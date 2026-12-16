import argparse
import logging
import shutil
import sys
from pathlib import Path
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

import mlflow
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("download_model")


def _find_dir_containing(root: Path, filename: str) -> Path | None:
    for match in sorted(root.rglob(filename)):
        return match.parent
    return None


def fetch_from_mlflow(settings, dst: Path) -> Path:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    log.info(
        "Downloading %s from %s",
        settings.mlflow_model_uri,
        settings.mlflow_tracking_uri,
    )
    return Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=settings.mlflow_model_uri, dst_path=str(dst)
        )
    )


def _azure_ml_client(settings):

    required = {
        "AZUREML_SUBSCRIPTION_ID": settings.azure_subscription_id,
        "AZUREML_RESOURCE_GROUP": settings.azure_resource_group,
        "AZUREML_WORKSPACE_NAME": settings.azure_workspace_name,
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        raise SystemExit(f"Missing Azure ML settings: {', '.join(missing)}")

    # Picks up `az login`, env-var service principals, managed identity, etc.
    return MLClient(
        DefaultAzureCredential(),
        settings.azure_subscription_id,
        settings.azure_resource_group,
        settings.azure_workspace_name,
    )


def fetch_from_azureml(settings, dst: Path) -> Path:
    client = _azure_ml_client(settings)

    if settings.azureml_model_name is None or settings.mlflow_model_uri is None:
        raise SystemExit(
            "Either AzureML Model name needs to be specified, or the MlFlow model URI"
        )

    if (
        settings.azureml_model_name is not None
        and settings.mlflow_model_uri is not None
    ):
        raise SystemExit(
            "Please ensure that only 1 of AzureML model name or Mlflow model URI are specified"
        )

    # Option A: a model registered in the workspace
    if settings.azureml_model_name:
        name = settings.azureml_model_name
        version = (
            settings.azureml_model_version
            or client.models.get(name, label="latest").version
        )
        log.info("Downloading Azure ML registered model %s (version %s)", name, version)
        client.models.download(name=name, version=version, download_path=str(dst))
        return dst

    # Option B: a run artifact, fetched through the workspace's MLflow endpoint
    if not settings.mlflow_model_uri:
        raise SystemExit(
            "For MODEL_SOURCE=azureml set AZUREML_MODEL_NAME (registered model) "
            "or MLFLOW_MODEL_URI (runs:/<run_id>/<path>)"
        )

    workspace = client.workspaces.get(settings.azure_workspace_name)
    mlflow.set_tracking_uri(workspace.mlflow_tracking_uri)
    log.info(
        "Downloading %s from Azure ML workspace %s",
        settings.mlflow_model_uri,
        settings.azure_workspace_name,
    )
    return Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=settings.mlflow_model_uri, dst_path=str(dst)
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Helper to resolve downloading the necessary models for the API"
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even if present")
    args = parser.parse_args()

    settings = get_settings()
    final_dir = settings.merged_model_path

    if final_dir.exists() and not args.force:
        log.info("Model already prepared at %s (use --force to rebuild)", final_dir)
        return 0
    if not settings.mlflow_model_uri:
        log.error("MLFLOW_MODEL_URI is not set (see .env.example)")
        return 1

    dtype = getattr(torch, settings.torch_dtype)
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = settings.model_dir / "mlflow_artifact"
    tmp_dir = settings.model_dir / "merged.tmp"

    # 1. Download the artifact ------------------------------------------------
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True)
    if settings.model_source == "azureml":
        local_root = fetch_from_azureml(settings, raw_dir)
    else:
        local_root = fetch_from_mlflow(settings, raw_dir)

    adapter_dir = _find_dir_containing(local_root, "adapter_config.json")
    tokenizer_dir = _find_dir_containing(
        local_root, "tokenizer_config.json"
    ) or _find_dir_containing(local_root, "tokenizer.json")

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    tokenizer = None
    if tokenizer_dir:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    # 2. Build the servable model --------------------------------------------
    if adapter_dir:
        peft_config = PeftConfig.from_pretrained(adapter_dir)
        if settings.base_model_location:
            base_id = settings.base_model_location
        else:
            raise SystemExit("No HF token configured to download model")

        log.info("Found LoRA/QLoRA adapter. Base model: %s", base_id)

        model = AutoModelForCausalLM.from_pretrained(
            base_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(base_id)

        # If training added tokens (e.g. a pad token), the base embedding matrix
        # must be resized *before* loading the adapter or shapes won't match.
        embeddings = model.get_input_embeddings().num_embeddings
        if len(tokenizer) != embeddings:
            log.info(
                "Resizing embeddings %d -> %d to match tokenizer",
                embeddings,
                len(tokenizer),
            )
            model.resize_token_embeddings(len(tokenizer))

        model = PeftModel.from_pretrained(model, adapter_dir)
        log.info("Merging adapter into base weights...")
        model = model.merge_and_unload()
    else:
        model_dir = _find_dir_containing(local_root, "config.json")
        if model_dir is None:
            log.error("No adapter_config.json or config.json found in the artifact")
            return 1
        log.info("Found a full model (no adapter); using it directly")
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=dtype, low_cpu_mem_usage=True
        )
        if tokenizer is None:
            log.error("No tokenizer found in the artifact")
            return 1

    # 3. Save atomically ------------------------------------------------------
    log.info("Saving to %s", final_dir)
    model.save_pretrained(tmp_dir, safe_serialization=True)
    tokenizer.save_pretrained(tmp_dir)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    tmp_dir.rename(final_dir)
    shutil.rmtree(raw_dir, ignore_errors=True)

    log.info("Done. You can now start the API.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
