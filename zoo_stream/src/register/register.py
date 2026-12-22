import logging
import os
from pathlib import Path

from azure.ai.ml import MLClient
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Model
from azure.identity import DefaultAzureCredential

from register.helpers import (
    STAGE,
    CANDIDATE,
    ARCHIVED,
    PRODUCTION,
    REJECTED,
    _set_stage,
    production_versions,
    _env,
    Decision,
)

logger = logging.getLogger(__name__)


def get_client() -> MLClient:
    """Works inside an AML job (AZUREML_ARM_*) and locally (AZURE_*)."""
    return MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=_env("AZUREML_ARM_SUBSCRIPTION", "AZURE_SUBSCRIPTION_ID"),
        resource_group_name=_env("AZUREML_ARM_RESOURCEGROUP", "AZURE_RESOURCE_GROUP"),
        workspace_name=_env("AZUREML_ARM_WORKSPACE_NAME", "AZURE_WORKSPACE_NAME"),
    )


def register_candidate(
    client: MLClient,
    model_path: str | Path,
    model_name: str,
    metadata: dict,
    run_id: str | None = None,
) -> Model:
    """
    Register the exported adapster folder as a new version tagged `candidate`.
    `metadata` is the custom_metadata.json written by ModelCardCallback
    """
    best = metadata.get("best_metric", {})
    tags = {
        "framework": "transformers",
        "method": "lora",
        "task": "text-generation",
        "base_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "metric_name": str(best.get("metric_name")),
        "metric_value": str(best.get("value")),
        "best_checkpoint": str(metadata.get("best_checkpoint")),
        "run_id": run_id or os.environ.get("AZUREML_RUN_ID", "local"),
        STAGE: CANDIDATE,
    }
    asset = Model(
        path=str(model_path),
        type=AssetTypes.CUSTOM_MODEL,
        name=model_name,
        description="Qwen LoRA adapter for ZooKeeper log generation (card + metadata involved)",
        tags=tags,
    )
    registered = client.models.create_or_update(asset)
    logger.info(f"Registered {registered.name} v{registered.version} as {CANDIDATE}")
    return registered


def decide_by_metric(
    candidate: Model,
    champion: Model | None,
    lower_is_better: bool = True,
    min_delta: float = 0.0,
    max_value: float | None = None,
) -> Decision:
    """
    Cheap rule using validation metric stored in the tags. If doing
    a real champion/challenger call, should use an evaluation report
    """
    cand_val = float(candidate.tags["metric_value"])

    if champion is None:
        if max_value is not None and (
            cand_val > max_value if lower_is_better else cand_val < max_value
        ):
            return Decision(
                False, f"no champion, but {cand_val:.4f} misses threshold {max_value}"
            )

        return Decision(True, "No existing production model")

    if champion.tags.get("metric_name") != candidate.tags.get("metric_name"):
        return Decision(False, "metric names differ; cannot compare on tags")

    champ_val = float(champion.tags["metric_value"])
    gain = (champ_val - cand_val) if lower_is_better else (cand_val - champ_val)
    if gain >= min_delta and gain > 0:
        return Decision(
            True, f"{cand_val:.4f} best champion v{champion.version} {champ_val:.4f}"
        )
    return Decision(
        False,
        f"{cand_val:.4f} does not beat champion v{champion.version} {champ_val:.4f}",
    )


def retire(client: MLClient, model: Model, superseeded_by: str) -> None:
    _set_stage(
        client, model.name, model.version, ARCHIVED, superseeded_by=superseeded_by
    )
    client.models.archive(name=model.name, version=model.version)
    logger.info(f"Archived {model.name} v{model.version}")


def promote(client: MLClient, name: str, version: str, reason: str) -> Model:
    """
    Make `version` the production model and archive whatever was production previously.
    The new version is tagged first so there is never a moment with no production model.
    If archiving fails the next run cleans up leftovers
    """
    new = _set_stage(client, name, version, PRODUCTION, promoted_reson=reason[:250])
    for old in production_versions(client, name):
        if old.version != new.version:
            retire(client, old, superseeded_by=new.version)
    logger.info(f"Promoted {name} v{version} to {PRODUCTION}")
    return new


def reject(client: MLClient, name: str, version: str, reason: str) -> Model:
    logger.info(f"Rejected {name} v{version}: {reason}")
    return _set_stage(client, name, version, REJECTED, rejected_reason=reason[:250])


def apply_decision(
    client: MLClient, name: str, version: str, decision: Decision
) -> str:
    if decision.promote:
        promote(client, name, version, decision.reason)
        return PRODUCTION
    reject(client, name, version, decision.reason)
    return REJECTED


def rollback(client: MLClient, name: str, version: str) -> Model:
    """
    Restores an archived version and makes it production again
    """
    client.models.restore(name=name, version=version)
    return promote(client, name, version, reason="manual rollback")


def register_and_promote(
    client: MLClient,
    model_path: str | Path,
    model_name: str,
    metadata: dict,
    **decide_kwargs,
) -> tuple[Model, str]:
    candidate = register_candidate(client, model_path, model_name, metadata)
    champions = production_versions(client, model_name)
    decision = decide_by_metric(
        candidate, champions[0] if champions else None, **decide_kwargs
    )
    return candidate, apply_decision(client, model_name, candidate.version, decision)
