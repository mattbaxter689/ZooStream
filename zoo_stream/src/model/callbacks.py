import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.transformers
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from model.model_card import build_model_card, MODEL_NAME


logger = logging.getLogger(__name__)

PARAMS_FILENAME = "training_params.json"

CURATED_PARAMS = [
    "num_train_epochs",
    "learning_rate",
    "weight_decay",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "lr_scheduler_type",
    "warmup_ratio",
    "seed",
]


# Helpers to be used by callbacks
def latest_eval(state: TrainerState) -> dict[str, float]:
    """
    Most recent eval_* metrics from the trainers log history
    """
    for entry in reversed(state.log_history):
        if "eval_loss" in entry:
            return {
                k: v
                for k, v in entry.items()
                if k.startswith("eval_") and isinstance(v, (int, float))
            }
    return {}


def build_training_params(
    args: TrainingArguments, state: TrainerState, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Everything needed to reproduce / audit a checkpoint, as plain json
    """
    return {
        "save_at": datetime.now(timezone.utc).isoformat(),
        "globale_step": state.globale_step,
        "epoch": state.epoch,
        "best_metric": state.best_metric,
        "best_model_checkpoint": state.best_model_checkpoint,
        "latest_eval": latest_eval(state),
        "azureml_run_id": os.environ.get("AZUREML_RUN_ID"),
        "training_args": args.to_dict(),
        **(extra or {}),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_test(json.dumps(payload, indent=2, default=str), encoding="utf-8")


# Callback implementations
class CuratedMlflowCallback(TrainerCallback):
    """
    Custom MLflow logger to avoind the 500-character parameter truncation errors
    """

    def __init__(self, extra_params: dict | None = None) -> None:
        super().__init__()
        self.extra_params = extra_params or {}

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if not state.is_world_process_zero:
            return

        args_dict = args.to_dict()
        params = {k: args_dict[k] for k in CURATED_PARAMS if k in args_dict}
        params.update(self.extra_params)

        # Truncate string representations safely
        safe_params = {k: str(v)[:500] for k, v in params.items()}
        mlflow.log_params(safe_params)

        # Dump full un-truncated config as artifact
        mlflow.log_dict(args_dict, "config/training_args.json")

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict | None = None,
        **kwargs: Any,
    ) -> None:
        if logs and state.is_world_process_zero:
            metrics = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
            mlflow.log_metrics(metrics, step=state.global_step)


class CheckpointParamsCallback(TrainerCallback):
    """
    Writes the training_params.json into each checkpoint folder,
    so that the params stay alongside each model's artifacts.
    """

    def __init__(self, extra_params: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.extra_params = extra_params or {}

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        if not state.is_world_process_zero:
            return

        ckpt_dir = (
            Path(args.output_dir) / f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
        )
        if not ckpt_dir.is_dir():
            logger.warning(f"Expected checkpoint dir {ckpt_dir} not foind; skipping")
            return

        payload = build_training_params(args, state, self.extra_params)
        _write_json(ckpt_dir / PARAMS_FILENAME, payload)
        logger.info(f"Save training params to {ckpt_dir / PARAMS_FILENAME}")


class ModelCardCallback(TrainerCallback):
    """
    At end of training (best checkpoint is already loaded because of
    load_best_model_at_end) export a clean, registerable folder. Because
    weights are saved first, PEFT will create it's own model card. Ours is added
    last so it overwrites that one
    """

    def __init__(
        self,
        export_dir: str | Path,
        artifact_filename: str,
        context: dict[str, Any] | None = None,
        log_to_mlflow: bool = True,
    ) -> None:
        super().__init__()
        self.export_dir = Path(export_dir)
        self.artifact_filename = artifact_filename
        self.context = context or {}
        self.log_to_mlflow = log_to_mlflow

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model=None,
        processing_class=None,
        **kwargs: Any,
    ) -> None:

        if not state.is_world_process_zero:
            return

        if model is None:
            raise RuntimeError(
                "Trainer did not pass `model` to on_train_end; Cannot export adapter"
            )

        if processing_class is None:
            logger.warning(
                "No `processing_class` was passed; tokenizer will not be saved with adapter"
            )

        export = self.export_dir
        export.mkdir(parents=True, exist_ok=True)

        # First save the weights and tokenizer
        model.save_pretrained(export)
        if processing_class is not None:
            processing_class.save_pretrained(export)

        # Then save out files, written last
        metadata = self.create_final_metadata(args, state)
        _write_json(export / self.artifact_filename, metadata)

        params = build_training_params(args, state, self.context)
        params["selected_checkpoint"] = state.best_model_checkpoint
        _write_json(export / PARAMS_FILENAME, params)

        (export / "README.md").write_text(
            build_model_card(metadata, params, self.context), encoding="utf-8"
        )

        if self.log_to_mlflow:
            mlflow.log_artifacts(str(export), artifact_path="adapter_model")

        logger.info(f"Export adapter, card, and metadata to {export}")

    def create_final_metadata(
        self,
        args: TrainingArguments,
        state: TrainerState,
    ) -> dict[str, int | str]:
        """
        Helper to create the custom model metadata artifact
        """
        return {
            "model_name": MODEL_NAME,
            "best_checkpoint_step": state.best_model_checkpoint,
            "best_metric": {
                "metric_name": args.metric_for_best_model,
                "value": state.best_metric,
            },
            "latest_eval": latest_eval(state),
            "training_stats": {
                "epoch": state.epoch,
                "global_step": state.global_step,
                "total_flos": state.total_flos,
                "log_history": state.log_history[-5:],  # Last few logs
            },
            "hyperparameters": {
                "learning_rate": args.learning_rate,
                "batch_size": args.per_device_train_batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "max_seq_length": getattr(args, "max_length", None),
            },
            "lora": self.context.get("lora", {}),
            "data": self.context.get("data", {}),
        }
