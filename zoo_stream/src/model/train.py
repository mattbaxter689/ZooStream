import gc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import torch
from transformers import EarlyStoppingCallback, TrainerCallback
from trl import SFTConfig, SFTTrainer

from model.callbacks import (
        CheckpointParamsCallback,
        CuratedMlflowCallback,
        ModelCardCallback,
        latest_eval
        )
from model.config.loader import load_config
from model.config.model_config import LoraConfigSchema, ModelFitConfig, TrainConfig
from model.data import load_splits
from model.zoo_model import setup_model_and_tokenizer

logger = logging.getLogger(__name__)

@dataclass
class TrainResult:
    best_metric: float | None
    best_checkpoint: str | None
    eval_metrics: dict[str, Any] = field(default_factory=dict)
    export_dir: Path | None = None

def apply_overrides(cfg: ModelFitConfig, overrides: dict[str, Any]) -> ModelFitConfig:
    """
    Apply flat overrides on top of the YAML config. Keys are either TraingConfig
    fields or lora_<field>. 
    """
    if not overrides:
        return cfg

    train_keys = set(TrainConfig.model_fields)
    lora_keys = {f"lora_{k}" for k in LoraConfigSchema.model_fields}
    unknown = set(overrides) - train_keys - lora_keys
    if unknown:
        raise ValueError(f"Unknown override keys: {sorted(unknown)}")

    train_updates = {k: v for k, v in overrides.items() if k in train_keys)}
    lora_updates = {k.removeprefix("lora_"): v for k, v, in overrides.items() if k in lora_keys}
    return cfg.model_copy(
            update={
                "training": TrainConfig.model_validate(
                    {**cfg.training.model_dump(), **train_updates}
                    ),
                "lora": LoraConfigSchema.model_validate(
                    {**cfg.lora.model_dump(), **lora_updates}
                    )
                }
            )

def train(
    config_path: str | Path,
    dataset_path: str | Path,
    model_path: str,
    export_dir: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
    extra_callbacks: list[TrainerCallback] | None = None,
    extra_params: dict[str, Any] | None = None,
    is_final: bool = True
) -> TrainResult:
    """
    is_final=True -> exports adapter and model card to export_dir
    is_final=False -> a tuning trial: checkpoints and metrics only
    """
    cfg = apply_overrides(load_config(config_path), overrides or {})
    output_dir = Path(output_dir or cfg.paths.output_dir)

    if is_final and export_dir is None:
        raise ValueError("export_dir is required when is_final=True")

    # load dataset
    split_dataset = load_splits(dataset_path, ("train", "val"))
    n_train, n_val = len(split_dataset["train"]), len(split_dataset["val"])

    model, tokenizer = setup_model_and_tokenizer(
        model_path=model_path,
        lora_r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
    )

    def to_prompt_completion(example):
        return {
            "prompt": [{"role": "user", "content": example["instruction"]}],
            "completion": [{"role": "assistant", "content": example["output"]}],
        }

    split_dataset = split_dataset.map(
            to_prompt_completion,
            remove_columns=split_dataset["train"].colume_names
            )

    training_args = SFTConfig(
        output_dir=str(output_dir),
        eval_strategy="steps",
        eval_steps=10,
        save_strategy="steps",
        save_steps=10,
        save_total_limit=2,
        num_train_epochs=cfg.training.epochs,
        learning_rate=cfg.training.learning_rate,
        per_device_train_batch_size=cfg.training.batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        weight_decay=cfg.training.weight_decay,
        logging_steps=5,
        fp16=False,
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        max_length=cfg.training.max_seq_length,
        completion_only_loss=True,
        eos_token="<|im_end|>",
        disable_tqdm=True,
    )

    context: dict[str, Any] = {
            "base_model_path": model_path,
            "lora": cfg.lora.model_dump(),
            "training_config": cfg.training.model_dump(),
            "data": {"dataset_dir": str(dataset_path), "train_rows": n_train, "val_rows": n_val},
            "overrides": overrides or {}
            **(extra_params or {})
            }

    callbacks: list[TrainerCallback] = [
            CuratedMlflowCallback(
                extra_params={
                    "lora_r": cfg.lora.r,
                    "lora_alpha": cfg.lora.alpha,
                    "lora_dropout": cfg.lora.dropout,
                    "max_seq_length": cfg.training.max_seq_length
                    }
                ),
            CheckpointParamsCallback(extra_params=context),
            # Set to 1 due to time taken for training. I use an old GPU due to cost
            # and this helps prevent overly long training runs
            EarlyStoppingCallback(early_stopping_patience=1),
            *(extra_callbacks or [])
            ]

    if is_final:
        callbacks.append(
                ModelCardCallback(
                    export_dir=export_dir,
                    artifact_filename=cfg.paths.artifact_name,
                    context=context
                    )
                )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=split_dataset["train"],
        eval_dataset=split_dataset["val"],
        callbacks=callbacks
    )

    try:
        logger.info("Starting training for custom model")
        trainer.train()
        state = trainer.state
        return TrainResult(
                best_metric=state.best_metric,
                best_checlpoint=state.best_model_checkpoint,
                eval_metrics=latest_eval(state)
                export_dir=Path(export_dir) if is_final else None
                )

    finally:
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
