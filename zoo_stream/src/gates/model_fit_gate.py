import argparse
import json
import logging
import os
from pathlib import Path

from model.train import train
from utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Model fit gate to train LLM model")
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Location of the base Qwen model on Azure",
    )
    parser.add_argument(
        "--train-data",
        type=str,
        required=True,
        help="Location of transformed log data for model fit",
    )
    parser.add_argument(
        "--model-output",
        type=str,
        required=True,
        helper="Output folder for the exported adapter + model card",
    )
    parser.add_argument(
        "--best-params",
        type=str,
        default=None,
        help="Optional best_params.json (file or folder) from the tuning gate",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/model_fit_pipeline.yaml"),
        help="Path to yaml config for data prep pipeline",
    )

    return parser.parse_args()


def load_overrides(path: str | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    if p.is_dir():
        p = p / "best_params.json"
    return json.loads(p.read_text())["overrides"]


def run(args: argparse.Namespace):

    setup_logging()

    # Force to bind to the current DSL step run.
    step_run_id = os.environ.get("AZUREML_RUN_ID")
    if step_run_id:
        os.environ["MLFLOW_RUN_ID"] = step_run_id

    overrides = load_overrides(args.best_params)
    if overrides:
        logger.info(f"Apply tuned overrides: {overrides}")

    result = train(
        config_path=args.config,
        dataset_path=args.train_data,
        model_path=args.model_dir,
        export_dir=args.model_output,
        overrides=overrides,
    )
    logger.info(
        f"best_metric={result.best_metric} checkpoint={result.best_checkpoint} "
        f"exported={result.export_dir}"
    )


if __name__ == "__main__":
    args = parse_args()
    run(args)
