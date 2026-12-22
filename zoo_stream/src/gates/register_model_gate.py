import argparse
import json
import logging
from pathlib import Path

from register.register import (
    Decision,
    apply_decision,
    get_client,
    production_versions,
    decide_by_metric,
    register_candidate,
)
from utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Model registration / promotion gate")
    sub = parser.add_subparsers(dest="command", required=True)

    reg = sub.add_parser("register", help="Register a candidate version")
    reg.add_argument(
        "--model-path", required=True, help="Folder exported by the fit gate"
    )
    reg.add_argument("--model-name", required=True)
    reg.add_argument("--artifact-name", default="custom_metadata.json")
    reg.add_argument(
        "--output-path", default=None, help="Writes registered_model.json here"
    )
    reg.add_argument("--auto-promote", action="store_true")
    reg.add_argument("--min-delta", type=float, default=0.0)
    reg.add_argument("--max-value", type=float, default=None)

    pro = sub.add_parser("promote", help="Promote or reject a registered version")
    pro.add_argument("--model-name", default=None)
    pro.add_argument("--version", default=None)
    pro.add_argument(
        "--registered-model", default=None, help="Folder with registered_model.json"
    )
    pro.add_argument(
        "--eval-report", required=True, help="Folder or file with report.json"
    )

    return parser.parse_args()


def _read_json(path: str, default_name: str) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / default_name
        return json.loads(p.read_text())


def run_register(args: argparse.Namespace) -> None:
    client = get_client()
    metadata = json.loads((Path(args.model_path) / args.artifact_name).read_text())
    candidate = register_candidate(client, args.model_path, args.model_name, metadata)

    outcome = "candidate"
    if args.auto_promte:
        champions = production_versions(client, args.model_name)
        decision = decide_by_metric(
            candidate,
            champions[0] if champions else None,
            min_delta=args.min_delta,
            max_value=args.max_value,
        )
        outcome = apply_decision(client, args.model_name, candidate.version, decision)

    if args.output_path:
        out = Path(args.output_path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "registered_model.json").write_text(
            json.dumps(
                {"name": candidate.name, "version": candidate.version, "stage": outcome}
            )
        )

    logger.info(f"{candidate.name} v{candidate.version} -> {outcome}")


def run_promote(args: argparse.Namespace) -> None:
    name, version = args.model_name, args.version
    if args.registered_model:
        reg = _read_json(args.registered_model, "registered_model.json")
        name, version = reg["name"], reg["version"]
    if not (name and version):
        raise SystemExit("Provide --model-name and --version, or --registered_model")

    report = _read_json(args.eval_report, "report.json")
    decision = Decision(bool(report["challenger_wins"]), str(report["reason"]))
    outcome = apply_decision(get_client(), name, version, decision)
    logger.info(f"{name} v{version} -> {outcome}: {decision.reason}")


if __name__ == "__main__":
    setup_logging()
    args = parse_args()
    run_register(args) if args.command == "register" else run_promote(args)
