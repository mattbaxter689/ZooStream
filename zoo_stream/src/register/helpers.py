import os
from dataclasses import dataclass
from datetime import datetime, timezone
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model

STAGE = "stage"
CANDIDATE = "candidate"
PRODUCTION = "production"
ARCHIVED = "archived"
REJECTED = "rejected"


@dataclass
class Decision:
    promote: bool
    reason: str


def _env(*names: str) -> str | None:
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    return None


def _version_key(model: Model) -> int:
    return int(model.version)


def production_versions(client: MLClient, name: str) -> list[Model]:
    """Active versions tagged production, with newest first"""
    models = client.models.list(name=name)
    prod = [m for m in models if (m.tags or {}).get(STAGE) == PRODUCTION]
    return sorted(prod, key=_version_key, reverse=True)


def _set_stage(
    client: MLClient, name: str, version: str, stage: str, **extra: str
) -> Model:
    model = client.models.get(name=name, version=version)
    model.tags = {
        **(model.tags or {}),
        STAGE: stage,
        f"{stage}_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }

    return client.models.create_or_update(model)
