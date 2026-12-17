from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field
from enum import Enum

from src.config import get_settings

_settings = get_settings()


class LogState(str, Enum):
    """
    The states based on what the training data was labelled with
    """

    NORMAL = "NORMAL_OPERATIONAL"
    ANOMALOUS = "ANOMALOUS_FAILURE"


class ApiKeyRecord(BaseModel):
    """
    An API key row as stored in the database (never contains
    raw key)
    """

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    key_prefix: str
    is_active: bool
    created_at: datetime
    last_used_at: datetime | None = None
    expires_at: datetime | None = None

    @classmethod
    def header_csv(cls) -> str:
        """
        A helper method to allow for referencing the fields as columns
        when executing SQL queries
        """
        return ", ".join(cls.model_fields.keys())


class GenerationRequest(BaseModel):
    state: LogState = Field(
        default=LogState.NORMAL, description="Kind of log window to generate"
    )
    component: str = Field(
        ...,
        pattern=r"^[A-Za-z0-9_.$-]{1,64}$",
        examples=["FastLeaderElection", "QuorumCnxManager", "NIOServerCnxn"],
        description="ZooKeeper component group, as seen in the training data.",
    )
    num_lines: int = Field(
        default=_settings.default_log_lines, ge=1, le=_settings.max_log_lines
    )
    temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=1.5,
        description="Low values keeps logs well-formed. 0 = greedy decoding",
    )
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)


class GenerationResponse(BaseModel):
    lines: list[str]
    requested_lines: int
    generated_lines: int
    truncated: bool = Field(
        description="True if generation hit the token limit before finishing"
    )
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    database_ok: bool


class ErrorResponse(BaseModel):
    detail: str
