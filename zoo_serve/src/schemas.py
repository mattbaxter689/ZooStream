from datetime import datetime
from pydantic import BaseModel, ConfigDict
from enum import Enum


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


class LogState(str, Enum):
    """
    The states based on what the training data was labelled with
    """

    NORMAL = "NORMAL_OPERATIONAL"
    ANOMALOUS = "ANOMALOUS_FAILURE"
