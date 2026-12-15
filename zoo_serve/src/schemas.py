from datetime import datetime
from pydantic import BaseModel, ConfigDict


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
    revoked_at: datetime | None = None
