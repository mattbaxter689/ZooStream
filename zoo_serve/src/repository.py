from datetime import datetime, timezone

from src.schemas import ApiKeyRecord
from src.database import execute, fetch_one


def insert_new_api_key(
    name: str, key_prefix: str, key_hash: str, expires_at: datetime | None = None
) -> ApiKeyRecord:
    """
    Create a new API key
    """

    key_id = execute(
        "INSERT INTO api_keys (name, key_prefix, key_hash, expires_at) VALUES (?, ?, ?, ?)",
        (name, key_prefix, key_hash, expires_at.isoformat() if expires_at else None),
    )
    if key_id is None:
        raise RuntimeError("Faild to create new key id")

    row = fetch_one(
        f"SELECT {ApiKeyRecord.header_csv()} FROM api_keys WHERE id = ?", (key_id,)
    )
    return ApiKeyRecord.model_validate(row)


def get_active_key_by_hash(key_hash: str) -> ApiKeyRecord | None:
    """
    Fetch the key by it's hased value, ensuring that it checks for ACTIVE keys
    """
    row = fetch_one(
        f"SELECT {ApiKeyRecord.header_csv()} FROM api_keys WHERE key_hash = ? and is_active = 1",
        (key_hash,),
    )

    return ApiKeyRecord.model_validate(row) if row else None


def touch_last_used(key_id: int) -> None:
    execute(
        "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
        (datetime.now(timezone.utc), key_id),
    )
