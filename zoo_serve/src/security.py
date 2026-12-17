from datetime import datetime, timezone
import hmac
import hashlib
import secrets
from fastapi.exceptions import HTTPException
from fastapi import status, Security
from fastapi.security import APIKeyHeader

from src.config import get_settings
from src.repository import get_active_key_by_hash, touch_last_used
from src.schemas import ApiKeyRecord


KEY_PREFIX = "zs_"
_api_key_header = APIKeyHeader(name=get_settings().api_key_header, auto_error=False)


def hash_api_key(raw_key: str) -> str:
    """
    HMAC-SHA256 with server-side pepper
    Fast keyed hash is important here
    """
    pepper = get_settings().api_key_pepper.encode()
    return hmac.new(pepper, raw_key.encode(), hashlib.sha256).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """
    Return (raw_key, display_prefix, key_hash). Raw key shown
    only once
    """
    raw_key = f"{KEY_PREFIX}{secrets.token_urlsafe(64)}"
    return raw_key, raw_key[:10], hash_api_key(raw_key)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "ApiKey"},
    )


def require_api_key(raw_key: str | None = Security(_api_key_header)) -> ApiKeyRecord:
    if not raw_key:
        raise _unauthorized("Missing API key")

    record = get_active_key_by_hash(hash_api_key(raw_key))
    if record is None:
        raise _unauthorized("No active API key found")

    if record.expires_at and record.expires_at <= datetime.now(timezone.utc):
        raise _unauthorized("API key has expired")

    touch_last_used(record.id)
    return record
