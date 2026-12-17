from collections.abc import Iterator
from contextlib import contextmanager
import sqlite3
from typing import Any

from src.config import get_settings


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """
    Open a connection; commit on success, rollback on error, always close
    """
    path = get_settings().database_path
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
    finally:
        conn.close()


def execute(sql: str, params: tuple[Any, ...] = ()) -> int:
    """
    Run a write statement and return the last inserted row_id
    """
    with get_connection() as conn:
        return conn.execute(sql, params).lastrowid


def fetch_one(sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    """
    Fetch a single row, returning as a dictionary if possible.
    This will be used to also coerce to pydantic base model
    """
    with get_connection() as conn:
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row else None


def fetch_all(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]] | None:
    """
    Fetch all matching rows based on criteria
    """
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows] if rows else None


def ping() -> bool:
    try:
        return fetch_one("SELECT 1 AS ok") is not None
    except sqlite3.SQLITE_ERROR:
        return False
