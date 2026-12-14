from collections.abc import Iterator
import sqlite3
from pathlib import Path


def get_connection() -> Iterator[sqlite3.Connection]:
    """
    Open a connection; commit on success, rollback on error, always close
    """
    path = Path("data/zoo_serve.db")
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
