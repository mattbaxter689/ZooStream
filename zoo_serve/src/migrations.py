import structlog
import hashlib
import re
from src.database import get_connection
from src.config import get_settings

logger = structlog.get_logger("migrations")

_FILENAME_RE = re.compile(r"^(\d{3,})_([a-z0-9_]+)\.sql$")

_BOOKKEEPING_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    checksum   TEXT NOT NULL,
    applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"""


class MigrationError(RuntimeError):
    pass


def run_migrations() -> list[str]:
    """
    Apply pending migrations. Returns the versions applied in this run
    """
    migrations_dir = get_settings().migrations_dir
    files = sorted(p for p in migrations_dir.glob("*.sql"))

    applied_now: list[str] = []

    # First create the table to manage the migrations and ensure that we are
    # applying migrations for new files ONLY
    with get_connection() as conn:
        conn.execute(_BOOKKEEPING_SQL)
        conn.commit()

        # Fetch what migrations are currently recorded in table
        applied = {
            r["version"]: r["checksum"]
            for r in conn.execute("SELECT version, checksum FROM schema_migrations")
        }

        conn.isolation_level = None

        for path in files:

            # Extract the version and name from the migration
            match = _FILENAME_RE.match(path.name)
            if not match:
                raise MigrationError(
                    f"Bad migration filename '{path.name}' (expected NNN_name.sql)"
                )

            # Extract the sql and convert to hashed value. Check the hashed value for what is
            # returned as the checksum from the applied field
            version, name = match.groups()
            sql = path.read_text(encoding="utf-8")
            checksum = hashlib.sha256(sql.encode()).hexdigest()

            if version in applied:
                if applied[version] != checksum:
                    raise MigrationError(
                        f"Migration {path.name} was modified after being applied. "
                        "Add a new migration instead of editing an old one"
                    )
                continue

            # If this is a new migration file, then execute the sql in the migration
            # And load the hashed value to maintain records of executed migrations
            script = (
                "BEGIN;\n"
                f"{sql}\n"
                "INSERT INTO schema_migrations (version, name, checksum) "
                f"VALUES ('{version}', '{name}', '{checksum}');\n"
                "COMMIT;"
            )

            try:
                conn.executescript(script)
            except Exception as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise MigrationError(f"Migration {path.name} failed: {exc}") from exc

            logger.info("Applied migration %s", path.name)
            applied_now.append(version)

    return applied_now
