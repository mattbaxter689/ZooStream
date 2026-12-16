import argparse
from datetime import datetime, timedelta, timezone

from src.repository import insert_new_api_key
from src.migrations import run_migrations
from src.security import generate_api_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Label for who/what this key is for")
    parser.add_argument("--expires-days", type=int, default=None)
    args = parser.parse_args()

    # Make sure table exists
    run_migrations()

    expires_at = (
        datetime.now(timezone.utc) + timedelta(days=args.expires_days)
        if args.expires_days
        else None
    )
    raw_key, prefix, key_hash = generate_api_key()
    record = insert_new_api_key(args.name, prefix, key_hash, expires_at)

    print(f"Created key #{record.id} for '{record.name}'")
    print(f"Expires: {record.expires_at or 'never'}")
    print("\nAPI key (copy it now, it cannot be shown again):\n")
    print(f"  {raw_key}\n")


if __name__ == "__main__":
    main()
