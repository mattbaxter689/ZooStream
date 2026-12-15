import logging

from src.migrations import run_migrations

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("main")


def main():
    applied = run_migrations()


if __name__ == "__main__":
    main()
