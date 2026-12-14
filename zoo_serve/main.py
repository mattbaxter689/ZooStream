import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("main")


def main():
    print("Hello from zoo-serve!")


if __name__ == "__main__":
    main()
