from pathlib import Path
from datasets import DatasetDict, load_dataset


def load_splits(
    data_dir: str | Path, splits: tuple[str, ...] = ("train", "val")
) -> DatasetDict:
    """
    Load the splits written by the data prep gate. Splits have been time blocked with
    an embargo, so use as-is rather than re-splitting
    """

    base = Path(data_dir)
    files = {s: str(base / f"{s}.jsonl") for s in splits}
    missing = [f for f in files.values() if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing split files {missing}")
    return load_dataset("json", data_files=files)
