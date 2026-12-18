import json
import logging
import random
from collections import Counter
from datetime import timedelta
from pathlib import Path

from zookeeper_sft.config.pipeline_config import DataPrepPipelineConfig
from zookeeper_sft.labeling import build_instruction, label_window
from zookeeper_sft.models import SFTRecord
from zookeeper_sft.parser import parse_lines
from zookeeper_sft.splitting import (
    SPLITS,
    apply_embargo,
    assign_splits,
    group_by_source,
    make_blocks,
    split_by_source,
)
from zookeeper_sft.windows import windows_for_block

logger = logging.getLogger(__name__)


def build_sft_dataset(
    config: DataPrepPipelineConfig, input_path: Path, output_path: Path
) -> dict[str, int]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input log not found: {input_path}")

    logger.info(f"Parsing {input_path}")
    with open(input_path, "r", encoding="utf-8", errors="replace") as f:
        entries = list(parse_lines(f, config.log_regex))
    logger.info(f"Parsed {len(entries)} records")
    entries = split_by_source(
        entries, timedelta(seconds=config.source_split_tolerance_seconds)
    )

    blocks = make_blocks(
        entries,
        block_duration=timedelta(minutes=config.block_duration_minutes),
        max_gap=timedelta(seconds=config.max_gap_seconds),
    )
    assignment = assign_splits(blocks, config.split_fractions, config.seed)
    blocks = apply_embargo(
        blocks, assignment, timedelta(seconds=config.embargo_seconds)
    )

    caps = {
        "train": config.max_samples,
        "val": max(
            1,
            round(
                config.max_samples
                * config.split_fractions[1]
                / config.split_fractions[0]
            ),
        ),
        "test": max(
            1,
            round(
                config.max_samples
                * config.split_fractions[2]
                / config.split_fractions[0]
            ),
        ),
    }

    # Collect per split first, then shuffle, so a cap doesn't
    # just keep the earliest blocks
    records: dict[str, list[SFTRecord]] = {s: [] for s in SPLITS}
    rng = random.Random(config.seed)

    for block, split in zip(blocks, assignment):
        if not block.entries:
            continue
        for source, source_entries in group_by_source(block.entries).items():

            for window in windows_for_block(
                source_entries,
                rng,
                windows_per_100_lines=config.windows_per_100_lines,
                duration_share=config.duration_share,
                min_len=config.min_lines,
                max_len=config.max_lines,
                duration_s=config.durations_s,
                max_windows=config.max_windows_per_block,
            ):
                if not window.entries:
                    continue
                output = window.render()
                if len(output) > config.max_output_chars:
                    continue
                label = label_window(window, config.scenario_keywords)
                records[split].append(
                    SFTRecord(
                        instruction=build_instruction(window, label, rng),
                        output=output,
                        meta={
                            "split": split,
                            "block_id": block.block_id,
                            "server": source,
                            "mode": window.mode,
                            "lines": len(window.entries),
                            "duration_s": window.duration_s,
                            "composition": label.composition,
                            "scenarios": list(label.scenarios),
                        },
                    )
                )
    output_path.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split in SPLITS:
        rows = records[split]
        rng.shuffle(rows)
        rows = rows[: caps[split]]

        with open(output_path / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r.to_dict()) + "\n")
        counts[split] = len(rows)
        logger.info(
            f"{split}: {len(rows)} records, composition {dict(Counter(r.meta['composition'] for r in rows))}"
        )
    return counts
