import logging
import random
import re
from collections import Counter
from dataclasses import dataclass, replace
from datetime import timedelta

from zookeeper_sft.models import LogEntry

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
_MYID_RE = re.compile(r"myid=(\d+)")


@dataclass(frozen=True)
class Block:
    block_id: int
    entries: tuple[LogEntry, ...]

    @property
    def has_issues(self) -> bool:
        return any(e.is_warning_or_error for e in self.entries)

    @property
    def start(self):
        return self.entries[0].ts

    @property
    def end(self):
        return self.entries[-1].ts


def split_by_source(entries: list[LogEntry], tolerance: timedelta) -> list[LogEntry]:
    """
    Tag each record with the server it came from

    A combined file made by concatenating several server's logs shows up as
    the timestamp jumping far backwards where one server's logs end and the next begins.
    Each stretch between jumps is one server; if is named after the most common`myid=N` in it,
    or `segment-N` if there is None. Records keep their original order
    """
    segments: list[list[LogEntry]] = [[]]
    prev_ts = None
    for e in entries:
        if e.ts is not None and prev_ts is not None and e.ts < prev_ts - tolerance:
            segments.append([])
        segments[-1].append(e)
        if e.ts is not None:
            prev_ts = e.ts

    tagged: list[LogEntry] = []
    used: set[str] = set()
    for i, seg in enumerate(segments):
        ids = Counter(
            m.group(1) for e in seg if (m := _MYID_RE.search(e.thread_component))
        )
        name = f"server-{ids.most_common(1)[0][0]}" if ids else f"segment-{i+1}"
        if name in used:
            name = f"{name}-{i + 1}"
        used.add(name)
        tagged.extend(replace(e, source=name) for e in seg)
    logger.info(
        f"Found {len(segments)} source segment(s): {dict(Counter(e.source for e in tagged))}"
    )
    return tagged


def group_by_source(entries: tuple[LogEntry, ...]) -> dict[str, tuple[LogEntry, ...]]:
    """Split a block's records by server, keeping time order within reach"""
    groups: dict[str, list[LogEntry]] = {}
    for e in entries:
        groups.setdefault(e.source, []).append(e)
    return {k: tuple(v) for k, v in groups.items()}


def make_blocks(
    entries: list[LogEntry], block_duration: timedelta, max_gap: timedelta
) -> list[Block]:
    """
    Cur the timeline into contiguous blocks. A block closes when it reach block_duration, or early at a quiet gap
    longer than max_gap.
    """
    timed = [e for e in entries if e.ts is not None]
    dropped = len(entries) - len(timed)
    if dropped:
        logger.warning(f"Dropped {dropped} records with unparseable timestamps")

    # Stable sort guards against minor out-of-order writes. With several
    # server this interleaves them on one timeline, so a block is a time
    # period shared by all server (one incident lands in one split); windows
    # are then cut server inside each block
    timed.sort(key=lambda e: e.ts)

    blocks: list[Block] = []
    current: list[LogEntry] = []
    for entry in timed:
        if current and (
            entry.ts - current[0].ts >= block_duration
            or entry.ts - current[-1].ts > max_gap
        ):
            blocks.append(Block(len(blocks), tuple(current)))
            current = []
        current.append(entry)
    if current:
        blocks.append(Block(len(blocks), tuple(current)))
    return blocks


def assign_splits(
    blocks: list[Block], fractions: tuple[float, float, float], seed: int
) -> list[str]:
    """
    Randomly assign whole blocks to splits, stratified by whether the block contains WARN/ERROR, so val and test
    both get incidents and healthy traffic. Deterministic for a given seed
    """
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f"split fractions must sum to 1, got {fractions}")

    rng = random.Random(seed)
    assignment = ["train"] * len(blocks)

    for has_issues in (True, False):
        ids = [b.block_id for b in blocks if b.has_issues == has_issues]
        rng.shuffle(ids)
        n = len(ids)
        n_val = round(n * fractions[1])
        n_test = round(n * fractions[2])
        if n >= 3:
            n_val, n_test = max(1, n_val), max(1, n_test)
        for i in ids[:n_val]:
            assignment[i] = "val"
        for i in ids[n_val : n_val + n_test]:
            assignment[i] = "test"

    return assignment


def apply_embargo(
    blocks: list[Block], assignment: list[str], embargo: timedelta
) -> list[Block]:
    """
    Trim block edges that touch a neighbouring block from a different split
    """
    trimmed: list[Block] = []
    for i, block in enumerate(blocks):
        cut_start = i > 0 and assignment[i - 1] != assignment[i]
        cut_end = i < len(blocks) - 1 and assignment[i + 1] != assignment[i]
        entries = [
            e
            for e in block.entries
            if not (cut_start and e.ts - block.start < embargo)
            and not (cut_end and block.end - e.ts < embargo)
        ]
        trimmed.append(Block(block.block_id, tuple(entries)))

    return trimmed
