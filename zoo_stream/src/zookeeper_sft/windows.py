import bisect
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from zookeeper_sft.models import LogEntry


@dataclass(frozen=True)
class Window:
    entries: tuple[LogEntry, ...]
    mode: Literal["count", "duration"]
    duration_s: int | None = None

    def render(self) -> str:
        t0 = self.entries[0].ts
        return "\n".join(e.render_relative(t0) for e in self.entries)


def sample_count_windows(
    entries: tuple[LogEntry, ...],
    rng: random.Random,
    n: int,
    min_len: int,
    max_len: int,
) -> Iterator[Window]:
    if len(entries) < min_len:
        return
    seen: set[tuple[int, int]] = set()
    for _ in range(n):
        length = rng.randint(min_len, min(max_len, len(entries)))
        start = rng.randint(0, len(entries) - length)
        if (start, length) in seen:
            continue
        seen.add((start, length))
        yield Window(entries[start : start + length], "count")


def sample_duration_windows(
    entries: tuple[LogEntry, ...],
    rng: random.Random,
    n: int,
    duration_s: tuple[int, ...],
) -> Iterator[Window]:
    """
    Windows start on a real record and span exactly `duration` of wall time.
    Only starts that leave a full duration inside the block are allowed, so a
    "30 seconds" example is never silently truncated by the block step.
    """
    if not entries:
        return
    times = [e.ts for e in entries]
    block_end = times[-1]
    seen: set[tuple[int, int]] = set()

    for _ in range(n):
        duration = rng.choice(duration_s)
        span = timedelta(seconds=duration)
        last_valid_start = bisect.bisect_right(times, block_end - span) - 1
        if last_valid_start < 0:
            continue
        start = rng.randint(0, last_valid_start)
        end = bisect.bisect_left(times, times[start] + span)
        if (start, duration) in seen:
            continue
        seen.add((start, duration))
        yield Window(entries[start:end], "duration", duration)


def windows_for_block(
    entries: tuple[LogEntry, ...],
    rng: random.Random,
    windows_per_100_lines: float,
    duration_share: float,
    min_len: int,
    max_len: int,
    duration_s: tuple[int, ...],
    max_windows: int | None = None,
) -> Iterator[Window]:
    """
    Sample a number of windows proportional to block size, split between both modes
    """
    total = math.ceil(len(entries) * windows_per_100_lines / 100)
    if max_windows is not None:
        total = min(total, max_windows)
    n_duration = round(total * duration_share)
    yield from sample_count_windows(entries, rng, total - n_duration, min_len, max_len)
    yield from sample_duration_windows(entries, rng, n_duration, duration_s)
