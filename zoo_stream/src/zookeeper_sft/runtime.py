import re
import time
from collections.abc import Iterable, Iterator
from datetime import datetime, timedelta

OFFSET_RE = re.compile(r"^\+(\d{2}):(\d{2}):(\d{2})\.(\d{3})")


def _offset_seconds(m: re.Match) -> float:
    h, mi, s, ms = (int(g) for g in m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000


def _zk_ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S,") + f"{dt.microsecond // 1000:03d}"


def stream_logs(
    generated_lines: Iterable[str],
    max_lines: int | None = None,
    max_duration_s: float | None = None,
    realtime: bool = False,
    t0: datetime | None = None,
) -> Iterator[str]:
    """
    Consume output line by line. Header lines get a real timestamp; stack-trace continuation lines pass through unchaged.
    Stops at max_lines records or once the offset passes max_duration_s
    """
    t0 = t0 or datetime.now()
    wall_start = time.monotonic()
    records = 0
    last_offset = 0.0

    for line in generated_lines:
        m = OFFSET_RE.match(line)
        if not m:
            if records:
                yield line
            continue
        # so we never go backwards
        offset = max(_offset_seconds(m), last_offset)
        if max_duration_s is not None and offset > max_duration_s:
            return
        if max_lines is not None and records >= max_lines:
            return

        if realtime:
            delay = offset - (time.monotonic() - wall_start)
            if delay > 0:
                time.sleep(delay)

        last_offset = offset
        records += 1
        yield _zk_ts(t0 + timedelta(seconds=offset)) + line[m.end() :]
