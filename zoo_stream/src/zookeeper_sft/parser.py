import re
from collections.abc import Iterable, Iterator
from dataclasses import replace
from datetime import datetime

from zookeeper_sft.models import LogEntry, ZK_TS_FORMAT


def parse_timestamp(value: str) -> datetime | None:
    try:
        return datetime.strptime(value, ZK_TS_FORMAT)
    except ValueError:
        return None


def parse_line(line: str, regex: re.Pattern) -> LogEntry | None:
    """
    Parse one header line. Returns None when the line doesn't match so
    the caller can attach it to the previous record (stack traces) instead
    of creating a fake UNKNOWN record
    """

    match = regex.match(line)
    if not match:
        return None
    ts_str = match.group(1)
    return LogEntry(
        timestamp=ts_str,
        level=match.group(2),
        thread_component=match.group(3),
        message=match.group(4),
        raw=line,
        ts=parse_timestamp(ts_str),
    )


def parse_lines(lines: Iterable[str], pattern: str) -> Iterator[LogEntry]:
    """
    Stream LogEntry records from raw lines. The regex is compiled once, and non-matching
    lines aer folded into the preceding record as continuation
    """
    regex = re.compile(pattern)
    current: LogEntry | None = None
    pending: list[str] = []

    for line in lines:
        line = line.rstrip("\n")
        if not line.strip():
            continue
        entry = parse_line(line, regex)
        if entry is None:
            if current is not None:
                pending.append(line)
            continue
        if current is not None:
            yield replace(current, continuation=tuple(pending))
        current, pending = entry, []

    if current is not None:
        yield replace(current, continuation=tuple(pending))
