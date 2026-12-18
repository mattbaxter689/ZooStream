from dataclasses import asdict, dataclass, field
from datetime import datetime

ZK_TS_FORMAT = "%Y-%m-%d %H:%M:%S,%f"


def format_offset(seconds: float) -> str:
    """
    Render a relative offset as +HH:MM:SS.mmm

    The model should learn spacing between records, not the absolute
    clock time. A runtime wrapper later swaps offset for now() + offset
    """

    total_ms = max(0, round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)

    return f"+{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


@dataclass(frozen=True)
class LogEntry:
    """
    Entry that represents a single parsed Zookeeper log record

    `continuation` holds lines that belong to this record but don't match the
    header regex (stack traces, "Cause by:", "at org.apache..." lines)
    """

    timestamp: str
    level: str
    thread_component: str
    message: str
    raw: str
    ts: datetime | None = None
    continuation: tuple[str, ...] = ()
    # which server's log this record came from
    source: str = ""

    @property
    def primary_component(self) -> str:
        """
        Extracts root component name from ZooKeeper thread strings.

        Examples:
        - 'QuorumPeer[myid=1]/0:0:0:0:0:0:0:0:2181:FastLeaderElection@774' -> 'FastLeaderElection'
        - '/10.10.34.11:3888:QuorumCnxManager$Listener@493'               -> 'QuorumCnxManager'
        - 'SendWorker:188978561024:QuorumCnxManager$SendWorker@688'     -> 'QuorumCnxManager'
        """
        # Strip line number following '@'
        component_part = self.thread_component.split("@")[0]
        raw_name = component_part.split(":")[-1].split("/")[-1]
        return raw_name.split("$")[0] if raw_name else self.thread_component

    @property
    def is_warning_or_error(self) -> bool:
        """
        Indicates if log level specifies issue
        """
        return self.level in ("ERROR", "WARN")

    @property
    def full_text(self) -> str:
        """Header lines plus any stack-trace continuation lines"""
        return "\n".join((self.raw, *self.continuation))

    def render_relative(self, t0: datetime) -> str:
        """Return the record with its leading timestamp replaced by an offset from t0"""
        if self.ts is None or not self.raw.startswith(self.timestamp):
            return self.full_text
        offset = format_offset((self.ts - t0).total_seconds())
        header = offset + self.raw[len(self.timestamp) :]
        return "\n".join((header, *self.continuation))


@dataclass(frozen=True)
class SFTRecord:
    """
    Represents the prompt / output pair to be used for model tuning.
    `meta` is for analysis and evaluation (split, block, scenario, window mode);
    Most SFT loaders ignore extra keys, but should still drop before training
    """

    instruction: str
    output: str
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
