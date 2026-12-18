from dataclasses import field
from pydantic import BaseModel, ConfigDict

DEFAULT_SCENARIO_KEYWORDS: dict[str, tuple[str, ...]] = {
    "a leader election": (
        "LOOKING",
        "New election",
        "Notification time out",
        "LEADER ELECTION TOOK",
    ),
    "session expirations": ("Expiring session",),
    "client connection loss": (
        "caught end of stream exception",
        "no session established for client",
        "Connection reset by peer",
        "Unexpected Exception",
    ),
    "quorum channel failures": (
        "Cannot open channel to",
        "Connection broken for id",
        "Broken pipe",
    ),
    "leader/follower sync failures": (
        "GOODBYE",
        "Unexpected exception causing shutdown while sock still open",
        "Exception when following the leader",
        "Unexpected exception, tries=",
        "Got zxid",
        "not first!",
    ),
    "server not serving requests": (
        "ZooKeeperServer not running",
        "shutdown of request processor complete",
    ),
}


class DataPrepPipelineConfig(BaseModel):
    """
    Central config for data preparation and processing
    """

    model_config = ConfigDict(frozen=True)

    log_regex: str = (
        r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2},\d{3})\s+-\s+(\w+)\s+\[(.*?)\]\s+-\s+(.*)$"
    )
    seed: int = 42

    # splitting all by time block
    split_fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)
    block_duration_minutes: int = 60
    max_gap_seconds: int = 300
    embargo_seconds: int = 120

    # Conatenated multi-server logs: a timestamp jump backwards by more
    # than thius marks the start of the next serves log
    source_split_tolerance_seconds: int = 300

    # Window sampling
    windows_per_100_lines: float = 10.0
    # fraction of windows that are time based
    duration_share: float = 0.4
    min_lines: int = 5
    max_lines: int = 200
    durations_s: tuple[int, ...] = (10, 30, 60, 120, 300)
    max_output_chars: int = 24_000
    max_windows_per_block: int | None = 40

    # Caps the samples
    max_samples: int = 3000

    scenario_keyworks: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_SCENARIO_KEYWORDS)
    )
