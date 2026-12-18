import random
from collections import Counter
from dataclasses import dataclass

from zookeeper_sft.windows import Window

COUNT_TEMPLATES = (
    "Generate {n} ZooKeeper log lines {scenario}.",
    "Produce a sequence of {n} ZooKeeper log entries {scenario}.",
    "Write {n} lines of ZooKeeper server logs {scenario}.",
    "Simulate {n} ZooKeeper log records {scenario}.",
)

DURATION_TEMPLATES = (
    "Generate {d} of ZooKeeper logs {scenario}.",
    "Simulate a stream of ZooKeeper server logs lasting {d}, {scenario}.",
    "Produce {d} worth of ZooKeeper log output {scenario}.",
    "Write ZooKeeper logs covering {d} {scenario}",
)


@dataclass(frozen=True)
class WindowLabel:
    scenarios: tuple[str, ...]
    issue_count: int
    total: int
    components: tuple[str, ...]

    @property
    def composition(self) -> str:
        if self.issue_count == 0:
            return "healthy"

        ratio = self.issue_count / self.total
        if ratio < 0.2:
            return "mixed"
        return "degraded"


def label_window(
    window: Window, scenario_keywords: dict[str, tuple[str, ...]]
) -> WindowLabel:
    text = "\n".join(e.full_text for e in window.entries)
    scenarios = tuple(
        name for name, kws in scenario_keywords.items() if any(kw in text for kw in kws)
    )
    components = Counter(e.primary_component for e in window.entries).most_common(3)
    return WindowLabel(
        scenarios=scenarios,
        issue_count=sum(e.is_warning_or_error for e in window.entries),
        total=len(window.entries),
        components=tuple(c for c, _ in components),
    )


def _format_duration(seconds: int) -> str:
    if seconds % 60 == 0:
        minutes = seconds // 60
        return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"
    return f"{seconds} seconds"


def _scenario_phase(label: WindowLabel) -> str:
    comps = ", ".join(label.components)
    if label.composition == "healthy":
        base = "showing normal cluster operation"
    elif label.scenarios:
        joined = " and ".join(label.scenarios)
        base = (
            f"mostly normal traffic with {joined}"
            if label.composition == "mixed"
            else f"simulating {joined}"
        )
    else:
        base = (
            "mostly normal traffic with a few warnings or errors"
            if label.composition == "mixed"
            else "simulating a degraded cluster with repeated warnings or errors"
        )

    return f"{base}, involving {comps}"


def build_instruction(window: Window, label: WindowLabel, rng: random.Random) -> str:
    scenario = _scenario_phase(label)
    if window.mode == "duration":
        return rng.choice(DURATION_TEMPLATES).format(
            d=_format_duration(window.duration_s), scenario=scenario
        )
    return rng.choice(COUNT_TEMPLATES).format(n=len(window.entries), scenario=scenario)
