"""What the page shows someone without a key: the models, and how busy the computer is.

Made for the internet, so it is built up from named fields instead of being
cut down from the monitor's snapshot: whatever is added to the snapshot later
stays private until it is added here on purpose. Reasons for failures, the
problem list, keys and usage never leave through it.

The load would also show when someone sits at the computer. So it is one
coarse average over the last ten minutes, without the history behind it.
"""

import json
import time
from datetime import datetime
from pathlib import Path

from model_catalog import ABOUT, shown_order

AVERAGED = 600  # seconds
STALE = 15  # seconds without a new snapshot: the monitor has stopped
REMEMBERED = 60  # seconds; however many visitors ask, the snapshot is read this often


def rounded(value: float, step: int) -> int:
    return round(value / step) * step


def load(stats: dict, now: float) -> dict:
    history = stats["history"]
    recent = [i for i, at in enumerate(history["time"]) if at > now - AVERAGED]

    def average(*series: str) -> float:
        return sum(history[name][i] for name in series for i in recent) / max(len(recent), 1)

    split = stats["power_parts_w"] is not None
    return {
        "gpu_percent": rounded(average("gpu_busy"), 10),
        "gpu_w": rounded(average("gpu_w"), 10) if split else None,
        "cpu_w": rounded(average("cpu_w"), 10) if split else None,
        "power_w": rounded(average("power_w"), 10),
        "memory_gb": rounded(average("mem_gpu_gb", "mem_other_gb"), 10),
        "memory_total_gb": round(stats["all_memory"]["total_gb"]),
        "tokens_per_second": round(average("tokens_per_second")),
    }


def models(states: dict) -> list[dict]:
    """The models that run or could; one the monitor knows cannot start is left out."""
    return [{"name": name, "about": ABOUT.get(name, ""),
             "state": states[name]["state"] if states[name]["state"] in ("live", "starting") else "off"}
            for name in sorted(states, key=shown_order)
            if not (states[name]["state"] == "off" and states[name].get("reason"))]


class Visitors:
    """The answer for visitors, made at most once a minute."""

    def __init__(self, stats: Path):
        self.stats = stats
        self.made = None  # time.monotonic() of the answer below
        self.answer = None

    def view(self) -> dict | None:
        """None while nothing is being measured."""
        if self.made is None or time.monotonic() - self.made > REMEMBERED:
            self.answer = self._make()
            self.made = time.monotonic()
        return self.answer

    def _make(self) -> dict | None:
        now = time.time()
        try:
            stats = json.loads(self.stats.read_text())
            if now - datetime.fromisoformat(stats["updated"]).timestamp() > STALE:
                return None
            return {"models": models(stats["model_states"]), "load": load(stats, now)}
        except (OSError, ValueError, KeyError):
            return None
