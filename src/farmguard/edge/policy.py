"""Alert decision logic. Mirrors ``decide()`` in the ESP32 sketch line for line, so the laptop
simulator and the board make identical decisions for identical model outputs.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Decision:
    """Outcome for one frame."""

    cls: int
    label: str
    conf: float
    votes: int
    alert: bool
    level: int


class AlertPolicy:
    """k-of-n temporal vote + per-class threshold + per-class cooldown.

    A frame votes for its top class only if the score passes that class's threshold. An alert
    fires when ``votes_needed`` of the last ``vote_window`` frames voted for the same class, the
    class has alert level >= 1, and that class has not alerted within ``cooldown_s``.
    """

    def __init__(
        self,
        classes: list[dict[str, Any]],
        vote_window: int,
        votes_needed: int,
        cooldown_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.names = [c["name"] for c in classes]
        self.levels = [int(c["alert_level"]) for c in classes]
        self.thresholds = [float(c["threshold"]) for c in classes]
        self.window: deque[int] = deque(maxlen=vote_window)
        self.votes_needed = votes_needed
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.last_alert: dict[int, float] = {}

    @classmethod
    def from_config(cls, cfg: dict[str, Any], **kw: Any) -> AlertPolicy:
        """Build from the experiment config's ``classes`` and ``edge`` sections."""
        e = cfg["edge"]
        return cls(cfg["classes"], e["vote_window"], e["votes_needed"], e["cooldown_s"], **kw)

    def reset(self) -> None:
        """Start a new event (new PIR trigger / new camera-trap sequence). Cooldowns persist."""
        self.window.clear()

    def update(self, probs: np.ndarray) -> Decision:
        """Feed one frame's class probabilities; return the decision."""
        top = int(np.argmax(probs))
        conf = float(probs[top])
        self.window.append(top if conf >= self.thresholds[top] else -1)
        votes = sum(1 for v in self.window if v == top)
        level = self.levels[top]
        alert = False
        if level >= 1 and votes >= self.votes_needed:
            now = self.clock()
            last = self.last_alert.get(top)
            if last is None or now - last >= self.cooldown_s:
                self.last_alert[top] = now
                alert = True
        return Decision(top, self.names[top], conf, votes, alert, level)
