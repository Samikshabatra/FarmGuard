"""Event-level scoring for replayed camera-trap bursts (the farmer-facing numbers)."""

from __future__ import annotations

from collections import Counter
from typing import Any


class EventScore:
    """Accumulates, per true class, how many events raised a warning-or-worse alert.

    A threat event (true class alert level >= 2) counts as detected when any frame raised an
    alert of level >= 2. An elephant event additionally counts as "named" when an elephant alert
    fired. A calm event (level < 2) that raised a level >= 2 alert is a false alarm.
    """

    def __init__(self, levels: dict[str, int]) -> None:
        self.levels = levels
        self.n: Counter[str] = Counter()
        self.alerted: Counter[str] = Counter()
        self.night_n: Counter[str] = Counter()
        self.night_alerted: Counter[str] = Counter()
        self.elephant_named = 0

    def add(self, true_label: str, is_night: bool | None, alerts: list[dict[str, Any]]) -> None:
        raised = any(a["level"] >= 2 for a in alerts)
        self.n[true_label] += 1
        self.alerted[true_label] += raised
        if is_night:
            self.night_n[true_label] += 1
            self.night_alerted[true_label] += raised
        if true_label == "elephant":
            self.elephant_named += any(a["label"] == "elephant" for a in alerts)

    def _rate(self, hit: int, n: int) -> float | None:
        return round(hit / n, 3) if n else None

    def summary(self) -> dict[str, Any]:
        threat = [c for c in self.n if self.levels.get(c, 0) >= 2]
        calm = [c for c in self.n if self.levels.get(c, 0) < 2]
        t_n, t_hit = sum(self.n[c] for c in threat), sum(self.alerted[c] for c in threat)
        c_n, c_hit = sum(self.n[c] for c in calm), sum(self.alerted[c] for c in calm)
        tn_n = sum(self.night_n[c] for c in threat)
        tn_hit = sum(self.night_alerted[c] for c in threat)
        return {
            "events": sum(self.n.values()),
            "threat_events": t_n,
            "threat_alert_rate": self._rate(t_hit, t_n),
            "threat_alert_rate_night": self._rate(tn_hit, tn_n),
            "calm_events": c_n,
            "false_alarm_rate": self._rate(c_hit, c_n),
            "elephant_events": self.n["elephant"],
            "elephant_alert_rate": self._rate(self.alerted["elephant"], self.n["elephant"]),
            "elephant_named_rate": self._rate(self.elephant_named, self.n["elephant"]),
            "elephant_alert_rate_night": self._rate(
                self.night_alerted["elephant"], self.night_n["elephant"]
            ),
            "per_class_alert_rate": {
                c: self._rate(self.alerted[c], self.n[c]) for c in sorted(self.n)
            },
            "per_class_events": dict(sorted(self.n.items())),
        }
