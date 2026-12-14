from __future__ import annotations

import pandas as pd

from farmguard.data.events import build_event_table, pick_seed_sequences, seq_key
from farmguard.edge.scoring import EventScore


def raw(seq: str, frame: int, label: str, family: str = "", cls: str = "mammalia") -> dict:
    return {
        "dataset_name": "D",
        "sequence_id": seq,
        "frame_num": str(frame),
        "url_gcp": f"http://x/{seq}/{frame}/{label}",
        "location_id": "L1",
        "datetime": "2020-01-01 23:00:00",
        "original_label": label,
        "common_name": "" if label == "empty" else label,
        "family": family,
        "class": cls,
    }


def test_event_table_keeps_burst_and_most_alarming_label(cfg: dict) -> None:
    rows = pd.DataFrame(
        [
            raw("s1", 0, "empty", cls=""),
            raw("s1", 1, "elephant", family="Elephantidae"),
            raw("s1", 2, "zebra", family="Equidae"),
            raw("s1", 3, "elephant", family="Elephantidae"),  # 4th frame: beyond the burst
            raw("s2", 0, "bird", cls="aves"),  # maps to no model class -> event dropped
        ]
    )
    seeds = pd.DataFrame(
        {"seq": ["D|s1", "D|s2"], "group": ["D/L1"] * 2, "seed_class": ["empty", "empty"]}
    )
    cached = rows.iloc[0]["url_gcp"]
    manifest = pd.DataFrame({"image_key": [cached], "local_path": ["empty/abc.jpg"]})
    t = build_event_table(rows, seeds, manifest, cfg, frames_per_event=3)
    assert set(t["sequence_id"]) == {"D|s1"}
    assert len(t) == 3 and (t["fg_class"] == "elephant").all()
    assert t.loc[t["image_key"] == cached, "local_path"].item() == "empty/abc.jpg"
    assert t.loc[t["image_key"] != cached, "local_path"].str.startswith("events").all()


def test_seed_sequences_come_from_one_split_and_are_capped() -> None:
    m = pd.DataFrame(
        {
            "dataset_name": ["D"] * 6,
            "sequence_id": ["a", "b", "c", "d", "e", None],
            "split": ["val", "val", "val", "train", "val", "val"],
            "fg_class": ["elephant"] * 3 + ["elephant", "empty", "empty"],
            "group": ["g"] * 6,
        }
    )
    s = pick_seed_sequences(m, "val", max_per_class=2, seed=0)
    assert set(s["seed_class"].value_counts().to_dict().items()) == {("elephant", 2), ("empty", 1)}
    assert "D|d" not in set(s["seq"]) and seq_key(m.iloc[[0]]).item() == "D|a"


def test_event_score(cfg: dict) -> None:
    levels = {c["name"]: c["alert_level"] for c in cfg["classes"]}
    sc = EventScore(levels)
    sc.add("elephant", True, [{"level": 3, "label": "elephant"}])
    sc.add("elephant", False, [{"level": 2, "label": "wild_boar"}])  # alerted, wrong name
    sc.add("wild_boar", False, [])
    sc.add("empty", True, [{"level": 2, "label": "primate"}])  # false alarm
    sc.add("other_animal", False, [{"level": 0, "label": "other_animal"}])  # level 0: not alarm
    s = sc.summary()
    assert s["elephant_alert_rate"] == 1.0 and s["elephant_named_rate"] == 0.5
    assert s["threat_alert_rate"] == round(2 / 3, 3) and s["elephant_alert_rate_night"] == 1.0
    assert s["false_alarm_rate"] == 0.5 and s["calm_events"] == 2
