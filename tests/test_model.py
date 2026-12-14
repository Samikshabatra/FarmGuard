from __future__ import annotations

import numpy as np

from farmguard.models.mobilenet import build_model
from farmguard.training.metrics import alarm_decisions, confusion, summarize


def test_model_fits_esp32_budget() -> None:
    model, _ = build_model(7, 96, 0.25, 0.2, pretrained=False)
    assert model.input_shape == (None, 96, 96, 1)
    assert model.output_shape == (None, 7)
    assert model.count_params() < 300_000  # ~1 byte/param in INT8 -> well under flash budget
    out = model.predict(np.zeros((2, 96, 96, 1), np.float32), verbose=0)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-4)


def test_metrics(cfg: dict) -> None:
    n = len(cfg["classes"])
    empty = n - 1
    y = np.array([0, 0, empty, empty])
    p = np.zeros((4, n))
    p[[0, 1, 2, 3], [0, empty, 0, empty]] = 0.95
    s = summarize(p, y, np.array([True, True, False, False]), cfg["classes"])
    assert s["elephant_recall"] == 0.5 and s["elephant_recall_night"] == 0.5
    assert s["false_alarm_rate"] == 0.5  # one empty frame raised an elephant alarm
    assert confusion(y, p.argmax(1), n)[0, empty] == 1
    assert alarm_decisions(p, cfg["classes"]).tolist() == [True, False, True, False]


def test_checkpoint_score_prefers_elephant_recall_over_macro(cfg: dict) -> None:
    from farmguard.training.metrics import checkpoint_score

    w = cfg["train"]["checkpoint_score"]
    macro_pick = {"elephant_recall": 0.52, "macro_recall": 0.465, "false_alarm_rate": 0.083}
    farm_pick = {"elephant_recall": 0.67, "macro_recall": 0.454, "false_alarm_rate": 0.063}
    assert checkpoint_score(farm_pick, w) > checkpoint_score(macro_pick, w)
    assert checkpoint_score(farm_pick, w) == 0.5 * 0.67 + 0.5 * 0.454 - 0.063
