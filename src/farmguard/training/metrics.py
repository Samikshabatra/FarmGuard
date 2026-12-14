"""Evaluation metrics that matter for a farm alarm, not just accuracy."""

from __future__ import annotations

from typing import Any

import numpy as np


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    """``n x n`` confusion matrix, rows = true class, cols = predicted class."""
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    """Recall per class (NaN for classes absent from ``y_true``)."""
    support = cm.sum(axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(support > 0, np.diag(cm) / support, np.nan)


def alarm_decisions(probs: np.ndarray, classes: list[dict[str, Any]]) -> np.ndarray:
    """Per-frame alarm: top class has alert level >= 2 and passes its threshold."""
    top = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    levels = np.array([c["alert_level"] for c in classes])
    thresholds = np.array([c["threshold"] for c in classes])
    return (levels[top] >= 2) & (conf >= thresholds[top])


def summarize(
    probs: np.ndarray,
    y: np.ndarray,
    night: np.ndarray,
    classes: list[dict[str, Any]],
) -> dict[str, Any]:
    """All headline numbers for one split.

    Returns:
        Dict with accuracy, macro recall, per-class recall, elephant recall (all and night),
        per-frame false-alarm rate on non-threat frames, and the confusion matrix.
    """
    names = [c["name"] for c in classes]
    n = len(names)
    pred = probs.argmax(axis=1)
    cm = confusion(y, pred, n)
    rec = per_class_recall(cm)
    eid = names.index("elephant") if "elephant" in names else None
    alarm = alarm_decisions(probs, classes)
    levels = np.array([c["alert_level"] for c in classes])
    non_threat = levels[y] < 2
    out: dict[str, Any] = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()) if len(y) else float("nan"),
        "macro_recall": float(np.nanmean(rec)),
        "per_class_recall": {names[i]: float(rec[i]) for i in range(n)},
        "false_alarm_rate": float(alarm[non_threat].mean()) if non_threat.any() else 0.0,
        "confusion": cm.tolist(),
    }
    if eid is not None:
        is_e = y == eid
        out["elephant_recall"] = float((pred[is_e] == eid).mean()) if is_e.any() else float("nan")
        night_e = is_e & night
        out["elephant_recall_night"] = (
            float((pred[night_e] == eid).mean()) if night_e.any() else float("nan")
        )
    return out


def plot_confusion(cm: np.ndarray, names: list[str], path: str, title: str) -> None:
    """Save a row-normalized confusion matrix heatmap with raw counts annotated."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if norm[i, j] > 0.5 else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_examples(
    x: np.ndarray, y: np.ndarray, probs: np.ndarray, names: list[str], path: str, k: int = 8
) -> None:
    """Grid: top row = confident correct predictions, bottom row = worst failures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    right = np.where(pred == y)[0]
    wrong = np.where(pred != y)[0]
    right = right[np.argsort(-conf[right])][:k]
    wrong = wrong[np.argsort(-conf[wrong])][:k]
    fig, axes = plt.subplots(2, k, figsize=(2 * k, 4.6))
    for row, idxs, label in ((0, right, "correct"), (1, wrong, "FAILURE")):
        for col in range(k):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(idxs):
                i = idxs[col]
                ax.imshow(x[i], cmap="gray", vmin=0, vmax=255)
                ax.set_title(
                    f"{label}\nT:{names[y[i]]}\nP:{names[pred[i]]} {conf[i]:.2f}",
                    fontsize=7,
                    color="green" if row == 0 else "red",
                )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def checkpoint_score(summary: dict[str, Any], weights: dict[str, float]) -> float:
    """Weighted sum of summary metrics, e.g. ``{elephant_recall: 0.5, false_alarm_rate: -1}``.

    Used to pick the checkpoint the farmer would want rather than the best average class.
    """
    return float(sum(w * summary[k] for k, w in weights.items()))
