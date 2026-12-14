"""Two-phase training: frozen-backbone head warm-up, then full fine-tune.

The checkpoint kept is the best epoch by the validation metric in the config (default
``val_macro_recall``), never simply the last epoch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import keras
import numpy as np

from farmguard.config import class_names, resolve
from farmguard.data.dataset import class_weights, load_arrays, make_tf_dataset
from farmguard.models.mobilenet import build_model
from farmguard.training.metrics import checkpoint_score, summarize
from farmguard.utils.tracking import Run


class ValMetrics(keras.callbacks.Callback):
    """Adds ``val_macro_recall``, ``val_elephant_recall``, ``val_false_alarm_rate`` and
    ``val_score`` (the config's weighted checkpoint score) to the logs.

    Must sit before ModelCheckpoint/EarlyStopping in the callback list so they can see them.
    """

    def __init__(
        self,
        ds_val: Any,
        y: np.ndarray,
        night: np.ndarray,
        classes: list[dict],
        run: Run,
        score_weights: dict[str, float],
    ) -> None:
        super().__init__()
        self.ds_val, self.y, self.night, self.classes, self.run = ds_val, y, night, classes, run
        self.score_weights = score_weights
        self.epoch_offset = 0

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs if logs is not None else {}
        probs = self.model.predict(self.ds_val, verbose=0)
        s = summarize(probs, self.y, self.night, self.classes)
        logs["val_macro_recall"] = s["macro_recall"]
        logs["val_elephant_recall"] = s.get("elephant_recall", float("nan"))
        logs["val_false_alarm_rate"] = s["false_alarm_rate"]
        logs["val_score"] = checkpoint_score(s, self.score_weights)
        step = self.epoch_offset + epoch
        self.run.log({f"epoch/{k}": float(v) for k, v in logs.items()}, step=step)
        print(
            f"  val macro_recall={s['macro_recall']:.3f} "
            f"elephant_recall={logs['val_elephant_recall']:.3f} "
            f"false_alarm={s['false_alarm_rate']:.3f} score={logs['val_score']:.3f}"
        )


def best_model_path(cfg: dict[str, Any]) -> Path:
    """Where the best checkpoint for this experiment lives."""
    return resolve(cfg, "models") / f"{cfg['experiment']}_best.keras"


def train(cfg: dict[str, Any], run: Run) -> keras.Model:
    """Train per config; returns the best model (reloaded from its checkpoint)."""
    names = class_names(cfg)
    tcfg, mcfg = cfg["train"], cfg["model"]
    data = load_arrays(resolve(cfg, cfg["data"]["arrays"]))
    ds_train = make_tf_dataset(
        data["x_train"], data["y_train"], tcfg["batch_size"], True, tcfg["augment"], cfg["seed"]
    )
    ds_val = make_tf_dataset(data["x_val"], data["y_val"], tcfg["batch_size"], False, None, 0)
    cw = class_weights(data["y_train"], len(names)) if tcfg["class_weighting"] else None
    run.log(
        {
            "n_train": int(len(data["y_train"])),
            "n_val": int(len(data["y_val"])),
            "class_weights": cw,
        }
    )

    model, backbone = build_model(
        len(names), mcfg["input_size"], mcfg["alpha"], mcfg["dropout"], mcfg["pretrained"]
    )
    ckpt = best_model_path(cfg)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    val_cb = ValMetrics(
        ds_val, data["y_val"], data["night_val"], cfg["classes"], run, tcfg["checkpoint_score"]
    )
    metric = tcfg["checkpoint_metric"]
    # One checkpoint callback for both phases, so phase 2 cannot overwrite a better phase-1 model.
    ckpt_cb = keras.callbacks.ModelCheckpoint(ckpt, monitor=metric, mode="max", save_best_only=True)

    def callbacks() -> list[keras.callbacks.Callback]:
        return [
            val_cb,
            ckpt_cb,
            keras.callbacks.EarlyStopping(
                monitor=metric, mode="max", patience=tcfg["early_stop_patience"]
            ),
        ]

    def compile_with(lr: float) -> None:
        model.compile(
            optimizer=keras.optimizers.Adam(lr),
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )

    # Phase 1: head only (only meaningful when the backbone is pretrained).
    if mcfg["pretrained"] and tcfg["head_epochs"] > 0:
        backbone.trainable = False
        compile_with(tcfg["head_lr"])
        h1 = model.fit(
            ds_train,
            validation_data=ds_val,
            epochs=tcfg["head_epochs"],
            class_weight=cw,
            callbacks=callbacks(),
            verbose=2,
        )
        val_cb.epoch_offset = len(h1.epoch)
    # Phase 2: everything.
    backbone.trainable = True
    compile_with(tcfg["finetune_lr"])
    model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=tcfg["finetune_epochs"],
        class_weight=cw,
        callbacks=callbacks(),
        verbose=2,
    )

    best = keras.models.load_model(ckpt)
    # epoch/* holds the LAST epoch; record what the saved (best) model actually scores.
    s = summarize(best.predict(ds_val, verbose=0), data["y_val"], data["night_val"], cfg["classes"])
    run.log(
        {
            "best_checkpoint": str(ckpt),
            "params": int(best.count_params()),
            **{f"best/val_{k}": s[k] for k in ("macro_recall", "accuracy", "false_alarm_rate")},
            "best/val_elephant_recall": s.get("elephant_recall", float("nan")),
        }
    )
    print(
        f"Best checkpoint on val: macro_recall={s['macro_recall']:.3f} "
        f"elephant_recall={s.get('elephant_recall', float('nan')):.3f} "
        f"false_alarm={s['false_alarm_rate']:.3f}"
    )
    return best
