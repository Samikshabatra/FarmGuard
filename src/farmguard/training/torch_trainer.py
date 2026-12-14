"""GPU trainer: long cosine schedule, weight averaging (EMA), distillation, QAT.

``trainer.py`` stopped after 10 fine-tune epochs while the model was still improving. This one
keeps the network identical (same RAM and latency on the ESP32) and spends more on training:

* augmentation on the GPU, so an epoch takes seconds and long schedules are practical;
* an EMA copy of the weights is evaluated and saved, which removes epoch-to-epoch noise;
* optional teacher(s): bigger models that see ``hires`` px input; the student learns their soft
  predictions on the same augmented image;
* optional quantization-aware training (``torch_mobilenet.ConvBN`` fake quantization).
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import keras
import numpy as np
import torch
import torch.nn.functional as F

from farmguard.config import class_names, load_config, resolve
from farmguard.data.dataset import class_weights, load_arrays
from farmguard.models.mobilenet import build_model
from farmguard.models.torch_mobilenet import TorchMobileNet, load_from_keras, save_to_keras
from farmguard.training.metrics import checkpoint_score, summarize
from farmguard.training.trainer import best_model_path
from farmguard.utils.tracking import Run


def _uniform(n: int, lo: float, hi: float, dev: torch.device) -> torch.Tensor:
    return torch.empty(n, 1, 1, 1, device=dev).uniform_(lo, hi)


def augment(x: torch.Tensor, cfg: dict[str, Any]) -> torch.Tensor:
    """Geometry + lighting on (N, 1, S, S) frames in [0, 255]. Noise is added per model later."""
    n, size, dev = x.shape[0], x.shape[-1], x.device
    lo, hi = cfg["scale"]  # fraction of the frame shown: < 1 zooms in, > 1 zooms out
    s = _uniform(n, lo, hi, dev).flatten()
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    t = torch.empty(n, 2, device=dev).uniform_(-2 * cfg["translate"], 2 * cfg["translate"])
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = s * flip, s, t
    grid = F.affine_grid(theta, [n, 1, size, size], align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    b = cfg["brightness"]
    x = x + 255.0 * _uniform(n, -b, b, dev)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * _uniform(n, 1 - cfg["contrast"], 1 + cfg["contrast"], dev) + mean
    night = cfg.get("night")
    if night:
        on = (torch.rand(n, 1, 1, 1, device=dev) < night["p"]).float()
        r = torch.linspace(-1, 1, size, device=dev)
        rr = torch.sqrt(r[None] ** 2 + r[:, None] ** 2) / math.sqrt(2)
        dark = x.clamp(0, 255) * _uniform(n, *night["darken"], dev)
        dark = dark * (1 - _uniform(n, *night["falloff"], dev) * rr)
        blur = F.interpolate(
            F.avg_pool2d(dark, 4, ceil_mode=True), size=(size, size), mode="bilinear"
        )
        soft = (torch.rand(n, 1, 1, 1, device=dev) < night["blur_p"]).float()
        x = on * (soft * blur + (1 - soft) * dark) + (1 - on) * x
    g0, g1 = cfg["gamma_range"]
    gamma = torch.exp(_uniform(n, math.log(g0), math.log(g1), dev))
    return 255.0 * (x.clamp(0, 255) / 255.0).clamp_min(1e-6) ** gamma


def to_input(x: torch.Tensor, size: int, noise_std: float = 0.0) -> torch.Tensor:
    """[0, 255] frames -> model input in [-1, 1] at ``size`` px, optionally with sensor noise."""
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True)
    if noise_std:
        x = x + torch.randn_like(x) * noise_std * torch.rand(x.shape[0], 1, 1, 1, device=x.device)
    return x.clamp(0, 255) / 127.5 - 1.0


@torch.no_grad()
def predict(model: TorchMobileNet, x_u8: np.ndarray, batch: int = 256) -> np.ndarray:
    """(N, S, S) uint8 -> (N, C) probabilities."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(x_u8), batch):
        x = torch.from_numpy(x_u8[i : i + batch]).to(dev).float()[:, None]
        out.append(F.softmax(model(x / 127.5 - 1.0), dim=1).float().cpu().numpy())
    return np.concatenate(out)


def load_torch(cfg: dict[str, Any], checkpoint: bool = True) -> tuple[TorchMobileNet, Any]:
    """Torch model with this config's best checkpoint (or ImageNet weights); also its Keras twin."""
    names, m = class_names(cfg), cfg["model"]
    if checkpoint:
        km = keras.models.load_model(best_model_path(cfg))
    else:
        km, _ = build_model(len(names), m["input_size"], m["alpha"], m["dropout"], True)
    net = TorchMobileNet(len(names), m["alpha"], m["dropout"])
    load_from_keras(net, km)
    return net, km


def train(cfg: dict[str, Any], run: Run) -> dict[str, Any]:
    """Train per ``cfg['torch_train']``; saves the best EMA weights as the Keras checkpoint."""
    tc, size, classes = cfg["torch_train"], cfg["model"]["input_size"], cfg["classes"]
    dev = torch.device("cuda")
    hires = load_arrays(resolve(cfg, tc["hires_arrays"]))
    low = load_arrays(resolve(cfg, cfg["data"]["arrays"]))
    if not np.array_equal(hires["idx_train"], low["idx_train"]):
        raise ValueError("hires_arrays and data.arrays hold different training rows")
    # The student is always scored on the exact frames the ESP32 gets (PIL resize).
    x_val = low["x_val"] if size == low["x_val"].shape[-1] else hires["x_val"]
    y_val, night_val = low["y_val"], low["night_val"]
    x = torch.from_numpy(hires["x_train"]).to(dev)
    y = torch.from_numpy(hires["y_train"]).to(dev)
    del hires

    init = tc.get("init", "imagenet")
    if init == "imagenet":
        net, keras_model = load_torch(cfg, checkpoint=False)
    else:
        net, keras_model = load_torch(load_config(resolve(cfg, f"configs/{init}.yaml")))
    net.dropout.p = cfg["model"]["dropout"]
    net = net.to(dev)
    net.quant = bool(tc.get("qat"))
    teachers = []
    for name in (tc.get("teacher") or {}).get("experiments", []):
        t_cfg = load_config(resolve(cfg, f"configs/{name}.yaml"))
        teachers.append((load_torch(t_cfg)[0].to(dev).eval(), t_cfg["model"]["input_size"]))
    ema = copy.deepcopy(net).eval()

    cw_map = class_weights(low["y_train"], len(classes))
    cw = torch.tensor([cw_map[i] for i in range(len(classes))], device=dev, dtype=torch.float32)
    decay = [p for p in net.parameters() if p.ndim > 1]
    no_decay = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tc["weight_decay"]}, {"params": no_decay}],
        lr=tc["lr"],
        weight_decay=0.0,
    )
    bs, epochs = tc["batch_size"], tc["epochs"]
    steps = len(x) // bs
    total, warm = epochs * steps, max(1, int(tc["warmup_epochs"] * steps))
    aug, metric = tc["augment"], cfg["train"]["checkpoint_metric"]
    best, step = -math.inf, 0
    history = []
    for epoch in range(epochs):
        start, seen, right, loss_sum = time.time(), 0, 0, 0.0
        net.train()
        if not tc["bn_train"] or net.quant:
            net.freeze_bn()
        perm = torch.randperm(len(x), device=dev)
        for i in range(steps):
            frac = min(1.0, step / warm)
            cos = 0.5 * (1 + math.cos(math.pi * max(0, step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = tc["lr"] * frac * (0.01 + 0.99 * cos)
            idx = perm[i * bs : (i + 1) * bs]
            yb = y[idx]
            xb = augment(x[idx].float()[:, None], aug)
            lam, yb2 = 1.0, yb
            if tc["mixup_alpha"] > 0:
                lam = float(np.random.beta(tc["mixup_alpha"], tc["mixup_alpha"]))
                other = torch.randperm(bs, device=dev)
                xb, yb2 = lam * xb + (1 - lam) * xb[other], yb[other]
            with torch.autocast("cuda", enabled=not net.quant):
                logits = net(to_input(xb, size, aug["noise_std"])).float()
            kw = {"weight": cw, "label_smoothing": tc["label_smoothing"]}
            loss = lam * F.cross_entropy(logits, yb, **kw)
            if lam < 1.0:
                loss = loss + (1 - lam) * F.cross_entropy(logits, yb2, **kw)
            if teachers:
                kd = tc["teacher"]
                temp = kd["temperature"]
                with torch.no_grad(), torch.autocast("cuda"):
                    soft = sum(
                        F.softmax(t(to_input(xb, s, aug["noise_std"])).float() / temp, dim=1)
                        for t, s in teachers
                    ) / len(teachers)
                kl = F.kl_div(F.log_softmax(logits / temp, 1), soft, reduction="batchmean")
                loss = (1 - kd["weight"]) * loss + kd["weight"] * temp**2 * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1
            d = min(tc["ema_decay"], (1 + step) / (10 + step))
            with torch.no_grad():
                for a, b in zip(ema.state_dict().values(), net.state_dict().values(), strict=True):
                    if a.dtype.is_floating_point:
                        a.lerp_(b, 1 - d)
            seen += bs
            right += int((logits.argmax(1) == yb).sum()) if i % 10 == 0 else 0
            loss_sum += float(loss.detach()) if i % 10 == 0 else 0.0
        s = summarize(predict(ema, x_val), y_val, night_val, classes)
        s["val_score"] = checkpoint_score(s, cfg["train"]["checkpoint_score"])
        value = s[metric.removeprefix("val_") if metric != "val_score" else metric]
        n_log = math.ceil(steps / 10)
        row = {
            "epoch": epoch,
            "loss": loss_sum / n_log,
            "train_accuracy": right / (n_log * bs),
            **{k: s[k] for k in ("accuracy", "macro_recall", "elephant_recall")},
            "false_alarm_rate": s["false_alarm_rate"],
        }
        history.append(row)
        if value > best:
            best, flag = value, " *"
            save_to_keras(ema, keras_model)
            path = best_model_path(cfg)
            keras_model.save(path)
            run.log({"best_epoch": epoch, "best": s, "best_checkpoint": str(path)})
        else:
            flag = ""
        print(
            f"epoch {epoch + 1}/{epochs} {time.time() - start:.0f}s "
            f"loss={row['loss']:.3f} train_acc={row['train_accuracy']:.3f} | val "
            f"acc={s['accuracy']:.3f} macro={s['macro_recall']:.3f} "
            f"elephant={s['elephant_recall']:.3f} deer={s['per_class_recall'].get('deer', 0):.3f} "
            f"false_alarm={s['false_alarm_rate']:.3f}{flag}",
            flush=True,
        )
    run.log({"history": history, "best_value": best, "params": int(keras_model.count_params())})
    return run.metrics["best"]
