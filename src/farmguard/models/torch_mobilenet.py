"""PyTorch twin of the Keras MobileNetV1 in ``mobilenet.py``, used only for GPU training.

Same layers, same weights, same outputs: weights are copied from Keras, trained here (with the
things Keras makes slow or awkward: trainable BatchNorm, distillation, quantization-aware
training) and copied back, so ``scripts/export.py`` and the firmware need no change.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BN_EPS = 1e-3  # keras.applications MobileNet
BN_MOMENTUM = 0.01  # Keras momentum 0.99
STRIDE2_BLOCKS = frozenset({2, 4, 6, 12})
N_BLOCKS = 13


def fake_quant_weight(w: torch.Tensor) -> torch.Tensor:
    """INT8 symmetric per-output-channel rounding (TFLite conv weights), straight-through grad."""
    scale = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale), -127, 127) * scale
    return w + (q - w).detach()


def fake_quant_range(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """INT8 asymmetric per-tensor rounding over [lo, hi], straight-through inside the range."""
    scale = (hi - lo).clamp_min(1e-8) / 255.0
    clipped = torch.maximum(torch.minimum(x, hi), lo)
    q = torch.round((clipped - lo) / scale) * scale + lo
    return clipped + (q - clipped).detach()


class ConvBN(nn.Module):
    """Conv + BatchNorm + ReLU6, with optional fake quantization of the folded weights/output."""

    def __init__(self, c_in: int, c_out: int, kernel: int, stride: int, depthwise: bool) -> None:
        super().__init__()
        self.stride = stride
        self.groups = c_in if depthwise else 1
        self.pad = (0, 1, 0, 1) if stride == 2 else (kernel // 2,) * 4
        self.weight = nn.Parameter(torch.zeros(c_out, c_in // self.groups, kernel, kernel))
        self.bn = nn.BatchNorm2d(c_out, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.register_buffer("act_max", torch.tensor(0.0))

    def forward(self, x: torch.Tensor, quant: bool) -> torch.Tensor:
        x = F.pad(x, self.pad) if any(self.pad) else x
        if not quant:
            return F.relu6(self.bn(F.conv2d(x, self.weight, None, self.stride, 0, 1, self.groups)))
        # QAT: fold the (frozen) BatchNorm into the conv, exactly as the TFLite converter does.
        std = torch.sqrt(self.bn.running_var + BN_EPS)
        gain = self.bn.weight / std
        weight = fake_quant_weight(self.weight * gain[:, None, None, None])
        bias = self.bn.bias - self.bn.running_mean * gain
        y = F.relu6(F.conv2d(x, weight, bias, self.stride, 0, 1, self.groups))
        if self.training:
            peak = y.detach().amax()
            new = torch.where(self.act_max == 0, peak, 0.99 * self.act_max + 0.01 * peak)
            self.act_max.copy_(new)
        return fake_quant_range(y, torch.zeros_like(self.act_max), self.act_max)


class TorchMobileNet(nn.Module):
    """Returns logits for (N, 1, S, S) inputs in [-1, 1]."""

    def __init__(self, num_classes: int, alpha: float, dropout: float) -> None:
        super().__init__()

        def ch(n: int) -> int:
            return int(n * alpha)

        outs = [64, 128, 128, 256, 256, 512, 512, 512, 512, 512, 512, 1024, 1024]
        self.stem = ConvBN(1, ch(32), 3, 2, False)
        blocks, c = [], ch(32)
        for i, out in enumerate(outs, start=1):
            blocks.append(ConvBN(c, c, 3, 2 if i in STRIDE2_BLOCKS else 1, True))
            blocks.append(ConvBN(c, ch(out), 1, 1, False))
            c = ch(out)
        self.blocks = nn.ModuleList(blocks)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c, num_classes)
        self.quant = False  # True = quantization-aware training

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x, self.quant)
        for block in self.blocks:
            x = block(x, self.quant)
        x = self.dropout(x.mean(dim=(2, 3)))
        if self.quant:
            w = self.fc.weight
            return F.linear(x, fake_quant_weight(w[:, :, None, None])[:, :, 0, 0], self.fc.bias)
        return self.fc(x)

    def freeze_bn(self) -> None:
        """Keep BatchNorm statistics fixed (call after every ``.train()``)."""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()


def _pairs(model: TorchMobileNet) -> list[tuple[str, ConvBN]]:
    """Keras layer name for every ConvBN."""
    names = ["conv1"]
    for i in range(1, N_BLOCKS + 1):
        names += [f"conv_dw_{i}", f"conv_pw_{i}"]
    return list(zip(names, [model.stem, *model.blocks], strict=True))


def _t(a: Any) -> torch.Tensor:
    return torch.from_numpy(np.array(a, dtype="float32"))


def load_from_keras(model: TorchMobileNet, keras_model: Any, head: bool = True) -> None:
    """Copy weights from the Keras classifier (``build_model``) into ``model``."""
    backbone = next(la for la in keras_model.layers if hasattr(la, "layers"))
    with torch.no_grad():
        for name, m in _pairs(model):
            kernel = _t(backbone.get_layer(name).get_weights()[0])
            # HWIO -> OIHW; Keras depthwise is (H, W, C, 1) -> (C, 1, H, W)
            order = (2, 3, 0, 1) if m.groups > 1 else (3, 2, 0, 1)
            m.weight.copy_(kernel.permute(*order))
            gamma, beta, mean, var = map(_t, backbone.get_layer(f"{name}_bn").get_weights())
            m.bn.weight.copy_(gamma)
            m.bn.bias.copy_(beta)
            m.bn.running_mean.copy_(mean)
            m.bn.running_var.copy_(var)
        if head:
            w, b = keras_model.get_layer("probs").get_weights()
            model.fc.weight.copy_(_t(w).T)
            model.fc.bias.copy_(_t(b))


def save_to_keras(model: TorchMobileNet, keras_model: Any) -> None:
    """Copy the trained weights back into a Keras classifier of the same shape."""
    backbone = next(la for la in keras_model.layers if hasattr(la, "layers"))

    def n(t: torch.Tensor) -> Any:
        return t.detach().cpu().numpy()

    for name, m in _pairs(model):
        # OIHW -> HWIO; depthwise (C, 1, H, W) -> (H, W, C, 1)
        kernel = m.weight.permute(*((2, 3, 0, 1) if m.groups > 1 else (2, 3, 1, 0)))
        backbone.get_layer(name).set_weights([n(kernel)])
        bn = m.bn
        backbone.get_layer(f"{name}_bn").set_weights(
            [n(bn.weight), n(bn.bias), n(bn.running_mean), n(bn.running_var)]
        )
    keras_model.get_layer("probs").set_weights([n(model.fc.weight.T), n(model.fc.bias)])
