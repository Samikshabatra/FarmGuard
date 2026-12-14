"""PyTorch twin of the Keras model. Skipped where torch is missing (the Windows env)."""

from __future__ import annotations

import numpy as np
import pytest

from farmguard.models.mobilenet import build_model

torch = pytest.importorskip("torch")


def _nets(quant: bool = False):
    from farmguard.models.torch_mobilenet import TorchMobileNet, load_from_keras

    km, _ = build_model(4, 112, 0.25, 0.0, pretrained=False)
    net = TorchMobileNet(4, 0.25, 0.0)
    load_from_keras(net, km)
    net.quant = quant
    return km, net.eval()


def test_weights_round_trip_between_keras_and_torch() -> None:
    from farmguard.models.torch_mobilenet import save_to_keras

    km, net = _nets()
    x = np.random.default_rng(0).uniform(-1, 1, (4, 112, 112, 1)).astype("float32")
    xt = torch.from_numpy(x).permute(0, 3, 1, 2)

    def p_torch() -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(net(xt), 1).numpy()

    assert np.abs(p_torch() - km.predict(x, verbose=0)).max() < 1e-4
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.01)
    other, _ = build_model(4, 112, 0.25, 0.0, pretrained=False)
    save_to_keras(net, other)
    assert np.abs(p_torch() - other.predict(x, verbose=0)).max() < 1e-4


def test_fake_quant_levels_and_gradient() -> None:
    from farmguard.models.torch_mobilenet import fake_quant_range, fake_quant_weight

    w = torch.randn(3, 2, 3, 3, requires_grad=True)
    q = fake_quant_weight(w)
    step = w.detach().abs().amax(dim=(1, 2, 3)) / 127
    assert torch.allclose(q[0] / step[0], torch.round(q[0] / step[0]), atol=1e-3)
    q.sum().backward()
    assert torch.allclose(w.grad, torch.ones_like(w))  # straight-through
    a = fake_quant_range(torch.tensor([-1.0, 0.5, 9.0]), torch.tensor(0.0), torch.tensor(6.0))
    assert a[0] == 0 and a[2] == 6 and abs(a[1] - 0.5) <= 6 / 255
