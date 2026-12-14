"""MobileNetV1 (alpha 0.25, 96x96x1) - the same family as TFLM's person-detection model, which is
known to fit a plain ESP32-WROOM-32 (~80-100 KB tensor arena, ~250-300 KB flash in INT8).
"""

from __future__ import annotations

import keras
import numpy as np


def _gray_from_rgb_weights(gray: keras.Model, alpha: float, size: int) -> None:
    """Copy ImageNet weights into the 1-channel model.

    For a grayscale image replicated to 3 channels, conv(x_rgb, W) == conv(x_gray, sum_c W), so
    summing the first conv kernel over its input channels is an exact conversion.
    """
    rgb = keras.applications.MobileNet(
        input_shape=(size, size, 3), alpha=alpha, include_top=False, weights="imagenet"
    )
    rgb_layers = {layer.name: layer for layer in rgb.layers}
    for layer in gray.layers:
        src = rgb_layers.get(layer.name)
        if src is None or not layer.weights:
            continue
        weights = src.get_weights()
        if layer.name == "conv1":
            weights = [np.sum(weights[0], axis=2, keepdims=True)]
        layer.set_weights(weights)


def build_model(
    num_classes: int,
    input_size: int = 96,
    alpha: float = 0.25,
    dropout: float = 0.2,
    pretrained: bool = True,
) -> tuple[keras.Model, keras.Model]:
    """Build the classifier.

    Args:
        num_classes: Output classes.
        input_size: Square input side (grayscale).
        alpha: MobileNet width multiplier.
        dropout: Dropout before the classifier.
        pretrained: Initialise the backbone from ImageNet.

    Returns:
        ``(model, backbone)``. Input: float32 in [-1, 1], shape (N, S, S, 1). Output: softmax.
    """
    backbone = keras.applications.MobileNet(
        input_shape=(input_size, input_size, 1),
        alpha=alpha,
        include_top=False,
        weights=None,
        pooling="avg",
    )
    if pretrained:
        _gray_from_rgb_weights(backbone, alpha, input_size)
    inputs = keras.Input((input_size, input_size, 1), name="frame")
    # With pretrained weights, keep BatchNorm in inference mode while fine-tuning.
    x = backbone(inputs, training=False if pretrained else None)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="farmguard_mobilenet"), backbone
