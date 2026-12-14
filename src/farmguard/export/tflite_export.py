"""Full-integer INT8 TFLite conversion, INT8 inference on the laptop, op checks."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from farmguard.data.preprocess import normalize

# Ops the ESP32 firmware registers (firmware/farmguard_esp32/farmguard_esp32.ino, setup()).
# Export fails if the model needs anything outside this set, instead of failing on the board.
FIRMWARE_OPS = frozenset(
    {
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "PAD",
        "MEAN",
        "AVERAGE_POOL_2D",
        "MAX_POOL_2D",
        "RESHAPE",
        "FULLY_CONNECTED",
        "SOFTMAX",
        "ADD",
        "MUL",
        "QUANTIZE",
        "DEQUANTIZE",
        "SHAPE",
        "STRIDED_SLICE",
        "PACK",
    }
)


def convert_int8(model, representative_u8: np.ndarray) -> bytes:  # model: keras.Model
    """Post-training full-integer quantization (int8 in, int8 out).

    Args:
        model: Trained float Keras model taking [-1, 1] inputs.
        representative_u8: (N, S, S) uint8 calibration frames from the training split.

    Returns:
        The ``.tflite`` flatbuffer bytes.
    """
    import tensorflow as tf

    def rep() -> Iterator[list[np.ndarray]]:
        for frame in representative_u8:
            yield [normalize(frame)[None, ..., None]]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def ops_used(tflite_bytes: bytes) -> list[str]:
    """Sorted unique op names in a ``.tflite`` model."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    return sorted({op["op_name"] for op in interp._get_ops_details()})


def input_lut(scale: float, zero_point: int) -> np.ndarray:
    """uint8 pixel -> int8 model input, identical to the LUT the ESP32 builds in setup()."""
    u = np.arange(256, dtype=np.float32)
    v = (u / np.float32(127.5) - np.float32(1.0)) / np.float32(scale)  # float32, as on the MCU
    q = np.sign(v) * np.floor(np.abs(v) + np.float32(0.5)) + zero_point  # lroundf semantics
    return np.clip(q, -128, 127).astype(np.int8)


class Int8Model:
    """Run the INT8 ``.tflite`` on the laptop exactly as the ESP32 will (uint8 frames in)."""

    def __init__(self, tflite_bytes: bytes) -> None:
        import tensorflow as tf

        self.interp = tf.lite.Interpreter(model_content=tflite_bytes)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        in_scale, in_zp = self.inp["quantization"]
        self.lut = input_lut(in_scale, in_zp)
        self.out_scale, self.out_zp = self.out["quantization"]

    def predict_one(self, frame_u8: np.ndarray) -> np.ndarray:
        """(S, S) uint8 -> class probabilities (float, dequantized)."""
        x = self.lut[frame_u8][None, ..., None]
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        q = self.interp.get_tensor(self.out["index"])[0].astype(np.float32)
        return (q - self.out_zp) * self.out_scale

    def predict(self, frames_u8: np.ndarray) -> np.ndarray:
        """(N, S, S) uint8 -> (N, C) probabilities."""
        return (
            np.stack([self.predict_one(f) for f in frames_u8])
            if len(frames_u8)
            else np.zeros((0, self.out["shape"][-1]), dtype=np.float32)
        )
