"""Assemble an Arduino library: TensorFlow Lite Micro + Espressif ESP-NN kernels for the ESP32.

No Arduino library ships ESP-NN for the plain ESP32 (tflm_esp32 2.0.0 is an ESP32-S3 binary,
TensorFlowLite_ESP32 / tflm_esp32 1.0.0 use reference kernels: 6.5 s per 112x112 frame).
This copies the same files Espressif's ESP-IDF CMake build compiles into an Arduino library.

Inputs (clone once, outside this project):
    git clone --depth 1 https://github.com/espressif/esp-nn.git
    git clone --depth 1 https://github.com/espressif/esp-tflite-micro.git

Usage:
    python scripts/build_espnn_library.py --esp-nn PATH --tflm PATH [--dest LIBRARIES_DIR]

The compile flags (ESP_NN, TF_LITE_STATIC_MEMORY, C++17, ...) live in
firmware/farmguard_esp32/build_opt.h, which the ESP32 core applies to every compile unit.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

LIB_NAME = "farmguard_tflm_espnn"

# Mirrors esp-tflite-micro/CMakeLists.txt.
MICRO_SRCS = [
    "debug_log.cc",
    "flatbuffer_conversions.cc",
    "flatbuffer_utils.cc",
    "memory_helpers.cc",
    "micro_allocation_info.cc",
    "micro_allocator.cc",
    "micro_common.cc",
    "micro_context.cc",
    "micro_interpreter_context.cc",
    "micro_interpreter_graph.cc",
    "micro_interpreter.cc",
    "micro_log.cc",
    "micro_op_resolver.cc",
    "micro_profiler.cc",
    "micro_resource_variable.cc",
    "esp/micro_time.cc",  # replaces micro_time.cc
    "micro_utils.cc",
    "recording_micro_allocator.cc",
    "system_setup.cc",
    "memory_planner/greedy_memory_planner.cc",
    "memory_planner/linear_memory_planner.cc",
    "arena_allocator/non_persistent_arena_buffer_allocator.cc",
    "arena_allocator/persistent_arena_buffer_allocator.cc",
    "arena_allocator/recording_single_arena_buffer_allocator.cc",
    "arena_allocator/single_arena_buffer_allocator.cc",
    "kernels/internal/common.cc",
    "kernels/internal/portable_tensor_utils.cc",
    "kernels/internal/quantization_util.cc",
    "kernels/internal/tensor_ctypes.cc",
]
# Reference kernels that esp_nn/ replaces.
ESP_NN_KERNELS = [
    "add",
    "batch_matmul",
    "conv",
    "depthwise_conv",
    "fully_connected",
    "hard_swish",
    "logistic",
    "quantize",
    "mul",
    "pad",
    "pooling",
    "reduce",
    "softmax",
    "transpose",
]
# Mirrors esp-nn/CMakeLists.txt for CONFIG_IDF_TARGET_ESP32 + CONFIG_NN_ESP32_MAC16.
ESPNN_SRCS = [
    "activation_functions/esp_nn_relu_ansi.c",
    "activation_functions/esp_nn_hard_swish_ansi.c",
    "common/esp_nn_mean_ansi.c",
    "basic_math/esp_nn_add_ansi.c",
    "basic_math/esp_nn_mul_ansi.c",
    "convolution/esp_nn_conv_ansi.c",
    "convolution/esp_nn_conv_opt.c",
    "convolution/esp_nn_depthwise_conv_ansi.c",
    "convolution/esp_nn_depthwise_conv_opt.c",
    "fully_connected/esp_nn_fully_connected_ansi.c",
    "softmax/esp_nn_softmax_ansi.c",
    "softmax/esp_nn_softmax_opt.c",
    "logistic/esp_nn_logistic_ansi.c",
    "pooling/esp_nn_avg_pool_ansi.c",
    "pooling/esp_nn_max_pool_ansi.c",
    "common/esp_nn_multicore.c",
    "fully_connected/esp_nn_fc_mt.c",
    "convolution/esp_nn_conv_mt_split.c",
    "basic_math/esp_nn_mul_mt.c",
    # ESP32 MAC16 unit. Only active with -DCONFIG_NN_ESP32_MAC16, which build_opt.h leaves off:
    # its scratch buffers need ~12 KB more RAM than is free at 112 px.
    "convolution/esp_nn_conv_esp32.c",
    "convolution/esp_nn_conv_mac16_esp32.S",
    "convolution/esp_nn_depthwise_conv_esp32.c",
    "convolution/esp_nn_depthwise_conv_mac16_esp32.S",
    "convolution/esp_nn_scratch_sizes_esp32.c",
]

UMBRELLA = """#pragma once
// TensorFlow Lite Micro (esp-tflite-micro) + ESP-NN, assembled by
// scripts/build_espnn_library.py. Needs the flags in the sketch's build_opt.h.
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
"""


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build(espnn: Path, tflm: Path, dest_root: Path) -> Path:
    lib = dest_root / LIB_NAME
    if lib.exists():
        shutil.rmtree(lib)  # only ever our own generated library
    src = lib / "src"
    micro = tflm / "tensorflow" / "lite" / "micro"
    kernels = micro / "kernels"

    # Every TFLM header (cheap, and avoids chasing include chains).
    for top in ("tensorflow", "signal"):  # signal/: declared by the op resolver header
        for h in (tflm / top).rglob("*.h"):
            copy(h, src / h.relative_to(tflm))
    # Sources, .cc -> .cpp (Arduino does not compile .cc).
    sources = [micro / s for s in MICRO_SRCS]
    replaced = {f"{k}.cc" for k in ESP_NN_KERNELS}
    sources += [p for p in kernels.glob("*.cc") if p.name not in replaced]
    sources += sorted((kernels / "esp_nn").glob("*.cc"))
    for s in sources:
        copy(s, (src / s.relative_to(tflm)).with_suffix(".cpp"))
    # flatbuffers headers at src/flatbuffers.
    fb = tflm / "third_party" / "flatbuffers" / "include" / "flatbuffers"
    shutil.copytree(fb, src / "flatbuffers")
    # ESP-NN: headers flat at src/ (Arduino only puts src/ on the include path).
    for h in list((espnn / "include").glob("*.h")) + list((espnn / "src").rglob("*.h")):
        copy(h, src / h.name)
    for s in ESPNN_SRCS:
        copy(espnn / "src" / s, src / "esp_nn_lib" / s)

    (src / f"{LIB_NAME}.h").write_text(UMBRELLA, encoding="utf-8")
    # esp-nn targets ESP-IDF 5; Arduino-ESP32 core 2.0.x is IDF 4.4, where esp_ptr_external_ram()
    # lives in soc/soc_memory_types.h.
    (src / "esp_memory_utils.h").write_text(
        "#pragma once\n// IDF 4.4 shim (Arduino-ESP32 core 2.0.x)\n"
        '#include "soc/soc_memory_types.h"\n',
        encoding="utf-8",
    )
    (lib / "library.properties").write_text(
        f"name={LIB_NAME}\nversion=1.0.0\nauthor=TensorFlow Authors, Espressif (assembled)\n"
        "maintainer=FarmGuard\nsentence=TFLite Micro with ESP-NN kernels for the ESP32\n"
        "paragraph=Generated by scripts/build_espnn_library.py\ncategory=Other\nurl=\n"
        f"architectures=esp32\nincludes={LIB_NAME}.h\n",
        encoding="utf-8",
    )
    for lic, name in ((tflm / "LICENSE", "LICENSE.tflm"), (espnn / "LICENSE", "LICENSE.esp-nn")):
        if lic.exists():
            copy(lic, lib / name)
    return lib


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--esp-nn", required=True, type=Path)
    ap.add_argument("--tflm", required=True, type=Path, help="esp-tflite-micro checkout")
    ap.add_argument(
        "--dest", type=Path, default=Path.home() / "Documents" / "Arduino" / "libraries"
    )
    args = ap.parse_args()
    lib = build(args.esp_nn.resolve(), args.tflm.resolve(), args.dest)
    n = sum(1 for p in lib.rglob("*") if p.suffix in {".cpp", ".c", ".S"})
    print(f"Wrote {lib} ({n} source files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
