"""Shared TensorRT engine-build helper for the FlashBEV / Tensorized TRT tools.

NOTE: the FlashSCA path (profile_latency_trt_sca.py) keeps its own build_engine
on purpose — it uses a different network flag (0 vs EXPLICIT_BATCH), a workspace
pool limit, no TF32 clear, and returns the serialized bytes instead of writing a
file. Those differences are intentional, so it is not consolidated here.
"""
import ctypes
from pathlib import Path

import tensorrt as trt


def build_engine(
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    builder_optimization_level: int,
    plugin_so: Path | None = None,
) -> None:
    """Parse an ONNX graph (loading an optional plugin .so) and serialize a TRT
    engine to engine_path. EXPLICIT_BATCH network; FP16 sets the flag, FP32
    clears TF32 for exactness."""
    logger = trt.Logger(trt.Logger.ERROR)
    if plugin_so is not None:
        ctypes.CDLL(str(plugin_so), mode=ctypes.RTLD_GLOBAL)
    trt.init_libnvinfer_plugins(logger, "")

    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"Failed to parse {onnx_path}:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.builder_optimization_level = builder_optimization_level
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        config.clear_flag(trt.BuilderFlag.TF32)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"Failed to build TRT engine for {onnx_path}")
    engine_path.write_bytes(bytes(serialized))
