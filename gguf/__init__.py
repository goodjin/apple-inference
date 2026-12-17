"""gguf — 只读 GGUF 头/元数据/张量目录视图（卡 D01）。

本包只解析 GGUF 文件的头部与元数据区，为下游卡片建立**只读视图**：
不载入张量数据块、不做推理、不做整文件哈希。

边界与失败方式见各模块：
- ``errors``   — 带定位信息的解析错误类型。
- ``spec``     — GGUF/GGML 类型表与张量字节估算。
- ``view``     — 单文件视图 ``GgufView`` 与分片合并 ``build_sharded_view``。
- ``types``    — 各量化类型 CPU 解码（D02 类型卡，当前 Q4_K）。
"""
from __future__ import annotations

from .errors import (
    GgufError,
    GgufFormatError,
    GgufTruncatedError,
    GgufDuplicateTensorError,
    GgufFieldTooLargeError,
    GgufOffsetOverflowError,
)
from .spec import (
    GGUF_MAGIC,
    GGUF_VERSION,
    VALUE_TYPES,
    GGML_TYPES,
    tensor_nbytes,
    type_name,
    SpecError,
    SpecMissingTensorError,
    SpecShapeError,
    SpecExtraTensorError,
    SpecLayerCountError,
    LayerKind,
    LayerSpec,
    ModelSpec,
    build_model_spec,
    build_mtp_spec,
    bind_layer,
)
from .view import GgufView, TensorEntry, TensorReader, ShardedGgufView, build_sharded_view
from .types import (
    Q4_K_BLOCK_SIZE,
    Q4_K_BLOCK_BYTES,
    dequantize_q4_k_block,
    dequantize_q4_k,
    dequantize_q4_k_tensor,
    q4_k_num_blocks,
    q4_k_nbytes,
)

__all__ = [
    "GgufError",
    "GgufFormatError",
    "GgufTruncatedError",
    "GgufDuplicateTensorError",
    "GgufFieldTooLargeError",
    "GgufOffsetOverflowError",
    "GGUF_MAGIC",
    "GGUF_VERSION",
    "VALUE_TYPES",
    "GGML_TYPES",
    "tensor_nbytes",
    "type_name",
    "SpecError",
    "SpecMissingTensorError",
    "SpecShapeError",
    "SpecExtraTensorError",
    "SpecLayerCountError",
    "LayerKind",
    "LayerSpec",
    "ModelSpec",
    "build_model_spec",
    "build_mtp_spec",
    "bind_layer",
    "GgufView",
    "TensorEntry",
    "TensorReader",
    "ShardedGgufView",
    "build_sharded_view",
    "Q4_K_BLOCK_SIZE",
    "Q4_K_BLOCK_BYTES",
    "dequantize_q4_k_block",
    "dequantize_q4_k",
    "dequantize_q4_k_tensor",
    "q4_k_num_blocks",
    "q4_k_nbytes",
]
