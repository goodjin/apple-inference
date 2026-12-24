"""GGUF / GGML 类型表与张量字节估算（卡 D01）。

常量与 B02 证据（.runs/B02-modelmap/gguf_header.py）保持一致：
GGUF magic/version、GGUF 值类型码、GGML 量化类型码，以及按类型估算
张量字节数所需的 (block_size, type_size) 表。这张表同时用于解析期
判断偏移是否溢出（无需读权重即可知道每个张量该占多少字节）。

只做最小实现：标准库 ``struct``，不引入新依赖。

**架构选择（D-qwen3-spec.01）**：``build_model_spec`` 按模型头
``general.architecture`` 选 spec——``qwen4exp`` 走原逻辑（行为不变），
``qwen3`` 走新增逻辑；其它值或缺失抛 ``SpecArchitectureError``
（不猜字段硬绑）。支持列表 ``SUPPORTED_ARCHITECTURES`` 只在本文件
定义一份，导入入口 ``gguf/imports.py`` 从这里取。
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from .errors import GgufError

# GGUF 文件头四个字节与小端版本。
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

# GGUF 值类型码 -> (名字, 定长标量字节数；-1=变长字符串, -2=数组)。
VALUE_TYPES = {
    0: ("u8", 1), 1: ("i8", 1), 2: ("u16", 2), 3: ("i16", 2),
    4: ("u32", 4), 5: ("i32", 4), 6: ("f32", 4), 7: ("bool", 1),
    8: ("str", -1), 9: ("arr", -2), 10: ("u64", 8), 11: ("i64", 8),
    12: ("f64", 8),
}

# GGML 类型码 -> 名字（覆盖 Qwen4 主模型与 MTP sidecar 出现的全部类型）。
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
    22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
    27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
}

# GGML 类型码 -> (blck_size, type_size_in_bytes)，逐项对照权威源
# llama.cpp ggml/src/ggml.c type_traits[].blck_size/.type_size（其字节数又
# 由 ggml-common.h 各 block 的 static_assert 固定）。用于按张量维度估算字节
# 数，判断 offset+size 是否越过文件末尾。复核记录（block_size, type_size）：
#   F32/I8/I16/I32/I64/F64/F16/BF16 均 blck=1，type_size=sizeof(对应标量)。
#   Q4_0(32,18) Q4_1(32,20) Q5_0(32,22) Q5_1(32,24) Q8_0(32,34)（32 元素块，
#   half 标度 + nibble/字节载荷，见 ggml-common.h QK4_0=32 等）。
#   Q2_K(256,84) Q3_K(256,110) Q4_K(256,144) Q5_K(256,176) Q6_K(256,210)
#   （QK_K=256 超块；Q4_K=half+K_SCALE_SIZE(12)+QK_K/2=144）。
#   IQ4_NL(32,18)：QK4_NL=32，block_iq4_nl=half(2)+qs[QK4_NL/2](16)=18。
#   IQ4_XS(256,136)：QK_K=256，block_iq4_xs=half(2)+u16(2)+QK_K/64(4)+QK_K/2(128)=136。
# 仅登记两模型实际出现的类型；未知类型返回 None（溢出检查标注"未校验"）。

# --- K 系量化超块尺寸（D02 类型卡用，对照 ggml-common.h / ggml-quants.c）----
# QK_K=256 是所有 K 系量化（Q2_K..Q6_K）的超块长度。
QK_K = 256

# Q4_K 块布局（ggml-common.h block_q4_K，144 字节）：
#   d     : half  块主刻度（2 字节）
#   dmin  : half  块次刻度（2 字节）
#   scales: u8[12] 8 个子块各 6-bit 刻度 + 6-bit 极小值
#   qs    : u8[128] 4-bit 两个一组的量化值
Q4_K_TYPE_ID = 12
Q4_K_BLOCK_SIZE = 256
Q4_K_BLOCK_BYTES = 144

# Q4_0（QK4_0=32）块布局：d: half + qs: u8[16]，共 18 字节。
Q4_0_TYPE_ID = 2
Q4_0_BLOCK_SIZE = 32
Q4_0_BLOCK_BYTES = 18

_BLOCK_TABLE = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    20: (32, 18),    # IQ4_NL
    23: (256, 136),  # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    30: (1, 2),     # BF16
}


def type_name(type_id: int) -> str:
    """GGML 类型码 -> 名字；未知则原样返回 ``?{id}``。"""
    return GGML_TYPES.get(type_id, f"?{type_id}")


def tensor_nbytes(dims, type_id: int):
    """按 GGML 已知类型估算张量字节数。

    参数：
        dims    — 各维大小（GGUF 中的 ne[0..n-1]，元素个 = 各维连乘）。
        type_id — GGML 类型码。

    返回：估算字节数 ``int``；该类型未在估算表中登记时返回 ``None``
    （表示"类型已知、但字节数未知"），调用方据此把溢出检查标注为
    "未校验"而非误判通过。
    """
    block = _BLOCK_TABLE.get(type_id)
    if block is None:
        return None
    block_size, type_size = block
    n = 1
    for d in dims:
        n *= int(d)
    if n == 0:
        return 0
    return (n + block_size - 1) // block_size * type_size


def read_u32(buf: bytes, off: int):
    """从 buf[off:] 读一个小端 u32，返回 (值, 新偏移)。"""
    return struct.unpack_from("<I", buf, off)[0], off + 4


def read_u64(buf: bytes, off: int):
    """从 buf[off:] 读一个小端 u64，返回 (值, 新偏移)。"""
    return struct.unpack_from("<Q", buf, off)[0], off + 8


# ===========================================================================
# 模型层结构绑定（D04）
#
# **架构选择（D-qwen3-spec.01）**：``build_model_spec`` 按模型头
# ``general.architecture`` 选 spec——``qwen4exp`` 走原逻辑（行为一字不变），
# ``qwen3`` 走新增逻辑；其它值或缺失抛 ``SpecArchitectureError``（不猜
# 字段硬绑）。支持列表 ``SUPPORTED_ARCHITECTURES`` 只在本文件定义一份，
# 导入入口 ``gguf/imports.py`` 从这里取。
#
# 各架构的超参键一律按 ``<arch>.<后缀>`` 取（不跨架构照抄键名），形状
# 期望值全部由模型头 KV 推出（qwen3 的 ``n_vocab`` 例外：它不在
# ``<arch>.*`` 里，按现有推断规则从 ``token_embd.weight`` 的第二维反推）。
# ===========================================================================
# D01 只解析出「有哪些张量、什么形状、什么类型」；D04 在此之上回答结构问题：
# 这个模型有几层、每层是哪一种（SSM/PLE/ATTENTION）、每层需要哪些张量、
# 逐张量把视图里的张量绑到层结构槽位上：缺一张就报错（指明层号+张量名），
# 形状维度顺序不符就报错（指明期望 vs 实际），避免把转置的权重静默装错位置。
#
# 必需张量集与维度期望来自 llama.cpp 权威源（只读摘录，注明来源行号）：
#   - src/models/qwen4exp.cpp（架构实现，本卡的唯一架构实现）
#   - src/llama-arch.cpp（张量名映射 LLM_TENSOR_* -> "blk.%d.xxx"）
#
# **重要**：本模块的期望张量名一律用真 GGUF 文件里的实际名（.weight 后缀、
# hc_attn_down_inject 这类名字）。llama-arch.cpp 的映射表里
# LLM_TENSOR_HC_ATTN_DOWN 写作 "blk.%d.hc_attn_down"（不含 .weight、不含
# _inject），真 GGUF 文件里这两对张量则各存成一张
# hc_attn_down_inject.weight / hc_ffn_down_inject.weight（实测）；源码树的
# 映射表里没有这个融合名，本机 gguf-py 转换器也只登记两张独立张量，
# 融合规则未在源码中体现。
# spec 常量按真名书写，并在来源串里同时记录映射表行号与实测名，便于复核。
#
# **已知局限（N1，主管裁定接受为已声明局限）**：误转置检出依赖「符号维度在
# ≥2 张张量间共享」——环境（``_build_dim_env``）先取首个出现的值作为该符号的
# 期望，再逐张量用 ``_shape_matches`` 比对。若某符号只出现在单张张量里
# （sole-source，例如某层型独有的 ssm_value_dim / indexer_dim / attn_value_dim），
# 该张量被整体转置后，环境从转置后的它自己取值，期望==实际，spec 无法独立
# 检出转置。本模型绝大多数符号（n_embd / n_expert / n_ff_exp / hc_dim 等）跨
# 张量共享，转置会被位置冲突检出（见单测 test_transposed_tensor_reports_*）；
# 仅 sole-source 符号存在此盲区。下游 C04 的逐张量 oracle（按真实 GGUF 逐张量
# 核对）是本盲区的最终防线；D04 不承担 sole-source 张量的转置保证。
# ===========================================================================


# ===========================================================================
# 架构选择（D-qwen3-spec.01）
# ---------------------------------------------------------------------------
# 本链按模型头 ``general.architecture`` 选 spec（``build_model_spec``）：
# 没写这个键、或架构没列进下面这张表，一律 ``SpecArchitectureError`` 拒绝，
# 不猜字段硬绑。支持列表只在本模块定义一份，导入入口 ``gguf/imports.py``
# 从这里引入；加架构 = 在这里加一行 + 对应的 ``_build_model_spec_<arch>``。
SUPPORTED_ARCHITECTURES: Tuple[str, ...] = ("qwen4exp", "qwen3")


class SpecError(GgufError):
    """D04 绑定错误的基类（仍属 ``GgufError`` 一网打尽）。"""


class SpecMissingTensorError(SpecError):
    """缺少必需张量：报错指明**层号**与**缺失张量名**（D04 专属验收①）。"""

    def __init__(self, layer: int, tensor_name: str, model_label: str = ""):
        self.layer = layer
        self.tensor_name = tensor_name
        self.model_label = model_label
        prefix = f"{model_label}: " if model_label else ""
        super().__init__(
            f"{prefix}第 {layer} 层缺少必需张量 {tensor_name!r}，无法绑定层结构"
        )


class SpecShapeError(SpecError):
    """张量维度顺序与映射期望不符（疑似转置）（D04 专属验收②）。

    报错指明张量名、期望 vs 实际维度顺序。
    """

    def __init__(self, tensor_name: str, expected: Sequence[int], actual: Sequence[int],
                 model_label: str = ""):
        self.tensor_name = tensor_name
        self.expected = list(expected)
        self.actual = list(actual)
        self.model_label = model_label
        prefix = f"{model_label}: " if model_label else ""
        super().__init__(
            f"{prefix}张量 {tensor_name!r} 维度顺序与期望不符（疑似转置）："
            f"期望 {list(expected)}，实际 {list(actual)}"
        )


class SpecExtraTensorError(SpecError):
    """视图里有层内张量无法绑到任何槽位（多出来 / 名字不在必需集内）。"""

    def __init__(self, tensor_name: str, layer: int, model_label: str = ""):
        self.tensor_name = tensor_name
        self.layer = layer
        self.model_label = model_label
        prefix = f"{model_label}: " if model_label else ""
        super().__init__(
            f"{prefix}第 {layer} 层出现无法绑定的张量 {tensor_name!r}，"
            f"不在该层型必需张量集内"
        )


class SpecLayerCountError(SpecError):
    """层数与 spec 声明不一致。"""

    def __init__(self, expected: int, actual: int, model_label: str = ""):
        self.expected = expected
        self.actual = actual
        self.model_label = model_label
        prefix = f"{model_label}: " if model_label else ""
        super().__init__(
            f"{prefix}层数与 spec 声明不符：期望 {expected}，实际 {actual}"
        )


class SpecArchitectureError(SpecError):
    """架构不在本链支持列表内，或模型头缺 ``general.architecture``。

    D-qwen3-spec.01：``build_model_spec`` 改成按架构选 spec——架构没列在
    ``SUPPORTED_ARCHITECTURES`` 里、或模型头压根没写这个键，一律拒绝，
    不猜字段硬绑（不拿别的架构的张量集硬套）。
    """

    def __init__(self, architecture, supported: Sequence[str],
                 model_label: str = ""):
        self.architecture = architecture
        self.supported = list(supported)
        self.model_label = model_label
        prefix = f"{model_label}: " if model_label else ""
        if architecture is None:
            super().__init__(
                f"{prefix}模型头缺 general.architecture，无法按架构选 spec"
                f"（本链支持：{', '.join(self.supported)}）"
            )
        else:
            super().__init__(
                f"{prefix}架构 {architecture!r} 不支持，本链支持："
                f"{', '.join(self.supported)}"
            )


class LayerKind(Enum):
    """qwen4exp 的三种层型（互斥，一层只属一种）。"""

    SSM = "ssm"                # 混合 SSM 层（attn_qkv_gate + 全套 ssm_*）
    PLE = "ple"                # SSM 层 + PLE 张量（本模型仅层 1）
    ATTENTION = "attention"    # 全注意力层（attn_q/k/v/output + indexer.*）

    def __str__(self) -> str:
        return self.value


@dataclass
class LayerSpec:
    """单层槽位：层号 + 层型 + 各槽位 (真张量名, 期望 dims 模板, 来源行号)。"""

    layer: int
    kind: LayerKind
    slots: Dict[str, Tuple[str, Tuple[str, ...], str]] = field(default_factory=dict)

    @property
    def tensor_names(self) -> List[str]:
        return [name for (name, _, _) in self.slots.values()]


@dataclass
class ModelSpec:
    """整模型：全局张量 + 各层 + 绑定结果（真张量名 -> TensorEntry）。"""

    label: str
    layer_count: int
    global_slots: Dict[str, Tuple[str, Tuple[str, ...], str]] = field(default_factory=dict)
    layers: List[LayerSpec] = field(default_factory=list)
    bindings: Dict[str, "TensorEntry"] = field(default_factory=dict)
    unbound: List[str] = field(default_factory=list)

    @property
    def bound_count(self) -> int:
        return len(self.bindings)

    def layer(self, il: int) -> LayerSpec:
        return self.layers[il]


# 全局（非 blk.*）张量：name -> (期望 dims 模板, 来源行号)。
# dims 模板用符号占位：n_embd / n_vocab / hc_fused / hc_lr / ple_head_dim / ple_rows。
# hc_fused 是融合张量（hc_*_down_inject.weight）的第二维 = low_rank + hc数，
# 不是 hc 数本身——hc 数是模型头 KV qwen4exp.hyper_connection.count。
# 期望维度按 GGUF dims 顺序（ne[0..n-1]，与 llama.cpp create_tensor 的 shape 一致）。
_GLOBAL_TENSORS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    # qwen4exp.cpp:158 create_tensor(tn(TOKEN_EMBD,"weight"), {n_embd, n_vocab}, 0)
    "token_embd.weight": (("n_embd", "n_vocab"),
                          "qwen4exp.cpp:158; llama-arch.cpp token_embd 映射"),
    # qwen4exp.cpp:163 create_tensor(tn(OUTPUT,"weight"), {n_embd, n_vocab}, NOT_REQUIRED)
    # 真文件里 output 存在；spec 按真文件必需处理。
    "output.weight": (("n_embd", "n_vocab"),
                      "qwen4exp.cpp:163; llama-arch.cpp output 映射"),
    # qwen4exp.cpp:159 hc_head_norm = create_tensor(tn(HC_HEAD_NORM,"weight"),
    #   {n_embd, hc}, ALLOW_RESHAPE)。真 GGUF 转换器把它折叠为 1D，实测
    #   [8192]（= hc_dim = hc数×n_embd = 4×2048；hc数取自模型头 KV
    #   qwen4exp.hyper_connection.count。融合张量第二维是 hc_fused=260 =
    #   low_rank 256 + hc数 4，勿与 hc数混称——旧注释把 260 写成 hc 是叫法错误）。
    #   模板按真文件 1D 形态书写。
    "output_hc_norm.weight": (("hc_dim",),
                              "qwen4exp.cpp:159; llama-arch.cpp:532 output_hc_norm(真名实测折叠 1D)"),
    # qwen4exp.cpp:160 hc_head_down {hc_dim, hc_lr}
    "output_hc_down.weight": (("hc_dim", "hc_lr"),
                              "qwen4exp.cpp:160; llama-arch.cpp:533 output_hc_down"),
    # qwen4exp.cpp:161 hc_head_up {hc_lr, hc_dim}
    "output_hc_up.weight": (("hc_lr", "hc_dim"),
                            "qwen4exp.cpp:161; llama-arch.cpp:534 output_hc_up"),
    # qwen4exp.cpp:179 per_layer_tok_embd {ple_head_dim, ple_rows}，仅 PLE 头存在时。
    "per_layer_token_embd.weight": (("ple_head_dim", "ple_rows"),
                                    "qwen4exp.cpp:179; llama-arch.cpp:559"),
}

# ---------------------------------------------------------------------------
# qwen3（D-qwen3-spec.01）：槽位表按架构取，不走上面 qwen4exp 的
# _GLOBAL_TENSORS / _LAYER_SLOTS / MoE 表。层型一律 LayerKind.ATTENTION：
# qwen3 是稠密 transformer，每层同一组 11 个槽位（llama-arch.cpp LLM_ARCH_QWEN3
# / LLM_TENSOR_NAMES_QWEN3 分支；真名与 dims 按小模型实测核对，见
# tests/test_gguf/test_spec_real.py 的 MNN-Pocket-0.3B 用例）。
# 不设 QKV bias 可选槽位：带 bias 的 qwen3 变体会被层内多余张量规则拒绝
# （SpecExtraTensorError），这是已写明的边界。
_QWEN3_GLOBAL_TENSORS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    # llama-arch.cpp QWEN3 分支 token_embd 映射；n_vocab 从本张量第二维反推。
    "token_embd.weight": (("n_embd", "n_vocab"),
                          "llama-arch.cpp:qwen3 token_embd; llama.cpp qwen3.cpp create_tensor"),
    # llama-arch.cpp QWEN3 分支 output_norm 映射（qwen3 有 output_norm，无 tied 权重文件里也无 output）。
    "output_norm.weight": (("n_embd",),
                           "llama-arch.cpp:qwen3 output_norm"),
}
# 可选全局：存在就照常绑定校验，缺失不算错（MNN-Pocket-0.3B 没有 output.weight）。
_QWEN3_GLOBAL_OPTIONAL: Dict[str, Tuple[Tuple[str, ...], str]] = {
    # llama-arch.cpp QWEN3 分支 output 映射；存在时 (n_embd, n_vocab)。
    "output.weight": (("n_embd", "n_vocab"),
                      "llama-arch.cpp:qwen3 output（NOT_REQUIRED）"),
}
# qwen3 每层 11 个必需槽位：槽位键 -> (真张量名模板, dims 模板, 来源)。
_QWEN3_LAYER_TENSORS: Dict[str, Tuple[str, Tuple[str, ...], str]] = {
    "attn_norm": ("blk.{il}.attn_norm.weight", ("n_embd",),
                  "llama-arch.cpp:qwen3 attn_norm"),
    "attn_q": ("blk.{il}.attn_q.weight", ("n_embd", "n_embd_q"),
               "llama-arch.cpp:qwen3 attn_q"),
    "attn_q_norm": ("blk.{il}.attn_q_norm.weight", ("n_embd_head_k",),
                    "llama-arch.cpp:qwen3 attn_q_norm（Qwen3 RMSNorm-per-head）"),
    "attn_k": ("blk.{il}.attn_k.weight", ("n_embd", "n_embd_k"),
               "llama-arch.cpp:qwen3 attn_k（GQA，n_embd_k = n_kv_heads×key_length）"),
    "attn_k_norm": ("blk.{il}.attn_k_norm.weight", ("n_embd_head_k",),
                    "llama-arch.cpp:qwen3 attn_k_norm"),
    "attn_v": ("blk.{il}.attn_v.weight", ("n_embd", "n_embd_v"),
               "llama-arch.cpp:qwen3 attn_v（n_embd_v = n_kv_heads×value_length）"),
    "attn_output": ("blk.{il}.attn_output.weight", ("n_embd_q", "n_embd"),
                    "llama-arch.cpp:qwen3 attn_output（GQA：out_proj 输入宽度"
                    "是 n_heads×head_dim，v_out 在 attention 内按 Q head 复制回全宽，"
                    "不是 n_kv_heads×head_v；qwen4exp 的 attn_out_dim 同理）"),
    "ffn_norm": ("blk.{il}.ffn_norm.weight", ("n_embd",),
                 "llama-arch.cpp:qwen3 ffn_norm"),
    "ffn_gate": ("blk.{il}.ffn_gate.weight", ("n_embd", "n_ff"),
                 "llama-arch.cpp:qwen3 ffn_gate（SwiGLU）"),
    "ffn_up": ("blk.{il}.ffn_up.weight", ("n_embd", "n_ff"),
               "llama-arch.cpp:qwen3 ffn_up"),
    "ffn_down": ("blk.{il}.ffn_down.weight", ("n_ff", "n_embd"),
                 "llama-arch.cpp:qwen3 ffn_down"),
}

# 每种层型的槽位：层型 -> {槽位名: (真张量名模板, dims 模板, 来源行号)}。
# 模板里的 "{il}" 在绑定层号时替换成层号。
_LAYER_SLOTS: Dict[LayerKind, Dict[str, Tuple[str, Tuple[str, ...], str]]] = {
    LayerKind.SSM: {
        # HC 模块（每层都有，qwen4exp.cpp:207-214）
        "hc_attn_norm": ("blk.{il}.hc_attn_norm.weight", ("hc_dim",),
                         "qwen4exp.cpp:207; llama-arch.cpp:541 hc_attn_norm"),
        # 真名 hc_attn_down_inject.weight：源码是两张独立张量——
        # hc_attn_down {hc_dim, hc_lr}（qwen4exp.cpp:208）与
        # hc_attn_inject {hc_dim, hc}（qwen4exp.cpp:210）；真 GGUF 里
        # 二者存成一张（实测），第二维 = low_rank + hc数。列顺序：前 low_rank 列是
        # down，后 hc 列是 inject（证据见 gguf/scalar/hc.py 的 hc_mix 文档）。名字映射：
        # llama-arch.cpp:542（hc_attn_down）/544（hc_attn_inject）。
        "hc_attn_down_inject": ("blk.{il}.hc_attn_down_inject.weight",
                                ("hc_dim", "hc_fused"),
                                "源码两张量 down {hc_dim,hc_lr}（qwen4exp.cpp:208）"
                                "+ inject {hc_dim,hc}（qwen4exp.cpp:210），真 GGUF "
                                "实测为一张、第二维=low_rank+hc数; "
                                "llama-arch.cpp:542/544"),
        "hc_attn_up": ("blk.{il}.hc_attn_up.weight", ("hc_lr", "hc_dim"),
                       "qwen4exp.cpp:209; llama-arch.cpp:543 hc_attn_up"),
        "hc_ffn_norm": ("blk.{il}.hc_ffn_norm.weight", ("hc_dim",),
                        "qwen4exp.cpp:211; llama-arch.cpp:545 hc_ffn_norm"),
        # 真名 hc_ffn_down_inject.weight：源码是两张独立张量——
        # hc_ffn_down {hc_dim, hc_lr}（qwen4exp.cpp:212）与
        # hc_ffn_inject {hc_dim, hc}（qwen4exp.cpp:214）；真 GGUF 里
        # 二者存成一张（实测），第二维 = low_rank + hc数。列顺序：前 low_rank 列是
        # down，后 hc 列是 inject（证据见 gguf/scalar/hc.py 的 hc_mix 文档）。名字映射：
        # llama-arch.cpp:546（hc_ffn_down）/548（hc_ffn_inject）。
        "hc_ffn_down_inject": ("blk.{il}.hc_ffn_down_inject.weight",
                               ("hc_dim", "hc_fused"),
                               "源码两张量 down {hc_dim,hc_lr}（qwen4exp.cpp:212）"
                               "+ inject {hc_dim,hc}（qwen4exp.cpp:214），真 GGUF "
                               "实测为一张、第二维=low_rank+hc数; "
                               "llama-arch.cpp:546/548"),
        "hc_ffn_up": ("blk.{il}.hc_ffn_up.weight", ("hc_lr", "hc_dim"),
                      "qwen4exp.cpp:213; llama-arch.cpp:547 hc_ffn_up"),
        # attn_qkv_gate（SSM 层专属，qwen4exp.cpp:217）：
        # create_tensor(tn(ATTN_GATE,"weight"), {n_embd, value_dim}, 0)
        "attn_qkv_gate": ("blk.{il}.attn_qkv_gate.weight", ("n_embd", "attn_value_dim"),
                          "qwen4exp.cpp:217; llama-arch.cpp:461 attn_gate"),
        # SSM 张量（qwen4exp.cpp:232-239）
        "ssm_conv1d": ("blk.{il}.ssm_conv1d.weight", ("ssm_d_conv", "conv_dim"),
                       "qwen4exp.cpp:232; llama-arch.cpp:488 ssm_conv1d"),
        # ssm_dt bias: create_tensor(tn(SSM_DT,"bias"), {ssm_dt_rank}, 0)
        "ssm_dt_bias": ("blk.{il}.ssm_dt.bias", ("ssm_dt_rank",),
                        "qwen4exp.cpp:233; llama-arch.cpp:489 ssm_dt"),
        # ssm_a: create_tensor(tn(SSM_A_NOSCAN), {ssm_dt_rank}, 0)
        "ssm_a": ("blk.{il}.ssm_a", ("ssm_dt_rank",),
                  "qwen4exp.cpp:234; llama-arch.cpp:487 ssm_a"),
        # ssm_beta_alpha 真名对应 LLM_TENSOR_SSM_BETA_ALPHA = "blk.%d.ssm_ba"
        # （llama-arch.cpp:490）；真 GGUF 里另存为 ssm_beta_alpha.weight。
        "ssm_beta_alpha": ("blk.{il}.ssm_beta_alpha.weight", ("n_embd", "n_v_heads"),
                           "qwen4exp.cpp:235-236 期望{n_embd,n_v_heads}; "
                           "真名实测 llama-arch.cpp:490"),
        # ssm_norm: create_tensor(tn(SSM_NORM,"weight"), {head_v_dim}, 0)
        "ssm_norm": ("blk.{il}.ssm_norm.weight", ("head_v_dim",),
                     "qwen4exp.cpp:237; llama-arch.cpp:493 ssm_norm"),
        # ssm_out: create_tensor(tn(SSM_OUT,"weight"), {value_dim, n_embd}, 0)
        "ssm_out": ("blk.{il}.ssm_out.weight", ("ssm_value_dim", "n_embd"),
                    "qwen4exp.cpp:238; llama-arch.cpp:494 ssm_out"),
    },
    LayerKind.ATTENTION: {
        # HC 模块同 SSM（qwen4exp.cpp:207-214，三种层型都有）
        "hc_attn_norm": ("blk.{il}.hc_attn_norm.weight", ("hc_dim",),
                         "qwen4exp.cpp:207; llama-arch.cpp:541"),
        "hc_attn_down_inject": ("blk.{il}.hc_attn_down_inject.weight",
                                ("hc_dim", "hc_fused"),
                                "源码两张量 down（qwen4exp.cpp:208）+ "
                                "inject（qwen4exp.cpp:210）融合; "
                                "llama-arch.cpp:542/544 真名"),
        "hc_attn_up": ("blk.{il}.hc_attn_up.weight", ("hc_lr", "hc_dim"),
                       "qwen4exp.cpp:209; llama-arch.cpp:543"),
        "hc_ffn_norm": ("blk.{il}.hc_ffn_norm.weight", ("hc_dim",),
                        "qwen4exp.cpp:211; llama-arch.cpp:545"),
        "hc_ffn_down_inject": ("blk.{il}.hc_ffn_down_inject.weight",
                               ("hc_dim", "hc_fused"),
                               "源码两张量 down（qwen4exp.cpp:212）+ "
                               "inject（qwen4exp.cpp:214）融合; "
                               "llama-arch.cpp:546/548 真名"),
        "hc_ffn_up": ("blk.{il}.hc_ffn_up.weight", ("hc_lr", "hc_dim"),
                      "qwen4exp.cpp:213; llama-arch.cpp:547"),
        # 全注意力（qwen4exp.cpp:216-218, 224-229）
        # create_tensor_qkv 里 Q/K/V 分开存：{n_embd, n_embd_q/k/v}
        "attn_q": ("blk.{il}.attn_q.weight", ("n_embd", "n_embd_q"),
                   "qwen4exp.cpp:224 create_tensor_qkv; llama-arch.cpp:441"),
        "attn_k": ("blk.{il}.attn_k.weight", ("n_embd", "n_embd_k"),
                   "qwen4exp.cpp:224; llama-arch.cpp:442"),
        "attn_v": ("blk.{il}.attn_v.weight", ("n_embd", "n_embd_v"),
                   "qwen4exp.cpp:224; llama-arch.cpp:443"),
        # attn_output: create_tensor(tn(ATTN_OUT,"weight"),
        #   {n_embd_head_k*n_head, n_embd}, 0)
        "attn_output": ("blk.{il}.attn_output.weight", ("attn_out_dim", "n_embd"),
                        "qwen4exp.cpp:225; llama-arch.cpp:444"),
        # attn_q_norm / attn_k_norm: {n_embd_head_k}
        "attn_q_norm": ("blk.{il}.attn_q_norm.weight", ("n_embd_head_k",),
                        "qwen4exp.cpp:227; llama-arch.cpp:459"),
        "attn_k_norm": ("blk.{il}.attn_k_norm.weight", ("n_embd_head_k",),
                        "qwen4exp.cpp:228; llama-arch.cpp:460"),
        # indexer.*（qwen4exp.cpp:229-232）
        "indexer_q_proj": ("blk.{il}.indexer.q_proj.weight",
                           ("n_embd", "indexer_q_dim"),
                           "qwen4exp.cpp:229; llama-arch.cpp:685"),
        "indexer_k_proj": ("blk.{il}.indexer.k_proj.weight",
                           ("n_embd", "indexer_k_dim"),
                           "qwen4exp.cpp:230; llama-arch.cpp:686"),
        "indexer_q_norm": ("blk.{il}.indexer.q_norm.weight", ("indexer_dim",),
                           "qwen4exp.cpp:231; llama-arch.cpp:687"),
        "indexer_k_norm": ("blk.{il}.indexer.k_norm.weight", ("indexer_dim",),
                           "qwen4exp.cpp:232; llama-arch.cpp:681"),
    },
}

# PLE 层在 SSM 层之上的额外槽位（qwen4exp.cpp:240-249）。
# 真 GGUF 里 ple_norm_* 带 .weight 后缀（llama-arch.cpp:551-554 是裸名，
# 转换器统一加 .weight），实测折叠为 1D [n_embd]。
_PLE_EXTRA: Dict[str, Tuple[str, Tuple[str, ...], str]] = {
    "ple_key": ("blk.{il}.ple_key.weight", ("n_embd", "hc_dim"),
                "qwen4exp.cpp:241; llama-arch.cpp:549"),
    "ple_value": ("blk.{il}.ple_value.weight", ("n_embd", "n_embd"),
                  "qwen4exp.cpp:242; llama-arch.cpp:550"),
    "ple_norm_key": ("blk.{il}.ple_norm_key.weight", ("hc_dim",),
                     "qwen4exp.cpp:243; llama-arch.cpp:551 真名+.weight"),
    "ple_norm_query": ("blk.{il}.ple_norm_query.weight", ("hc_dim",),
                       "qwen4exp.cpp:244; llama-arch.cpp:552 真名+.weight"),
    "ple_norm_conv": ("blk.{il}.ple_norm_conv.weight", ("hc_dim",),
                      "qwen4exp.cpp:245; llama-arch.cpp:553 真名+.weight"),
    "ple_conv1d": ("blk.{il}.ple_conv1d.weight", ("ple_conv_kernel", "hc_dim"),
                   "qwen4exp.cpp:246; llama-arch.cpp:554"),
}

# MoE 张量（每层都有，qwen4exp.cpp:251-260，在层循环内）。
# 三种层型（SSM/PLE/ATTENTION）都带这套 MoE 张量。
_MOE_SLOTS: Dict[str, Tuple[str, Tuple[str, ...], str]] = {
    "ffn_gate_inp": ("blk.{il}.ffn_gate_inp.weight", ("n_embd", "n_expert"),
                     "qwen4exp.cpp:251; llama-arch.cpp:446"),
    "ffn_gate_inp_shexp": ("blk.{il}.ffn_gate_inp_shexp.weight", ("n_embd",),
                           "qwen4exp.cpp:255; llama-arch.cpp:486"),
    "ffn_gate_exps": ("blk.{il}.ffn_gate_exps.weight", ("n_embd", "n_ff_exp", "n_expert"),
                      "qwen4exp.cpp:252; llama-arch.cpp:454"),
    "ffn_up_exps": ("blk.{il}.ffn_up_exps.weight", ("n_embd", "n_ff_exp", "n_expert"),
                    "qwen4exp.cpp:253; llama-arch.cpp:457"),
    "ffn_down_exps": ("blk.{il}.ffn_down_exps.weight", ("n_ff_exp", "n_embd", "n_expert"),
                      "qwen4exp.cpp:254; llama-arch.cpp:456"),
    "ffn_gate_shexp": ("blk.{il}.ffn_gate_shexp.weight", ("n_embd", "n_ff_shexp"),
                       "qwen4exp.cpp:256; llama-arch.cpp:466"),
    "ffn_up_shexp": ("blk.{il}.ffn_up_shexp.weight", ("n_embd", "n_ff_shexp"),
                     "qwen4exp.cpp:257; llama-arch.cpp:467"),
    "ffn_down_shexp": ("blk.{il}.ffn_down_shexp.weight", ("n_ff_shexp", "n_embd"),
                       "qwen4exp.cpp:258; llama-arch.cpp:468"),
}


# 层型判定依据：层内张量名里哪些张量存在即属哪种层型。
# 判定优先级：ATTENTION（有 attn_q.weight）> PLE（有 ple_*.weight）> SSM。
_LAYER_KIND_MARKERS: Tuple[Tuple[str, LayerKind], ...] = (
    ("attn_q.weight", LayerKind.ATTENTION),
    ("attn_k.weight", LayerKind.ATTENTION),
    ("ple_key.weight", LayerKind.PLE),
    ("ple_value.weight", LayerKind.PLE),
    ("attn_qkv_gate.weight", LayerKind.SSM),
    ("ssm_conv1d.weight", LayerKind.SSM),
)

# MTP sidecar（blk.40.*）的必需张量集：一个 nextn 预测层。
# 来源：qwen4exp.cpp 主循环只 for il<n_layer（不加载 nextn）；MTP 是
# 独立 sidecar（qwen35moe.cpp:40-42 探测 blk.0.attn_norm.weight 缺失
# 即 mtp_only）。nextn.* 张量映射见 llama-arch.cpp:582-587。
# 这里按真 GGUF（blk.40.*）实测名与 dims 书写，来源行号注明。
# key 用统一模板（层号用 {il}），绑定 MTP 时把层号替换进去。
_MTP_LAYER_TENSORS: Dict[str, Tuple[Tuple[str, ...], str, str]] = {
    # 统一模板里的层号占位 {il}；dims 模板 / 来源 / 该张量的槽位键。
    "blk.{il}.attn_q.weight": (("n_embd", "n_embd_q"),
                               "llama-arch.cpp:441; qwen4exp.cpp:224", "attn_q"),
    "blk.{il}.attn_k.weight": (("n_embd", "n_embd_k"),
                               "llama-arch.cpp:442", "attn_k"),
    "blk.{il}.attn_v.weight": (("n_embd", "n_embd_v"),
                               "llama-arch.cpp:443", "attn_v"),
    "blk.{il}.attn_output.weight": (("attn_out_dim", "n_embd"),
                                    "llama-arch.cpp:444", "attn_output"),
    "blk.{il}.attn_q_norm.weight": (("n_embd_head_k",),
                                    "llama-arch.cpp:459", "attn_q_norm"),
    "blk.{il}.attn_k_norm.weight": (("n_embd_head_k",),
                                    "llama-arch.cpp:460", "attn_k_norm"),
    # MoE 全套（同主模型层，qwen4exp.cpp:251-260）
    "blk.{il}.ffn_gate_inp.weight": (("n_embd", "n_expert"),
                                     "llama-arch.cpp:446; qwen4exp.cpp:251", "ffn_gate_inp"),
    "blk.{il}.ffn_gate_inp_shexp.weight": (("n_embd",),
                                           "llama-arch.cpp:486; qwen4exp.cpp:255", "ffn_gate_inp_shexp"),
    "blk.{il}.ffn_gate_exps.weight": (("n_embd", "n_ff_exp", "n_expert"),
                                      "llama-arch.cpp:454; qwen4exp.cpp:252", "ffn_gate_exps"),
    "blk.{il}.ffn_up_exps.weight": (("n_embd", "n_ff_exp", "n_expert"),
                                    "llama-arch.cpp:457; qwen4exp.cpp:253", "ffn_up_exps"),
    "blk.{il}.ffn_down_exps.weight": (("n_ff_exp", "n_embd", "n_expert"),
                                      "llama-arch.cpp:456; qwen4exp.cpp:254", "ffn_down_exps"),
    "blk.{il}.ffn_gate_shexp.weight": (("n_embd", "n_ff_shexp"),
                                       "llama-arch.cpp:466; qwen4exp.cpp:256", "ffn_gate_shexp"),
    "blk.{il}.ffn_up_shexp.weight": (("n_embd", "n_ff_shexp"),
                                     "llama-arch.cpp:467; qwen4exp.cpp:257", "ffn_up_shexp"),
    "blk.{il}.ffn_down_shexp.weight": (("n_ff_shexp", "n_embd"),
                                       "llama-arch.cpp:468; qwen4exp.cpp:258", "ffn_down_shexp"),
    # HC 模块（同主模型层）
    "blk.{il}.hc_attn_norm.weight": (("hc_dim",),
                                     "llama-arch.cpp:541; qwen4exp.cpp:207", "hc_attn_norm"),
    "blk.{il}.hc_attn_down_inject.weight": (("hc_dim", "hc_fused"),
                                            "llama-arch.cpp:542/544 真名; qwen4exp.cpp:208+210 down+inject 融合", "hc_attn_down_inject"),
    "blk.{il}.hc_attn_up.weight": (("hc_lr", "hc_dim"),
                                   "llama-arch.cpp:543; qwen4exp.cpp:209", "hc_attn_up"),
    "blk.{il}.hc_ffn_norm.weight": (("hc_dim",),
                                    "llama-arch.cpp:545; qwen4exp.cpp:211", "hc_ffn_norm"),
    "blk.{il}.hc_ffn_down_inject.weight": (("hc_dim", "hc_fused"),
                                           "llama-arch.cpp:546/548 真名; qwen4exp.cpp:212+214 down+inject 融合", "hc_ffn_down_inject"),
    "blk.{il}.hc_ffn_up.weight": (("hc_lr", "hc_dim"),
                                  "llama-arch.cpp:547; qwen4exp.cpp:213", "hc_ffn_up"),
    # indexer.*（MTP blk.40 实测带 indexer，llama-arch.cpp:681-687）
    "blk.{il}.indexer.q_proj.weight": (("n_embd", "indexer_q_dim"),
                                       "llama-arch.cpp:685 indexer.q_proj", "indexer_q_proj"),
    "blk.{il}.indexer.k_proj.weight": (("n_embd", "indexer_k_dim"),
                                       "llama-arch.cpp:686 indexer.k_proj", "indexer_k_proj"),
    "blk.{il}.indexer.q_norm.weight": (("indexer_dim",),
                                       "llama-arch.cpp:687 indexer.q_norm", "indexer_q_norm"),
    "blk.{il}.indexer.k_norm.weight": (("indexer_dim",),
                                       "llama-arch.cpp:681 indexer.k_norm", "indexer_k_norm"),
    # nextn.*（llama-arch.cpp:582-587）
    "blk.{il}.nextn.eh_proj.weight": (("eh_proj_dim", "n_embd"),
                                      "llama-arch.cpp:582 nextn.eh_proj", "nextn_eh_proj"),
    "blk.{il}.nextn.enorm.weight": (("n_embd",),
                                    "llama-arch.cpp:584 nextn.enorm", "nextn_enorm"),
    "blk.{il}.nextn.hnorm.weight": (("hc_dim",),
                                    "llama-arch.cpp:585 nextn.hnorm", "nextn_hnorm"),
    "blk.{il}.nextn.hc_head_down.weight": (("hc_dim", "hc_lr"),
                                           "llama-arch.cpp:586 nextn.hc_head_down", "nextn_hc_head_down"),
    "blk.{il}.nextn.hc_head_up.weight": (("hc_lr", "hc_dim"),
                                         "llama-arch.cpp:587 nextn.hc_head_up", "nextn_hc_head_up"),
    "blk.{il}.nextn.hc_head_norm.weight": (("hc_dim",),
                                           "llama-arch.cpp:583 nextn.hc_head_norm(真名实测)", "nextn_hc_head_norm"),
}


# 折叠形 1D 张量：llama.cpp 用 TENSOR_ALLOW_RESHAPE 把这些 gamma 在转换器
# 里折叠成 1D（实测真 GGUF 里 output_hc_norm / ple_norm_* 都是 1D，长度
# = hc_dim = hc数 × n_embd）。这些张量的形状校验同时接受「多维模板」与
# 「折叠 1D 连乘积」两种形态，其余张量仍严格按模板维度顺序校验（误转置必报）。
_FOLDED_1D = {
    "output_hc_norm",     # 原 2D（qwen4exp.cpp:159）折叠为 1D，长度 = hc_dim
    "output_hc_norm.weight",
    "ple_norm_key",       # 同上，折叠 1D 长度 = hc_dim
    "ple_norm_key.weight",
    "ple_norm_query",     # 同上，折叠 1D 长度 = hc_dim
    "ple_norm_query.weight",
    "ple_norm_conv",      # 同上，折叠 1D 长度 = hc_dim
    "ple_norm_conv.weight",
    # MTP nextn 的 head norm（llama-arch.cpp:583 -> output_hc_norm 同族），
    # 真 GGUF 折叠为 1D（实测 [8192] = hc_dim）。
    "nextn.hc_head_norm.weight",
}


def _shape_matches(actual: Sequence[int], expected: Sequence[int],
                   tensor_name: str) -> bool:
    """形状匹配：折叠 1D 张量接受多维模板或折叠连乘积；其余严格匹配。

    折叠判定按张量名后缀（去掉 ``blk.<il>.`` 前缀后比对），这样主模型的
    ``output_hc_norm`` 与 MTP 的 ``nextn.hc_head_norm`` 都能命中。
    """
    if list(actual) == list(expected):
        return True
    bare = tensor_name.split(".", 1)[1] if tensor_name.startswith("blk.") else tensor_name
    if (tensor_name in _FOLDED_1D or bare in _FOLDED_1D) and len(actual) == 1:
        prod = 1
        for d in expected:
            prod *= d
        if actual[0] == prod:
            return True
    return False


class _DimEnv:
    """把符号维度名解析成整数的环境（视图 KV + 张量推断）。"""

    def __init__(self, label: str):
        self.label = label
        self._values: Dict[str, int] = {}

    def set(self, key: str, value: int) -> None:
        self._values[key] = int(value)

    def get(self, symbol: str) -> Optional[int]:
        return self._values.get(symbol)


def _int_or_none(v) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


# 张量后缀 -> 符号维度顺序（用于从 dims 反推符号）。
# 后缀 = 张量名去掉 "blk.<il>." 前缀后的部分。
_INFER_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("token_embd.weight", ("n_embd", "n_vocab")),
    ("output.weight", ("n_embd", "n_vocab")),
    ("hc_attn_up.weight", ("hc_lr", "hc_dim")),
    ("hc_attn_down_inject.weight", ("hc_dim", "hc_fused")),
    ("hc_ffn_up.weight", ("hc_lr", "hc_dim")),
    ("hc_ffn_down_inject.weight", ("hc_dim", "hc_fused")),
    ("attn_qkv_gate.weight", ("n_embd", "attn_value_dim")),
    ("attn_q.weight", ("n_embd", "n_embd_q")),
    ("attn_k.weight", ("n_embd", "n_embd_k")),
    ("attn_v.weight", ("n_embd", "n_embd_v")),
    ("attn_output.weight", ("attn_out_dim", "n_embd")),
    ("attn_q_norm.weight", ("n_embd_head_k",)),
    ("attn_k_norm.weight", ("n_embd_head_k",)),
    ("indexer.q_proj.weight", ("n_embd", "indexer_q_dim")),
    ("indexer.k_proj.weight", ("n_embd", "indexer_k_dim")),
    ("indexer.q_norm.weight", ("indexer_dim",)),
    ("indexer.k_norm.weight", ("indexer_dim",)),
    ("ssm_conv1d.weight", ("ssm_d_conv", "conv_dim")),
    ("ssm_dt.bias", ("ssm_dt_rank",)),
    ("ssm_a", ("ssm_dt_rank",)),
    ("ssm_beta_alpha.weight", ("n_embd", "n_v_heads")),
    ("ssm_norm.weight", ("head_v_dim",)),
    ("ssm_out.weight", ("ssm_value_dim", "n_embd")),
    ("ffn_gate_exps.weight", ("n_embd", "n_ff_exp", "n_expert")),
    ("ffn_up_exps.weight", ("n_embd", "n_ff_exp", "n_expert")),
    ("ffn_down_exps.weight", ("n_ff_exp", "n_embd", "n_expert")),
    ("ffn_gate_shexp.weight", ("n_embd", "n_ff_shexp")),
    ("ffn_up_shexp.weight", ("n_embd", "n_ff_shexp")),
    ("ffn_down_shexp.weight", ("n_ff_shexp", "n_embd")),
    ("ffn_gate_inp.weight", ("n_embd", "n_expert")),
    ("ffn_gate_inp_shexp.weight", ("n_embd",)),
    ("ple_key.weight", ("n_embd", "hc_dim")),
    ("ple_value.weight", ("n_embd", "n_embd")),
    ("ple_conv1d.weight", ("ple_conv_kernel", "hc_dim")),
    ("nextn.eh_proj.weight", ("eh_proj_dim", "n_embd")),
    ("nextn.enorm.weight", ("n_embd",)),
    ("nextn.hnorm.weight", ("hc_dim",)),
    ("nextn.hc_head_down.weight", ("hc_dim", "hc_lr")),
    ("nextn.hc_head_up.weight", ("hc_lr", "hc_dim")),
    ("nextn.hc_head_norm.weight", ("n_embd",)),
    # 仅 2D 形态才参与推断；真文件把 output_hc_norm 折叠成 1D，此规则实际
    # 不触发（1D 时 len(dims) != 2 直接跳过）。
    ("output_hc_norm.weight", ("n_embd", "hc_fused")),
    ("output_hc_down.weight", ("hc_dim", "hc_lr")),
    ("output_hc_up.weight", ("hc_lr", "hc_dim")),
    ("per_layer_token_embd.weight", ("ple_head_dim", "ple_rows")),
)


def _build_dim_env(tensors: Sequence, kv: Dict[str, object],
                   label: str) -> _DimEnv:
    """从张量列表 + KV 构建符号维度环境。

    推断顺序：KV 直接给（block_count / expert_count / expert_feed_forward_length
    / expert_shared_feed_forward_length / hyper_connection.count /
    hyper_connection.low_rank 等）；其余符号从已知张量 dims 反推（同一符号在
    多张张量里必须一致，否则 spec 报 SpecError）。

    末尾做 HC 维度交叉校验（``_cross_check_hc_dims``）：hc_dim 必须等于
    hc数 × n_embd，融合张量第二维（hc_fused）必须等于 low_rank + hc数；
    KV 缺 hyper_connection 键时按退路从张量反推，退路走不通即报 SpecError。
    """
    env = _DimEnv(label)
    # 符号 -> 定值来源（KV 键或首个定值张量名）；交叉校验报错指名用。
    provenance: Dict[str, str] = {}

    # 1) 从 KV 直接读（qwen4exp 的 hparams 命名）
    for key in ("qwen4exp.block_count", "block_count"):
        v = _int_or_none(kv.get(key))
        if v is not None:
            env.set("block_count", v)
            break
    for sym, key in (
        ("n_expert", "qwen4exp.expert_count"),
        ("n_ff_exp", "qwen4exp.expert_feed_forward_length"),
        ("n_ff_shexp", "qwen4exp.expert_shared_feed_forward_length"),
    ):
        v = _int_or_none(kv.get(key))
        if v is not None:
            env.set(sym, v)
    # hyper connection：hc 数与 low_rank（键名实测自真模型第一分片头，
    # Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf）。low_rank 就是 hc_lr 符号，
    # KV 优先；KV 缺失时由张量反推或走退路（见 _cross_check_hc_dims）。
    for sym, key in (
        ("hc_count", "qwen4exp.hyper_connection.count"),
        ("hc_lr", "qwen4exp.hyper_connection.low_rank"),
    ):
        v = _int_or_none(kv.get(key))
        if v is not None:
            env.set(sym, v)
            provenance[sym] = f"KV {key}={v}"

    # 2) 从张量 dims 反推（按 create_tensor 的 shape 顺序 = GGUF dims 顺序）
    #    同名符号可在多张张量里出现，每张都尝试填；已定值则校验一致性。
    _BLK_PREFIX = re.compile(r"^blk\.\d+\.")
    by_suffix: Dict[str, List] = {}
    for t in tensors:
        suffix = _BLK_PREFIX.sub("", t.name) if t.name.startswith("blk.") else t.name
        by_suffix.setdefault(suffix, []).append(t)
    for name_suffix, syms in _INFER_RULES:
        for t in by_suffix.get(name_suffix, ()):
            if len(t.dims) != len(syms):
                continue
            for sym, d in zip(syms, t.dims):
                # 环境只取首个出现的值作为符号的"期望"参考；不一致不在这里
                # 报错（可能是某张张量被转置），留给 bind_layer 的逐张量
                # 维度校验（SpecShapeError）来精确指出是哪张张量、期望 vs 实际。
                if env.get(sym) is None:
                    env.set(sym, d)
                    provenance[sym] = t.name

    # 3) HC 维度交叉校验（hc_dim / 融合张量第二维 vs 模型头参数）。
    _cross_check_hc_dims(env, label, provenance)
    return env


# HC 交叉校验用的模型头 KV 键名（真模型第一分片头实测）：
#   qwen4exp.hyper_connection.count   = 4   （hc 数）
#   qwen4exp.hyper_connection.low_rank = 256（hc_lr）
_HC_COUNT_KV = "qwen4exp.hyper_connection.count"
_HC_LOW_RANK_KV = "qwen4exp.hyper_connection.low_rank"


def _cross_check_hc_dims(env: _DimEnv, label: str,
                         provenance: Dict[str, str]) -> None:
    """HC 维度交叉校验（D04 补强）：hc 维度必须与模型头参数一致。

    此前 spec 只检查「所有融合张量第二维互相一致」，并把该维记成符号 hc——
    它其实是 low_rank + hc数 的融合宽度，不是 hc 数。这里加两条恒等式校验
    （报错指名具体张量与期望/实际）：

      ① hc_dim == hc数 × n_embd
         （hc_dim 来源如 hc_attn_norm.weight；n_embd 来源如 token_embd.weight）
      ② 融合张量 hc_*_down_inject.weight 第二维（hc_fused）== low_rank + hc数

    hc 数与 low_rank 优先从模型头 KV 直读；KV 缺失走退路：
      - 无 hc 数：要求 hc_dim 能被 n_embd 整除，商即 hc 数；
      - 无 low_rank：用 hc_*_up.weight 第一维反推的 hc_lr。
    这里只校验维度、不校验融合张量的列顺序。列顺序已定案（H1）：前 low_rank
    列是 down、后 hc 列是 inject（证据见 gguf/scalar/hc.py 的 hc_mix 文档）。
    """
    def _src(sym: str) -> str:
        return provenance.get(sym, "<来源未知>")

    n_embd = env.get("n_embd")
    hc_dim = env.get("hc_dim")
    hc_fused = env.get("hc_fused")

    # hc 数：KV 直读；缺失时退路 hc_dim // n_embd（要求整除）。
    hc_count = env.get("hc_count")
    if hc_count is None and (hc_fused is not None or hc_dim is not None):
        if hc_dim is None or n_embd is None or n_embd <= 0:
            raise SpecError(
                f"{label}: HC 交叉校验退路失败：KV 无 {_HC_COUNT_KV!r}，且无法"
                f"从张量（hc_dim 来源 {_src('hc_dim')!r}、n_embd 来源 "
                f"{_src('n_embd')!r}）推出 hc 数（期望 hc_dim = hc数 × n_embd）"
            )
        if hc_dim % n_embd != 0:
            raise SpecError(
                f"{label}: HC 交叉校验退路失败：KV 无 {_HC_COUNT_KV!r}，张量 "
                f"{_src('hc_dim')!r} 实际 hc_dim={hc_dim} 不能被张量 "
                f"{_src('n_embd')!r} 的 n_embd={n_embd} 整除，无法推出 hc 数"
                f"（期望 hc_dim = hc数 × n_embd）"
            )
        hc_count = hc_dim // n_embd
        env.set("hc_count", hc_count)

    # 校验①：hc_dim == hc数 × n_embd。
    if hc_dim is not None and n_embd is not None and hc_count is not None:
        expected_dim = hc_count * n_embd
        if hc_dim != expected_dim:
            raise SpecError(
                f"{label}: HC 交叉校验失败（hc_dim ≠ hc数 × n_embd）：张量 "
                f"{_src('hc_dim')!r} 实际 hc_dim={hc_dim}，按 hc数={hc_count}"
                f" 与张量 {_src('n_embd')!r} 的 n_embd={n_embd} 期望 "
                f"hc_dim={expected_dim}"
            )

    # 校验②：融合张量第二维（hc_fused）== low_rank + hc数。
    if hc_fused is not None:
        hc_lr = env.get("hc_lr")
        if hc_lr is None:
            raise SpecError(
                f"{label}: HC 交叉校验失败：无法确定 low_rank——KV 无 "
                f"{_HC_LOW_RANK_KV!r}，视图里也无 hc_attn_up.weight / "
                f"hc_ffn_up.weight 可反推 hc_lr；张量 {_src('hc_fused')!r} "
                f"实际第二维={hc_fused} 无从校验（期望 第二维 = low_rank + hc数）"
            )
        expected_fused = hc_lr + hc_count
        if hc_fused != expected_fused:
            raise SpecError(
                f"{label}: HC 交叉校验失败（融合张量第二维 ≠ low_rank + hc数）："
                f"张量 {_src('hc_fused')!r} 实际第二维={hc_fused}，按 "
                f"low_rank={hc_lr}（来源 {_src('hc_lr')}）+ hc数={hc_count} "
                f"期望第二维={expected_fused}"
            )


# qwen3 维度符号的反推规则（D-qwen3-spec.01）：与 _INFER_RULES 的头部两条
# 一致——n_vocab 从 token_embd.weight / output.weight 第二维反推；qwen3 不写
# 死任何数字，其余符号只从头部 KV 推（见 _build_dim_env_qwen3）。
_QWEN3_INFER_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("token_embd.weight", ("n_embd", "n_vocab")),
    ("output.weight", ("n_embd", "n_vocab")),
)


def _build_dim_env_qwen3(tensors: Sequence, kv: Dict[str, object],
                         label: str) -> _DimEnv:
    """从张量列表 + KV 构建 qwen3 的符号维度环境。

    推断顺序（不写死数字）：
    1) 头部 KV 直读：qwen3.embedding_length -> n_embd、
       qwen3.feed_forward_length -> n_ff、qwen3.attention.head_count ->
       n_heads、qwen3.attention.head_count_kv -> n_kv_heads、
       qwen3.attention.key_length -> n_embd_head_k、
       qwen3.attention.value_length -> n_embd_head_v。
    2) 派生：n_embd_q = n_heads×n_embd_head_k、n_embd_k =
       n_kv_heads×n_embd_head_k、n_embd_v = n_kv_heads×n_embd_head_v
       （GQA；前件 KV 缺键时不设，留给 _resolve_dims 报未知符号）。
    3) 张量反推（_QWEN3_INFER_RULES）：n_vocab 从 token_embd.weight /
       output.weight 第二维反推（n_embd 缺 KV 时也顺带补上）。

    KV 缺键不在这里报错：缺失符号走 ``_resolve_dims`` 现有的未知符号
    SpecError，与 qwen4exp 路径口径一致，不新造错误类。
    """
    env = _DimEnv(label)
    for sym, key in (
        ("n_embd", "qwen3.embedding_length"),
        ("n_ff", "qwen3.feed_forward_length"),
        ("n_heads", "qwen3.attention.head_count"),
        ("n_kv_heads", "qwen3.attention.head_count_kv"),
        ("n_embd_head_k", "qwen3.attention.key_length"),
        ("n_embd_head_v", "qwen3.attention.value_length"),
    ):
        v = _int_or_none(kv.get(key))
        if v is not None:
            env.set(sym, v)
    if env.get("n_heads") is not None and env.get("n_embd_head_k") is not None:
        env.set("n_embd_q", env.get("n_heads") * env.get("n_embd_head_k"))
    if env.get("n_kv_heads") is not None and env.get("n_embd_head_k") is not None:
        env.set("n_embd_k", env.get("n_kv_heads") * env.get("n_embd_head_k"))
    if env.get("n_kv_heads") is not None and env.get("n_embd_head_v") is not None:
        env.set("n_embd_v", env.get("n_kv_heads") * env.get("n_embd_head_v"))
    _BLK_PREFIX = re.compile(r"^blk\.\d+\.")
    by_suffix: Dict[str, List] = {}
    for t in tensors:
        suffix = _BLK_PREFIX.sub("", t.name) if t.name.startswith("blk.") else t.name
        by_suffix.setdefault(suffix, []).append(t)
    for name_suffix, syms in _QWEN3_INFER_RULES:
        for t in by_suffix.get(name_suffix, ()):
            if len(t.dims) != len(syms):
                continue
            for sym, d in zip(syms, t.dims):
                if env.get(sym) is None:
                    env.set(sym, d)
    return env


def _resolve_dims(template: Sequence[str], env: _DimEnv,
                  label: str, tensor_name: str) -> List[int]:
    """把符号 dims 模板解析成具体整数；有符号未定值即报 SpecError。"""
    out: List[int] = []
    for sym in template:
        v = env.get(sym)
        if v is None:
            raise SpecError(
                f"{label}: 张量 {tensor_name!r} 的期望维度含未知符号 {sym!r}，"
                f"无法确定具体形状（KV 或张量推断里未给出）"
            )
        out.append(v)
    return out


def _layer_kind_for(tensor_names: Sequence[str]) -> LayerKind:
    """按层内张量名判定层型（ATTENTION > PLE > SSM）。

    ``tensor_names`` 是视图里的全名（``blk.<il>.xxx``）；marker 是去前缀后的
    后缀（``xxx``），这里统一剥掉 ``blk.<il>.`` 前缀再比对。
    """
    _blk = re.compile(r"^blk\.\d+\.")
    suffixes = {_blk.sub("", n) if n.startswith("blk.") else n for n in tensor_names}
    for marker, kind in _LAYER_KIND_MARKERS:
        if marker in suffixes:
            return kind
    if any(n.startswith("ssm_") for n in suffixes):
        return LayerKind.SSM
    if any(n.startswith("ple_") for n in suffixes):
        return LayerKind.PLE
    if any(n.startswith("attn_q") for n in suffixes):
        return LayerKind.ATTENTION
    raise SpecError("无法判定层型：层内既无 ssm_* 也无 ple_* / attn_q 张量")


def bind_layer(layer: int, view, env: _DimEnv,
               *, model_label: str = "") -> LayerSpec:
    """绑定单层：判定层型、收集槽位、逐张量查视图并校验维度顺序。

    缺必需张量抛 ``SpecMissingTensorError``（含层号 + 张量名）；
    维度顺序不符抛 ``SpecShapeError``（含期望 vs 实际）；
    层内有无法绑定的张量抛 ``SpecExtraTensorError``。
    """
    prefix = f"blk.{layer}."
    layer_tensors: Dict[str, object] = {}
    for t in view.tensors:
        if t.name.startswith(prefix):
            layer_tensors[t.name] = t

    kind = _layer_kind_for(list(layer_tensors.keys()))
    slots: Dict[str, Tuple[str, Tuple[str, ...], str]] = {}

    if kind == LayerKind.PLE:
        # PLE 层 = SSM 层槽位 + PLE 额外槽位
        for k, v in _LAYER_SLOTS[LayerKind.SSM].items():
            slots[k] = (v[0].replace("{il}", str(layer)), v[1], v[2])
        for k, v in _PLE_EXTRA.items():
            slots[k] = (v[0].replace("{il}", str(layer)), v[1], v[2])
    else:
        for k, v in _LAYER_SLOTS[kind].items():
            slots[k] = (v[0].replace("{il}", str(layer)), v[1], v[2])

    # MoE 张量（每层都有，qwen4exp.cpp:251-260）
    for k, v in _MOE_SLOTS.items():
        slots[k] = (v[0].replace("{il}", str(layer)), v[1], v[2])

    # 逐槽位查视图：缺则 SpecMissingTensorError；维度不符则 SpecShapeError。
    bound_names: set = set()
    for slot_key, (tensor_name, dims_template, _src) in slots.items():
        entry = layer_tensors.get(tensor_name)
        if entry is None:
            raise SpecMissingTensorError(layer, tensor_name, model_label)
        expected = _resolve_dims(dims_template, env, model_label, tensor_name)
        if not _shape_matches(entry.dims, expected, tensor_name):
            raise SpecShapeError(tensor_name, expected, entry.dims, model_label)
        bound_names.add(tensor_name)

    # 层内多余张量（不在必需集）：报 SpecExtraTensorError。
    extras = sorted(set(layer_tensors) - bound_names)
    if extras:
        raise SpecExtraTensorError(extras[0], layer, model_label)

    return LayerSpec(layer=layer, kind=kind, slots=slots)


def _build_model_spec_qwen4exp(view, *, label: str = "",
                               expect_layer_count: Optional[int] = None) -> ModelSpec:
    """从 ``gguf/`` 视图绑定出 qwen4exp 整模型 spec。

    参数：
        view                — ``ShardedGgufView`` 或 ``GgufView``。
        label               — 模型短标签（进错误信息）。
        expect_layer_count  — 期望层数（给定时与实际不符报 ``SpecLayerCountError``）。

    返回：
        ``ModelSpec``：全局张量 + 各层（层型 + 槽位）+ 逐张量 bindings
        （真张量名 -> TensorEntry）+ unbound（多余视图张量名）。

    失败方式（D04 专属验收）：
        - 缺必需张量  -> ``SpecMissingTensorError``（指明层号 + 张量名）
        - 误转置      -> ``SpecShapeError``（指明期望 vs 实际维度顺序）
        - 层数不符    -> ``SpecLayerCountError``
        - 层内多余张量 -> ``SpecExtraTensorError``（指明层号 + 张量名）
        - 全局多余张量 -> 不报错，列入 ``ModelSpec.unbound``，由调用方决定
          是否拒绝

    本函数只按 qwen4exp 的张量布局绑定；架构选择在 ``build_model_spec``
    （本模块唯一公开入口），qwen3 走 ``_build_model_spec_qwen3``。
    """
    label = label or getattr(view, "label", "") or "model"

    tensors: List = list(view.tensors)
    kv: Dict[str, object] = getattr(view, "kv", {}) or {}

    env = _build_dim_env(tensors, kv, label)

    # 全局张量（非 blk.*）
    global_slots: Dict[str, Tuple[str, Tuple[str, ...], str]] = {}
    bound: Dict[str, object] = {}
    for name, (dims_template, src) in _GLOBAL_TENSORS.items():
        entry = next((t for t in tensors if t.name == name), None)
        if entry is None:
            # per_layer_token_embd 仅 PLE 头存在时必需；缺失不算错。
            if name == "per_layer_token_embd.weight":
                continue
            raise SpecMissingTensorError(-1, name, label)
        expected = _resolve_dims(dims_template, env, label, name)
        if not _shape_matches(entry.dims, expected, name):
            raise SpecShapeError(name, expected, entry.dims, label)
        global_slots[name] = (name, dims_template, src)
        bound[name] = entry

    # 层数：blk.<i>. 里的层号集合
    layer_ids = sorted({
        int(t.name[4:].split(".", 1)[0])
        for t in tensors
        if t.name.startswith("blk.") and t.name[4].isdigit()
    })
    if expect_layer_count is not None and len(layer_ids) != expect_layer_count:
        raise SpecLayerCountError(expect_layer_count, len(layer_ids), label)

    # 逐层绑定
    layers: List[LayerSpec] = []
    for il in layer_ids:
        ls = bind_layer(il, view, env, model_label=label)
        layers.append(ls)
        for (tensor_name, _, _) in ls.slots.values():
            entry = next((t for t in tensors if t.name == tensor_name), None)
            if entry is not None:
                bound[tensor_name] = entry

    # 多余视图张量（不在全局集、也不在任何层槽位里）
    all_slot_names = set(global_slots) | {
        name for ls in layers for (name, _, _) in ls.slots.values()
    }
    unbound = sorted(t.name for t in tensors if t.name not in all_slot_names)

    return ModelSpec(
        label=label,
        layer_count=len(layer_ids),
        global_slots=global_slots,
        layers=layers,
        bindings=bound,
        unbound=unbound,
    )


# ---------------------------------------------------------------------------
# qwen3 路径（D-qwen3-spec.01）：结构仿 _build_model_spec_qwen4exp，
# 槽位/维度按 _QWEN3_* 表与 _build_dim_env_qwen3，异常类与返回结构共用。


def _bind_qwen3_layer(layer: int, view, env: _DimEnv,
                      *, model_label: str = "") -> LayerSpec:
    """绑定 qwen3 的一个层：11 个必需槽位，层型一律 ``LayerKind.ATTENTION``。

    qwen3 是稠密 transformer：槽位按 ``_QWEN3_LAYER_TENSORS`` 取（不走
    qwen4exp 的 _LAYER_SLOTS / MoE / 层型判定）。层内出现表外张量（含
    QKV bias）报 ``SpecExtraTensorError``。
    """
    prefix = f"blk.{layer}."
    layer_tensors = {t.name: t for t in view.tensors if t.name.startswith(prefix)}
    slots: Dict[str, Tuple[str, Tuple[str, ...], str]] = {
        key: (tpl.replace("{il}", str(layer)), dims, src)
        for key, (tpl, dims, src) in _QWEN3_LAYER_TENSORS.items()
    }
    bound_names = set()
    for tensor_name, dims_template, _src in slots.values():
        entry = layer_tensors.get(tensor_name)
        if entry is None:
            raise SpecMissingTensorError(layer, tensor_name, model_label)
        expected = _resolve_dims(dims_template, env, model_label, tensor_name)
        if not _shape_matches(entry.dims, expected, tensor_name):
            raise SpecShapeError(tensor_name, expected, entry.dims, model_label)
        bound_names.add(tensor_name)
    extras = sorted(set(layer_tensors) - bound_names)
    if extras:
        raise SpecExtraTensorError(extras[0], layer, model_label)
    return LayerSpec(layer=layer, kind=LayerKind.ATTENTION, slots=slots)


def _view_kv(view) -> Dict[str, object]:
    """读模型头 KV。

    ``ShardedGgufView``（``build_sharded_view`` 的返回值）的 KV 在首分片
    ``views[0].kv`` 上，顶层没有 ``.kv``；单文件视图（含测试替身）直接
    在 ``view.kv``。按架构选 spec 必须两处都能读，否则拿不到
    ``general.architecture``。
    """
    views = getattr(view, "views", None)
    if views:
        return getattr(views[0], "kv", {}) or {}
    return getattr(view, "kv", {}) or {}


def _build_model_spec_qwen3(view, *, label: str = "",
                            expect_layer_count: Optional[int] = None) -> ModelSpec:
    """从 ``gguf/`` 视图绑定出 qwen3 整模型 spec（D-qwen3-spec.01）。

    参数与返回结构同 ``_build_model_spec_qwen4exp``。差异点：
    - 槽位按 ``_QWEN3_GLOBAL_TENSORS`` / ``_QWEN3_GLOBAL_OPTIONAL`` /
      ``_QWEN3_LAYER_TENSORS`` 取；层型一律 ``LayerKind.ATTENTION``
      （qwen3 无 MoE、无 hyper connection、无 SSM/indexer）。
    - 全局必需 ``token_embd.weight`` / ``output_norm.weight``；可选
      ``output.weight``（存在就绑定校验，缺失不算错——MNN-Pocket-0.3B
      这类文件里没有它）。
    - 维度只从头部 KV 推（``_build_dim_env_qwen3``），n_vocab 从
      ``token_embd.weight`` 第二维反推，不写死数字；KV 缺键走
      ``_resolve_dims`` 的未知符号 SpecError，不新造错误类。

    失败方式：缺必需张量 ``SpecMissingTensorError``；误转置
    ``SpecShapeError``；层数不符 ``SpecLayerCountError``；层内多余张量
    ``SpecExtraTensorError``；全局多余张量列入 ``ModelSpec.unbound``。
    """
    label = label or getattr(view, "label", "") or "model"

    tensors: List = list(view.tensors)
    kv: Dict[str, object] = _view_kv(view)

    env = _build_dim_env_qwen3(tensors, kv, label)

    # 全局张量（非 blk.*）：必需 2 个 + 可选 1 个
    global_slots: Dict[str, Tuple[str, Tuple[str, ...], str]] = {}
    bound: Dict[str, object] = {}
    for name, (dims_template, src) in (
        list(_QWEN3_GLOBAL_TENSORS.items()) + list(_QWEN3_GLOBAL_OPTIONAL.items())
    ):
        entry = next((t for t in tensors if t.name == name), None)
        if entry is None:
            # output.weight 仅可选；缺失不算错。
            if name in _QWEN3_GLOBAL_OPTIONAL:
                continue
            raise SpecMissingTensorError(-1, name, label)
        expected = _resolve_dims(dims_template, env, label, name)
        if not _shape_matches(entry.dims, expected, name):
            raise SpecShapeError(name, expected, entry.dims, label)
        global_slots[name] = (name, dims_template, src)
        bound[name] = entry

    # 层数：blk.<i>. 里的层号集合（与 qwen4exp 路径同一写法）
    layer_ids = sorted({
        int(t.name[4:].split(".", 1)[0])
        for t in tensors
        if t.name.startswith("blk.") and t.name[4].isdigit()
    })
    if expect_layer_count is not None and len(layer_ids) != expect_layer_count:
        raise SpecLayerCountError(expect_layer_count, len(layer_ids), label)

    # 逐层绑定
    layers: List[LayerSpec] = []
    for il in layer_ids:
        ls = _bind_qwen3_layer(il, view, env, model_label=label)
        layers.append(ls)
        for (tensor_name, _, _) in ls.slots.values():
            entry = next((t for t in tensors if t.name == tensor_name), None)
            if entry is not None:
                bound[tensor_name] = entry

    # 多余视图张量（不在全局集、也不在任何层槽位里）
    all_slot_names = set(global_slots) | {
        name for ls in layers for (name, _, _) in ls.slots.values()
    }
    unbound = sorted(t.name for t in tensors if t.name not in all_slot_names)

    return ModelSpec(
        label=label,
        layer_count=len(layer_ids),
        global_slots=global_slots,
        layers=layers,
        bindings=bound,
        unbound=unbound,
    )


def build_model_spec(view, *, label: str = "",
                     expect_layer_count: Optional[int] = None) -> ModelSpec:
    """按模型头 ``general.architecture`` 选择 spec 实现（本模块公开入口）。

    读 ``general.architecture``：
    - ``"qwen4exp"`` -> ``_build_model_spec_qwen4exp``（MoE/HC/indexer
      全量布局，行为与 D04 合入版一致）；
    - ``"qwen3"`` -> ``_build_model_spec_qwen3``（稠密 11 槽位布局）；
    - 键缺失、或值不在 ``SUPPORTED_ARCHITECTURES`` 里 ->
      ``SpecArchitectureError``，不猜字段硬绑。
    ``label`` / ``expect_layer_count`` 语义与 D04 合入版一致。
    """
    label = label or getattr(view, "label", "") or "model"
    kv: Dict[str, object] = _view_kv(view)
    arch = kv.get("general.architecture")
    if arch not in SUPPORTED_ARCHITECTURES:
        raise SpecArchitectureError(arch, SUPPORTED_ARCHITECTURES, model_label=label)
    if arch == "qwen4exp":
        return _build_model_spec_qwen4exp(
            view, label=label, expect_layer_count=expect_layer_count)
    return _build_model_spec_qwen3(
        view, label=label, expect_layer_count=expect_layer_count)


def build_mtp_spec(view, *, label: str = "mtp") -> ModelSpec:
    """绑定 MTP sidecar 的单个 nextn 预测层（blk.<il>.nextn.*）。

    MTP 是独立文件，主循环不加载它（qwen4exp.cpp:150 只 for il<n_layer）。
    这里把 blk.<il>.nextn.* 所在层当成一层来绑定，必需集与维度期望见
    ``_MTP_LAYER_TENSORS``。全局张量（token_embd / output）可选。
    """
    label = label or getattr(view, "label", "") or "mtp"
    tensors: List = list(view.tensors)
    kv: Dict[str, object] = getattr(view, "kv", {}) or {}
    env = _build_dim_env(tensors, kv, label)

    # MTP 层号：从 blk.<i>.nextn.* 解析（真文件是 40）
    mtp_layer_ids = sorted({
        int(t.name[4:].split(".", 1)[0])
        for t in tensors
        if t.name.startswith("blk.") and ".nextn." in t.name
    })
    if not mtp_layer_ids:
        raise SpecMissingTensorError(-1, "blk.<il>.nextn.*", label)
    il = mtp_layer_ids[-1]

    prefix = f"blk.{il}."
    by_name = {t.name: t for t in tensors}
    bound: Dict[str, object] = {}
    slots: Dict[str, Tuple[str, Tuple[str, ...], str]] = {}

    for tpl, (dims_template, src, slot_key) in _MTP_LAYER_TENSORS.items():
        tensor_name = tpl.replace("{il}", str(il))
        entry = by_name.get(tensor_name)
        if entry is None:
            raise SpecMissingTensorError(il, tensor_name, label)
        expected = _resolve_dims(dims_template, env, label, tensor_name)
        if not _shape_matches(entry.dims, expected, tensor_name):
            raise SpecShapeError(tensor_name, expected, entry.dims, label)
        slots[slot_key] = (tensor_name, dims_template, src)
        bound[tensor_name] = entry

    # MTP 全局：token_embd / output（与主模型共享，可缺；真文件都在）
    for gname in ("token_embd.weight", "output.weight"):
        entry = by_name.get(gname)
        if entry is None:
            continue
        tpl, src = _GLOBAL_TENSORS[gname]
        expected = _resolve_dims(tpl, env, label, gname)
        if not _shape_matches(entry.dims, expected, gname):
            raise SpecShapeError(gname, expected, entry.dims, label)
        bound[gname] = entry

    ls = LayerSpec(layer=il, kind=LayerKind.ATTENTION, slots=slots)
    # unbound：视图里既不在 MTP 层槽位、也不是 MTP 全局张量的
    unbound = sorted(
        t.name for t in tensors
        if t.name not in bound
        and not t.name.startswith(prefix)
        and t.name not in ("token_embd.weight", "output.weight")
    )
    return ModelSpec(
        label=label,
        layer_count=1,
        global_slots={},
        layers=[ls],
        bindings=bound,
        unbound=unbound,
    )
