#!/usr/bin/env python3
"""F06-pre：qwen3 小模型逐层参照期望生成器（卡 F06-pre.expectations.01）。

依据设计 ``docs/engine/design/F-engine.md``（v2.3，md5 ``73edccaf4a5a01973a295e08990e5492``，
§7.2 / §7.3 / §8.1 / §8.3 / §11.1 / §14）：F06.01/02/03 需要「逐层中间张量」与「最终 logits」两样期望，
本卡用 Python CPU 参照自产逐层期望，并用 llama-debug 1.1.1（已实测支持 qwen3）
产最终 logits 作为端到端 oracle。

产物（默认写到 ``tests/engine/fixtures/f06_expectations/``）：

- ``case_<name>.json`` + ``case_<name>.bin``：两个固定输入的逐层选定中间张量
  （CPU 参照，float32 小端二进制，按 json 里的偏移切片）。
- ``case_<name>_llama_logits.bin``：llama-debug ``--save-logits`` 产出的末位置
  logits（65536 × float32，oracle）。
- ``greedy_128.json``：128 步贪心参照（prompt ids + 128 个 token ids + 每步
  argmax 值 + llama.cpp 贪心文本）。
- ``MANIFEST.json``：每项的 shape / dtype / 字节数 / 生成命令 / 容差。

**算法口径**（llama.cpp qwen3 语义，与 llama-debug 图节点逐个对齐）：

1. ``embd`` = ``GET_ROWS(token_embd.weight, ids)``（Q4_1 解量化）。
2. 每层：``attn_norm`` = ``MUL(rms_norm(h, eps), blk.N.attn_norm.weight)``
   （**权重直接乘存储值，不折叠 1+delta**）。依据三条：
   ① llama-debug 打印的图节点就是 ``MUL(norm-N, blk.N.attn_norm.weight)``，没有加 1 这一步；
   ② 实测存储值本身像绝对 gamma——``output_norm.weight`` 均值 5.9（范围 1.94~10.9）、
      ``attn_q_norm`` / ``attn_k_norm`` 均值 1.7 且含负值，只有 ``attn_norm`` / ``ffn_norm``
      的量级偏小（约 0.02 / 0.30），是各层自己的缩放，不是统一的 delta 约定；
   ③ 本参照的 ``attn_norm-0`` 与 llama-debug 打印的同名张量 **sum 完全一致**
      （0.434780 对 0.434780）。若折叠 1+delta，这一项会差约 50 倍。
3. ``q/k/v`` = ``MUL_MAT(blk.N.attn_{q,k,v}.weight, attn_norm)``（Q4_1 解量化后
   f64 点积；GGUF 维度 ne0 是收缩维，故权重按行取、行内元素连续）。
4. ``q_norm`` / ``k_norm`` = 逐头 RMSNorm（每头 64 维，权重 ``attn_{q,k}_norm``
   是 [64]、所有头共用同一组）+ 乘权重；**在 rope 之前**。
5. ``rope``：NEOX 全 64 维（半分对 ``(j, j+32)``），``freq_base=1e6``（小模型
   KV 实测值；``gguf/scalar/rope.py`` 的默认 1e7 不适用），位置为序列内绝对
   位置 0..T-1；只作用于 Q 与 K。
6. 因果注意力：GQA（14 个 Q 头 / 2 个 KV 头，Q 头 h 取 KV 头 ``h // 7``），
   ``scale = 1/sqrt(64) = 0.125``（模型无 ``attention.scale`` KV），softmax 后
   加权求和 V。
7. ``attn_output`` = ``MUL_MAT(blk.N.attn_output.weight, concat(各头输出))``，
   残差相加。
8. ``ffn_norm`` = ``MUL(rms_norm(h, eps), blk.N.ffn_norm.weight)``；
   ``gate/up`` = ``MUL_MAT(blk.N.ffn_{gate,up}.weight, ffn_norm)``；
   ``swiglu`` = ``silu(gate) * up``；``ffn_out`` = ``MUL_MAT(blk.N.ffn_down.weight,
   swiglu)``；残差相加。
9. 末层后：``result_norm`` = ``MUL(rms_norm(h, eps), output_norm.weight)``；
   ``result_output`` = ``MUL_MAT(token_embd.weight, result_norm)``（tied 输出头）。

**与 ``gguf/scalar/`` 的关系**：标量算子（rmsnorm / rope / softmax / silu /
swiglu / matmul）的语义以仓库 ``gguf/scalar/*`` 为准；本脚本用 numpy 向量化
实现同一公式，并在 ``--verify`` 里对同一份输入做一次「numpy 向量化 vs
``gguf.scalar.*`` 纯 Python」的逐元素交叉核对（相对误差阈 1e-12）。

**为什么用 numpy（偏离卡面「只用标准库 + 现有 gguf/tokenizer 包」）**：小模型
权重共 3.03 亿个元素（197 个 Q4_1 张量 + token_embd），纯 Python 解量化 + 点积
需要数小时且内存不可承受；128 步贪心更是不可能。numpy 只出现在本脚本内，
仓库其它代码不依赖它（仓库既有测试也只在测试里可选 import numpy）。

**确定性**：同一台机器重复运行产出的字节完全一致（无随机数、无 hash 序依赖）；
``--verify`` 会重算并与已落盘文件逐字节比对。

用法::

    python tests/engine/fixtures/gen_f06_expectations.py --model <模型路径> \
        --out-dir tests/engine/fixtures/f06_expectations [--verify] \
        [--llama-debug /opt/homebrew/bin/llama-debug]

退出码：0 正常；2 用法错误；3 生成或核对失败（有问题时打印问题清单）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from gguf.lookup.embd import tensor_data_base  # noqa: E402
from gguf.view import GgufView, build_sharded_view  # noqa: E402
from tokenizer.vocab import Vocab  # noqa: E402

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 3

# 默认模型（小模型）与默认输出目录。
DEFAULT_MODEL = "/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/MNN-Pocket-0.3B-Instruct-Q4_1.gguf"
DEFAULT_OUT_DIR = _REPO_ROOT / "tests" / "engine" / "fixtures" / "f06_expectations"

# 两个固定输入：短 prompt，且与 llama-debug 跑过的输入对齐。
CASE_A_TEXT = "hello"
CASE_B_TEXT = "The capital of France is"

# 128 步贪心的固定输入（设计 §8.3：固定英文序列，由 F06-pre 先定，F07 卡沿用）。
GREEDY_TEXT = "Once upon a time"

# 每个 case 最多存多少个位置的中间张量（体积上限 8 MB 的裁剪口径）。
MAX_STORED_POSITIONS = 8

# 交叉核对阈值：numpy 向量化 vs ``gguf.scalar.*`` 纯 Python 的最大相对误差。
CROSS_CHECK_RTOL = 1e-12

# 冻结容差（先分析后冻结，数字与依据见 MANIFEST.json 的 tolerances 段）。
# GPU（f32 累加）vs 本参照（f64 累加）：按 f32-vs-f64 实测量级冻结。
FROZEN_GPU_ATOL = 1e-4
FROZEN_GPU_RTOL = 1e-3
# CPU 参照 vs llama-debug：llama.cpp 的 Q4_1 点积把激活量化到 Q8_0，差距 ~1e-2
# 相对量级，这里只作宽松的一致性判据（argmax 另作硬判据）。
FROZEN_LOGITS_ATOL = 0.5
FROZEN_LOGITS_RTOL = 5e-2
FROZEN_TENSOR_ATOL = 0.5
FROZEN_TENSOR_RTOL = 5e-2


# --------------------------------------------------------------------------
# GGUF 读取
# --------------------------------------------------------------------------


def _dequant_q4_1(raw: bytes, n: int) -> np.ndarray:
    """Q4_1 解量化（numpy 向量化），口径与 ``gguf/types/q4_1.py`` 逐字一致。

    每块 32 元素 / 20 字节：fp16 ``d``、fp16 ``m``、16 字节 nibble；元素 0..15
    取低 nibble、16..31 取高 nibble；值 = ``nibble * d + m``。用 f64 承载（fp16
    的 d/m 精确表示成 f64），与仓库纯 Python 参照的取值逐位一致。
    """
    if n < 0:
        raise ValueError(f"Q4_1: 元素个数 n={n} 不能为负")
    n_blocks = (n + 31) // 32
    need = n_blocks * 20
    if len(raw) < need:
        raise ValueError(f"Q4_1: 字节不足——需要 {need} 字节，仅 {len(raw)} 字节")
    dtype = np.dtype([("d", "<f2"), ("m", "<f2"), ("qs", "u1", (16,))])
    blocks = np.frombuffer(raw[:need], dtype=dtype, count=n_blocks)
    d = blocks["d"].astype(np.float64)
    m = blocks["m"].astype(np.float64)
    qs = blocks["qs"].astype(np.uint8)
    lo = (qs & 0x0F).astype(np.float64)
    hi = (qs >> 4).astype(np.float64)
    vals = np.empty((n_blocks, 32), dtype=np.float64)
    vals[:, :16] = lo * d[:, None] + m[:, None]
    vals[:, 16:] = hi * d[:, None] + m[:, None]
    return vals.reshape(-1)[:n]


class ModelReader:
    """小模型只读访问：按张量名取 float64 数组（Q4_1 解量化 / F32 直读）。

    ``dtype`` 可选 ``np.float32``：用于「f32 累加 vs f64 累加」的差异度量
    （GPU 内核是 f32 累加，冻结容差时要用这个数字）。
    """

    def __init__(self, model_path: str, dtype=np.float64):
        self.path = Path(model_path)
        self.dtype = dtype
        if not self.path.is_file():
            raise FileNotFoundError(f"模型文件不存在：{self.path}")
        sharded = build_sharded_view([self.path], label="small")
        if len(sharded.views) != 1:
            raise ValueError(f"本卡只支持单文件模型，收到 {len(sharded.views)} 个分片")
        self.view: GgufView = sharded.views[0]
        self.base = tensor_data_base(self.view)
        self._cache: Dict[str, np.ndarray] = {}

        def kv_int(key: str, default: Optional[int] = None) -> int:
            value = self.view.kv_get(key, default)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"模型 KV {key} 不是整数：{value!r}")
            return value

        def kv_float(key: str) -> float:
            value = self.view.kv_get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"模型 KV {key} 不是数值：{value!r}")
            return float(value)

        arch = self.view.kv_get("general.architecture")
        if arch != "qwen3":
            raise ValueError(f"本卡只支持 qwen3 架构，收到 {arch!r}")
        self.arch = arch
        self.n_layer = kv_int("qwen3.block_count")
        self.n_embd = kv_int("qwen3.embedding_length")
        self.n_ff = kv_int("qwen3.feed_forward_length")
        self.n_head = kv_int("qwen3.attention.head_count")
        self.n_head_kv = kv_int("qwen3.attention.head_count_kv")
        self.head_dim = kv_int("qwen3.attention.key_length")
        self.eps = kv_float("qwen3.attention.layer_norm_rms_epsilon")
        self.freq_base = kv_float("qwen3.rope.freq_base")
        self.eos_id = kv_int("tokenizer.ggml.eos_token_id")
        self.padding_id = kv_int("tokenizer.ggml.padding_token_id", -1)
        self.context_length = kv_int("qwen3.context_length")
        token_embd = self.view.tensor("token_embd.weight")
        self.n_vocab = int(token_embd.dims[1])
        self.vocab = Vocab.from_view(self.view)

    # -- 张量读取 ----------------------------------------------------------

    def tensor(self, name: str) -> np.ndarray:
        """取张量的全部元素（float64，一维）。"""
        if name in self._cache:
            return self._cache[name]
        entry = self.view.tensor(name)
        if entry.nbytes is None:
            raise ValueError(f"张量 {name} 的字节数未知")
        raw = self.view.read_bytes(self.base + entry.offset, entry.nbytes)
        if entry.type == "F32":
            values = np.frombuffer(raw, dtype="<f4").astype(self.dtype)
        elif entry.type == "Q4_1":
            values = _dequant_q4_1(raw, entry.numel).astype(self.dtype)
        else:
            raise ValueError(f"张量 {name} 的类型 {entry.type} 不在本卡支持范围")
        self._cache[name] = values
        return values

    def matrix(self, name: str) -> np.ndarray:
        """取 2 维权重张量，按 ``[out, in]`` 返回（行 = 输出通道，行内连续）。"""
        entry = self.view.tensor(name)
        dims = [int(d) for d in entry.dims]
        if len(dims) != 2:
            raise ValueError(f"张量 {name} 的维度 {dims} 不是 2 维")
        values = self.tensor(name)
        return values.reshape(dims[1], dims[0])

    def vector(self, name: str) -> np.ndarray:
        entry = self.view.tensor(name)
        dims = [int(d) for d in entry.dims]
        if len(dims) != 1:
            raise ValueError(f"张量 {name} 的维度 {dims} 不是 1 维")
        return self.tensor(name)

    def embed(self, token_ids: Sequence[int]) -> np.ndarray:
        """``GET_ROWS(token_embd.weight, ids)``：取每个 token 的嵌入行。"""
        embd = self.matrix("token_embd.weight")  # [n_vocab, n_embd]
        return embd[np.asarray(token_ids, dtype=np.int64)]

    def close(self) -> None:
        self.view.close()


# --------------------------------------------------------------------------
# 标量算子（numpy 向量化；语义与 gguf.scalar.* 一致）
# --------------------------------------------------------------------------


def rmsnorm(x: np.ndarray, eps: float, weight: Optional[np.ndarray] = None) -> np.ndarray:
    """沿最后一轴做 RMSNorm：``y = x / sqrt(mean(x^2) + eps) [* w]``。"""
    mean = np.mean(x * x, axis=-1, keepdims=True)
    scale = 1.0 / np.sqrt(mean + eps)
    y = x * scale
    if weight is not None:
        y = y * weight
    return y


def rope_neox(x: np.ndarray, positions: np.ndarray, freq_base: float) -> np.ndarray:
    """NEOX 全维旋转（输入形状 ``[..., head_dim]``，位置为绝对位置）。

    半分对 ``(j, j + head_dim/2)``：``theta_j = pos * freq_base ** (-2j/head_dim)``；
    ``out[j] = x[j]*cos - x[j+half]*sin``；``out[j+half] = x[j]*sin + x[j+half]*cos``。
    """
    half = x.shape[-1] // 2
    j = np.arange(half, dtype=np.float64)
    theta = positions.astype(np.float64)[:, None] * np.power(freq_base, -2.0 * j / x.shape[-1])[None, :]
    cos = np.cos(theta)[:, None, :].astype(x.dtype)
    sin = np.sin(theta)[:, None, :].astype(x.dtype)
    x0 = x[..., :half]
    x1 = x[..., half:]
    out = np.empty_like(x)
    out[..., :half] = x0 * cos - x1 * sin
    out[..., half:] = x0 * sin + x1 * cos
    return out


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定 softmax（先减最大值）。"""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU：``x / (1 + exp(-x))``（与 gguf.scalar.activation.silu 同式）。"""
    with np.errstate(over="ignore"):
        return x / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------
# 参考前向
# --------------------------------------------------------------------------


class LayerCapture:
    """单层捕获的中间张量（按位置存，float64）。"""

    def __init__(self) -> None:
        self.attn_norm: List[np.ndarray] = []
        self.attn_q: List[np.ndarray] = []
        self.attn_k: List[np.ndarray] = []
        self.attn_v: List[np.ndarray] = []
        self.attn_ctx: List[np.ndarray] = []
        self.attn_out: List[np.ndarray] = []
        self.ffn_out: List[np.ndarray] = []


class Qwen3Reference:
    """qwen3 稠密模型的 CPU 参照前向（f64 累加，带 KV 缓存）。"""

    def __init__(self, reader: ModelReader):
        self.r = reader
        self.scale = 1.0 / math.sqrt(reader.head_dim)
        self.n_rep = reader.n_head // reader.n_head_kv
        # 每层的 K/V 缓存：[n_head_kv, T, head_dim]
        self._k_cache: List[np.ndarray] = []
        self._v_cache: List[np.ndarray] = []

    # -- 单层 --------------------------------------------------------------

    def _layer(self, layer: int, h: np.ndarray, positions: np.ndarray,
               capture: Optional[LayerCapture]) -> np.ndarray:
        r = self.r
        prefix = f"blk.{layer}"
        attn_norm = rmsnorm(h, r.eps, r.vector(f"{prefix}.attn_norm.weight"))
        if capture is not None:
            capture.attn_norm.append(attn_norm.copy())

        wq = r.matrix(f"{prefix}.attn_q.weight")     # [n_head*head_dim, n_embd]
        wk = r.matrix(f"{prefix}.attn_k.weight")     # [n_head_kv*head_dim, n_embd]
        wv = r.matrix(f"{prefix}.attn_v.weight")
        q = attn_norm @ wq.T
        k = attn_norm @ wk.T
        v = attn_norm @ wv.T
        if capture is not None:
            capture.attn_q.append(q.copy())
            capture.attn_k.append(k.copy())
            capture.attn_v.append(v.copy())

        # 逐头 RMSNorm（q/k 各 64 维，权重所有头共用）
        q = q.reshape(-1, r.n_head, r.head_dim)
        k = k.reshape(-1, r.n_head_kv, r.head_dim)
        q = rmsnorm(q, r.eps, r.vector(f"{prefix}.attn_q_norm.weight"))
        k = rmsnorm(k, r.eps, r.vector(f"{prefix}.attn_k_norm.weight"))

        # rope（只作用于 Q/K），位置是序列内绝对位置
        q = rope_neox(q, positions, r.freq_base)
        k = rope_neox(k, positions, r.freq_base)

        # KV 缓存：本次的 K/V 追加到历史
        if len(self._k_cache) <= layer:
            self._k_cache.append(np.zeros((r.n_head_kv, 0, r.head_dim), dtype=r.dtype))
            self._v_cache.append(np.zeros((r.n_head_kv, 0, r.head_dim), dtype=r.dtype))
        self._k_cache[layer] = np.concatenate([self._k_cache[layer], k.transpose(1, 0, 2)], axis=1)
        v_heads = v.reshape(-1, r.n_head_kv, r.head_dim)
        self._v_cache[layer] = np.concatenate([self._v_cache[layer], v_heads.transpose(1, 0, 2)], axis=1)
        k_all = self._k_cache[layer]
        v_all = self._v_cache[layer]

        # 因果注意力（GQA）
        t_cur = q.shape[0]
        t_hist = k_all.shape[1]
        ctx = np.empty((t_cur, r.n_head, r.head_dim), dtype=r.dtype)
        for head in range(r.n_head):
            kv_head = head // self.n_rep
            scores = q[:, head, :] @ k_all[kv_head, :t_hist, :].T  # [t_cur, t_hist]
            scores = scores * self.scale
            # 因果掩码：位置 p 只看 <= p 的历史
            hist_positions = np.arange(t_hist - t_cur, t_hist)
            mask = hist_positions[None, :] > positions[:, None]
            scores = np.where(mask, -np.inf, scores)
            probs = softmax(scores, axis=-1)
            ctx[:, head, :] = probs @ v_all[kv_head, :t_hist, :]

        ctx_flat = ctx.reshape(t_cur, r.n_head * r.head_dim)
        if capture is not None:
            capture.attn_ctx.append(ctx_flat.copy())
        attn_out = ctx_flat @ r.matrix(f"{prefix}.attn_output.weight").T
        if capture is not None:
            capture.attn_out.append(attn_out.copy())
        h = h + attn_out

        # FFN
        ffn_norm = rmsnorm(h, r.eps, r.vector(f"{prefix}.ffn_norm.weight"))
        gate = ffn_norm @ r.matrix(f"{prefix}.ffn_gate.weight").T
        up = ffn_norm @ r.matrix(f"{prefix}.ffn_up.weight").T
        act = silu(gate) * up
        ffn_out = act @ r.matrix(f"{prefix}.ffn_down.weight").T
        if capture is not None:
            capture.ffn_out.append(ffn_out.copy())
        return h + ffn_out

    # -- 整段前向 ----------------------------------------------------------

    def forward(self, token_ids: Sequence[int], capture_layers: bool = False,
                reset_cache: bool = True) -> Tuple[np.ndarray, Optional[List[LayerCapture]], np.ndarray]:
        """前向；返回 (末位置 logits, 每层捕获, 末位置 final norm)。

        ``token_ids`` 是本次新输入的 token（位置从缓存长度开始）。
        """
        r = self.r
        if reset_cache:
            self._k_cache = []
            self._v_cache = []
        offset = self._k_cache[0].shape[1] if self._k_cache else 0
        positions = np.arange(offset, offset + len(token_ids), dtype=np.int64)
        h = r.embed(token_ids)
        captures: Optional[List[LayerCapture]] = [] if capture_layers else None
        for layer in range(r.n_layer):
            cap = LayerCapture() if capture_layers else None
            h = self._layer(layer, h, positions, cap)
            if capture_layers:
                assert captures is not None
                captures.append(cap)
        final_norm = rmsnorm(h, r.eps, r.vector("output_norm.weight"))
        logits = final_norm @ r.matrix("token_embd.weight").T
        return logits, captures, final_norm

    def greedy(self, prompt_ids: Sequence[int], steps: int,
               capture_first: bool = False) -> Dict[str, object]:
        """贪心生成 ``steps`` 步：返回 token ids、每步 argmax 值与末位置 logits。"""
        self._k_cache = []
        self._v_cache = []
        ids = list(prompt_ids)
        logits, _, _ = self.forward(ids, capture_layers=capture_first, reset_cache=True)
        sampled: List[int] = []
        argmax_values: List[float] = []
        for _ in range(steps):
            row = logits[-1]
            best = int(np.argmax(row))  # 并列取最小 token id（numpy argmax 返回首个）
            sampled.append(best)
            argmax_values.append(float(row[best]))
            logits, _, _ = self.forward([best], reset_cache=False)
        return {
            "prompt_ids": list(prompt_ids),
            "sampled_ids": sampled,
            "argmax_values": argmax_values,
            "final_logits": logits[-1],
        }


# --------------------------------------------------------------------------
# 与 gguf.scalar.* 的交叉核对（numpy 向量化 vs 仓库纯 Python 参照）
# --------------------------------------------------------------------------


def cross_check(reader: ModelReader) -> List[str]:
    """对同一份输入比较 numpy 实现与 ``gguf.scalar.*``，返回问题清单。"""
    from gguf.scalar import activation as g_activation
    from gguf.scalar import matmul as g_matmul
    from gguf.scalar import rmsnorm as g_rmsnorm
    from gguf.scalar import rope as g_rope
    from gguf.scalar import softmax as g_softmax

    problems: List[str] = []
    rng = np.random.default_rng(20261222)
    x = rng.normal(size=896)

    # rmsnorm
    w = reader.vector("blk.0.attn_norm.weight")
    mine = rmsnorm(x, reader.eps, w)
    theirs = np.asarray(g_rmsnorm.rms_norm(list(x), reader.eps, list(w)))
    rel = float(np.max(np.abs(mine - theirs) / np.maximum(np.abs(theirs), 1e-300)))
    if rel > CROSS_CHECK_RTOL:
        problems.append(f"rmsnorm 相对误差 {rel:.3e} > {CROSS_CHECK_RTOL:.0e}")

    # rope（qwen3 走全 64 维 NEOX；sections=None 即 [n_pairs,0,0,0] 的退化约定）
    head = rng.normal(size=64)
    pos = 3.0
    mine = rope_neox(head[None, :], np.array([pos]), reader.freq_base)[0]
    theirs = np.asarray(g_rope.rope(list(head), pos, n_dims_rot=64,
                                    freq_base=reader.freq_base, sections=None))
    rel = float(np.max(np.abs(mine - theirs) / np.maximum(np.abs(theirs), 1e-300)))
    if rel > CROSS_CHECK_RTOL:
        problems.append(f"rope 相对误差 {rel:.3e} > {CROSS_CHECK_RTOL:.0e}")

    # softmax
    logits = rng.normal(size=17)
    mine = softmax(logits)
    theirs = np.asarray(g_softmax.softmax(list(logits)))
    rel = float(np.max(np.abs(mine - theirs) / np.maximum(np.abs(theirs), 1e-300)))
    if rel > CROSS_CHECK_RTOL:
        problems.append(f"softmax 相对误差 {rel:.3e} > {CROSS_CHECK_RTOL:.0e}")

    # silu / swiglu
    gate = rng.normal(size=33)
    up = rng.normal(size=33)
    mine = silu(gate) * up
    theirs = np.asarray(g_activation.swiglu(list(gate), list(up)))
    rel = float(np.max(np.abs(mine - theirs) / np.maximum(np.abs(theirs), 1e-300)))
    if rel > CROSS_CHECK_RTOL:
        problems.append(f"swiglu 相对误差 {rel:.3e} > {CROSS_CHECK_RTOL:.0e}")

    # matmul（取模型里真实的一行做点积）
    wq = reader.matrix("blk.0.attn_q.weight")
    x_in = rng.normal(size=896)
    mine = x_in @ wq[3]
    theirs = np.asarray(g_matmul.matmul([list(x_in)], [list(wq[3])]))[0][0]
    rel = float(abs(mine - theirs) / max(abs(theirs), 1e-300))
    if rel > CROSS_CHECK_RTOL:
        problems.append(f"matmul 相对误差 {rel:.3e} > {CROSS_CHECK_RTOL:.0e}")

    return problems


# --------------------------------------------------------------------------
# fixture 落盘
# --------------------------------------------------------------------------


def _f32_bytes(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array, dtype="<f4").tobytes()


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


class FixtureWriter:
    """把一个 case 的逐层张量写成一个二进制 blob + 一份 json 索引。"""

    def __init__(self) -> None:
        self.blobs: List[bytes] = []
        self.entries: List[dict] = []

    def add(self, name: str, array: np.ndarray, dtype: str = "float32") -> None:
        if dtype == "float32":
            data = _f32_bytes(array)
        elif dtype == "int32":
            data = np.ascontiguousarray(array, dtype="<i4").tobytes()
        else:
            raise ValueError(f"未知 dtype {dtype}")
        offset = sum(len(b) for b in self.blobs)
        self.blobs.append(data)
        self.entries.append({
            "name": name,
            "shape": list(array.shape),
            "dtype": dtype,
            "offset": offset,
            "bytes": len(data),
        })

    def payload(self) -> bytes:
        return b"".join(self.blobs)


def build_case(reader: ModelReader, ref: Qwen3Reference, name: str, text: str,
               positions_to_store: int) -> Tuple[dict, bytes, np.ndarray]:
    """跑一个 case，返回 (case json, blob bytes, 末位置 logits)。"""
    token_ids = reader.vocab.encode(text)
    logits, captures, final_norm = ref.forward(token_ids, capture_layers=True, reset_cache=True)
    n_stored = min(len(token_ids), positions_to_store)

    writer = FixtureWriter()
    for layer, cap in enumerate(captures):  # type: ignore[union-attr]
        for pos in range(n_stored):
            writer.add(f"layer{layer}.pos{pos}.attn_norm", cap.attn_norm[0][pos])
            writer.add(f"layer{layer}.pos{pos}.attn_q", cap.attn_q[0][pos])
            writer.add(f"layer{layer}.pos{pos}.attn_k", cap.attn_k[0][pos])
            writer.add(f"layer{layer}.pos{pos}.attn_v", cap.attn_v[0][pos])
            writer.add(f"layer{layer}.pos{pos}.attn_ctx", cap.attn_ctx[0][pos])
            writer.add(f"layer{layer}.pos{pos}.attn_out", cap.attn_out[0][pos])
            writer.add(f"layer{layer}.pos{pos}.ffn_out", cap.ffn_out[0][pos])
    writer.add("final_norm", final_norm[-1])
    writer.add("logits", logits[-1])

    case = {
        "name": name,
        "prompt_text": text,
        "prompt_ids": list(token_ids),
        "n_prompt_tokens": len(token_ids),
        "stored_positions": n_stored,
        "model": {
            "architecture": reader.arch,
            "block_count": reader.n_layer,
            "embedding_length": reader.n_embd,
            "feed_forward_length": reader.n_ff,
            "head_count": reader.n_head,
            "head_count_kv": reader.n_head_kv,
            "head_dim": reader.head_dim,
            "rms_eps": reader.eps,
            "rope_freq_base": reader.freq_base,
            "eos_token_id": reader.eos_id,
            "padding_token_id": reader.padding_id,
            "vocab_size": reader.n_vocab,
            "attention_scale": ref.scale,
        },
        "tensors": writer.entries,
    }
    return case, writer.payload(), logits[-1]


# --------------------------------------------------------------------------
# oracle（llama-debug）与对照
# --------------------------------------------------------------------------


def run_llama_debug(llama_debug: str, model: str, text: str, out_dir: Path,
                    expected_bytes: int) -> Path:
    """跑 llama-debug 导出末位置 logits，返回产出的 .bin 路径。

    ``out_dir`` 是**专用临时目录**（不能是 fixture 目录，否则会和已落盘的
    ``case_*.bin`` 混在一起）。llama-debug 会同时产出 ``*.bin``（logits）与
    ``*-tokens.bin``（prompt token ids，4 字节），按**字节数**挑 logits 文件，
    不靠文件名猜。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.bin"):
        stale.unlink()
    cmd = [
        llama_debug, "-m", model, "-p", text, "-n", "1", "-ngl", "0", "-t", "4",
        "--no-warmup", "-s", "1234", "--save-logits", "--logits-output-dir", str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-debug 退出码 {proc.returncode}：{proc.stderr[-800:]}")
    candidates = [p for p in sorted(out_dir.glob("*.bin"))
                  if p.stat().st_size == expected_bytes]
    if not candidates:
        sizes = {p.name: p.stat().st_size for p in sorted(out_dir.glob("*.bin"))}
        raise RuntimeError(f"llama-debug 没有产出 {expected_bytes} 字节的 logits 文件"
                           f"（实际产物 {sizes}）")
    return candidates[0]


def run_llama_completion(llama_completion: str, model: str, text: str, steps: int) -> str:
    """跑 llama-completion（原始补全、贪心），返回生成的文本。"""
    cmd = [
        llama_completion, "-m", model, "-p", text, "-n", str(steps), "-ngl", "0",
        "-t", "4", "--no-warmup", "-s", "1234", "--temp", "0", "-no-cnv",
        "--ignore-eos", "--no-display-prompt",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-completion 退出码 {proc.returncode}：{proc.stderr[-800:]}")
    return proc.stdout


def compare_logits(mine: np.ndarray, oracle: np.ndarray) -> Dict[str, object]:
    """CPU 参照 logits 与 oracle logits 的差异统计。"""
    diff = np.abs(mine - oracle)
    denom = np.maximum(np.abs(oracle), 1e-12)
    return {
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "max_rel": float((diff / denom).max()),
        "argmax_cpu": int(np.argmax(mine)),
        "argmax_oracle": int(np.argmax(oracle)),
        "argmax_equal": bool(int(np.argmax(mine)) == int(np.argmax(oracle))),
        "cosine": float(mine @ oracle / (np.linalg.norm(mine) * np.linalg.norm(oracle))),
    }


def within_tolerance(mine: np.ndarray, oracle: np.ndarray,
                      atol: float, rtol: float) -> bool:
    return bool(np.all(np.abs(mine - oracle) <= atol + rtol * np.abs(oracle)))


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
                    encoding="utf-8")


def _model_manifest(reader: ModelReader) -> dict:
    return {
        "architecture": reader.arch,
        "block_count": reader.n_layer,
        "embedding_length": reader.n_embd,
        "feed_forward_length": reader.n_ff,
        "head_count": reader.n_head,
        "head_count_kv": reader.n_head_kv,
        "head_dim": reader.head_dim,
        "rms_eps": reader.eps,
        "rope_freq_base": reader.freq_base,
        "eos_token_id": reader.eos_id,
        "padding_token_id": reader.padding_id,
        "vocab_size": reader.n_vocab,
    }


def generate(args: argparse.Namespace) -> int:
    """生成全部期望数据并落盘。"""
    out_dir: Path = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = ModelReader(args.model)
    problems: List[str] = list(cross_check(reader))
    ref = Qwen3Reference(reader)

    manifest: dict = {
        "schema": "f06_expectations/1",
        "generator": "tests/engine/fixtures/gen_f06_expectations.py",
        "design": ("docs/engine/design/F-engine.md v2.3"
                   "（md5 73edccaf4a5a01973a295e08990e5492；§7.2 / §7.3 / §8.3 / §14）"),
        "norm_weight_convention": {
            "rule": "归一化权重直接乘存储值，不折叠 1+delta",
            "evidence": [
                "llama-debug 的图节点是 MUL(norm-N, blk.N.attn_norm.weight)，没有加 1 这一步",
                ("实测存储值像绝对 gamma：output_norm.weight 均值 5.9（1.94~10.9）、"
                 "attn_q_norm / attn_k_norm 均值 1.7 且含负值"),
                "本参照 attn_norm-0 的 sum 与 llama-debug 打印值一致（0.434780 对 0.434780）",
            ],
        },
        "generator_dependencies": {
            "generator_script": {
                "numpy": ("必需：小模型权重 3.03 亿元素 + 128 步贪心，纯 Python 解量化与点积"
                          "不可承受；numpy 只用于生成器内部的 f32/f64 向量化计算"),
                "repo_packages": ["gguf.view", "gguf.lookup.embd", "tokenizer.vocab"],
                "stdlib_only_otherwise": True,
            },
            "reading_fixtures": {
                "numpy": "不需要",
                "needs": "标准库 + pytest（tests/engine/test_f06_expectations.py 只读产物）",
            },
            "note": "不重新生成期望数据时（例如只跑 --verify 或只跑 pytest）无需 numpy",
        },
        "verify_scope": {
            "covers": [
                "重算 CPU 参照并与已落盘 .bin 逐字节比对（哈希/长度/结构）",
                "CPU 参照 logits 与 llama-debug oracle 的数值交叉核对（argmax 相等 + 冻结容差）",
                "greedy_128.json 的 128 步 token 序列重算比对",
            ],
            "not_covered": [
                "f32 累加 vs f64 累加的交叉核对（生成时做一次，结果记在 f32_vs_f64 段）",
            ],
        },
        "model_path": str(args.model),
        "model": _model_manifest(reader),
        "tolerances": {
            "gpu_vs_cpu_reference": {
                "atol": FROZEN_GPU_ATOL,
                "rtol": FROZEN_GPU_RTOL,
                "note": ("GPU（f32 累加）对本参照（f64 累加）的判据；量级依据是本卡的 "
                         "f32-vs-f64 实测（见 f32_vs_f64 段）"),
            },
            "llama_debug": {
                "atol": FROZEN_LOGITS_ATOL,
                "rtol": FROZEN_LOGITS_RTOL,
                "note": ("CPU 参照与 llama-debug 的判据。差距来源：llama.cpp 的 Q4_1 点积把"
                         "激活量化到 Q8_0（ggml vec_dot_type），每次矩阵乘带 ~1e-3 相对误差，"
                         "逐层放大后到 ~1e-2；因此本项容差只用于「同一实现族的一致性」，"
                         "不能用来判 GPU 内核的精度——GPU 内核应与本参照比（见 gpu_vs_cpu_reference）"),
            },
        },
        "cases": [],
    }

    case_logits: Dict[str, np.ndarray] = {}
    for name, text in [("hello", CASE_A_TEXT), ("capital", CASE_B_TEXT)]:
        case, payload, logits = build_case(reader, ref, name, text, MAX_STORED_POSITIONS)
        case_logits[name] = logits
        case_path = out_dir / f"case_{name}.json"
        blob_path = out_dir / f"case_{name}.bin"
        case_path.write_text(json.dumps(case, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
        blob_path.write_bytes(payload)

        oracle_path = out_dir / f"case_{name}_llama_logits.bin"
        if args.llama_debug:
            tmp_dir = Path(tempfile.mkdtemp(prefix="f06-oracle-"))
            try:
                produced = run_llama_debug(args.llama_debug, args.model, text,
                                           tmp_dir, reader.n_vocab * 4)
                produced.replace(oracle_path)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        entry = {
            "name": f"case_{name}",
            "description": "逐层中间张量（CPU 参照，float32）+ 末位置 logits",
            "prompt_text": text,
            "json": case_path.name,
            "binary": blob_path.name,
            "tensors": len(case["tensors"]),
            "bytes": blob_path.stat().st_size,
            "md5": _md5(blob_path),
            "command": ("python tests/engine/fixtures/gen_f06_expectations.py "
                        f"--model {args.model} --out-dir <OUT_DIR>"),
        }
        if oracle_path.is_file():
            oracle = np.frombuffer(oracle_path.read_bytes(), dtype="<f4").astype(np.float64)
            stats = compare_logits(logits, oracle)
            entry["oracle"] = {
                "file": oracle_path.name,
                "bytes": oracle_path.stat().st_size,
                "md5": _md5(oracle_path),
                "command": (f"llama-debug -m {args.model} -p '{text}' -n 1 -ngl 0 -t 4 "
                            f"--no-warmup -s 1234 --save-logits --logits-output-dir <dir>"),
                "comparison_cpu_vs_oracle": stats,
            }
            if not stats["argmax_equal"]:
                problems.append(f"{name}: argmax 不一致 {stats['argmax_cpu']} vs {stats['argmax_oracle']}")
            if not within_tolerance(logits, oracle, FROZEN_LOGITS_ATOL, FROZEN_LOGITS_RTOL):
                problems.append(f"{name}: logits 超出冻结容差 "
                                f"(atol={FROZEN_LOGITS_ATOL}, rtol={FROZEN_LOGITS_RTOL})")
            print(f"[{name}] CPU vs llama-debug: {json.dumps(stats, ensure_ascii=False)}")
        manifest["cases"].append(entry)

    # 128 步贪心参照
    greedy_ids = reader.vocab.encode(GREEDY_TEXT)
    greedy = ref.greedy(greedy_ids, args.steps)
    cpu_text = reader.vocab.decode(greedy["sampled_ids"])
    llama_info: dict = {"text": None, "text_equal": None, "token_equal": None}
    if args.llama_completion:
        llama_text = run_llama_completion(args.llama_completion, args.model, GREEDY_TEXT,
                                          args.steps)
        # llama-completion 在生成文本后固定追加换行，比较时去掉首尾空白。
        llama_stripped = llama_text.strip()
        llama_ids = reader.vocab.encode(llama_stripped)
        llama_info = {
            "text": llama_text,
            "text_stripped": llama_stripped,
            "text_equal": llama_stripped == cpu_text.strip(),
            "token_ids_from_text": llama_ids,
            "token_equal": list(llama_ids) == list(greedy["sampled_ids"]),
            "command": (f"llama-completion -m {args.model} -p '{GREEDY_TEXT}' -n {args.steps} "
                        f"-ngl 0 -t 4 --no-warmup -s 1234 --temp 0 -no-cnv --ignore-eos "
                        f"--no-display-prompt"),
        }
        if not llama_info["text_equal"]:
            problems.append("128 步贪心：CPU 参照解码文本与 llama-completion 输出不一致")
        if not llama_info["token_equal"]:
            problems.append("128 步贪心：CPU 参照 token 序列与 llama-completion 文本反分词结果不一致")
    greedy_doc = {
        "prompt_text": GREEDY_TEXT,
        "prompt_ids": list(greedy["prompt_ids"]),
        "steps": args.steps,
        "sampled_ids": greedy["sampled_ids"],
        "argmax_values": greedy["argmax_values"],
        "cpu_decoded_text": cpu_text,
        "llama_cpp": llama_info,
        "eos_policy": ("本参照遇 EOS（65512）不停，固定生成 128 步；llama.cpp 侧默认遇 EOS 会停，"
                       "所以对拍用的 llama-completion 调用需要 --ignore-eos 才同样跑满 128 步"),
        "note": ("逐 token 精确比较（贪心确定性，无容差）。llama_cpp.token_ids_from_text 是把 "
                 "llama.cpp 1.1.1 贪心生成的原文（llama_cpp.text）用仓库 tokenizer 反分词得到的 "
                 "token id——不是读 llama 的 id 文件；英文文本的反分词在本例上是幂等的，"
                 "因此等价于逐 token 对拍"),
    }
    greedy_path = out_dir / "greedy_128.json"
    greedy_path.write_text(json.dumps(greedy_doc, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    manifest["greedy"] = {
        "file": greedy_path.name,
        "bytes": greedy_path.stat().st_size,
        "md5": _md5(greedy_path),
        "steps": args.steps,
        "llama_cpp_text_equal": llama_info.get("text_equal"),
        "llama_cpp_token_equal": llama_info.get("token_equal"),
        "eos_policy": ("本参照遇 EOS（65512）不停，固定生成 128 步；llama.cpp 侧默认遇 EOS 会停，"
                       "对拍时需加 --ignore-eos 才同样跑满 128 步"),
        "token_comparison_method": ("把 llama.cpp 生成的原文用仓库 tokenizer 反分词得到 token id 再逐"
                                    "token 比较（不是读 llama 的 id 文件；英文文本反分词幂等）"),
    }

    # f32 累加 vs f64 累加：GPU 内核是 f32 累加，冻结「GPU vs CPU 参照」容差时
    # 用这个数字（llama.cpp 的差距另有来源，见 MANIFEST 的说明字段）。
    reader32 = ModelReader(args.model, dtype=np.float32)
    ref32 = Qwen3Reference(reader32)
    ids32 = reader32.vocab.encode(CASE_A_TEXT)
    logits32, _, _ = ref32.forward(ids32, capture_layers=False, reset_cache=True)
    stats32 = compare_logits(logits32[-1].astype(np.float64), case_logits["hello"])
    manifest["f32_vs_f64"] = {
        "case": "hello",
        "comparison": stats32,
        "note": ("同一套算法、同一份权重，只改累加精度（f32 vs f64）。GPU 内核按 f32 累加，"
                 "因此「GPU vs 本参照」的容差应按这个量级冻结；与 llama-debug 的差距另有来源"
                 "（llama.cpp 的 Q4_1 点积把激活量化到 Q8_0，见 tolerances.llama_debug 说明）"),
    }
    print(f"[f32 vs f64] {json.dumps(stats32, ensure_ascii=False)}")
    reader32.close()

    manifest_path = out_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    reader.close()

    print(f"已写出 {out_dir}")
    for item in manifest["cases"]:
        print(f"  {item['binary']}  {item['bytes']} 字节  md5={item['md5']}")
    print(f"  greedy_128.json  {greedy_path.stat().st_size} 字节")
    if problems:
        print(f"发现 {len(problems)} 个问题：")
        for item in problems:
            print(f"  - {item}")
        return EXIT_FAILED
    print("生成完成：0 problem")
    return EXIT_OK


def verify(args: argparse.Namespace) -> int:
    """重算参照并与已落盘文件核对；打印问题清单。"""
    out_dir = Path(args.out_dir)
    reader = ModelReader(args.model)
    problems: List[str] = list(cross_check(reader))
    ref = Qwen3Reference(reader)
    for name, text in [("hello", CASE_A_TEXT), ("capital", CASE_B_TEXT)]:
        case, payload, logits = build_case(reader, ref, name, text, MAX_STORED_POSITIONS)
        blob_path = out_dir / f"case_{name}.bin"
        if not blob_path.is_file():
            problems.append(f"缺少 {blob_path}")
            continue
        old = blob_path.read_bytes()
        if old != payload:
            problems.append(f"{blob_path.name} 与重算结果不一致"
                            f"（{len(old)} vs {len(payload)} 字节）")
        oracle_path = out_dir / f"case_{name}_llama_logits.bin"
        if oracle_path.is_file():
            oracle = np.frombuffer(oracle_path.read_bytes(), dtype="<f4").astype(np.float64)
            stats = compare_logits(logits, oracle)
            print(f"[{name}] CPU vs llama-debug: {json.dumps(stats, ensure_ascii=False)}")
            if not stats["argmax_equal"]:
                problems.append(f"{name}: argmax 不一致 "
                                f"{stats['argmax_cpu']} vs {stats['argmax_oracle']}")
            if not within_tolerance(logits, oracle, FROZEN_LOGITS_ATOL, FROZEN_LOGITS_RTOL):
                problems.append(f"{name}: logits 超出冻结容差")
    greedy_path = out_dir / "greedy_128.json"
    if greedy_path.is_file():
        doc = json.loads(greedy_path.read_text(encoding="utf-8"))
        recomputed = ref.greedy(doc["prompt_ids"], doc["steps"])
        if list(recomputed["sampled_ids"]) != list(doc["sampled_ids"]):
            problems.append("greedy_128.json 的 token 序列与重算结果不一致")
        else:
            print(f"[greedy] {doc['steps']} 步 token 序列与重算一致")
    reader.close()
    if problems:
        print(f"发现 {len(problems)} 个问题：")
        for item in problems:
            print(f"  - {item}")
        return EXIT_FAILED
    print("核对通过：0 problem")
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="F06-pre 参照期望生成器")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="小模型 GGUF 路径")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="输出目录")
    parser.add_argument("--verify", action="store_true", help="重算并与已落盘文件核对")
    parser.add_argument("--llama-debug", default="", help="llama-debug 可执行文件路径（给了就重跑 oracle）")
    parser.add_argument("--llama-completion", default="", help="llama-completion 可执行文件路径")
    parser.add_argument("--steps", type=int, default=128, help="贪心步数")
    args = parser.parse_args(argv)
    if args.verify:
        return verify(args)
    return generate(args)


if __name__ == "__main__":
    sys.exit(main())
