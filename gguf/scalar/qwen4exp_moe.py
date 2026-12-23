"""Qwen4 MoE 共享专家与加权合并的标量 CPU 数值参照（卡 G00-pre，f64 累加）。

冻结四块缺口中的「共享专家 + 合并」一块，供 G07/G08 对拍。路由直接复用已合入
的 ``gguf.scalar.moe_route.moe_route``（不重写）。

权威源（本机 llama.cpp 树，逐行核对 2026-12-23）：

- 路由：``src/models/qwen4exp.cpp:992-1001`` 调 ``build_moe_ffn``：
  ``n_expert=256, n_expert_used=8, norm_w=true, w_scale=expert_weights_scale
  (主模型无此 KV → 0.0), gating=SOFTMAX``。softmax（256 路）→
  ``ggml_argsort_top_k`` 取 8 → 取对应权重 → 重归一（权重和 clamp 2^-14
  后相除）。并列冻结「索引小者优先」（见 ``moe_route.py`` docstring）。
- 专家前向（每专家）：``build_lora_mm_id`` gate/up → ``ggml_swiglu_split
  (gate, up) = silu(gate) * up`` → down（``build_moe_ffn``，llama-graph.cpp
  :2150-2305；``ffn_moe_gate/up`` 在 dump 中为 {512,8,1,1}）。
  **qwen4exp 不走 swiglu_clamp**：llama-graph.cpp:2225-2231 的 clamp 分支
  白名单只有 MAPLE / DEEPSEEK4 / DFLASH / HY_V4，不含本架构（找茬 N6）。
- 共享专家（qwen4exp.cpp:1010-1034）：``build_ffn(up=ffn_up_shexp,
  gate=ffn_gate_shexp, down=ffn_down_shexp, SILU, PAR)`` = ``down @
  (silu(gate @ x) * (up @ x))``；共享门 ``sigmoid(ffn_gate_inp_shexp · x)``
  （逐 token 一个标量）；``ffn_out = moe_out + ffn_shexp * shared_gate``
  （dump 节点 ``ffn_out-0 = ADD(ffn_moe_out-0, ffn_shexp_gated-0)``，
  gen-clean.out:1402）。
- 加权合并（llama-graph.cpp:2307-2338）：``experts = down_out * weights``
  （按 slot 逐元素乘），然后 ``moe_out = slot0 + slot1 + ... + slot7``，
  **累加顺序 = 路由顺序（slot 0→7），不排序不去重**。
  **待 G08 用 dump 钉死（设计稿 §10.2-⑬/⑲）**：topk 顺序 vs id 顺序；
  本参照冻结为路由顺序（= ``moe_route`` 返回的专家顺序），G08 单专家/重复
  专家用例对拍后确认。

容器口径同已合入 scalar 模块：只接受 list/tuple，非数值/形状不符抛
``ValueError``（信息带位置）。全程 f64 顺序累加，不修改入参，无副作用。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .activation import swiglu
from .matmul import matmul
from .moe_route import moe_route

__all__ = [
    "moe_route_qwen4exp",
    "moe_expert_forward",
    "shared_expert",
    "moe_merge",
    "QWEN4_N_EXPERT",
    "QWEN4_N_EXPERT_USED",
]

# 主模型实测常量（模型 KV：expert_count=256, expert_used_count=8）
QWEN4_N_EXPERT = 256
QWEN4_N_EXPERT_USED = 8


def _as_float(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} 不是数值（实际类型 {type(value).__name__}）")
    return float(value)


def _check_vector(v: object, name: str) -> List[float]:
    if not isinstance(v, (list, tuple)):
        raise ValueError(f"{name} 必须是 list 或 tuple，实际是 {type(v).__name__}")
    if len(v) == 0:
        raise ValueError(f"{name} 不能为空")
    return [_as_float(x, f"{name}[{i}]") for i, x in enumerate(v)]


def _check_matrix(m: object, name: str) -> List[List[float]]:
    if not isinstance(m, (list, tuple)):
        raise ValueError(f"{name} 必须是 list 或 tuple，实际是 {type(m).__name__}")
    if len(m) == 0:
        raise ValueError(f"{name} 不能为空")
    rows: List[List[float]] = []
    width: Optional[int] = None
    for r, row in enumerate(m):
        if not isinstance(row, (list, tuple)):
            raise ValueError(f"{name}[{r}] 必须是 list 或 tuple，实际是 {type(row).__name__}")
        if width is None:
            width = len(row)
            if width == 0:
                raise ValueError(f"{name}[0] 不能为空")
        elif len(row) != width:
            raise ValueError(f"{name} 各行长度不一致：{name}[0] 长 {width}，{name}[{r}] 长 {len(row)}")
        rows.append([_as_float(v, f"{name}[{r}][{i}]") for i, v in enumerate(row)])
    return rows


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def moe_route_qwen4exp(
    logits: Sequence[float],
    top_k: int = QWEN4_N_EXPERT_USED,
) -> Tuple[List[int], List[float]]:
    """qwen4exp MoE 路由：直接复用 ``moe_route(logits, top_k, norm_w=True)``。

    对应 qwen4exp.cpp:992-1001 的 ``build_moe_ffn`` 参数：256 选 8、
    softmax 门控、``norm_w=true``（重归一 + 权重和 clamp 2^-14）、
    ``expert_weights_scale=0``（无额外缩放）、无 router bias。并列冻结
    「索引小者优先」（``moe_route.py``）。

    参数：
        logits — [n_expert] 路由 logits（主模型 256；本函数不强制 256，
                 由调用方/测试传实际专家数）。
        top_k  — 选中专家数（默认 8）。

    返回 (expert_indices, weights)：按权重降序、并列按索引升序；
    weights 已重归一（和为 1，clamp 后）。

    失败方式：同 ``moe_route``（容器/空/top_k 非法/非数值抛 ``ValueError``）。
    副作用：无。
    """
    return moe_route(logits, top_k=top_k, norm_w=True)


def moe_expert_forward(
    x: Sequence[float],
    gate_w: Sequence[Sequence[float]],
    up_w: Sequence[Sequence[float]],
    down_w: Sequence[Sequence[float]],
) -> List[float]:
    """单个被选专家（SwiGLU）：``down @ (silu(gate @ x) * (up @ x))``。

    对应 ``build_moe_ffn`` 的 gate/up（``build_lora_mm_id``）→
    ``ggml_swiglu_split`` → down。权重按 ggml 行序 [out, in]。
    本架构不走 ``swiglu_clamp``（llama-graph.cpp:2225-2231 白名单只有
    MAPLE / DEEPSEEK4 / DFLASH / HY_V4，不含 qwen4exp），所以是普通
    ``silu(gate) * up``，没有 clamp 分支。

    参数：
        x      — [n_embd] 单 token 输入。
        gate_w — [ff, n_embd] 专家 gate 权重行。
        up_w   — [ff, n_embd] 专家 up 权重行。
        down_w — [n_embd, ff] 专家 down 权重行。

    返回 [n_embd]（尚未乘路由权重）。

    失败方式：形状不符/非数值抛 ``ValueError``。副作用：无。
    """
    x_v = _check_vector(x, "x")
    gw = _check_matrix(gate_w, "gate_w")
    uw = _check_matrix(up_w, "up_w")
    dw = _check_matrix(down_w, "down_w")
    if len(gw[0]) != len(x_v) or len(uw[0]) != len(x_v):
        raise ValueError(
            f"gate_w/up_w 列数 ({len(gw[0])}/{len(uw[0])}) 必须等于 len(x)={len(x_v)}"
        )
    if len(gw) != len(uw):
        raise ValueError(f"gate_w 行数 {len(gw)} != up_w 行数 {len(uw)}")
    if len(dw[0]) != len(gw) or len(dw) != len(x_v):
        raise ValueError(
            f"down_w 形状 [{len(dw)}][{len(dw[0])}] 必须为 [n_embd={len(x_v)}][ff={len(gw)}]"
        )
    g = matmul([x_v], gw)[0]
    u = matmul([x_v], uw)[0]
    h = swiglu(g, u)
    return matmul([h], dw)[0]


def shared_expert(
    x: Sequence[float],
    gate_w: Sequence[Sequence[float]],
    up_w: Sequence[Sequence[float]],
    down_w: Sequence[Sequence[float]],
    gate_inp_w: Sequence[float],
) -> List[float]:
    """共享专家：SwiGLU 前向 × per-token sigmoid 门。

    对应 qwen4exp.cpp:1010-1034：``ffn_shexp = build_ffn(SILU, PAR)``；
    ``shared_gate = sigmoid(ffn_gate_inp_shexp · x)``；返回
    ``ffn_shexp * shared_gate``（与 ``moe_out`` 相加由调用方做，
    ``ffn_out = moe_out + ffn_shexp_gated``）。

    参数：
        x          — [n_embd] 单 token 输入。
        gate_w/up_w/down_w — 共享专家权重 [out, in]（gate/up [512, 2048]、
                       down [2048, 512]）。
        gate_inp_w — [n_embd] 共享门权重（``ffn_gate_inp_shexp.weight``）。

    返回 [n_embd]（已乘 sigmoid 门）。

    失败方式：形状不符/非数值抛 ``ValueError``。副作用：无。
    """
    x_v = _check_vector(x, "x")
    gi = _check_vector(gate_inp_w, "gate_inp_w")
    if len(gi) != len(x_v):
        raise ValueError(f"gate_inp_w 长度 {len(gi)} != len(x)={len(x_v)}")
    y = moe_expert_forward(x_v, gate_w, up_w, down_w)
    dot = 0.0
    for i in range(len(x_v)):
        dot += gi[i] * x_v[i]
    sg = _sigmoid(dot)
    return [v * sg for v in y]


def moe_merge(
    expert_outputs: Sequence[Sequence[float]],
    weights: Sequence[float],
) -> List[float]:
    """被选专家加权合并：``Σ_i expert_outputs[i] * weights[i]``，按路由顺序累加。

    对应 llama-graph.cpp:2307-2338：每 slot 先乘权重，再 ``slot0 + slot1 +
    ... + slot7`` 顺序相加。**累加顺序 = 路由顺序（slot 0→7），不排序、
    不去重**（同一专家被多位置/重复选中各算一次）；**加权顺序待 G08 用
    dump 钉死（§10.2-⑬/⑲）**，G08 单专家用例对拍后确认。

    参数：
        expert_outputs — [n_used, n_embd] 各选中专家的 down 输出（按路由顺序）。
        weights        — [n_used] 路由权重（``moe_route_qwen4exp`` 的 weights）。

    返回 [n_embd]。实现上第一项直接作为累加初值（``e0*w0``），再依次
    加 ``e_i*w_i``（与源码 ``moe_out = cur_experts[0]; add(...)`` 同序）。

    失败方式：空输入/长度不符/非数值抛 ``ValueError``。副作用：无。
    """
    if not isinstance(expert_outputs, (list, tuple)) or len(expert_outputs) == 0:
        raise ValueError("expert_outputs 必须是非空 list/tuple")
    ws = _check_vector(weights, "weights")
    if len(ws) != len(expert_outputs):
        raise ValueError(
            f"weights 长度 {len(ws)} != 专家输出个数 {len(expert_outputs)}"
        )
    outs = [_check_vector(o, f"expert_outputs[{i}]") for i, o in enumerate(expert_outputs)]
    n_embd = len(outs[0])
    for i, o in enumerate(outs):
        if len(o) != n_embd:
            raise ValueError(f"expert_outputs[{i}] 长度 {len(o)} != {n_embd}")
    acc = [o * ws[0] for o in outs[0]]
    for i in range(1, len(outs)):
        o = outs[i]
        w = ws[i]
        for j in range(n_embd):
            acc[j] += o[j] * w
    return acc
