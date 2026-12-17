"""HC 块（门控归一 + SiLU 门 + 低秩混合器 + scatter 注入）的小尺寸 CPU 数值参照（卡 D06）。

权威源（本机本地源码树，已逐行核对）：
``/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/src/models/qwen4exp.cpp``
的 ``build_hc_mix``（第 267-321 行）与 ``build_hc_combine``（第 323-351 行），
主模型层循环在第 394-443 行。融合算子 ``ggml_dsv4_hc_pre_gated`` /
``ggml_dsv4_hc_post`` 的 CPU 实现在 ``ggml/src/ggml-cpu/ops.cpp:11326`` 与
``ggml/src/ggml.c:6555``，与非融合参考路径数值等价。

HC（hyper-connection）把 ``[n_embd, hc, T]`` 的并行残差流就地保留，替代普通
LayerNorm。本模块给出**小尺寸 CPU 数值参照**：用 Python 标准库按源码公式逐步
转写，供后续 f32 内核对照。只依赖标准库，不引入 numpy。

公式（与源码逐行对应，记 hc=流数, hc_dim=hc*n_embd, r=低秩=hc_lr, eps=rms 的 eps）：

  门控归一（qwen4exp.cpp:281-283，grouped RMSNorm）：
    xn0 = rms_norm(x, eps)                 # 逐流归一，x/sqrt(mean(x^2)+eps)
    xn  = xn0 * w_norm                     # w_norm=hc_*_norm.weight [hc_dim]（折叠 gamma）

  SiLU 门 + 低秩混合器（:285-288）：
    lo   = mul_mat(w_down, xn)             # w_down=[hc_dim, r], xn=[hc_dim, T] -> [r, T]
    lo   = silu(lo * (1/hc))               # :286 先乘 1/hc 再 silu
    gate = mul_mat(w_up, lo)               # w_up=[r, hc_dim], lo=[r, T] -> [hc_dim, T]

  混合器：门控 + 沿 hc 均值（:298-311，非融合参考路径）：
    gated = xn * sigmoid(gate)             # [n_embd, hc, T]
    mixed = mean_over_hc(gated)            # 沿 hc 求均值 -> [n_embd, T]

  scatter 注入权重（:315-318，在 build_hc_mix 内）：
    inject = mul_mat(w_inject, xn)         # w_inject=[hc_dim, hc], xn=[hc_dim, T] -> [hc, T]

  combine：残差 + 块输出按 inject 缩放（build_hc_combine :323-351）：
    w   = 2 * sigmoid(inject * (1/hc))     # :332-333，centering on 1
    cur = residual + block_out * w         # block_out=[n_embd, T] 广播到各流

``ggml_mul_mat(a, b)`` 的语义是 ``a^T @ b``（a=[K, M], b=[K, N] -> [M, N]），
本模块用 ``mul_mat`` 复刻该语义（见 :func:`mul_mat`）。

本模块只做数值参照：非法形状抛 ``ValueError``（带位置），不读写文件、不联网。
"""
from __future__ import annotations

import math
from typing import List, Tuple

# 标量 = float；张量用「行优先嵌套 list」（外层第 0 维）。
Scalar = float
Tensor1 = List[Scalar]                       # [n]
Tensor2 = List[List[Scalar]]                 # [rows][cols]
Tensor3 = List[List[List[Scalar]]]           # [d0][d1][d2]


# ---------------------------------------------------------------------------
# 基础逐元素 / 归约算子（纯标准库，数值语义对齐 ggml 的 f32 路径）
# ---------------------------------------------------------------------------

def _silu(v: Scalar) -> Scalar:
    """SiLU（swish）：v * sigmoid(v)。对应 ggml_silu（ggml.c:2824）。"""
    return v / (1.0 + math.exp(-v))


def _sigmoid(v: Scalar) -> Scalar:
    """sigmoid：1/(1+exp(-v))。对应 ggml_sigmoid（ggml.c:2768）。"""
    return 1.0 / (1.0 + math.exp(-v))


def rms_norm(x: Tensor3, eps: Scalar) -> Tensor3:
    """逐流 RMSNorm：对最后一维（n_embd）求均方，x/sqrt(mean(x^2)+eps)。

    对应 ggml_rms_norm（ggml.c:3167）——eps 在根号内。``x`` 为 [n_embd, hc, T]，
    对每个 (hc, T) 列沿 n_embd 归一。返回与 ``x`` 同形状的新张量。
    """
    if not x or not x[0] or not x[0][0]:
        raise ValueError("rms_norm: 输入张量为空")
    n_embd = len(x)
    hc = len(x[0])
    nt = len(x[0][0])
    out: Tensor3 = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            ss = 0.0
            for e in range(n_embd):
                v = x[e][c][t]
                ss += v * v
            inv = 1.0 / math.sqrt(ss / n_embd + eps)
            for e in range(n_embd):
                out[e][c][t] = x[e][c][t] * inv
    return out


def mul_mat(a: Tensor2, b: Tensor2) -> Tensor2:
    """``ggml_mul_mat(a, b)`` 的 CPU 复刻：``a^T @ b``。

    ``a``=[K, M]（K=hc_dim 行、M 列），``b``=[K, N]，结果=[M, N]，
    结果[i][j] = sum_k a[k][i] * b[k][j]。对应 ggml.c:3341 的 mul_mat 语义
    （权重矩阵按列存，左操作数转置后乘右操作数）。要求 ``a`` 与 ``b`` 第 0 维
    （K）相等。
    """
    if not a or not b:
        raise ValueError("mul_mat: 输入张量为空")
    k_a = len(a)
    m = len(a[0])
    k_b = len(b)
    if k_a != k_b:
        raise ValueError(
            f"mul_mat: 收缩维不一致——a 有 {k_a} 行（K），b 有 {k_b} 行（K），须相等"
        )
    n = len(b[0])
    out: Tensor2 = [[0.0] * n for _ in range(m)]
    for i in range(m):
        oi = out[i]
        for j in range(n):
            s = 0.0
            for k in range(k_a):
                s += a[k][i] * b[k][j]   # a[k][i]：a 的第 k 行第 i 列（a=[K,M] 行优先）
            oi[j] = s
    return out


def scale(x: Tensor2, s: Scalar) -> Tensor2:
    """标量乘：``ggml_scale``（ggml.c:3467）。返回新张量。"""
    return [[v * s for v in row] for row in x]


# ---------------------------------------------------------------------------
# HC 块的两个阶段
# ---------------------------------------------------------------------------

def _check_x(x: Tensor3, hc: int) -> Tuple[int, int]:
    """校验输入流张量 ``x``=[n_embd, hc, T] 的形状，返回 (n_embd, nt)。"""
    if not x or not x[0] or not x[0][0]:
        raise ValueError("hc_mix: 输入流张量 x 为空")
    n_embd = len(x)
    if len(x[0]) != hc:
        raise ValueError(
            f"hc_mix: 流数不符——x 第 1 维（hc）为 {len(x[0])}，期望 {hc}"
        )
    nt = len(x[0][0])
    for c, plane in enumerate(x):
        if len(plane) != hc:
            raise ValueError(
                f"hc_mix: 流数不符——x 第 {c} 个平面的第 0 维（hc）为 {len(plane)}，期望 {hc}"
            )
        for t, row in enumerate(plane):
            if len(row) != nt:
                raise ValueError(
                    f"hc_mix: 序列长度不一致——x[{c}][{t}] 长度 {len(row)} != {nt}"
                )
    return n_embd, nt


def _apply_w_norm(xn0: Tensor3, w_norm: Tensor1, n_embd: int, hc: int) -> Tensor3:
    """``xn = xn0 * w_norm``：折叠 gamma [hc_dim] 逐元素乘 [n_embd, hc, T]。

    hc_dim 的第 k 个分量对应 (c = k // n_embd, e = k % n_embd)，即第 c 流的第 e
    个嵌入通道。返回 [n_embd, hc, T]。
    """
    hc_dim = n_embd * hc
    if len(w_norm) != hc_dim:
        raise ValueError(
            f"hc_mix: w_norm 长度 {len(w_norm)} != hc_dim={hc_dim}（n_embd*hc）"
        )
    nt = len(xn0[0][0])
    out: Tensor3 = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                out[e][c][t] = xn0[e][c][t] * w_norm[c * n_embd + e]
    return out


def _flatten_xn(xn: Tensor3, n_embd: int, hc: int, nt: int) -> Tensor2:
    """[n_embd, hc, T] -> [hc_dim, T]（行 = c*n_embd+e，列 = token），供 mul_mat 用。"""
    flat: Tensor2 = [[0.0] * nt for _ in range(n_embd * hc)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                flat[c * n_embd + e][t] = xn[e][c][t]
    return flat


def hc_mix(
    x: Tensor3,
    w_norm: Tensor1,
    w_down: Tensor2,
    w_up: Tensor2,
    w_inject: Tensor2,
    eps: Scalar,
    hc: int,
) -> Tuple[Tensor2, Tensor2]:
    """HC 混合阶段（qwen4exp.cpp:267-321）：门控归一 + SiLU 门 + 低秩混合器 + scatter。

    参数：
        x        — 输入残差流 [n_embd, hc, T]（n_embd=嵌入维, hc=流数, T=token 数）。
        w_norm   — 归一 gamma（折叠）[hc_dim]，hc_dim = hc*n_embd。对应 hc_*_norm.weight。
        w_down   — 低秩下投影 [hc_dim, r]（r=低秩维 hc_lr）。对应 hc_*_down.weight。
        w_up     — 低秩上投影 [r, hc_dim]。对应 hc_*_up.weight。
        w_inject — scatter 权重 [hc_dim, hc]。对应 hc_*_down_inject.weight
                   （GGUF 转换器对源码 hc_attn_inject / hc_ffn_inject 的改名）。
        eps      — RMSNorm 的 eps（f_norm_rms_epsilon）。
        hc       — 流数（dsv4_hc_mult），须 > 1（源码 qwen4exp.cpp:49 强制 >1）。

    返回：
        (mixed, inject)
        mixed  — 混合后的单流 [n_embd, T]（沿 hc 求过均值）。
        inject — scatter 注入权重 [hc, T]（供后续 hc_combine 用）。

    失败方式（非法形状抛 ValueError，带位置）：
        - ``x`` 的流数 / 序列长度不一致；
        - ``w_norm`` 长度 != hc_dim；
        - ``w_down`` / ``w_up`` / ``w_inject`` 的低秩维或 hc_dim 与输入不符；
        - ``hc <= 1``（源码要求 >1，无混合意义）。

    副作用：无（纯计算，不读写文件、不联网）。
    """
    if hc <= 1:
        raise ValueError(f"hc_mix: hc={hc} 非法——源码要求流数 >1（qwen4exp.cpp:49）")
    n_embd, nt = _check_x(x, hc)
    hc_dim = n_embd * hc

    # 门控归一（:281-283）：rms_norm 后逐元素乘折叠 gamma
    xn0 = rms_norm(x, eps)
    xn = _apply_w_norm(xn0, w_norm, n_embd, hc)          # [n_embd, hc, T]
    xn_flat = _flatten_xn(xn, n_embd, hc, nt)            # [hc_dim, T]

    # 低秩混合器（:285-288）：down -> silu(1/hc) -> up
    lo = mul_mat(w_down, xn_flat)                        # [r, T]
    lo = scale(lo, 1.0 / hc)
    lo = [[_silu(v) for v in row] for row in lo]         # silu(lo/hc)
    gate = mul_mat(w_up, lo)                             # [hc_dim, T]
    gate3 = _unflatten(gate, n_embd, hc, nt)             # [n_embd, hc, T]

    # 混合器：门控 + 沿 hc 均值（:298-311）
    mixed: Tensor2 = [[0.0] * nt for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                mixed[e][t] += xn[e][c][t] * _sigmoid(gate3[e][c][t])
    inv_hc = 1.0 / hc
    for e in range(n_embd):
        for t in range(nt):
            mixed[e][t] *= inv_hc

    # scatter 注入权重（:315-318）：inject = w_inject^T @ xn -> [hc, T]
    if not w_inject or not w_inject[0]:
        raise ValueError("hc_mix: w_inject 为空")
    if len(w_inject) != hc_dim:
        raise ValueError(
            f"hc_mix: w_inject 行数 {len(w_inject)} != hc_dim={hc_dim}"
        )
    if len(w_inject[0]) != hc:
        raise ValueError(
            f"hc_mix: w_inject 列数 {len(w_inject[0])} != hc={hc}"
        )
    inject = mul_mat(w_inject, xn_flat)                  # [hc, T]

    return mixed, inject


def _unflatten(flat: Tensor2, n_embd: int, hc: int, nt: int) -> Tensor3:
    """[hc_dim, T] -> [n_embd, hc, T]（行 = c*n_embd+e）。"""
    out: Tensor3 = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                out[e][c][t] = flat[c * n_embd + e][t]
    return out


def hc_combine(
    residual: Tensor3,
    block_out: Tensor2,
    inject: Tensor2,
    hc: int,
) -> Tensor3:
    """HC combine 阶段（qwen4exp.cpp:323-351）：残差 + 块输出按 inject 缩放。

    参数：
        residual  — 输入残差流 [n_embd, hc, T]。
        block_out — 块（token mixer / MoE）输出 [n_embd, T]。
        inject    — ``hc_mix`` 返回的 [hc, T]。
        hc        — 流数。

    返回：
        cur [n_embd, hc, T]——每流 = residual + block_out * (2*sigmoid(inject/hc))。

    失败方式：形状不符抛 ValueError（带位置）。

    副作用：无。
    """
    if not residual or not residual[0] or not residual[0][0]:
        raise ValueError("hc_combine: 残差流张量为空")
    n_embd = len(residual)
    if len(residual[0]) != hc:
        raise ValueError(
            f"hc_combine: 流数不符——residual 第 1 维（hc）为 {len(residual[0])}，期望 {hc}"
        )
    nt = len(residual[0][0])
    if len(block_out) != n_embd or any(len(r) != nt for r in block_out):
        bo_shape = [len(block_out), len(block_out[0]) if block_out else 0]
        raise ValueError(
            f"hc_combine: block_out 形状 {bo_shape} != [n_embd={n_embd}, T={nt}]"
        )
    if len(inject) != hc or any(len(r) != nt for r in inject):
        inj_shape = [len(inject), len(inject[0]) if inject else 0]
        raise ValueError(
            f"hc_combine: inject 形状 {inj_shape} != [hc={hc}, T={nt}]"
        )

    # w = 2 * sigmoid(inject / hc)（:332-333）
    inv_hc = 1.0 / hc
    w = [[2.0 * _sigmoid(inject[c][t] * inv_hc) for t in range(nt)] for c in range(hc)]

    # cur = residual + block_out * w（block_out 广播到各流）
    out: Tensor3 = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                out[e][c][t] = residual[e][c][t] + block_out[e][t] * w[c][t]
    return out


__all__ = [
    "rms_norm",
    "mul_mat",
    "scale",
    "hc_mix",
    "hc_combine",
]
