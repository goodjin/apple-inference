"""HC 块（门控归一 + SiLU 门 + 低秩混合器 + scatter 注入）的小尺寸 CPU 数值参照（卡 D06）。

权威源（本机本地源码树，已逐行核对）：
``/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/src/models/qwen4exp.cpp``
的 ``build_hc_mix``（第 267-321 行）与 ``build_hc_combine``（第 323-351 行），
主模型层循环在第 394-443 行。融合算子 ``ggml_dsv4_hc_pre_gated`` 定义在
``ggml/src/ggml.c:6555``、``ggml_dsv4_hc_post`` 定义在 ``ggml/src/ggml.c:6565``；
``dsv4_hc_post`` 的 CPU 内核在 ``ggml/src/ggml-cpu/ops.cpp:11326-11400``。
融合算子与非融合参考路径数值等价，本模块按非融合路径转写。

HC（hyper-connection）把 ``[n_embd, hc, T]`` 的并行残差流就地保留，替代普通
LayerNorm。本模块给出**小尺寸 CPU 数值参照**：用 Python 标准库按源码公式逐步
转写，供后续 f32 内核对照。只依赖标准库，不引入 numpy。

复用与同包模块的关系（为什么复用、避免漂移）：本卡的阻断项正是「同一个
silu / rms_norm 公式在 hc.py 里又写了一份、只有一份修过上溢」。所以本模块
**不再自带 silu / rms_norm 实现**，改为复用同包已合入的标量参照：

- ``gguf/scalar/activation.py`` 的 ``silu``（逐元素，``x/(1+exp(-x))``，上溢
  按 IEEE 返回 ``-0.0``，与 ggml 的 ``ggml_silu_f32`` 对齐）；
- ``gguf/scalar/rmsnorm.py`` 的 ``rms_norm``（按段归一，``eps<=0`` 抛
  ``ValueError``，与 ggml 的 ``ggml_compute_forward_rms_norm_f32`` 对齐）。

HC 的 grouped RMSNorm 对每条流、每个 token 位置沿 ``n_embd`` 归一，因此本
模块对每个 (流 c, token t) 取出长度 ``n_embd`` 的向量，调 ``rms_norm(vec, eps,
weight=gamma_c)``（gamma 取自折叠的 ``w_norm``），与源码 ``ggml_rms_norm`` 后
乘 ``w_norm`` 的语义一致。归一之外的低秩 down/silu/up、门控、沿 hc 均值、
scatter 注入、combine 仍是 HC 独有，本模块就地实现。

公式（与源码逐行对应，记 hc=流数, hc_dim=hc*n_embd, r=低秩=hc_lr, eps=rms 的 eps）：

  门控归一（qwen4exp.cpp:281-283，grouped RMSNorm）：
    xn[c][e][t] = rms_norm(x[c,:,t], eps, weight=w_norm[c*n_embd:(c+1)*n_embd])[e]

  SiLU 门 + 低秩混合器（:285-288）：
    lo   = mul_mat(w_down, xn)             # w_down=[hc_dim, r], xn=[hc_dim, T] -> [r, T]
    lo   = silu(lo * (1/hc))               # :286 先乘 1/hc 再过 silu（复用 activation.silu）
    gate = mul_mat(w_up, lo)               # w_up=[r, hc_dim], lo=[r, T] -> [hc_dim, T]

  混合器：门控 + 沿 hc 均值（:298-311，非融合参考路径）：
    gated = xn * sigmoid(gate)             # [n_embd, hc, T]
    mixed = mean_over_hc(gated)            # 沿 hc 求均值 -> [n_embd, T]

  scatter 注入权重（:315-318，在 build_hc_mix 内）：
    inject = mul_mat(w_inject, xn)         # w_inject=[hc_dim, hc], xn=[hc_dim, T] -> [hc, T]

  combine：残差 + 块输出按 inject 缩放（build_hc_combine :323-351）：
    w   = 2 * sigmoid(inject * (1/hc))     # :332-333，centering on 1
    cur = residual + block_out * w         # block_out=[n_embd, T] 广播到各流

真模型数值核对（2026-12-18，Homebrew llama-debug 1.1.1，Qwen4-35B-A3B-Q4_K_M，第 0 层
attn 侧，日志 ``/Users/good/local-ai/apps/apple-inference/.worktrees/D06-hc/.runs/hc-colorder/run3.log``
（该路径是非版本化运行目录，worktree 清理后日志可能已不在；数值结论本身以
本段文字为准）：
用仓库自带的 ``gguf.types.q8_0.dequantize_row_q8_0`` 解码融合权重，xn 取每流
RMSNorm(eps=1e-6) 再乘 gamma 段，复算 y = W_fusedᵀ·xn、node_13 = y/hc（hc=4）：token 0
的 10 个打印值全部对上，整张量 sum(y)/4 = -19597.2 对 dump 的 -19595.1；下游最大绝对
偏差 node_15 0.012、hc_gate-0 0.077、hc_mixed-0 0.002、ffn 侧 node_157 < 1e-3——本模块
公式与二进制一致（lo 乘 1/hc 再 silu、inject 不缩放、combine 用 2·sigmoid(inject·1/hc)）。
融合张量 blk.N.hc_{attn,ffn}_down_inject.weight（dims=[8192,260]）列顺序定案（H1）：前
low_rank(256) 列是 down、后 hc(4) 列是 inject。残差来源没有复算，推测是二进制侧把 xn
量化成 Q8_0 再做点积。

``ggml_mul_mat(a, b)`` 的语义是 ``a^T @ b``（a=[K, M], b=[K, N] -> [M, N]），
本模块用 ``mul_mat`` 复刻该语义（见 :func:`mul_mat`）。``sigmoid`` 没有可复用的
同包模块，就地实现为不溢出的写法（``v<0`` 用 ``exp(v)``，``v>=0`` 用
``1/(1+exp(-v))``），使 ``sigmoid(-inf)=0``、``sigmoid(+inf)=1``、
``sigmoid(NaN)=NaN``，与 ggml f32 的 ``expf`` 上溢给 ``+inf`` 语义对齐。

hc 的流数不限于 2：源码只要求 ``hc > 1``（qwen4exp.cpp:49），本模块对任意
``hc >= 2`` 都按同一套公式生效（测试用 hc=2/3/4 验证）。

本模块只做数值参照：容器参数（整体与每一行）只接受 ``list``/``tuple``，其它
容器（dict/set/bytes/生成器等）在容器层一律抛 ``ValueError``（与已合入的
matmul、mul_mat_id、rope 的容器口径一致）；形状类错误抛 ``ValueError``、
非数值元素在算术处自然抛 ``TypeError``（与已合入的 softmax、l2norm 一致），
不读写文件、不联网。
"""
from __future__ import annotations

import math
from typing import List, Tuple

from .activation import silu as _silu_vec
from .rmsnorm import rms_norm as _rms_norm

# 标量 = float；张量用「行优先嵌套 list」（外层第 0 维）。
Scalar = float
Tensor1 = List[Scalar]                       # [n]
Tensor2 = List[List[Scalar]]                 # [rows][cols]
Tensor3 = List[List[List[Scalar]]]           # [d0][d1][d2]


# ---------------------------------------------------------------------------
# 就地基础算子（无可复用的同包模块才在本模块实现）
# ---------------------------------------------------------------------------

def _sigmoid(v: Scalar) -> Scalar:
    """不溢出的 sigmoid：``v<0`` 用 ``exp(v)/(1+exp(v))``，``v>=0`` 用
    ``1/(1+exp(-v))``。

    与 ggml f32 的 ``expf`` 上溢给 ``+inf`` 对齐：``sigmoid(-大)=0.0``、
    ``sigmoid(+大)=1.0``、``sigmoid(-inf)=0.0``、``sigmoid(+inf)=1.0``、
    ``sigmoid(NaN)=NaN``。不抛 ``OverflowError``。
    """
    if v < 0.0:
        e = math.exp(v)          # v<0 时 exp(v) 在 (0,1)，不会上溢
        return e / (1.0 + e)
    return 1.0 / (1.0 + math.exp(-v))  # v>=0 时 exp(-v) 在 (0,1]，不会上溢


def mul_mat(a: Tensor2, b: Tensor2) -> Tensor2:
    """``ggml_mul_mat(a, b)`` 的 CPU 复刻：``a^T @ b``。

    ``a``=[K, M]（K=hc_dim 行、M 列），``b``=[K, N]，结果=[M, N]，
    结果[i][j] = sum_k a[k][i] * b[k][j]。对应 ggml.c:3341 的 mul_mat 语义
    （权重矩阵按列存，左操作数转置后乘右操作数）。要求 ``a`` 与 ``b`` 第 0 维
    （K）相等；非数值元素在乘法处自然抛 ``TypeError``。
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
                s += a[k][i] * b[k][j]
            oi[j] = s
    return out


def scale(x: Tensor2, s: Scalar) -> Tensor2:
    """标量乘：``ggml_scale``（ggml.c:3467）。返回新张量。"""
    return [[v * s for v in row] for row in x]


# ---------------------------------------------------------------------------
# HC 块的两个阶段
# ---------------------------------------------------------------------------

def _check_container(obj: object, func: str, where: str) -> None:
    """容器层校验：``obj`` 必须是 ``list`` 或 ``tuple``（与已合入 matmul /
    mul_mat_id / rope 的容器口径一致），否则 ``ValueError``。

    必须在空值/形状检查之前调用：整数键 ``0..n-1`` 的 dict 能混过 ``len()`` /
    下标的形状检查后被当成数据行静默算出「结果」，bytes 迭代出整数、set 顺序
    不定、生成器只能迭代一次，都必须在容器层拒绝。消息带函数名、参数路径与
    实际类型名（如 ``hc_mix: x[0] 必须是 list 或 tuple，实际是 dict``）。
    """
    if not isinstance(obj, (list, tuple)):
        raise ValueError(
            f"{func}: {where} 必须是 list 或 tuple，实际是 {type(obj).__name__}"
        )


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


def _flatten_xn(xn: Tensor3, n_embd: int, hc: int, nt: int) -> Tensor2:
    """[n_embd, hc, T] -> [hc_dim, T]（行 = c*n_embd+e，列 = token），供 mul_mat 用。"""
    flat: Tensor2 = [[0.0] * nt for _ in range(n_embd * hc)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                flat[c * n_embd + e][t] = xn[e][c][t]
    return flat


def _unflatten_xn(flat: Tensor2, n_embd: int, hc: int, nt: int) -> Tensor3:
    """[hc_dim, T] -> [n_embd, hc, T]（行 = c*n_embd+e）。"""
    out: Tensor3 = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        for t in range(nt):
            for e in range(n_embd):
                out[e][c][t] = flat[c * n_embd + e][t]
    return out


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
        w_down   — 低秩下投影 [hc_dim, r]（r=低秩维 hc_lr）。
        w_up     — 低秩上投影 [r, hc_dim]。
        w_inject — scatter 权重 [hc_dim, hc]。
        eps      — RMSNorm 的 eps（f_norm_rms_epsilon），透传给 rmsnorm.rms_norm。
        hc       — 流数（dsv4_hc_mult），须 > 1（源码 qwen4exp.cpp:49 强制 >1）。

        GGUF 张量映射（如实说明）：
        - 本地源码树（llama.cpp qwen4exp.cpp 的 build_hc_mix）用的是两个独立张量
          hc_*_down（[hc_dim, r]）与 hc_*_inject（[hc_dim, hc]）；本模块的 w_down /
          w_inject 参数即对应这两个独立张量。
        - 真模型里二者融合成一个 hc_*_down_inject 张量（第二维 = low_rank + hc 数）。
          列顺序定案（H1）：前 low_rank 列是 down、后 hc 列是 inject（数值核对证据见
          本模块 docstring 的「真模型数值核对」段）。本模块只认调用方按正确约定
          切好的两个独立张量。

    返回：
        (mixed, inject)
        mixed  — 混合后的单流 [n_embd, T]（沿 hc 求过均值）。
        inject — scatter 注入权重 [hc, T]（供后续 hc_combine 用）。

    失败方式：
        - 容器类错误抛 ``ValueError``（先于空值/形状检查）：``x``（三层）、
          ``w_norm``、``w_down`` / ``w_up`` / ``w_inject``（整体与每一行）只接受
          ``list`` 或 ``tuple``，其它容器（dict/set/bytes/生成器等）一律拒绝，
          消息带参数路径与实际类型名（与 matmul / mul_mat_id / rope 的容器口径一致）。
        - 形状类错误抛 ``ValueError``（带位置）：``x`` 流数 / 序列长度不一致、
          ``w_norm`` 长度 != hc_dim、``w_down`` / ``w_up`` / ``w_inject`` 的低秩维
          或 hc_dim 与输入不符、``hc <= 1``、``eps <= 0``（透传自 rmsnorm.rms_norm）。
        - 非数值元素在算术处自然抛 ``TypeError``（与 softmax、l2norm 一致）。

    副作用：无（纯计算，不读写文件、不联网）。
    """
    if hc <= 1:
        raise ValueError(f"hc_mix: hc={hc} 非法——源码要求流数 >1（qwen4exp.cpp:49）")
    if not isinstance(eps, (int, float)) or isinstance(eps, bool):
        raise ValueError(f"hc_mix: eps 必须是数值，收到 {type(eps).__name__}")
    # 容器层校验（先于空值/形状检查）：整体与每一行只接受 list/tuple
    _check_container(x, "hc_mix", "x")
    for i, plane in enumerate(x):
        _check_container(plane, "hc_mix", f"x[{i}]")
        for j, row in enumerate(plane):
            _check_container(row, "hc_mix", f"x[{i}][{j}]")
    _check_container(w_norm, "hc_mix", "w_norm")
    for name, mat in (("w_down", w_down), ("w_up", w_up), ("w_inject", w_inject)):
        _check_container(mat, "hc_mix", name)
        for i, row in enumerate(mat):
            _check_container(row, "hc_mix", f"{name}[{i}]")
    n_embd, nt = _check_x(x, hc)
    hc_dim = n_embd * hc

    # 门控归一（:281-283）：逐 (流,token) 沿 n_embd 调 rms_norm，再乘 gamma 段
    if len(w_norm) != hc_dim:
        raise ValueError(
            f"hc_mix: w_norm 长度 {len(w_norm)} != hc_dim={hc_dim}（n_embd*hc）"
        )
    xn: Tensor3 = [[[0.0] * nt for _ in range(hc)] for _ in range(n_embd)]
    for c in range(hc):
        gamma_c = w_norm[c * n_embd:(c + 1) * n_embd]
        for t in range(nt):
            vec = [x[e][c][t] for e in range(n_embd)]
            normed = _rms_norm(vec, eps=eps, weight=gamma_c)
            for e in range(n_embd):
                xn[e][c][t] = normed[e]

    # 低秩混合器（:285-288）：down -> silu(1/hc) -> up
    xn_flat = _flatten_xn(xn, n_embd, hc, nt)            # [hc_dim, T]
    lo = mul_mat(w_down, xn_flat)                        # [r, T]
    lo = scale(lo, 1.0 / hc)
    # silu 逐元素（复用 activation.silu，按 flat 喂入再reshape 回 [r, T]）
    r_dim = len(lo)
    lo_flat = [v for row in lo for v in row]
    lo_silu = _silu_vec(lo_flat)                         # silu(lo/hc)
    lo = [lo_silu[i * nt:(i + 1) * nt] for i in range(r_dim)]
    gate = mul_mat(w_up, lo)                             # [hc_dim, T]
    gate3 = _unflatten_xn(gate, n_embd, hc, nt)          # [n_embd, hc, T]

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

    失败方式：
        - 容器类错误抛 ``ValueError``（先于空值/形状检查）：``residual``（三层）、
          ``block_out`` / ``inject``（整体与每一行）只接受 ``list`` 或 ``tuple``，
          其它容器（dict/set/bytes/生成器等）一律拒绝，消息带参数路径与实际
          类型名（与 matmul / mul_mat_id / rope 的容器口径一致）。
        - 形状不符抛 ``ValueError``（带位置）。
        - 非数值元素在算术处自然抛 ``TypeError``。

    副作用：无。
    """
    # 容器层校验（先于空值/形状检查）：整体与每一行只接受 list/tuple
    _check_container(residual, "hc_combine", "residual")
    for i, plane in enumerate(residual):
        _check_container(plane, "hc_combine", f"residual[{i}]")
        for j, row in enumerate(plane):
            _check_container(row, "hc_combine", f"residual[{i}][{j}]")
    for name, mat in (("block_out", block_out), ("inject", inject)):
        _check_container(mat, "hc_combine", name)
        for i, row in enumerate(mat):
            _check_container(row, "hc_combine", f"{name}[{i}]")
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


__all__ = ["hc_mix", "hc_combine"]
