"""Qwen4 GDN（gated delta net）标量 CPU 数值参照（卡 G00-pre，f64 累加）。

本模块冻结 qwen4exp 的 SSM/GDN 四块参照中的「GDN 递推」一块，供 G03/G04
对拍。只用标准库（math），并复用同包已合入的 ``l2norm.l2_norm``、
``matmul.matmul``、``rmsnorm.rms_norm``、``activation.silu``。

权威源（本机 llama.cpp 树，逐符号核对 2026-12-23）：

- 输入变换：``src/models/qwen4exp.cpp:861-986`` ``build_layer_attn_linear``
  与 ``:460-474`` ``build_qkvz``；真 GGUF 把 ``wqkv`` 与 ``wqkv_gate`` 融合成
  ``blk.{i}.attn_qkv_gate.weight`` [2048, 12288]（dump 实测节点
  ``linear_attn_qkvz-0 = MUL_MAT(blk.0.attn_qkv_gate.weight{2048, 12288})``，
  见 ``.runs/G00-oracle-g4/logs/gen-clean.out:249``）：前 8192 列 = qkv
  （key_dim*2+value_dim = 2048+2048+4096），后 4096 列 = z（value_dim）。
  ``ssm_beta_alpha.weight`` [2048, 64] 前 32 列 = beta、后 32 列 = alpha。
  切分证据链（找茬 B1 后升级，2026-12-23 核对，详见 ``.runs/G00-pre/REPORT.md``）：
    (a) 本机 llama.cpp 源码快照（0.4.1）``qwen4exp.cpp:235-236`` 里
        ``ssm_beta`` / ``ssm_alpha`` 是两张独立张量（各
        ``create_tensor(..., {n_embd, n_v_heads})``）；
    (b) 真 GGUF（1.1.1 口径）把两者融合成 ``blk.N.ssm_beta_alpha.weight
        {2048, 64}``（gen-clean.out:495 等每层 ``beta_alpha-N =
        MUL_MAT(blk.N.ssm_beta_alpha.weight{2048, 64, 1, 1}, hc_mixed-N)``）；
    (c) 1.1.1 计算图 dump 里两张视图都是**连续 VIEW**：``beta-N =
        VIEW(beta_alpha-N{64,1,1,1}, ) = {1, 32, 1, 1}``（gen-clean.out:543 等）、
        ``alpha-N = VIEW(beta_alpha-N{64,1,1,1}, ) = {32, 1, 1, 1}``
        （gen-clean.out:502 等）——形状不同且各自连续，排除「按 k 头/维交错
        切分」（交错块不会是单个连续 VIEW）；
    (d) 30 个 SSM 层（层 0/1/2/4/5/6/8/10/12/13/14/16/17/18/20/21/22/24/25/26/
        28/29/30/32/33/34/36/37/38，ATTN 层 3/7/... 无此节点）逐层核对：
        ``beta-N`` 打印首 3 值 == ``beta_alpha-N`` 打印首 3 值；``alpha-N``
        打印末 3 值 == ``beta_alpha-N`` 打印末 3 值；``sum(beta-N) +
        sum(alpha-N) ≈ sum(beta_alpha-N)``（4 位小数打印误差，最大差 7.7e-5）。
        逐层期望值与 dump 行号见 ``tests/test_gguf/test_qwen4exp_gdn.py`` 的
        ``BETA_ALPHA_LAYER_ANCHORS``。
  beta 再过 ``sigmoid``（``beta_sigmoid-0``）；alpha 加 ``ssm_dt`` bias 后
  ``softplus``，乘 ``ssm_a``（文件里存的即 ``-A_log.exp()``，dump 中为负值）
  得 ``gate``（qwen4exp.cpp:886-905）。
- 短卷积：``ggml_ssm_conv``（``ggml/src/ggml-cpu/ops.cpp:9703-9748``）：
  ``out[c,t] = Σ_{k=0}^{K-1} kernel[k,c] * padded[t+k,c]``，其中 padded 是
  3 步历史 + 当前 token，kernel[k,c] 是第 c 通道第 k 个 tap（GGUF dims
  {4, 8192}：ne0=4 为核宽、ne1=8192 为通道），之后过 ``silu``
  （qwen4exp.cpp:923-924）。
- q/k L2 归一：``src/models/models.h:14-19`` ``build_gdn_l2_norm``：
  ``scale(rms_norm(x, eps/n), 1/sqrt(n))``，等价于 ``x / sqrt(Σx² + eps)``
  （``l2norm.l2_norm``）。eps = attention.layer_norm_rms_epsilon ≈ 1e-6。
  q/k 各 16 头，重复到 32 个 v 头（``ggml_repeat_4d`` 周期重复：v 头 h 用
  k 头 h % 16，qwen4exp.cpp:960-968）。
- 递推（单 token autoregressive）：``src/models/delta-net-base.cpp:289-372``
  ``build_delta_net_autoregressive``（v1 的 chunk 近似公式已作废，以本节为准）：

      S_k = q->ne[0] (=128)
      scale = 1 / sqrt(S_k)                     # :319
      q = q * scale                             # :321
      g = exp(gate)                             # :339（每 v 头一个标量）
      s = s * g                                 # :340（逐元素）
      sk = sum_rows(s * k)                      # :343-344：sk[j] = Σ_i s[i,j]·k[i]
      d = (v - sk) * beta                       # :347-348
      s = s + k ⊗ d                             # :351-355：s[i,j] += k[i]·d[j]
      out = sum_rows(s * q)                     # :358-359：out[j] = Σ_i s[i,j]·q[i]

  状态布局（ggml [S_v, S_v, H_v, n_seqs]）：``state[h][i][j]``，i 是 ne0、
  j 是 ne1；上式的 s[i,j] 即此布局。每 v 头一份 128×128 矩阵。
- 输出门控归一：``build_norm_gated``（qwen4exp.cpp:476-486）：
  ``rms_norm(output, ssm_norm) * sigmoid(z)``（sigmoid 门，不是 silu；与
  Qwen3.5 GDN 的唯一数值差异）。``ssm_norm`` 为已折叠 (1+w) 的 gamma。

容器口径与已合入 scalar 模块一致：矩阵/向量只接受 list/tuple，非数值
元素或形状不符抛 ``ValueError``（信息带位置）。所有累加在 Python float
（IEEE-754 binary64）下按固定顺序进行，结果只读输入、不修改入参、无副作用。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .activation import silu
from .l2norm import l2_norm
from .matmul import matmul
from .rmsnorm import rms_norm

__all__ = [
    "gdn_input_project",
    "gdn_conv_step",
    "gdn_prepare_qkv",
    "gdn_recurrent_step",
    "gdn_norm_gated",
    "GDN_N_EMBD",
    "GDN_N_K_HEADS",
    "GDN_N_V_HEADS",
    "GDN_HEAD_DIM",
    "GDN_CONV_KERNEL",
    "GDN_EPS",
]

# 主模型实测常量（docs/engine/design/G-engine.md §2.2、§2.4 与模型 KV）
GDN_N_EMBD = 2048
GDN_N_K_HEADS = 16
GDN_N_V_HEADS = 32
GDN_HEAD_DIM = 128
GDN_CONV_KERNEL = 4
GDN_EPS = 1e-6


def _as_float(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} 不是数值（实际类型 {type(value).__name__}）")
    return float(value)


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


def _check_vector(v: object, name: str) -> List[float]:
    if not isinstance(v, (list, tuple)):
        raise ValueError(f"{name} 必须是 list 或 tuple，实际是 {type(v).__name__}")
    if len(v) == 0:
        raise ValueError(f"{name} 不能为空")
    return [_as_float(x, f"{name}[{i}]") for i, x in enumerate(v)]


def _sigmoid(x: float) -> float:
    # 与 ggml_sigmoid_f32 等价，数值稳定写法；ggml 用 1/(1+exp(-x))，f64 下同值。
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _softplus(x: float) -> float:
    # ggml-impl.h:107-109 ggml_compute_softplus_f32: x > 20 ? x : log(1 + exp(x))
    if x > 20.0:
        return x
    return math.log1p(math.exp(x))


def gdn_input_project(
    x: Sequence[Sequence[float]],
    w_qkv_gate: Sequence[Sequence[float]],
    w_beta_alpha: Sequence[Sequence[float]],
    ssm_dt: Sequence[float],
    ssm_a: Sequence[float],
    n_embd: int = GDN_N_EMBD,
    n_k_heads: int = GDN_N_K_HEADS,
    n_v_heads: int = GDN_N_V_HEADS,
    head_dim: int = GDN_HEAD_DIM,
) -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[List[float]]]:
    """GDN 输入投影与切分：qkv/z 融合切分 + beta/alpha 切分 + 门。

    对应 ``build_qkvz`` + ``build_layer_attn_linear`` 的 beta/alpha 段
    （qwen4exp.cpp:460-474、:880-905）。

    参数：
        x            — [T, n_embd] 输入（HC mix 后的单流 hidden）。
        w_qkv_gate   — [qkv_dim + z_dim, n_embd] 融合权重（ggml 行序，GGUF
                       ``attn_qkv_gate.weight`` [2048, 12288]）；前 qkv_dim 行
                       输出 qkv（q|k|v 拼接），后 z_dim 行输出 z。
                       qkv_dim = 2*n_k_heads*head_dim + n_v_heads*head_dim，
                       z_dim = n_v_heads*head_dim。
        w_beta_alpha — [2*n_v_heads, n_embd] 融合权重（GGUF
                       ``ssm_beta_alpha.weight`` [2048, 64]）；前 n_v_heads 行
                       输出 beta logits，后 n_v_heads 行输出 alpha logits。
        ssm_dt       — [n_v_heads] alpha 的 bias（``ssm_dt.bias``）。
        ssm_a        — [n_v_heads] ``ssm_a``（文件里存的即 -A_log.exp()，负值）。
        n_embd / n_k_heads / n_v_heads / head_dim — 模型维度，默认主模型值
                       （2048 / 16 / 32 / 128），测试可传小值。

    返回 (qkv, z, beta, gate)：
        qkv  — [T, qkv_dim] q|k|v 拼接（尚未卷积、尚未切头）。
        z    — [T, z_dim] 输出门输入（尚未切头）。
        beta — [T, n_v_heads]，已 ``sigmoid``（源码 ``beta_sigmoid``）。
        gate — [T, n_v_heads]，``softplus(alpha + ssm_dt) * ssm_a``（递推里的
               ``g = exp(gate)`` 用这个值）。

    失败方式：容器/形状不符或非数值元素抛 ``ValueError``（信息带位置）。
    副作用：无（纯计算，不修改入参）。
    """
    x_rows = _check_matrix(x, "x")
    w_qz = _check_matrix(w_qkv_gate, "w_qkv_gate")
    w_ba = _check_matrix(w_beta_alpha, "w_beta_alpha")
    dt = _check_vector(ssm_dt, "ssm_dt")
    a = _check_vector(ssm_a, "ssm_a")

    qkv_dim = 2 * n_k_heads * head_dim + n_v_heads * head_dim
    z_dim = n_v_heads * head_dim
    if len(w_qz) != qkv_dim + z_dim:
        raise ValueError(
            f"w_qkv_gate 行数 {len(w_qz)} != qkv_dim+z_dim={qkv_dim + z_dim}"
            f"（qkv_dim={qkv_dim}, z_dim={z_dim}）"
        )
    if len(w_ba) != 2 * n_v_heads:
        raise ValueError(f"w_beta_alpha 行数 {len(w_ba)} != 2*n_v_heads={2 * n_v_heads}")
    if len(dt) != n_v_heads or len(a) != n_v_heads:
        raise ValueError(
            f"ssm_dt/ssm_a 长度 ({len(dt)}/{len(a)}) 必须等于 n_v_heads={n_v_heads}"
        )
    if len(x_rows[0]) != n_embd:
        raise ValueError(f"x 列数 {len(x_rows[0])} != n_embd={n_embd}")

    qz = matmul(x_rows, w_qz)
    ba = matmul(x_rows, w_ba)

    qkv: List[List[float]] = []
    z: List[List[float]] = []
    beta: List[List[float]] = []
    gate: List[List[float]] = []
    for t, row in enumerate(qz):
        qkv.append(row[:qkv_dim])
        z.append(row[qkv_dim:])
        ba_row = ba[t]
        beta.append([_sigmoid(v) for v in ba_row[:n_v_heads]])
        g_row: List[float] = []
        for h in range(n_v_heads):
            # qwen4exp.cpp:893-900: alpha + ssm_dt -> softplus -> * ssm_a
            g_row.append(_softplus(ba_row[n_v_heads + h] + dt[h]) * a[h])
        gate.append(g_row)
    return qkv, z, beta, gate


def gdn_conv_step(
    qkv: Sequence[Sequence[float]],
    conv_hist: Sequence[Sequence[float]],
    kernel: Sequence[Sequence[float]],
) -> Tuple[List[List[float]], List[List[float]]]:
    """GDN 短卷积（depthwise 因果卷积 + silu）+ 历史滚动更新。

    对应 ``ggml_ssm_conv``（ops.cpp:9703-9748）与 qwen4exp.cpp:913-924：
    ``out[t][c] = silu(Σ_{k=0}^{K-1} kernel[c][k] * padded[t+k][c])``，其中
    ``padded = conv_hist + qkv``（历史 oldest-first，长度 K-1=3）。

    参数：
        qkv       — [T, conv_channels] 当前块的 qkv 输入（T>=1）。
        conv_hist — [K-1, conv_channels] 历史（最旧在前；清零可重放）。
        kernel    — [conv_channels, K] 每通道 K 个 tap（GGUF
                    ``ssm_conv1d.weight`` dims {4, 8192}：ne0=K=4，ne1=通道）。
                    tap k=0 作用在最旧历史（t-(K-1)），tap k=K-1 作用在当前 token。

    返回 (conv_out, new_conv_hist)：
        conv_out     — [T, conv_channels]，已过 ``silu``。
        new_conv_hist— [K-1, conv_channels] = ``padded`` 最后 K-1 行，
                       供下一块继续（单步与切块边界一致）。

    失败方式：形状不符/非数值抛 ``ValueError``；``conv_hist`` 行数必须为
    ``K-1``，各输入通道数一致。副作用：无（不修改入参）。
    """
    q = _check_matrix(qkv, "qkv")
    hist = _check_matrix(conv_hist, "conv_hist")
    ker = _check_matrix(kernel, "kernel")
    t_len = len(q)
    channels = len(q[0])
    k_size = len(ker[0])
    if len(ker) != channels:
        raise ValueError(f"kernel 行数 {len(ker)} != 通道数 {channels}")
    if len(hist) != k_size - 1:
        raise ValueError(f"conv_hist 行数 {len(hist)} 必须为 K-1={k_size - 1}")
    if len(hist[0]) != channels:
        raise ValueError(f"conv_hist 通道数 {len(hist[0])} != {channels}")

    padded = [list(r) for r in hist] + [list(r) for r in q]
    raw: List[List[float]] = []
    for t in range(t_len):
        row: List[float] = []
        for c in range(channels):
            acc = 0.0
            # 源码 sumf 按 i0=0..nc-1 顺序累加（f32），参照 f64 同序
            for k in range(k_size):
                acc += padded[t + k][c] * ker[c][k]
            row.append(acc)
        raw.append(row)
    out = [silu(r) for r in raw]
    new_hist = [list(r) for r in padded[t_len:t_len + (k_size - 1)]]
    return out, new_hist


def gdn_prepare_qkv(
    conv_out_row: Sequence[float],
    n_k_heads: int = GDN_N_K_HEADS,
    n_v_heads: int = GDN_N_V_HEADS,
    head_dim: int = GDN_HEAD_DIM,
    eps: float = GDN_EPS,
) -> Tuple[List[List[float]], List[List[float]], List[List[float]]]:
    """把单 token 的卷积输出切 q/k/v，q/k 做 L2 归一并按周期重复到 v 头数。

    对应 qwen4exp.cpp:929-968：``q_conv`` 在 [0, key_dim)、``k_conv`` 在
    [key_dim, 2*key_dim)、``v_conv`` 在 [2*key_dim, 2*key_dim+value_dim)；
    q/k 走 ``build_gdn_l2_norm``（``x / sqrt(Σx² + eps)``，见模块 docstring）；
    ``ggml_repeat_4d`` 周期重复：v 头 h 用 q/k 头 h % n_k_heads。

    参数：
        conv_out_row — [2*n_k_heads*head_dim + n_v_heads*head_dim] 单 token
                       卷积后输出（``gdn_conv_step`` 的一行）。
        n_k_heads / n_v_heads / head_dim — 默认主模型 16 / 32 / 128。
        eps          — L2 归一的 eps（模型 RMS eps ≈ 1e-6）。

    返回 (q, k, v)：
        q — [n_v_heads, head_dim]，已 L2 归一 + 重复到 v 头数。
        k — [n_v_heads, head_dim]，同上。
        v — [n_v_heads, head_dim]，未归一。
        每个头向量由调用方再交给 ``gdn_recurrent_step``（q 的 1/√S_k 缩放
        在递推函数内部做，不在此处）。

    失败方式：长度不符/非数值抛 ``ValueError``。副作用：无。
    """
    row = _check_vector(conv_out_row, "conv_out_row")
    key_dim = n_k_heads * head_dim
    value_dim = n_v_heads * head_dim
    if len(row) != 2 * key_dim + value_dim:
        raise ValueError(
            f"conv_out_row 长度 {len(row)} != 2*key_dim+value_dim={2 * key_dim + value_dim}"
        )
    if n_v_heads % n_k_heads != 0:
        raise ValueError(f"n_v_heads ({n_v_heads}) 必须能被 n_k_heads ({n_k_heads}) 整除")

    q_src = [row[h * head_dim:(h + 1) * head_dim] for h in range(n_k_heads)]
    k_src = [row[key_dim + h * head_dim:key_dim + (h + 1) * head_dim] for h in range(n_k_heads)]
    v_base = 2 * key_dim
    v = [list(row[v_base + h * head_dim:v_base + (h + 1) * head_dim]) for h in range(n_v_heads)]

    q_norm = [l2_norm(head, eps) for head in q_src]
    k_norm = [l2_norm(head, eps) for head in k_src]
    q = [list(q_norm[h % n_k_heads]) for h in range(n_v_heads)]
    k = [list(k_norm[h % n_k_heads]) for h in range(n_v_heads)]
    return q, k, v


def gdn_recurrent_step(
    q: Sequence[Sequence[float]],
    k: Sequence[Sequence[float]],
    v: Sequence[Sequence[float]],
    gate: Sequence[float],
    beta: Sequence[float],
    state: Sequence[Sequence[Sequence[float]]],
) -> Tuple[List[List[float]], List[List[List[float]]]]:
    """GDN 单 token 递推（autoregressive 路径，delta-net-base.cpp:289-372）。

    公式（逐符号对照源码，模块 docstring 有行号）：

        scale = 1/√S_k
        g_h   = exp(gate[h])
        S_h[i][j] *= g_h
        sk[j] = Σ_i S_h[i][j] · k_h[i]
        d[j]  = (v_h[j] - sk[j]) · beta[h]
        S_h[i][j] += k_h[i] · d[j]
        out_h[j] = Σ_i S_h[i][j] · (q_h[i] · scale)

    注意：先更新状态、再用更新后的状态算输出（源码 :351-359）；gate 是
    ``exp(gate)`` 乘状态（v1 的 ``state×(1-beta)+outer(k,v)×beta`` 作废）。

    参数：
        q, k — [n_v_heads, S_k]；k 为 L2 归一后的值，q 也先 L2 归一（本函数
               内部只乘 1/√S_k，不重复归一）。
        v    — [n_v_heads, S_v]（源码断言 S_k == S_v）。
        gate — [n_v_heads]，递推衰减对数率（来自 ``gdn_input_project``）。
        beta — [n_v_heads]，已 sigmoid 的 delta 门（同上）。
        state— [n_v_heads, S_k, S_v]，状态矩阵 S_h[i][j]（i=ggml ne0，
               j=ggml ne1）；不修改入参。

    返回 (output, new_state)：
        output    — [n_v_heads, S_v]。
        new_state — [n_v_heads, S_k, S_v] 新状态（新列表）。

    gate 溢出语义（评审①）：源码 ``g = ggml_exp(ctx0, g)`` 在 f32 下溢出为
    ``+inf`` 不报错。本参照在 Python ``math.exp`` 溢出（gate > ~709.78）时
    同样取 ``g = +inf``（不抛 ``OverflowError``；随后 ``0 × inf = NaN`` 与
    C f32 一致）。主模型的 ``gate = softplus(alpha + dt) * ssm_a`` 中
    ``ssm_a`` 恒负（实测 blk.0.ssm_a 首值 -58.119），gate 恒负，不触发。

    失败方式：形状不符/非数值抛 ``ValueError``；S_k != S_v 抛 ``ValueError``
    （源码 GGML_ASSERT(S_k == S_v)）。副作用：无（不修改入参）。
    """
    q_m = _check_matrix(q, "q")
    k_m = _check_matrix(k, "k")
    v_m = _check_matrix(v, "v")
    gate_v = _check_vector(gate, "gate")
    beta_v = _check_vector(beta, "beta")

    h_count = len(q_m)
    if not (len(k_m) == len(v_m) == len(gate_v) == len(beta_v) == len(state) == h_count):
        raise ValueError(
            "q/k/v/gate/beta/state 的头数不一致："
            f"{h_count}/{len(k_m)}/{len(v_m)}/{len(gate_v)}/{len(beta_v)}/{len(state)}"
        )
    s_k = len(q_m[0])
    s_v = len(v_m[0])
    if s_k != s_v:
        raise ValueError(f"S_k ({s_k}) != S_v ({s_v})（源码 GGML_ASSERT(S_k == S_v)）")
    if len(k_m[0]) != s_k:
        raise ValueError(f"k 的维度 {len(k_m[0])} != S_k={s_k}")

    scale = 1.0 / math.sqrt(float(s_k))
    out: List[List[float]] = []
    new_state: List[List[List[float]]] = []
    for h in range(h_count):
        q_h = q_m[h]
        k_h = k_m[h]
        v_h = v_m[h]
        if len(q_h) != s_k or len(v_h) != s_v:
            raise ValueError(f"第 {h} 头 q/k/v 维度与 S_k={s_k}/S_v={s_v} 不符")
        st = state[h]
        if len(st) != s_k or any(len(r) != s_v for r in st):
            raise ValueError(f"state[{h}] 形状必须是 [{s_k}][{s_v}]")

        try:
            g = math.exp(gate_v[h])
        except OverflowError:
            # 源码 ggml_exp 在 f32 下溢出为 +inf（不抛错）；参照同样取 inf
            g = math.inf
        b = beta_v[h]
        # s = s * g（逐元素，新矩阵）
        s_mat = [[_as_float(st[i][j], f"state[{h}][{i}][{j}]") * g for j in range(s_v)]
                 for i in range(s_k)]

        # sk = sum_rows(s * k): sk[j] = Σ_i s[i,j]·k[i]
        sk = [0.0] * s_v
        for j in range(s_v):
            acc = 0.0
            for i in range(s_k):
                acc += s_mat[i][j] * k_h[i]
            sk[j] = acc

        # d = (v - sk) * beta
        d = [(v_h[j] - sk[j]) * b for j in range(s_v)]

        # s += k ⊗ d: s[i,j] += k[i]·d[j]
        for i in range(s_k):
            ki = k_h[i]
            row = s_mat[i]
            for j in range(s_v):
                row[j] += ki * d[j]

        # out = sum_rows(s * q_scaled): out[j] = Σ_i s[i,j]·(q[i]·scale)
        out_h = [0.0] * s_v
        for j in range(s_v):
            acc = 0.0
            for i in range(s_k):
                acc += s_mat[i][j] * (q_h[i] * scale)
            out_h[j] = acc

        out.append(out_h)
        new_state.append(s_mat)
    return out, new_state


def gdn_norm_gated(
    output: Sequence[Sequence[float]],
    ssm_norm: Sequence[float],
    z: Sequence[Sequence[float]],
    eps: float = GDN_EPS,
) -> List[List[float]]:
    """GDN 输出门控归一（sigmoid 门，不是 silu）。

    对应 qwen4exp.cpp:476-486 ``build_norm_gated``：
    ``y[h][d] = rms_norm(output[h], eps, weight=ssm_norm)[d] * sigmoid(z[h][d])``，
    逐 v 头（每头 n=head_v_dim=128），复用 ``rmsnorm.rms_norm``。

    参数：
        output   — [n_v_heads, head_v_dim] 递推输出（``gdn_recurrent_step``）。
        ssm_norm — [head_v_dim] 已折叠 (1+w) 的 gamma（``ssm_norm.weight``）。
        z        — [n_v_heads, head_v_dim] 输出门输入（``gdn_input_project`` 的 z
                   切头后）。
        eps      — RMS eps（≈1e-6）。

    返回 [n_v_heads, head_v_dim]。

    失败方式：形状不符/非数值抛 ``ValueError``。副作用：无。
    """
    out_m = _check_matrix(output, "output")
    z_m = _check_matrix(z, "z")
    w = _check_vector(ssm_norm, "ssm_norm")
    if len(out_m) != len(z_m):
        raise ValueError(f"output 头数 {len(out_m)} != z 头数 {len(z_m)}")
    result: List[List[float]] = []
    for h in range(len(out_m)):
        if len(out_m[h]) != len(w) or len(z_m[h]) != len(w):
            raise ValueError(
                f"第 {h} 头维度与 ssm_norm 长度 {len(w)} 不符："
                f"output={len(out_m[h])}, z={len(z_m[h])}"
            )
        normed = rms_norm(out_m[h], eps, w)
        result.append([normed[d] * _sigmoid(z_m[h][d]) for d in range(len(w))])
    return result
