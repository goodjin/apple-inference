"""Qwen4 PLE（per-layer embedding）n-gram 哈希与注入图的标量 CPU 数值参照（卡 G00-pre）。

冻结四块缺口中的「PLE 哈希 / 注入」一块，供 G02 对拍。只用标准库（math），
norm 复用同包已合入的 ``rmsnorm.rms_norm``、``activation.silu``、``matmul.matmul``。

权威源（本机 llama.cpp 树，逐行核对 2026-12-23）：

- **n-gram 哈希**：``src/models/qwen4exp.cpp:1066-1127``
  ``llm_graph_input_ple::set_input``：
    - 每个 token 构造 ``ctx[0..n_gram-1]``：``ctx[0]`` = 当前 token；
      ``ctx[s]``（s=1..n_gram-1）= 往前第 s 个前驱 token（取自 attention
      KV cells，``get_prev_tokens``，llama-kv-cache.cpp:1836-1885）。
    - 前驱缺失（序列开头之前/无缓存 cell，源码 ``t < 0``）或前驱是 PLE
      EOS（``ple.eos_token_id``，**主模型实测 248044，不是 tokenizer 的
      eos 248046**）→ ``cut``，从该位置起及更早全部写成 EOS（源码
      ``cut = cut || t < 0 || t == eos; ctx[s] = cut ? eos : t``）。当前
      token 自身是 EOS 不截断自己的上下文。
    - **位置 0（无历史窗口）口径**（设计稿 §10.2-⑰，本卡查源码定案）：
      ``get_prev_tokens`` 对 ``p = pos - d < 0`` 的位置直接留
      ``LLAMA_TOKEN_NULL (-1)``（llama-kv-cache.cpp:1872-1875）；
      ``set_input`` 把 ``t < 0`` 视为 cut → 全部前导位写成 EOS。
      所以位置 0 的窗口是 ``[token, 248044, 248044]``（**不是 pad，也不是
      248046**）；位置 1 是 ``[token, prev0, 248044]``。
    - 混合：``mixed_n = (ctx[0]*m[0]) ^ ... ^ (ctx[n-1]*m[n-1])``（uint64
      乘回绕 + XOR），对 n=2..n_gram 各算一次；第 n 档占
      ``heads_per_ngram`` 个头（基址 ``(n-2)*heads_per_ngram``），
      ``row[h] = mixed_n % head_vocab_sizes[h] + head_offsets[h]``。
      主模型：ngram_size=3、heads_per_ngram=8 → n_heads=16（n=2 的 8 头 +
      n=3 的 8 头）。
    - 真实 KV 常量（只读 ``Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`` 核对，
      2026-12-23）：``ple.layer_multipliers=[23703573157769, 20109073645365,
      8052911324071]``、``ple.head_offsets`` 16 项首 0、``ple.head_vocab_sizes``
      16 项、``ple.eos_token_id=248044``、``ple.image_token_id=248056``。
      见本模块常量与 ``.runs/G00-pre/`` 记录。
- **注入图**：``qwen4exp.cpp:1206-1294`` ``build_ple``：
    1. ``key = ple_key @ ple_emb``（[8192, T]），``value = ple_value @ ple_emb``
       （[2048, T]）；``ple_emb`` 是 16 个头 × 128 维 = 2048 拼接。
    2. ``grouped_norm(x, w)``：reshape [n_embd, hc, T]，对每流按 n_embd 维
       RMSNorm（eps=1e-6）后乘 w 的对应流切片（w 折叠 [n_embd, hc]，存储
       顺序流优先：流 c 占 [c*n_embd:(c+1)*n_embd]）。``key`` 与 ``query``
       （query 输入 = 当前 hidden/res_hc）各做一次。
    3. ``s[c] = Σ_d key_norm[c][d] * query_norm[c][d] / sqrt(n_embd)``（逐流
       点积后乘 1/sqrt(2048)，:1225-1228）。
    4. ``gate[c] = sigmoid(sgn(s[c]) * sqrt(clamp(|s[c]|, 1e-6, inf)))``
       （signed-sqrt 门，:1229-1233；``sgn(0)=0`` → gate=0.5）。
    5. ``gated[c][d] = value[d] * gate[c]``（value 广播到各流，:1236-1241）。
    6. ``normalized = grouped_norm(gated, ple_norm_conv)``（:1243-1248，仍是
       逐流 n_embd 维 RMSNorm）。
    7. depthwise 因果膨胀卷积（核宽 4、膨胀 = ngram_size = 3、历史
       (4-1)*3 = 9 步，:1250-1289）：
       ``out[ch, t] = Σ_{k=0}^{3} kernel[ch][k] * padded[t + k*3][ch]``
       （padded = 9 步历史 + 当前块；GGUF ``ple_conv1d`` dims {4, 8192}：
       ne0=4 为核宽、ne1=8192 为通道）；之后 ``silu``。
    8. 三路相加：``out = hidden + (gated + silu(conv_out))``（:1294）。

容器口径同已合入 scalar 模块：只接受 list/tuple，非数值/形状不符抛
``ValueError``（信息带位置）。全程 f64 顺序累加，不修改入参，无副作用。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .activation import silu
from .matmul import matmul
from .rmsnorm import rms_norm

__all__ = [
    "ple_context",
    "ple_hash_rows",
    "ple_conv_step",
    "ple_inject",
    "QWEN4_PLE_LAYER_MULTIPLIERS",
    "QWEN4_PLE_HEAD_OFFSETS",
    "QWEN4_PLE_HEAD_VOCAB_SIZES",
    "QWEN4_PLE_EOS_TOKEN_ID",
    "QWEN4_PLE_IMAGE_TOKEN_ID",
    "QWEN4_PLE_NGRAM_SIZE",
    "QWEN4_PLE_HEADS_PER_NGRAM",
    "QWEN4_PLE_CONV_KERNEL",
    "QWEN4_PLE_N_EMBD",
    "QWEN4_PLE_HC",
    "QWEN4_PLE_HEAD_DIM",
]

# 真实主模型 KV（Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf，只读核对 2026-12-23）
QWEN4_PLE_LAYER_MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
QWEN4_PLE_HEAD_OFFSETS = (
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444,
    150002747,
)
QWEN4_PLE_HEAD_VOCAB_SIZES = (
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169,
    10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271,
    10000303, 10000339,
)
QWEN4_PLE_EOS_TOKEN_ID = 248044       # qwen4exp.ple.eos_token_id（≠ tokenizer eos 248046）
QWEN4_PLE_IMAGE_TOKEN_ID = 248056     # qwen4exp.ple.image_token_id
QWEN4_PLE_NGRAM_SIZE = 3
QWEN4_PLE_HEADS_PER_NGRAM = 8
QWEN4_PLE_CONV_KERNEL = 4
QWEN4_PLE_N_EMBD = 2048
QWEN4_PLE_HC = 4
QWEN4_PLE_HEAD_DIM = 128

_U64_MASK = (1 << 64) - 1


def _as_float(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} 不是数值（实际类型 {type(value).__name__}）")
    return float(value)


def _as_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} 必须是整数（实际类型 {type(value).__name__}）")
    return value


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


def ple_context(
    token: int,
    prev_tokens: Sequence[int] = (),
    n_gram: int = QWEN4_PLE_NGRAM_SIZE,
    eos: int = QWEN4_PLE_EOS_TOKEN_ID,
) -> List[int]:
    """构造 PLE n-gram 窗口 ``ctx[0..n_gram-1]``（含 EOS/缺失截断）。

    对应 qwen4exp.cpp:1099-1110。位置 0 无历史窗口时（``prev_tokens=()``）
    返回 ``[token, eos, eos]``（缺失前驱读作 PLE EOS 248044，不是 pad/248046；
    源码 ``t < 0`` 即 cut，见模块 docstring）。

    参数：
        token       — 当前 token id（自身是 EOS 也不截断自己的上下文）。
        prev_tokens — 前驱 token，**由近到远**（prev_tokens[0] = 前一个 token，
                      prev_tokens[1] = 前两个 token ...）；缺失位置可少传，
                      或传负数/None 表示无 cell。
                      与 ``get_prev_tokens``（llama-kv-cache.cpp:1836-1889）的
                      换算：该函数原始缓冲 ``res[i*n+j]`` 是**最旧在前**
                      （``d = n - j``：j=0 是往前 n 个，j=n-1 是最近前驱），
                      ``set_input`` 取 ``prev[i*n_prev + (n_prev - s)]``
                      （qwen4exp.cpp:1107）；本函数接口取 nearest-first，
                      即 ``prev_tokens[s-1] == res[i*n_prev + (n_prev - s)]``。
                      （注：找茬任务书里“j=0 是最近前驱”的说法与源码相反，
                      以源码为准，见 REPORT.md「评审后修复」。）
        n_gram      — 窗口长度（主模型 3）。
        eos         — PLE EOS token id（主模型 248044）。

    返回长度 n_gram 的 list[int]：``[token, ctx1, ctx2, ...]``。

    失败方式：n_gram < 2、token 非整数抛 ``ValueError``。副作用：无。
    """
    tok = _as_int(token, "token")
    if not isinstance(n_gram, int) or isinstance(n_gram, bool) or n_gram < 2:
        raise ValueError(f"n_gram 必须为 >= 2 的整数，收到 {n_gram!r}")
    if not isinstance(prev_tokens, (list, tuple)):
        raise ValueError(
            f"prev_tokens 必须是 list 或 tuple，实际是 {type(prev_tokens).__name__}"
        )
    prev = list(prev_tokens)
    ctx = [tok]
    cut = False
    for s in range(1, n_gram):
        t = None
        if not cut:
            if s - 1 < len(prev):
                t = prev[s - 1]
                if t is not None:
                    t = _as_int(t, f"prev_tokens[{s - 1}]")
        if cut or t is None or t < 0 or t == eos:
            cut = True
            ctx.append(eos)
        else:
            ctx.append(t)
    return ctx


def ple_hash_rows(
    ctx_tokens: Sequence[int],
    layer_multipliers: Sequence[int] = QWEN4_PLE_LAYER_MULTIPLIERS,
    head_vocab_sizes: Sequence[int] = QWEN4_PLE_HEAD_VOCAB_SIZES,
    head_offsets: Sequence[int] = QWEN4_PLE_HEAD_OFFSETS,
    n_gram: Optional[int] = None,
    heads_per_ngram: int = QWEN4_PLE_HEADS_PER_NGRAM,
) -> List[int]:
    """PLE n-gram 哈希行号：``row[h] = mixed_n % vocab[h] + offset[h]``。

    对应 qwen4exp.cpp:1112-1122：对 n = 2..n_gram，
    ``mixed_n = (ctx[0]*m[0]) ^ ... ^ (ctx[n-1]*m[n-1])``（uint64 回绕），
    第 n 档占 ``heads_per_ngram`` 个头，基址 ``(n-2)*heads_per_ngram``。
    行号直接交给 ``gguf/lookup/ple.py:lookup_ple_embedding`` 取表。

    参数：
        ctx_tokens       — 长度 n_gram 的窗口（``ple_context`` 的输出；ctx[0]
                           当前 token，ctx[s] 往前第 s 个）。
        layer_multipliers— [n_gram] uint64 乘子（真实 KV 默认值见常量）。
        head_vocab_sizes — [n_heads] 每头词表大小。
        head_offsets     — [n_heads] 每头行偏移。
        n_gram           — 窗口长度；None 时取 ``len(ctx_tokens)``。
        heads_per_ngram  — 每档 n 的头数（主模型 8 → n_heads=16）。

    返回 list[int]，长度 ``(n_gram-1)*heads_per_ngram``（主模型 16）。

    失败方式：长度不符（ctx/multipliers/vocab/offsets 与 n_gram、
    heads_per_ngram 不一致）、非整数抛 ``ValueError``。副作用：无。
    """
    if not isinstance(ctx_tokens, (list, tuple)):
        raise ValueError(
            f"ctx_tokens 必须是 list 或 tuple，实际是 {type(ctx_tokens).__name__}"
        )
    if n_gram is None:
        n_gram = len(ctx_tokens)
    if not isinstance(n_gram, int) or isinstance(n_gram, bool) or n_gram < 2:
        raise ValueError(f"n_gram 必须为 >= 2 的整数，收到 {n_gram!r}")
    if len(ctx_tokens) != n_gram:
        raise ValueError(f"ctx_tokens 长度 {len(ctx_tokens)} != n_gram={n_gram}")
    ctx = [_as_int(t, f"ctx_tokens[{i}]") for i, t in enumerate(ctx_tokens)]
    m = [_as_int(v, f"layer_multipliers[{i}]") for i, v in enumerate(layer_multipliers)]
    if len(m) < n_gram:
        raise ValueError(f"layer_multipliers 长度 {len(m)} < n_gram={n_gram}")
    if not isinstance(heads_per_ngram, int) or isinstance(heads_per_ngram, bool) or heads_per_ngram <= 0:
        raise ValueError(f"heads_per_ngram 必须为正整数，收到 {heads_per_ngram!r}")
    n_heads = (n_gram - 1) * heads_per_ngram
    vocab = [_as_int(v, f"head_vocab_sizes[{i}]") for i, v in enumerate(head_vocab_sizes)]
    offs = [_as_int(v, f"head_offsets[{i}]") for i, v in enumerate(head_offsets)]
    if len(vocab) != n_heads or len(offs) != n_heads:
        raise ValueError(
            f"head_vocab_sizes/head_offsets 长度 ({len(vocab)}/{len(offs)}) "
            f"必须等于 (n_gram-1)*heads_per_ngram={n_heads}"
        )
    for h in range(n_heads):
        if vocab[h] <= 0:
            raise ValueError(f"head_vocab_sizes[{h}] 必须 > 0，收到 {vocab[h]}")
        if offs[h] < 0:
            raise ValueError(f"head_offsets[{h}] 不能为负，收到 {offs[h]}")

    rows: List[int] = []
    for n in range(2, n_gram + 1):
        # uint64 回绕：每个乘积与 XOR 都在 64 位内
        mixed = (ctx[0] * m[0]) & _U64_MASK
        for j in range(1, n):
            mixed ^= (ctx[j] * m[j]) & _U64_MASK
        base = (n - 2) * heads_per_ngram
        for g in range(heads_per_ngram):
            h = base + g
            rows.append(mixed % vocab[h] + offs[h])
    return rows


def ple_conv_step(
    x: Sequence[Sequence[float]],
    conv_hist: Sequence[Sequence[float]],
    kernel: Sequence[Sequence[float]],
    kernel_size: int = QWEN4_PLE_CONV_KERNEL,
    dilation: int = QWEN4_PLE_NGRAM_SIZE,
) -> Tuple[List[List[float]], List[List[float]]]:
    """PLE depthwise 因果膨胀卷积（+ silu）与历史滚动更新。

    对应 qwen4exp.cpp:1250-1289：``out[ch, t] = silu(Σ_{k=0}^{K-1}
    kernel[ch][k] * padded[t + k*dil][ch])``，``padded = conv_hist + x``，
    ``conv_hist`` 长度 ``(K-1)*dil``（主模型 9，oldest-first）。tap k=0 读
    最旧历史（t-(K-1)*dil），tap k=K-1 读当前 token（t）。

    参数：
        x           — [T, hc_dim] 归一后的 gated value（T>=1）。
        conv_hist   — [(K-1)*dil, hc_dim] 历史（最旧在前；清零可重放）。
        kernel      — [hc_dim, K] 每通道 K 个 tap（GGUF ``ple_conv1d`` dims
                      {4, 8192}：ne0=K=4，ne1=通道）。
        kernel_size — 核宽 K（默认 4）。
        dilation    — 膨胀（= ngram_size，默认 3）。

    返回 (conv_out, new_conv_hist)：
        conv_out      — [T, hc_dim]，已过 ``silu``（源码 :1289）。
        new_conv_hist — [(K-1)*dil, hc_dim] = padded 最后 hist_len 行。

    失败方式：形状不符/非数值抛 ``ValueError``。副作用：无。
    """
    x_m = _check_matrix(x, "x")
    hist = _check_matrix(conv_hist, "conv_hist")
    ker = _check_matrix(kernel, "kernel")
    if not isinstance(kernel_size, int) or isinstance(kernel_size, bool) or kernel_size <= 0:
        raise ValueError(f"kernel_size 必须为正整数，收到 {kernel_size!r}")
    if not isinstance(dilation, int) or isinstance(dilation, bool) or dilation <= 0:
        raise ValueError(f"dilation 必须为正整数，收到 {dilation!r}")
    hist_len = (kernel_size - 1) * dilation
    channels = len(x_m[0])
    if len(ker) != channels:
        raise ValueError(f"kernel 行数 {len(ker)} != 通道数 {channels}")
    if len(ker[0]) != kernel_size:
        raise ValueError(f"kernel 列数 {len(ker[0])} != kernel_size={kernel_size}")
    if len(hist) != hist_len:
        raise ValueError(f"conv_hist 行数 {len(hist)} 必须为 (K-1)*dil={hist_len}")
    if len(hist[0]) != channels:
        raise ValueError(f"conv_hist 通道数 {len(hist[0])} != {channels}")

    t_len = len(x_m)
    padded = [list(r) for r in hist] + [list(r) for r in x_m]
    raw: List[List[float]] = []
    for t in range(t_len):
        row: List[float] = []
        for ch in range(channels):
            acc = 0.0
            for k in range(kernel_size):
                acc += padded[t + k * dilation][ch] * ker[ch][k]
            row.append(acc)
        raw.append(row)
    out = [silu(r) for r in raw]
    new_hist = [list(r) for r in padded[t_len:t_len + hist_len]]
    return out, new_hist


def ple_inject(
    hidden: Sequence[Sequence[Sequence[float]]],
    ple_emb: Sequence[Sequence[float]],
    ple_key: Sequence[Sequence[float]],
    ple_value: Sequence[Sequence[float]],
    ple_norm_key: Sequence[float],
    ple_norm_query: Sequence[float],
    ple_norm_conv: Sequence[float],
    ple_conv1d: Sequence[Sequence[float]],
    conv_hist: Sequence[Sequence[float]],
    eps: float = 1e-6,
    n_embd: int = QWEN4_PLE_N_EMBD,
    hc: int = QWEN4_PLE_HC,
    kernel_size: int = QWEN4_PLE_CONV_KERNEL,
    dilation: int = QWEN4_PLE_NGRAM_SIZE,
) -> Tuple[List[List[List[float]]], List[List[float]]]:
    """PLE 注入图（层 1）：key/value 投影 → signed-sqrt 门 → 卷积归一 → 因果膨胀卷积 → 三路相加。

    逐条对应 qwen4exp.cpp:1206-1294（见模块 docstring 第 1-8 步）。
    所有 norm 的权重按「已折叠 (1+w)」传入，存储布局流优先（流 c 占
    ``[c*n_embd:(c+1)*n_embd]``，共 hc*n_embd = 8192）。

    参数：
        hidden       — [T, hc, n_embd] 当前 res_hc（PLE 在 HC mix 之前注入，
                       每个 HC 流一份 hidden）。
        ple_emb      — [T, n_heads*head_dim] = [T, 2048] 查表结果（16 头 ×128
                       拼接，行号由 ``ple_hash_rows`` 给出）。
        ple_key      — [hc*n_embd, 2048] = [8192, 2048]（GGUF ple_key.weight
                       [2048, 8192] 的 ggml 行序）。
        ple_value    — [2048, 2048]（GGUF ple_value.weight）。
        ple_norm_key — [8192] 折叠 gamma（ple_norm_key.weight）。
        ple_norm_query — [8192] 折叠 gamma。
        ple_norm_conv  — [8192] 折叠 gamma。
        ple_conv1d   — [8192, K] 每通道 K 个 tap（GGUF dims {4, 8192}）。
        conv_hist    — [(K-1)*dil, 8192] 卷积历史（最旧在前；清零可重放）。
        eps          — RMS eps（≈1e-6）。
        n_embd / hc / kernel_size / dilation — 默认主模型 2048 / 4 / 4 / 3。

    返回 (new_hidden, new_conv_hist)：
        new_hidden    — [T, hc, n_embd] = hidden + (gated + silu(conv_out))。
        new_conv_hist — [(K-1)*dil, 8192] 供下一块继续。

    失败方式：形状不符/非数值抛 ``ValueError``（信息带位置）。副作用：无。
    """
    hid = [[_check_vector(hidden[t][c], f"hidden[{t}][{c}]") for c in range(len(hidden[t]))]
           for t in range(len(hidden))]
    for t, h in enumerate(hid):
        if len(h) != hc:
            raise ValueError(f"hidden[{t}] 的流数 {len(h)} != hc={hc}")
        for c, row in enumerate(h):
            if len(row) != n_embd:
                raise ValueError(f"hidden[{t}][{c}] 长度 {len(row)} != n_embd={n_embd}")
    emb_m = _check_matrix(ple_emb, "ple_emb")
    if len(emb_m) != len(hid):
        raise ValueError(f"ple_emb 的 T ({len(emb_m)}) != hidden 的 T ({len(hid)})")
    key_w = _check_matrix(ple_key, "ple_key")
    val_w = _check_matrix(ple_value, "ple_value")
    nk = _check_vector(ple_norm_key, "ple_norm_key")
    nq = _check_vector(ple_norm_query, "ple_norm_query")
    nc = _check_vector(ple_norm_conv, "ple_norm_conv")
    conv_w = _check_matrix(ple_conv1d, "ple_conv1d")
    hc_dim = hc * n_embd
    if len(key_w) != hc_dim:
        raise ValueError(f"ple_key 行数 {len(key_w)} != hc*n_embd={hc_dim}")
    if len(val_w) != n_embd:
        raise ValueError(f"ple_value 行数 {len(val_w)} != n_embd={n_embd}")
    if len(nk) != hc_dim or len(nq) != hc_dim or len(nc) != hc_dim:
        raise ValueError(
            f"ple_norm_* 长度 ({len(nk)}/{len(nq)}/{len(nc)}) 必须等于 hc*n_embd={hc_dim}"
        )
    if len(conv_w) != hc_dim:
        raise ValueError(f"ple_conv1d 行数 {len(conv_w)} != hc*n_embd={hc_dim}")
    if len(emb_m[0]) != len(key_w[0]) or len(emb_m[0]) != len(val_w[0]):
        raise ValueError(
            f"ple_emb 维度 {len(emb_m[0])} 与 ple_key/ple_value 列数 "
            f"({len(key_w[0])}/{len(val_w[0])}) 不符"
        )

    def grouped_norm(flat: List[float], w: List[float]) -> List[float]:
        out: List[float] = []
        for c in range(hc):
            seg = flat[c * n_embd:(c + 1) * n_embd]
            wseg = w[c * n_embd:(c + 1) * n_embd]
            out.extend(rms_norm(seg, eps, wseg))
        return out

    inv_sqrt = 1.0 / math.sqrt(float(n_embd))
    new_hidden: List[List[List[float]]] = []
    normed_rows: List[List[float]] = []
    gated_rows: List[List[float]] = []
    for t in range(len(hid)):
        key_flat = matmul([emb_m[t]], key_w)[0]
        value = matmul([emb_m[t]], val_w)[0]
        key_n = grouped_norm(key_flat, nk)
        hidden_flat = [hid[t][c][d] for c in range(hc) for d in range(n_embd)]
        query_n = grouped_norm(hidden_flat, nq)

        gate: List[float] = []
        for c in range(hc):
            acc = 0.0
            base = c * n_embd
            for d in range(n_embd):
                acc += key_n[base + d] * query_n[base + d]
            s = acc * inv_sqrt
            mag = math.sqrt(max(abs(s), 1e-6))
            sgn = 1.0 if s > 0.0 else (-1.0 if s < 0.0 else 0.0)
            gate.append(_sigmoid(sgn * mag))

        gated_flat = [value[d] * gate[c] for c in range(hc) for d in range(n_embd)]
        gated_rows.append(gated_flat)
        normed_rows.append(grouped_norm(gated_flat, nc))

    conv_out, new_hist = ple_conv_step(
        normed_rows, conv_hist, conv_w, kernel_size=kernel_size, dilation=dilation
    )
    for t in range(len(hid)):
        hidden_flat = [hid[t][c][d] for c in range(hc) for d in range(n_embd)]
        out_flat = [hidden_flat[i] + gated_rows[t][i] + conv_out[t][i] for i in range(hc_dim)]
        new_hidden.append([
            out_flat[c * n_embd:(c + 1) * n_embd] for c in range(hc)
        ])
    return new_hidden, new_hist
