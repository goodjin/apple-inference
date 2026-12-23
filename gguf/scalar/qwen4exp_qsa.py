"""Qwen4 QSA（稀疏注意力索引）标量 CPU 数值参照（卡 G00-pre，f64 累加）。

冻结四块缺口中的「QSA 池化 + 打分 + top_k + 稀疏读取」，供 G05/G06 对拍。
只用标准库（math），norm/rope/softmax 复用同包已合入参照。

权威源（本机 llama.cpp 树，逐行核对 2026-12-23）：

- ``src/models/qwen4exp.cpp:542-773`` ``build_qsa_top_k`` / ``build_attn_qsa``；
  ``src/llama-memory-hybrid-idx.cpp:273-566`` ``set_input_qsa``（块分组、
  未满块与 tail 的可见性、块位置）。
- **块均值池化**（qwen4exp.cpp:613-633）：indexer cache 里是 raw k（未归一
  未旋转，:598 注释）；按 ``pos // r`` 分块（r = compress_ratios[il] = 4），
  **只有凑满 r 个 cell 的块才被池化**（set_input_qsa ``grp_slots[g] !=
  slots_full`` 跳过未满组）；池化 = 块内 r 个成员逐元素求和后乘 ``1/r``
  （源码先加 r 个 slice 再 scale，本参照同序）。未满的尾块不参与打分，
  它的 cell 指向一个「备用块」，bias 恒为 +1e9 → **永远可见**（不靠分数
  入选，靠 top_k 预算里的 r-1 个尾巴名额 + bias）。
- **索引打分**（qwen4exp.cpp:636-685）：pooled k 做 RMSNorm（``index_k_norm``
  折叠 gamma）+ IMROPE（位置 = 块起始位置 ``blk_pos = block_index * r``，
  四轴同值）；q 由 ``index_q_proj`` 出 4 头 × 128 维，做 RMSNorm
  （``index_q_norm``）+ IMROPE（位置 = token 位置）。打分是 lightning
  indexer：``score[b] = Σ_h relu(Σ_d q[h][d] · k_pooled[b][d])``，
  **relu 在按头求和之前，非 softmax，无头权重**（dump 旁证：
  ``indexer_score-3 = (f32) LIGHTNING_INDEXER(indexer_q-3{128,4,1,1},
  indexer_k-3{128,1,64,1}) = {64,1,1,1}``，只有两个输入，无权重张量，
  gen-clean.out:4951）。q/k 的 norm 与 rope 由调用方用 ``rmsnorm.rms_norm``
  与 ``rope.rope`` 复用完成，本模块只做打分。
- **top_k 预算与块边界**（qwen4exp.cpp:727-748）：score 先按块展开到每个
  cell（块内 cell 同分），加上 bias（未满尾块 +1e9，遮罩/未来 cell 为
  -inf，正常块 0，:679-697、set_input_qsa:551-566），再对展开后的
  n_kv 个 cell 取 ``width = min(n_kv, indexer_top_k + r - 1) = min(n_kv,
  2051)`` 个（``ggml_top_k``）。预算含整块 + r-1 个尾巴名额，所以切在
  块边界上。
- **并列规则（冻结，待 G05 用 dump 验证）**：``ggml_top_k`` 的 CPU 实现用
  ``std::partial_sort`` + ``cmp_top_k{data[a] > data[b]}``（ops.cpp:8550-8583），
  对同分元素顺序是未定义行为。本参照冻结为「**同分取低 index**」（与
  ``moe_route.py`` 的并列规则一致），排序键 ``(-score, index)``。
  **待核实 §10.2-⑯ / 待核实 ①**：G05 卡需用 dump 或人工构造并列样本
  核对一次，若 llama.cpp 实际给出别的顺序再改此规则。
- **稀疏注意力读取**（qwen4exp.cpp:750-840）：把 KV cache 按 top_k 索引
  挖出，只在选中 cell 上做 GQA 注意力（``build_attn_mha`` + top_k mask，
  kq_scale = 1/sqrt(256) = 0.0625，hparams.f_attention_scale == 0 时）。
  有效可见 = 被选中 ∩ 原因果 mask（未来 cell 仍被原 mask 遮住）。
  本参照按「选中集合的直接计算 + 因果遮罩（cell index > query 位置不可见）」
  实现，假定标量场景下 cell index 即 token 位置。

容器口径同已合入 scalar 模块：只接受 list/tuple，非数值/形状不符抛
``ValueError``（信息带位置）。全程 f64 顺序累加，不修改入参，无副作用。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

__all__ = [
    "qsa_pool",
    "qsa_score",
    "qsa_expand_scores",
    "qsa_top_k",
    "qsa_sparse_attn",
    "QSA_RATIO",
    "QSA_TOP_K",
    "QSA_INDEXER_HEADS",
    "QSA_INDEXER_DIM",
    "QSA_TAIL_BIAS",
    "QSA_KQ_SCALE",
]

# 主模型实测常量（docs/engine/design/G-engine.md §2、§5.2 与模型 KV）
QSA_RATIO = 4            # compress_ratios 在 ATTN 层为 4
QSA_TOP_K = 2048         # attention.indexer.top_k
QSA_INDEXER_HEADS = 4    # attention.indexer.head_count
QSA_INDEXER_DIM = 128    # attention.indexer.key_length
QSA_TAIL_BIAS = 1e9      # set_input_qsa:551 未满尾块/备用块 bias（有限大值）
QSA_KQ_SCALE = 1.0 / 16.0  # 1/sqrt(n_embd_head=256)，qwen4exp.cpp:838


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


def qsa_pool(
    k_raw: Sequence[Sequence[float]],
    ratio: int = QSA_RATIO,
) -> List[List[float]]:
    """QSA 块均值池化：只池化凑满 ratio 个 cell 的整块（未满尾块不池化）。

    对应 qwen4exp.cpp:613-633 与 set_input_qsa 的块分组（见模块 docstring）。
    对每块 b（cell ``b*ratio .. b*ratio+ratio-1``）逐元素求和后乘 ``1/ratio``；
    求和顺序 = 成员下标升序（与源码按 slice 0..r-1 相加一致）。

    参数：
        k_raw — [n_kv, idx_dim] indexer cache 里的 raw key（未 norm、未 rope）。
        ratio — 块大小（ATTN 层 compress_ratios = 4）。

    返回：
        pooled — [n_blocks, idx_dim]，``n_blocks = n_kv // ratio``（**只含整块**）。
        若 ``n_kv < ratio`` 返回空列表 ``[]``（该序列没有任何整块，所有 cell
        都是永远可见的尾块）。

    未满尾块（``n_kv % ratio`` 个 cell）的语义：不参与打分，bias 为
    ``QSA_TAIL_BIAS``（+1e9）恒可见，由 ``qsa_expand_scores`` 填入。
    ``qsa_score`` 只对整块打分，尾块不产生 block score。

    失败方式：ratio <= 0、k_raw 形状非法/非数值抛 ``ValueError``。副作用：无。
    """
    if not isinstance(ratio, int) or isinstance(ratio, bool) or ratio <= 0:
        raise ValueError(f"ratio 必须为正整数，收到 {ratio!r}")
    k = _check_matrix(k_raw, "k_raw")
    idx_dim = len(k[0])
    n_blocks = len(k) // ratio
    inv = 1.0 / float(ratio)
    pooled: List[List[float]] = []
    for b in range(n_blocks):
        acc = [0.0] * idx_dim
        for i in range(ratio):
            row = k[b * ratio + i]
            for d in range(idx_dim):
                acc[d] += row[d]
        pooled.append([v * inv for v in acc])
    return pooled


def qsa_score(
    q: Sequence[Sequence[float]],
    k_pooled: Sequence[Sequence[float]],
) -> List[float]:
    """lightning indexer 打分：``score[b] = Σ_h relu(Σ_d q[h][d] · k_pooled[b][d])``。

    对应 qwen4exp.cpp:636-685（LIGHTNING_INDEXER）：逐头点积 → relu → 按头
    求和；**非 softmax，无头权重**。输入应为已做过 RMSNorm + IMROPE 的值
    （q 每头一个 128 维向量；pooled k 单头 128 维，4 个 q 头共享）。
    调用方复用 ``rmsnorm.rms_norm`` 与 ``rope.rope`` 准备：
      - pooled k：``rms_norm(pooled[b], eps, index_k_norm折叠)`` →
        ``rope(..., pos=block_index*ratio, n_dims_rot=64, freq_base=1e7,
        sections=[11,11,10,0])``（位置 = 块起始位置）；
      - q[h]：``rms_norm(q[h], eps, index_q_norm折叠)`` →
        ``rope(..., pos=token_pos, ...)``。

    参数：
        q        — [n_idx_h, idx_dim]（主模型 n_idx_h=4, idx_dim=128）。
        k_pooled — [n_blocks, idx_dim] 已 norm + rope 的池化 key。

    返回：
        score — [n_blocks]，每个整块一个分数（非负）。

    失败方式：形状不符（q 与 k_pooled 的 idx_dim 不等）/非数值抛
    ``ValueError``。副作用：无。
    """
    q_m = _check_matrix(q, "q")
    k_m = _check_matrix(k_pooled, "k_pooled")
    idx_dim = len(k_m[0])
    if len(q_m[0]) != idx_dim:
        raise ValueError(f"q 的维度 {len(q_m[0])} != k_pooled 的维度 {idx_dim}")
    scores: List[float] = []
    for b in range(len(k_m)):
        kb = k_m[b]
        total = 0.0
        for h in range(len(q_m)):
            qh = q_m[h]
            dot = 0.0
            for d in range(idx_dim):
                dot += qh[d] * kb[d]
            # relu 在按头求和之前（源码先 ggml_relu 再逐头相加）
            if dot > 0.0:
                total += dot
        scores.append(total)
    return scores


def qsa_expand_scores(
    block_scores: Sequence[float],
    n_kv: int,
    ratio: int = QSA_RATIO,
    mask: Optional[Sequence[float]] = None,
    tail_bias: float = QSA_TAIL_BIAS,
) -> List[float]:
    """把块分数展开成每 cell 分数，并给未满尾块填 +1e9 可见 bias。

    对应 qwen4exp.cpp:679-697 的 expanded 构造与 set_input_qsa 的 bias：
      - 整块 b 的 cell（``b*ratio .. b*ratio+ratio-1``）取 ``block_scores[b]``；
      - 未满尾块的 cell（下标 >= n_blocks*ratio）取 ``tail_bias``（+1e9，
        恒可见）；
      - 若给 ``mask``（[n_kv] float，可见为 0、遮罩/未来为 -inf），逐 cell
        相加（对应源码 ``expanded + kq_mask``）。

    参数：
        block_scores — [n_blocks] ``qsa_score`` 的输出，n_blocks 必须等于
                       ``n_kv // ratio``。
        n_kv         — cell 总数（= 已缓存 token 数）。
        ratio        — 块大小（默认 4）。
        mask         — 预留参数：可选 [n_kv] 注意力遮罩加数（0 或 -inf）。
                       当前唯一调用方 ``qsa_sparse_attn`` 不传它，而是用
                       ``q_pos`` 做因果过滤——二者等价（未来 cell 加 -inf
                       与直接剔除该 cell 结果一致）。保留 arg 作接口完整性。
        tail_bias    — 未满尾块 bias（默认 +1e9）。

    返回 [n_kv] 展开分数。

    失败方式：长度不符/非数值抛 ``ValueError``。副作用：无。
    """
    if not isinstance(n_kv, int) or isinstance(n_kv, bool) or n_kv < 0:
        raise ValueError(f"n_kv 必须为非负整数，收到 {n_kv!r}")
    if not isinstance(ratio, int) or isinstance(ratio, bool) or ratio <= 0:
        raise ValueError(f"ratio 必须为正整数，收到 {ratio!r}")
    bs = [_as_float(v, f"block_scores[{i}]") for i, v in enumerate(block_scores)]
    n_full = n_kv // ratio
    if len(bs) != n_full:
        raise ValueError(
            f"block_scores 长度 {len(bs)} != n_kv//ratio={n_full}（n_kv={n_kv}, ratio={ratio}）"
        )
    if mask is not None:
        mk = _check_vector(mask, "mask")
        if len(mk) != n_kv:
            raise ValueError(f"mask 长度 {len(mk)} != n_kv={n_kv}")
    else:
        mk = None
    expanded: List[float] = []
    for c in range(n_kv):
        v = bs[c // ratio] if c < n_full * ratio else float(tail_bias)
        if mk is not None:
            v = v + mk[c]
        expanded.append(v)
    return expanded


def qsa_top_k(
    scores: Sequence[float],
    top_k: int = QSA_TOP_K,
    ratio: int = QSA_RATIO,
) -> List[int]:
    """QSA top_k 选择：预算 ``width = min(n_kv, top_k + ratio - 1)``，同分取低 index。

    对应 qwen4exp.cpp:727-748 ``ggml_top_k(expanded, width)``。``scores`` 是
    ``qsa_expand_scores`` 产出的展开后每 cell 分数（已含 +1e9 尾块 bias 与
    -inf 遮罩）。

    冻结规则（**待 G05 用 dump 验证**，见模块 docstring 与设计稿 §10.2-⑯）：
      - 排序键 ``(-score, index)``：分数降序，**同分取低 index**；
      - 返回前 ``width`` 个 cell 下标；
      - ``width = min(n_kv, top_k + ratio - 1)``（默认 min(n_kv, 2051)），
        预算含整块 + ratio-1 个尾巴名额，切在块边界上。

    参数：
        scores — [n_kv] 展开后每 cell 分数。
        top_k  — indexer_top_k（默认 2048）。
        ratio  — 块大小（默认 4）。

    返回 list[int]（长度 width，按分数降序、同分 index 升序）。

    失败方式：空 scores、top_k <= 0、ratio <= 0、非数值抛 ``ValueError``。
    副作用：无。
    """
    sc = _check_vector(scores, "scores")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError(f"top_k 必须为正整数，收到 {top_k!r}")
    if not isinstance(ratio, int) or isinstance(ratio, bool) or ratio <= 0:
        raise ValueError(f"ratio 必须为正整数，收到 {ratio!r}")
    n = len(sc)
    width = min(n, top_k + ratio - 1)
    order = list(range(n))
    order.sort(key=lambda i: (-sc[i], i))
    return order[:width]


def qsa_sparse_attn(
    q: Sequence[Sequence[float]],
    k: Sequence[Sequence[Sequence[float]]],
    v: Sequence[Sequence[Sequence[float]]],
    selected: Sequence[int],
    q_pos: int,
    kq_scale: float = QSA_KQ_SCALE,
    n_head_kv: int = 2,
) -> List[List[float]]:
    """QSA 稀疏注意力（单 query token）：只在选中 cell 上算 GQA 注意力 + 因果遮罩。

    对应 qwen4exp.cpp:750-840 ``build_attn_qsa`` + ``build_attn_mha``：
    有效可见集合 = ``selected`` 中满足 ``cell <= q_pos`` 的 cell（原因果
    mask 仍生效：未来 cell 即使被 top_k 选中也不可见）；在可见集合上做
    GQA（16 个 q 头共享 2 个 kv 头，q 头 h 用 kv 头 ``h // (n_head //
    n_head_kv)``），softmax 含 ``kq_scale``（1/sqrt(256)=0.0625）。

    参数：
        q        — [n_head, head_dim] 单 token 查询。
        k        — [n_kv, n_head_kv, head_dim] KV cache 的 K。
        v        — [n_kv, n_head_kv, head_dim] KV cache 的 V。
        selected — top_k 选中的 cell 下标（``qsa_top_k`` 输出）。
        q_pos    — 查询 token 位置；标量参照假定 cell 下标 == token 位置，
                   故 ``cell > q_pos`` 不可见。**该假定仅对单序列连续生成
                   有效**（无序列复用/跳跃）；多序列或 §4.3 的 rollback
                   场景 cell↔位置映射会偏，届时需改为传真实位置表
                   （找茬 N4，设计稿 §10.2 已登记）。
        kq_scale — 注意力缩放（默认 1/16，qwen4exp.cpp:838）。
        n_head_kv— KV 头数（默认 2）。

    返回 [n_head, head_dim]。

    失败方式：形状不符/非数值/``selected`` 为空或越界/没有可见 cell 抛
    ``ValueError``（无可见 cell 时源码 softmax 得 NaN，这里显式拒绝）。
    副作用：无。
    """
    q_m = _check_matrix(q, "q")
    n_head = len(q_m)
    head_dim = len(q_m[0])
    if not isinstance(n_head_kv, int) or isinstance(n_head_kv, bool) or n_head_kv <= 0:
        raise ValueError(f"n_head_kv 必须为正整数，收到 {n_head_kv!r}")
    if n_head % n_head_kv != 0:
        raise ValueError(f"n_head ({n_head}) 必须能被 n_head_kv ({n_head_kv}) 整除")
    group = n_head // n_head_kv

    if not isinstance(k, (list, tuple)) or len(k) == 0:
        raise ValueError("k 必须是非空 list/tuple")
    n_kv = len(k)
    k_m: List[List[List[float]]] = []
    v_m: List[List[List[float]]] = []
    if not isinstance(v, (list, tuple)) or len(v) != n_kv:
        raise ValueError(f"v 的 cell 数必须等于 k 的 cell 数 {n_kv}")
    for c in range(n_kv):
        kc = _check_matrix(k[c], f"k[{c}]")
        vc = _check_matrix(v[c], f"v[{c}]")
        if len(kc) != n_head_kv or len(vc) != n_head_kv:
            raise ValueError(
                f"cell {c} 的 kv 头数必须是 {n_head_kv}：k={len(kc)}, v={len(vc)}"
            )
        if len(kc[0]) != head_dim or len(vc[0]) != head_dim:
            raise ValueError(
                f"cell {c} 的 head_dim 必须为 {head_dim}：k={len(kc[0])}, v={len(vc[0])}"
            )
        k_m.append(kc)
        v_m.append(vc)

    sel = []
    for i, c in enumerate(selected):
        if isinstance(c, bool) or not isinstance(c, int):
            raise ValueError(f"selected[{i}] 必须是整数，收到 {type(c).__name__}")
        if c < 0 or c >= n_kv:
            raise ValueError(f"selected[{i}]={c} 越界（n_kv={n_kv}）")
        if c <= q_pos:
            sel.append(c)
    if not sel:
        raise ValueError(
            f"selected 中没有 <= q_pos ({q_pos}) 的可见 cell（selected={list(selected)}）"
        )
    if not isinstance(kq_scale, (int, float)) or isinstance(kq_scale, bool):
        raise ValueError(f"kq_scale 必须是数值，收到 {type(kq_scale).__name__}")
    scale = float(kq_scale)

    out: List[List[float]] = []
    for h in range(n_head):
        kvh = h // group
        qh = q_m[h]
        logits: List[float] = []
        for c in sel:
            dot = 0.0
            kc = k_m[c][kvh]
            for d in range(head_dim):
                dot += qh[d] * kc[d]
            logits.append(dot * scale)
        # softmax（max-subtract, exp, f64 求和）
        mval = max(logits)
        exps = [math.exp(x - mval) for x in logits]
        total = math.fsum(exps)
        probs = [e / total for e in exps]
        out_h = [0.0] * head_dim
        for i, c in enumerate(sel):
            p = probs[i]
            vc = v_m[c][kvh]
            for d in range(head_dim):
                out_h[d] += p * vc[d]
        out.append(out_h)
    return out
