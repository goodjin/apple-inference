"""MoE 路由全链 CPU 数值参照（D06）。

对应 llama.cpp 中 Qwen4-MoE 等模型的 MoE 路由计算：
1. 路由 logits 做 softmax（全专家，无 bias，无 scale）；
2. 取 top-k 个专家；
3. 重归一（权重和归 1）并 clamp。

源码依据（llama.cpp，实读确认）：
- src/models/qwen4exp.cpp:997-1001 — build_moe_ffn 调用，gating=softmax，无 router bias。
- src/llama-graph.cpp:2043-2150 — build_moe_ffn 实现：
  - probs = ggml_soft_max(ctx0, logits)  （全专家 softmax）
  - selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used)
  - weights = ggml_get_rows(ctx0, probs, selected_experts)
  - norm_w 路径：weights_sum = ggml_sum_rows → ggml_clamp(6.103515625e-5, INFINITY)
    → weights = ggml_div(weights, weights_sum)
  - w_scale 路径（本模块不处理，固定 0）
- ggml/src/ggml-cpu/ops.cpp:
  - ggml_compute_forward_soft_max_f32 (5584) — max-subtract, exp, sum, 1/sum scale
  - ggml_compute_forward_argsort_f32 (8489) — std::sort with cmp_argsort<DESC>:
    data[a] > data[b] → a 排在 b 前面（严格弱序，等价于 Python sorted(key=-val, idx)）
  - ggml_compute_forward_top_k_f32 (8557) — 用 std::partial_sort + swap，但
    build_moe_ffn 走的是 argsort_top_k 路径，不是 top_k 算子。

冻结规则（本参照与 C 端可能不一致处）：

1. **clamp 位置与常量**：在重归一之后（weights/sum）、返回之前。
   常量 6.103515625e-5 = 2^-14，即 F16 的最小正规数（min normal）。
   源码注释写 "smallest number representable by F16" 不精确——F16 还有更小的
   次正规数（min subnormal = 2^-24 = 5.96e-8），该常量取的是 min normal。
   影响：当所有选中权重之和 < 6.103515625e-5 时，sum 被提升到该值，
   导致各权重被等比例缩小（权重和 < 1）。正常使用中不会发生（softmax 输出
   之和 ≥ 1，top-k 选中后权重之和 ≤ 1 但通常远大于该阈值）。

2. **并列裁决**：ggml_argsort_top_k 用 std::sort + 严格弱序
   cmp_argsort<DESC>: data[a] > data[b]。std::sort 对等价元素（data[a]==data[b]）
   的顺序**不保证**，是未定义行为。本参照**冻结**为「并列时索引小者优先」，
   即按 (-value, index) 排序。C 端在并列处可能给出不同顺序，需下游自行处理。

3. **返回顺序**：按权重从大到小；并列时索引小者在前。
   这与冻结规则 1 一致（argsort DESC + 冻结 tie-break）。

接口：
    moe_route(logits, top_k=8, norm_w=True) -> (expert_indices, weights)

    参数：
      logits: 长度 N 的序列（N = 专家数），每个元素为路由 logits。
      top_k:  选中专家数，默认 8。
      norm_w: 是否重归一，默认 True（与 Qwen4-MoE 一致）。

    返回：
      (expert_indices, weights)
      expert_indices: list[int]，选中的专家索引，按权重从大到小排列。
      weights:        list[float]，对应权重（norm_w=True 时已重归一并 clamp）。

    异常：
      容器口径（与 matmul/rope 一致）：logits 只接受 list/tuple，dict/set/
      bytes/str/生成器/None 等其它容器 → ValueError（消息带参数名与实际类型名）；
      空 logits、top_k <= 0、top_k > 专家数、非数值元素 → ValueError。
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

__all__ = ["moe_route"]

# llama.cpp: ggml_clamp(weights_sum, 6.103515625e-5, INFINITY)
# 源码注释 "smallest number representable by F16"，实际值 = F16 min normal = 2^-14
_CLAMP_MIN = 6.103515625e-05  # 2^-14，F16 最小正规数


def moe_route(
    logits: Sequence[float],
    top_k: int = 8,
    norm_w: bool = True,
) -> Tuple[List[int], List[float]]:
    """MoE 路由 softmax → top-k → 重归一，CPU 数值参照。

    Args:
        logits: 路由 logits 序列，长度 = 专家数。
        top_k:  选中专家数。
        norm_w: 是否重归一（权重和归 1）。

    Returns:
        (expert_indices, weights)
        expert_indices 按权重降序，并列按索引升序。

    Raises:
        ValueError: 输入非法。容器口径（与已合入 matmul/rope 一致）：
            ``logits`` 只接受 ``list`` 或 ``tuple``，dict/set/bytes/str/生成器/
            None 等其它容器一律 ``ValueError``，消息带参数名与实际类型名（如
            ``moe_route: logits 必须是 list 或 tuple，实际是 dict``）——
            dict 迭代出键、bytes 迭代出整数，放行会被当成数据静默算错。
            其余（空 logits、top_k 非法、非数值元素）同原口径。
    """
    # --- 输入校验 ---
    # 容器口径（与已合入 matmul/rope/mul_mat_id 一致）：logits 只接受
    # list/tuple；dict（迭代出键）、bytes（迭代出整数）、set 等容器放行会被
    # 当成数据静默算错，在 len/元素校验之前拒绝。
    if not isinstance(logits, (list, tuple)):
        raise ValueError(
            f"moe_route: logits 必须是 list 或 tuple，实际是 {type(logits).__name__}"
        )
    n = len(logits)
    if n == 0:
        raise ValueError("logits 不能为空")
    if top_k <= 0:
        raise ValueError(f"top_k 必须为正整数，当前为 {top_k}")
    if top_k > n:
        raise ValueError(
            f"top_k ({top_k}) 不能超过专家数 ({n})"
        )

    # 校验所有元素为数值（int/float，不含 bool——bool 是 int 子类但语义上不是 logits）
    for i, v in enumerate(logits):
        if isinstance(v, bool):
            raise ValueError(
                f"logits[{i}] = {v!r} 是 bool，不接受非数值类型"
            )
        if not isinstance(v, (int, float)):
            raise ValueError(
                f"logits[{i}] = {v!r} 类型 {type(v).__name__}，需要 int 或 float"
            )

    # --- Step 1: softmax（全专家）---
    # 与 ggml_compute_forward_soft_max_f32 一致：max-subtract, exp, sum, 1/sum scale
    max_val = max(logits)
    exp_vals: List[float] = []
    sum_exp = 0.0
    for v in logits:
        e = math.exp(v - max_val)
        exp_vals.append(e)
        sum_exp += e
    inv_sum = 1.0 / sum_exp
    probs = [e * inv_sum for e in exp_vals]

    # --- Step 2: top-k 选择 ---
    # 冻结规则：按 (-prob, index) 排序，取前 top_k 个
    # 对应 ggml_argsort_top_k 的 argsort DESC + 冻结 tie-break
    indexed = list(enumerate(probs))
    indexed.sort(key=lambda x: (-x[1], x[0]))
    selected = indexed[:top_k]

    # selected 已按权重降序、并列按索引升序排列
    expert_indices = [idx for idx, _ in selected]
    weights = [prob for _, prob in selected]

    # --- Step 3: 重归一（norm_w=True）---
    if norm_w:
        # weights_sum = sum(选中权重)
        weights_sum = sum(weights)
        # clamp(weights_sum, _CLAMP_MIN, inf)
        weights_sum = max(weights_sum, _CLAMP_MIN)
        # weights = weights / weights_sum
        inv_sum = 1.0 / weights_sum
        weights = [w * inv_sum for w in weights]

    return expert_indices, weights
