"""RMSNorm 的小尺寸 CPU 数值参照（卡 D06，实例 D06.rmsnorm.01）。

权威源（本机本地源码树，已逐行核对）：
- 公式与 eps 位置：llama.cpp ``ggml_rms_norm`` CPU 实现
  ``ggml/src/ggml-cpu/ops.cpp:3924-3968``（``ggml_compute_forward_rms_norm_f32``，
  第 3955-3961 行）::

      ggml_float sum = 0.0;                       // ggml_float = double
      for (int64_t i00 = 0; i00 < ne00; i00++)
          sum += (ggml_float)(x[i00] * x[i00]);   // 平方用 f32 算，再升 f64 累加
      const float mean  = sum / ne00;             // f64 除法后截到 f32
      const float scale = 1.0f / sqrtf(mean + eps);  // f32 + eps，f32 sqrt
      ...
      y[i00] = x[i00] * scale * w[i00];           // 左->右：x*scale 先算(f32)，再 *w(f32)

  ``ggml_float`` 在 ``ggml/src/ggml-cpu/vec.h:15`` 定义为 ``double``；
  ``GGML_ASSERT(eps >= 0.0f)`` 见 ops.cpp:3948。
- 权重折叠（GGUF 存 delta，加载时加回 1.0）：D06-prep.01 §1.1 注（B03-embed v2
  V2-4；mlx sanitize 惯例 qwen3_next.py:513-515）。引擎把
  ``y = rms_norm(x) * (1 + w_delta)`` 拆成 ``w = 1 + w_delta`` 一次乘（
  ``build_norm``：llama-graph.cpp:1583-1624 先 ``ggml_rms_norm`` 再
  ``ggml_mul(cur, mw)``；qwen4exp.cpp:281 同款）。本参照直接收「已折叠」权重
  ``w = 1 + w_delta``，调用方负责把 delta 折叠好传入（与引擎图内 ``mw`` 同义）。

eps = 1e-6（主模型 qwen4exp 与小模型 qwen3 相同；D06-prep.01 §1.1、
kv_full ``attention.layer_norm_rms_epsilon = 9.999999974752427e-07``）。

归约轴 = 末轴（长度 n = len(x)），输出与 x 等长；无权重时是纯归一
（``build_norm`` 中 ``mw`` 为 None 时不乘权重，llama-graph.cpp:1605-1607）。

本模块只依赖标准库：``math``（sqrt / isfinite），输入输出 ``list[float]``
（Python float = IEEE-754 双精度）。纯计算，不读写文件、不联网、无副作用。

参数与失败口径（任务接口）：
    rms_norm(x, eps, weight=None) -> list[float]
    - x      — 待归约的向量（末轴即整段 x），非空；元素为普通 Python float。
    - eps    — 加到 mean 上的小正数（> 0）；与源码同位置（mean+eps）。
    - weight — 与 x 等长的「已折叠」权重（w = 1 + delta）；None 表示纯归一。
    失败方式（均抛 ``ValueError``，信息带位置）：
    - 检查顺序：eps（类型 → >0）→ x 容器 → x 空向量 → weight 容器 → weight
      长度。x 不是 list/tuple、或 weight 不是 None/list/tuple 时按非法容器
      拒绝（信息带参数名与实际类型名）——否则 dict 的键、bytes 的字节、
      set 的元素会被静默当向量/权重算错；x=None 报类型错而不是空向量。
    - x 为空；x 与 weight 长度不符；eps <= 0。
"""
from __future__ import annotations

import math
from typing import List, Optional

# 主/小模型共用 RMSNorm eps（见模块 docstring）。
RMSNORM_EPS = 1e-6


def rms_norm(
    x: List[float],
    eps: float = RMSNORM_EPS,
    weight: Optional[List[float]] = None,
) -> List[float]:
    """对单段向量做 RMSNorm（含可选权重），返回与 x 等长的 list[float]。

    计算顺序严格对齐源码 ops.cpp:3955-3961：平方和用 float 累加（本实现用
    Python float = f64，比源码 f32 累加更精确；源码先 ``x*x``（f32）再升 f64，
    本实现直接 ``(f)**2``（f64），差异仅为 f32 平方的舍入，远小于候选容差），
    除以 n 得 mean，加 eps 后开方取倒数得 scale，再逐元素 x*scale(*w)。

    参数：
        x      — 待归约向量（只接受 list/tuple，其它容器抛 ``ValueError``）；
                 空列表抛 ``ValueError``。
        eps    — 加到 mean 上的小正数；<= 0 抛 ``ValueError``（源码要求 eps>=0，
                 本参照任务口径取 eps>0，0 也拒绝以避免除零歧义）。
        weight — 与 x 等长的已折叠权重（None 或 list/tuple，其它容器抛
                 ``ValueError``）；None 为纯归一。长度不符抛 ``ValueError``。

    返回：
        ``list[float]``，长度 = len(x)；``weight`` 为 None 时 y_i = x_i * scale，
        否则 y_i = x_i * scale * w_i。

    副作用：无（纯计算，不读写文件、不联网）。
    """
    if not isinstance(eps, (int, float)) or isinstance(eps, bool):
        raise ValueError(f"eps 必须是数值，收到 {type(eps).__name__}")
    if eps <= 0.0:
        raise ValueError(f"eps 必须大于 0，收到 eps={eps!r}")
    # 容器口径（与 matmul/mul_mat_id 一致）：x 只接受 list/tuple，其它容器
    # （dict/set/bytes/str/生成器等）会被迭代出键/字节/字符静默算错，必须
    # 在「空向量」之前拒绝（x=None 报类型错而不是 empty）。
    if not isinstance(x, (list, tuple)):
        raise ValueError(
            f"rms_norm: x 必须是 list 或 tuple，实际是 {type(x).__name__}"
        )
    n = len(x)
    if n == 0:
        raise ValueError("x 不能为空（归约轴长度 n 必须 >= 1）")
    if weight is not None and not isinstance(weight, (list, tuple)):
        raise ValueError(
            f"rms_norm: weight 必须是 None 或 list/tuple，"
            f"实际是 {type(weight).__name__}"
        )
    if weight is not None and len(weight) != n:
        raise ValueError(
            f"weight 长度 {len(weight)} 与 x 长度 {n} 不符（两者必须等长）"
        )

    # sum(x^2) 用 f64 累加（比源码 f32 累加更精确；差异 < 候选容差）。
    sum_sq = 0.0
    for i, v in enumerate(x):
        sum_sq += v * v
    mean = sum_sq / n
    scale = 1.0 / math.sqrt(mean + eps)

    if weight is None:
        return [v * scale for v in x]
    return [v * scale * w for v, w in zip(x, weight)]
