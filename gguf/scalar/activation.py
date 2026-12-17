"""激活算子的 CPU 数值参照：SiLU 与 SwiGLU（卡 D06.activation.01）。

本模块是**高精度参照**：给后面要写的 f32 内核当对照基准用。计算全部在
IEEE-754 binary64（Python ``float``）下做，公式与 llama.cpp 的 ggml CPU
实现逐字对应，因此 f32 内核的舍入误差可以直接相对本模块的输出判定。

权威源（本机本地源码树，已逐行核对）：
``/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/``

1. SiLU 标量式——``ggml/src/ggml-cpu/vec.h:1045-1048``::

       inline static float ggml_silu_f32(float x) {
           return x/(1.0f + expf(-x));
       }

2. SiLU 逐元素回退路径（无向量指令时）——``ggml/src/ggml-cpu/vec.cpp:449-452``::

       for (; i < n; ++i) {
           y[i] = ggml_silu_f32(x[i]);
       }

3. SwiGLU 逐元素式——``ggml/src/ggml-cpu/vec.cpp:449-452``（``ggml_vec_swiglu_f32``
   的标量回退）::

       for (; i < n; ++i) {
           y[i] = ggml_silu_f32(x[i]) * g[i];
       }

   其中 ``x`` 是**门**（src0，先过 silu），``g`` 是**上投影**（src1，逐元素相乘）。

4. SwiGLU 的算子侧语义——``ggml/src/ggml-cpu/ops.cpp:3178-3224``
   （``ggml_compute_forward_swiglu_f32``：``nc = src1 ? src0->ne[0] : src0->ne[0]/2``，
   ``ggml_vec_swiglu_f32(nc, dst, src0_p, src1_p)``）与
   ``ggml/src/ggml.c:2906-2931``（``ggml_glu_impl``：第二输入非空即 split 形态，
   结果张量形状取第一个输入）。

5. 图侧调用——``src/llama-graph.cpp:2246``（MoE 专家）：
   ``cur = ggml_swiglu_split(ctx0, cur, up);`` 即 ``cur`` 是门、``up`` 是上投影；
   同文件 2249 行是无门时的 ``ggml_silu``。

6. SiLU 的模型侧使用点——``src/models/qwen4exp.cpp:923-924``（GDN 短卷积后的
   ``conv_output_silu``）、``:1289``（``conv_out = ggml_silu(ctx0, conv_out);``）、
   ``:286``（HC 低秩门 ``lo = ggml_silu(...)``）。
   （D06-prep.01 报告把 SiLU 记为 ``qwen4exp.cpp:264``；当前源码树的第 264 行是
   空行，实际调用点如上——差异见本卡交付报告。）

数值口径（逐条与上面的 C 实现对齐）：

``silu(x) = x / (1 + exp(-x))``，在 binary64 下求值：

=========================  ===========================================
输入                        结果
=========================  ===========================================
``+0.0``                    ``+0.0``（符号保留）
``-0.0``                    ``-0.0``（符号保留）
有限 x，``x > -709.78``      正常值
有限 x，``x <= -709.78``     ``exp(-x)`` 溢出为 ``+inf`` → ``x/inf`` →
                            ``-0.0``（带 x 的符号）
``+inf``                    ``+inf``（``exp(-inf)=0`` → ``inf/1``）
``-inf``                    ``NaN``（``exp(+inf)=inf`` → ``-inf/inf``）
``NaN``                     ``NaN``
=========================  ===========================================

C 的 ``expf`` 溢出阈值是 f32 的 ~88.7228（``expf(y) > FLT_MAX``），本模块在
binary64 下溢出点是 ~709.78；因此**本模块与 f32 内核在 x < -88.7228 的负尾上
取值不同**：f32 内核得 ``-0.0``，本模块保留约 ``1e-42`` 量级的真值
（绝对差 ≤ 4e-42）。这是精度差异而非语义差异，判定 f32 内核时要用绝对容差
兜住该区间。

``swiglu(gate, up) = silu(gate) * up``，非有限值按 IEEE 逐元素传播：

- ``gate`` 非有限：``+inf`` → 结果 ``±inf``（``up`` 为 ``0`` 时 ``0*inf`` → ``NaN``）；
  ``-inf`` → ``NaN``；``NaN`` → ``NaN``。
- ``gate`` 有限、``up = +inf``：结果为 ``±inf``，但 ``gate = 0``（``silu(0)=0``）
  时 ``0 * inf`` → ``NaN``（IEEE 规定，不是本模块的特例）。
- ``up = NaN`` → 结果 ``NaN``。

失败方式：

- ``swiglu`` 的两个输入长度不等 → 抛 ``ValueError``，信息带两个长度与
  **首个越界位置**（较短序列的长度）。
- 元素不是数值（``int`` / ``float`` 之外） → 抛 ``TypeError``，信息带元素下标。

副作用：无（纯计算，不读写文件、不联网、不改全局状态）。
"""
from __future__ import annotations

import math
from typing import Iterable, List

__all__ = ["silu", "swiglu"]

_INF = float("inf")


def _exp_ieee(value: float) -> float:
    """``math.exp``，但上溢按 IEEE 返回 ``+inf`` 而不是抛 ``OverflowError``。

    C 的 ``expf``/``exp`` 上溢时给 ``+inf``；Python 的 ``math.exp`` 上溢抛
    ``OverflowError``。这里把两者对齐：溢出即 ``+inf``，其余情形（含
    ``±inf``、``NaN``）与 ``math.exp`` 完全一致。

    下溢不在此处理：``math.exp`` 对下溢返回 ``0.0``，与 C 一致。
    """
    try:
        return math.exp(value)
    except OverflowError:
        return _INF


def _as_float(value: object, index: int, name: str) -> float:
    """把输入元素转成 ``float``；非数值元素抛带下标的 ``TypeError``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name}[{index}] 不是数值（实际类型 {type(value).__name__}）"
        )
    return float(value)


def _silu_scalar(value: float) -> float:
    """单元素 SiLU，公式与 ``ggml_silu_f32`` 逐字对应。

    这里的除法不做任何特判：``x/inf`` 给 ``±0.0``、``inf/inf`` 给 ``NaN``，
    与 IEEE-754 的默认行为一致，也与 C 的 ``-inf/inf`` 一致。
    """
    denominator = 1.0 + _exp_ieee(-value)
    return value / denominator


def silu(x: Iterable[float]) -> List[float]:
    """逐元素 SiLU（``x / (1 + exp(-x))``）。

    参数：
        x — 可迭代的数值序列（``list[float]`` / ``tuple[float]`` 均可）。
            元素按 binary64 解释。

    返回：
        与输入等长的 ``list[float]``，第 i 项是 ``silu(x[i])``。空输入返回空列表。

    失败方式：
        元素不是数值时抛 ``TypeError``，信息带该元素下标。

    副作用：无。

    非有限值与极值的传播见模块 docstring 的数值口径表（``+inf`` → ``+inf``；
    ``-inf`` → ``NaN``；``NaN`` → ``NaN``；``x <= -709.78`` → ``-0.0``）。
    """
    return [_silu_scalar(_as_float(value, index, "x")) for index, value in enumerate(x)]


def swiglu(gate: Iterable[float], up: Iterable[float]) -> List[float]:
    """逐元素 SwiGLU（``silu(gate) * up``）。

    参数：
        gate — 门控序列（先过 SiLU）。对应 ggml 的 ``src0``。
        up   — 上投影序列（后乘）。对应 ggml 的 ``src1``。
        两个序列必须等长。

    返回：
        与输入等长的 ``list[float]``，第 i 项是 ``silu(gate[i]) * up[i]``。
        空输入返回空列表。

    失败方式：
        两个序列长度不等 → 抛 ``ValueError``，信息带两个长度与**首个越界位置**
        （即较短序列的长度，索引从 0 起）。
        元素不是数值时抛 ``TypeError``，信息带该元素下标。

    副作用：无。

    非有限值传播见模块 docstring：``gate`` 为 ``-inf``/``NaN`` → ``NaN``；
    ``gate=0`` 且 ``up=+inf`` → ``NaN``（IEEE 的 ``0 * inf``）。
    """
    gate_values = list(gate)
    up_values = list(up)
    if len(gate_values) != len(up_values):
        raise ValueError(
            "swiglu: gate 与 up 长度不一致"
            f"（gate={len(gate_values)}, up={len(up_values)}）；"
            f"首个越界位置 index={min(len(gate_values), len(up_values))}"
        )
    result: List[float] = []
    for index, (gate_value, up_value) in enumerate(zip(gate_values, up_values)):
        silu_value = _silu_scalar(_as_float(gate_value, index, "gate"))
        result.append(silu_value * _as_float(up_value, index, "up"))
    return result
