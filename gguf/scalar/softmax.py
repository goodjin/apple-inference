"""注意力 softmax 的 CPU 数值参照（卡 D06，实例 softmax.01）。

权威源（本机本地源码树，已逐行核对）：
``/Users/good/local-ai/runtime/strata/install/third_party/llama.cpp/src/models/qwen4exp.cpp``
第 838 行（``build_attn``）::

    const float kq_scale = hparams.f_attention_scale == 0.0f
                         ? 1.0f / sqrtf(float(n_embd_head))
                         : hparams.f_attention_scale;
    ...
    cur = build_attn(inp, nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);

即 S1 注意力 softmax 的标量 ``scale = 1/sqrt(d)``（d=head_k=head_v=256，
故 scale=0.0625）**在 softmax 之外、由调用方（build_attn）乘到 QKᵀ 上**；
本模块只实现 softmax 本身，对应 ggml 的 ``ggml_soft_max``（scale=1.0）。

ggml 侧的数值流程（``ggml/src/ggml-cpu/ops.cpp:5584`` ``ggml_compute_forward_soft_max_f32``
与 ``ggml/src/ggml-cpu/vec.cpp:531`` ``ggml_vec_soft_max_f32``）::

    1. wp[i] = logits[i] * scale          // 本模块 scale=1.0，wp 即 logits
    2. max  = ggml_vec_max_f32(wp)        // 归约最大，MAX 宏逐元素比较
    3. y[i]  = expf(wp[i] - max)          // 减最大值做数值稳定
    4. sum  = (double)Σ y[i]              // 用 ggml_float(=double) 累加
    5. out[i] = y[i] / sum                // 归一化，和为 1

本模块严格复刻该流程，只依赖标准库：``math.exp``（对应 ``expf`` 的 IEEE-754
double 版，比 f32 更精确，作为高精度参照）、``math.fsum``（精确求和，对应
ggml 用 double 累加 ``sum``）。输入输出均为 ``list[float]``（Python float 即
IEEE-754 双精度）。只读、不落盘、不联网。

接口（本实例）：
    softmax(logits) -> list[float]
数值稳定（先减最大值）；空列表抛 ``ValueError``。

非有限输入行为（按 ggml 的 C 实现推演，逐条见 docstring 与测试）：
    - 含 ``+inf``：max=+inf，命中项 expf(inf-inf)=expf(NaN)=NaN，NaN 传播到
      整个输出（与 C 一致；C 仅在 NDEBUG 外 assert 拦截，release 照常传播）。
    - 含 ``-inf``（掩码位）且另有有限最大值：max 有限，命中项
      expf(-inf - max)=expf(-inf)=0，该项为 0、其余归一化和为 1。
    - 全 ``-inf``：max=-inf，expf(-inf-(-inf))=expf(NaN)=NaN，NaN 传播。
    - 含 ``NaN``：ggml 的 MAX 宏在归约时把 NaN 带入 max，随后 expf(NaN)=NaN
      传播到整个输出（本模块用与 MAX 相同的 ``>`` 归约忠实复刻）。

不确定项（见报告）：SIMD 路径的 ``ggml_v_expf`` 是多项式近似，与标量
``expf`` 末位可能不同；本参照用精确 ``math.exp``，对拍真实内核时需留意该差异。
"""
from __future__ import annotations

import math
from typing import List

__all__ = ["softmax"]


def _max_same_as_ggml(values: List[float]) -> float:
    """按 ggml ``ggml_vec_max_f32`` 的 MAX 宏语义求最大值。

    ggml 用 ``MAX(max, x[i])``（即 ``(a > b) ? a : b``）归约：NaN 参与比较时
    ``max > NaN`` 为假，会把 NaN 选进 max，随后 NaN 在 exp 中传播。为忠实复刻
    C 行为（而非 Python 内置 ``max`` 会跳过 NaN），这里用同样的 ``>`` 归约。
    """
    it = iter(values)
    m = next(it)
    for v in it:
        # MAX(m, v) == (m > v ? m : v)；NaN 比较恒 False，故 v 为 NaN 时取 v。
        if not (m > v):
            m = v
    return m


def softmax(logits: List[float]) -> List[float]:
    """对一行 logits 做数值稳定的 softmax，返回概率列表（和为 1）。

    参数：
        logits：一维 logits（Python float，IEEE-754 双精度）。注意力 QKᵀ·scale
            的标量缩放由调用方在 softmax 之外完成（见模块 docstring，qwen4exp
            :838），本函数不缩放（对应 ggml ``ggml_soft_max`` scale=1.0）。

    返回：
        与输入等长的概率列表，``out[i] = exp(logits[i] - max) / Σ exp(...)``，
        有限输入下和为 1（双精度）。

    失败方式：
        - ``logits`` 只接受 ``list`` 或 ``tuple``（与已合入 matmul/rope 的容器
          口径一致）：dict/set/bytes/str/生成器/None 等其它容器一律抛
          ``ValueError``，消息带参数名与实际类型名（如 ``softmax: logits 必须
          是 list 或 tuple，实际是 dict``）——dict 迭代出键、bytes 迭代出整数，
          放行会被当成数据静默算错。
        - 空列表：抛 ``ValueError``（归约轴长度 0 非法）。
        - 非有限输入（+inf/−inf/NaN/全 −inf）按 ggml C 实现推演传播，见模块
          docstring；不主动抛错。

    副作用：无（纯计算，不落盘、不联网）。
    """
    # 容器口径（与已合入 matmul/rope 一致）：logits 只接受 list/tuple，其余
    # 容器（dict/set/bytes/str/生成器/None）在空向量检查之前拒绝。
    if not isinstance(logits, (list, tuple)):
        raise ValueError(
            f"softmax: logits 必须是 list 或 tuple，实际是 {type(logits).__name__}"
        )
    n = len(logits)
    if n == 0:
        raise ValueError("softmax: empty logits (reduction axis length 0)")

    # 1) 缩放（本实例 scale=1.0，logits 即 wp）。
    # 2) 减最大值做数值稳定（按 ggml MAX 语义求 max）。
    m = _max_same_as_ggml(logits)

    # 3) exp(wp[i] - max)；4) double 精确求和；5) 归一化。
    exps = [math.exp(x - m) for x in logits]
    total = math.fsum(exps)
    return [e / total for e in exps]
