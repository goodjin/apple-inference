"""旋转位置编码（部分 RoPE）的 CPU 数值参照（卡 D06）。

本模块只实现任务给定的最小接口：对一个序列位置做 RoPE 旋转，其余维度
原样返回。公式对照 llama.cpp 的 CPU RoPE（只读权威源）：

- qwen4exp 主模型每头 256 维，只旋转前 ``n_rot=64`` 维，V 不参与
  ``ggml_rope_multi``（``src/models/qwen4exp.cpp`` 的 Q/K 调用）；
- 角度频率为 ``pos * freq_base ** (-2*i/n_rot)``；CPU kernel 按
  ``theta_scale=pow(freq_base, -2/n_dims)`` 逐对累乘，数学上同该闭式
  （``ggml/src/ggml-cpu/ops.cpp`` 的 ``ggml_compute_forward_rope_flt``）；
- 配对方式为 GGML_ROPE_TYPE_NORMAL 的相邻对：``(x[2j], x[2j+1])``
  与 ``(cos theta_j, sin theta_j)`` 作平面旋转（同文件 ``rotate_pairs``）；
- 默认 ``freq_scale=1``、``ext_factor=0``（未启用 YaRN 缩放）；``sections``
  参数保留在接口里供后续按 mRoPE 接线，但主模型 Q/K 与 indexer Q/K 调用
  都只传一个标量位置，未用 mRoPE 的 4 位置轴，故本参照不实现该分支。

仅依赖标准库（``math``）；输入输出均为 ``list[float]``（Python float 为 IEEE
双精度）。这是后续 f32 内核对照用的高精度参照，不做联网、不读模型权重。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

__all__ = ["rope", "rope_pair_count"]


def rope_pair_count(n_dims_rot: int) -> int:
    """返回 ``n_dims_rot`` 维参与旋转时的二维平面数（每平面 2 维）。"""
    if not isinstance(n_dims_rot, int) or isinstance(n_dims_rot, bool):
        raise ValueError(f"n_dims_rot 必须是整数，收到 {type(n_dims_rot).__name__}")
    if n_dims_rot < 0 or n_dims_rot % 2 != 0:
        raise ValueError(f"n_dims_rot 必须为非负偶数，收到 {n_dims_rot}")
    return n_dims_rot // 2


def _validate(x: Sequence[float], pos: float, n_dims_rot: int, freq_base: float,
              sections: Optional[Sequence[int]]) -> None:
    if not isinstance(x, (list, tuple)):
        raise ValueError(f"x 必须是序列（list/tuple），收到 {type(x).__name__}")
    n = len(x)
    if not isinstance(pos, (int, float)) or isinstance(pos, bool):
        raise ValueError(f"pos 必须是数值，收到 {type(pos).__name__}")
    if pos < 0:
        raise ValueError(f"pos 不能为负，收到 {pos}")
    if not isinstance(freq_base, (int, float)) or isinstance(freq_base, bool):
        raise ValueError(f"freq_base 必须是数值，收到 {type(freq_base).__name__}")
    if freq_base <= 0:
        raise ValueError(f"freq_base 必须大于 0，收到 {freq_base}")
    if not isinstance(n_dims_rot, int) or isinstance(n_dims_rot, bool):
        raise ValueError(f"n_dims_rot 必须是整数，收到 {type(n_dims_rot).__name__}")
    if n_dims_rot < 0:
        raise ValueError(f"n_dims_rot 不能为负，收到 {n_dims_rot}")
    if n_dims_rot % 2 != 0:
        raise ValueError(f"n_dims_rot 必须为偶数，收到 {n_dims_rot}")
    if n_dims_rot > n:
        raise ValueError(
            f"n_dims_rot={n_dims_rot} 超过 x 长度 {n}（只旋转前缀，不能越界）"
        )
    if sections is not None:
        if isinstance(sections, (str, bytes)) or not hasattr(sections, "__len__"):
            raise ValueError(
                f"sections 必须是 None 或长度 4 的整数序列，收到 {type(sections).__name__}"
            )
        sec = list(sections)
        if len(sec) != 4:
            raise ValueError(f"sections 必须恰有 4 个分量，收到 {len(sec)}")
        for i, v in enumerate(sec):
            if not isinstance(v, int) or isinstance(v, bool):
                raise ValueError(f"sections[{i}] 必须是整数，收到 {type(v).__name__}")
            if v < 0:
                raise ValueError(f"sections[{i}] 不能为负，收到 {v}")
        sec_total = sum(sec)
        if sec_total != n_dims_rot:
            raise ValueError(
                f"sections 各分量之和 {sec_total} 与 n_dims_rot={n_dims_rot} 不自洽"
            )


def rope(x: Sequence[float], pos: float, n_dims_rot: int = 64,
         freq_base: float = 1e7, sections: Optional[Sequence[int]] = None) -> List[float]:
    """对一个序列位置做部分 RoPE，返回长度与 ``x`` 相同的新列表。

    参数：
        x           — 单个头的向量（长度 ``n``，每元素为 Python float）。
        pos         — 序列位置（数值，>=0；整数是常见情形）；``pos=0`` 时
                      恒等返回。
        n_dims_rot  — 参与旋转的维度数（默认 64）；必须是 0..len(x) 的偶数，
                      其余 ``len(x)-n_dims_rot`` 维原样返回。
        freq_base   — RoPE 频率基（默认 1e7）；必须为正数。
        sections    — 保留参数（GGML mRoPE 的 4 段维度配额）；给定时四分量
                      之和必须等于 ``n_dims_rot``。主模型 Q/K 与 indexer
                      Q/K 均传单一标量位置，未使用 mRoPE，故本参照不改变
                      角度，仅做自洽性校验。

    返回：
        ``list[float]``，长度 = ``len(x)``：前 ``n_dims_rot`` 维旋转，
        其余维原样拷贝。

    失败方式：
        参数非法时抛 ``ValueError``，信息包含实际位置（``pos``/``x`` 长度/
        ``sections`` 下标）。

    副作用：无（纯计算，不读写文件、不联网）。

    实现说明（与源码对照）：
        角度 ``theta_j = pos * freq_base ** (-2*j/n_dims_rot)``；等价于
        llama.cpp CPU kernel 的 ``theta_scale=pow(freq_base, -2/n_dims)``
        从 ``theta=pos`` 开始逐对累乘。旋转为 ``(x0, x1) -> (x0*cos - x1*sin,
        x0*sin + x1*cos)``。本模块不做 YaRN（``ext_factor=0``）、不做
        freq_factors 逐维缩放（源码传 ``nullptr``），与 qwen4exp 的两处
        ``ggml_rope_multi`` 调用一致。
    """
    _validate(x, pos, n_dims_rot, freq_base, sections)

    out: List[float] = list(x)
    if pos == 0:
        return out
    n_pairs = n_dims_rot // 2
    for j in range(n_pairs):
        theta = pos * math.pow(freq_base, -2.0 * j / n_dims_rot)
        c = math.cos(theta)
        s = math.sin(theta)
        i0 = 2 * j
        i1 = i0 + 1
        x0 = x[i0]
        x1 = x[i1]
        out[i0] = x0 * c - x1 * s
        out[i1] = x0 * s + x1 * c
    return out
