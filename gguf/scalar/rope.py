"""旋转位置编码（部分 IMROPE）的 CPU 数值参照（卡 D06）。

本模块只覆盖 qwen4exp 主模型实际走的路径：IMROPE（GGML_ROPE_TYPE_IMROPE=40），
只旋转每个头的 64 维，其余维度原样返回；V 不参与旋转。源码事实（只读权威源，
本机 llama.cpp 树）：

- 模式与调用：``LLM_ARCH_QWEN4EXP`` 返回 ``LLAMA_ROPE_TYPE_IMROPE``
  （``src/llama-model.cpp:3068-3070``；``ggml.h:254`` 定义 IMROPE=40）。
  qwen4exp 对 Q/K 与 indexer Q/K 都调 ``ggml_rope_multi(..., n_rot=64,
  sections, rope_type=IMROPE, ...)``（``src/models/qwen4exp.cpp:806`` 的
  ``Apply IMRoPE`` 注释、:821-832、:628-641）；没有发现其它 RoPE 模式调用点。
- 位置轴数：``n_pos_per_embd()`` 对 IMROPE 返回 4
  （``src/llama-hparams.cpp:285-287``）；``build_inp_pos`` 生成
  ``n_tokens * 4`` 的 I32 位置张量（``src/llama-graph.cpp:2447-2453``）。
  文本 batch 四轴广播同一位置（``llama-batch.cpp:775-781``：广播同一位置给所有
  RoPE section），图像 batch 才逐轴复制。本参照不预设文本流四轴同值，调用方显式
  给位置。
- 配对：CPU kernel 对 NEOX/MROPE/IMROPE 使用半分对，配对 ``(j, j+n_dims/2)``
  （``ggml/src/ggml-cpu/ops.cpp:6209-6213`` 的 ``rotate_pairs(n_dims,
  n_dims/2, ...)``；``:6062-6080`` 中 ``ic=i0/2``、``x1=src[ic+n_dims/2]``）。
  相邻对 ``(2j, 2j+1)`` 只属于 NORMAL 分支（``:6206-6207``），本模块不提供。
- 四轴位置与 sections：sect_dims = sum(sections)，sector = pair_index %
  sect_dims（``ops.cpp:6000-6008``）。IMROPE 不启用 indep_sects 的独立 theta
  重置（``is_vision`` 才传 true；``:6195`` 的 indep_sects 分支），按 sector % 3 选轴：
  sector%3==0 取时间轴、==1 取高度轴、==2 取宽度轴、否则取额外轴
  （``ops.cpp:6026-6040``）。四个轴位置按 ``pos_t, pos_h, pos_w, pos_e`` 读取
  （``ops.cpp:6199-6203``）。
- 角度频率：``theta_j = freq_scale * pos[axis(j)] * freq_base **
  (-2*j/n_dims_rot)``。源码 CPU kernel 用 ``theta_scale=pow(freq_base,
  -2/n_dims)`` 从 ``theta=pos`` 开始逐对累乘（``ops.cpp:5975-5989``、:6143），
  数学上等价。模型没有 ``rope.scaling.*`` KV（实测），``freq_scale=1``、
  ``ext_factor=0``；给下游 f32 内核：应按 cparams 推导 YaRN/ext_factor，本
  参照固定未缩放口径。
- sections 是“按旋转对”的配额：4 个非负整数且和必须等于 ``n_dims_rot/2``。
  主模型实测 ``rope.dimension_sections=[11,11,10,0]``，和 32 = 64/2。

仅依赖标准库（``math``）；输入输出均为 ``list[float]``（Python float 为 IEEE
双精度）。这是后续 f32 内核对照用的高精度参照，不做联网、不读模型权重。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple, Union

__all__ = ["rope"]

Position = Union[float, Sequence[float]]


def _finite_number(value: float, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} 必须是数值，收到 {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须是有限数，收到 {value}")
    return float(value)


def _validate_sections(sections: Optional[Sequence[int]], n_pairs: int) -> Tuple[int, ...]:
    if sections is None:
        return (n_pairs, 0, 0, 0)
    if isinstance(sections, (str, bytes)) or not hasattr(sections, "__len__"):
        raise ValueError(
            f"sections 必须是 None 或长度 4 的整数序列，收到 {type(sections).__name__}"
        )
    sec = tuple(sections)
    if len(sec) != 4:
        raise ValueError(f"sections 必须恰有 4 个分量，收到 {len(sec)}")
    for i, v in enumerate(sec):
        if not isinstance(v, int) or isinstance(v, bool):
            raise ValueError(f"sections[{i}] 必须是整数，收到 {type(v).__name__}")
        if v < 0:
            raise ValueError(f"sections[{i}] 不能为负，收到 {v}")
    if sum(sec) != n_pairs:
        raise ValueError(
            f"sections 各分量之和 {sum(sec)} 必须等于 n_dims_rot/2={n_pairs}"
        )
    return sec


def _validate(
    x: Sequence[float],
    pos: Position,
    n_dims_rot: int,
    freq_base: float,
    sections: Optional[Sequence[int]],
) -> Tuple[float, float, float, float]:
    if not isinstance(x, (list, tuple)):
        raise ValueError(f"x 必须是序列（list/tuple），收到 {type(x).__name__}")
    n = len(x)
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
    base = _finite_number(freq_base, "freq_base")
    if base <= 0:
        raise ValueError(f"freq_base 必须大于 0，收到 {freq_base}")

    n_pairs = n_dims_rot // 2
    sec = _validate_sections(sections, n_pairs)

    if isinstance(pos, (int, float)) and not isinstance(pos, bool):
        if not math.isfinite(pos):
            raise ValueError(f"pos 必须是有限数，收到 {pos}")
        if pos < 0:
            raise ValueError(f"pos 不能为负，收到 {pos}")
        return float(pos), float(pos), float(pos), float(pos)

    if isinstance(pos, (str, bytes)) or not hasattr(pos, "__len__"):
        raise ValueError(f"pos 必须是数值或长度 4 的位置序列，收到 {type(pos).__name__}")
    axes = tuple(pos)
    if len(axes) != 4:
        raise ValueError(f"pos 序列必须恰有 4 个轴位置，收到 {len(axes)}")
    vals = []
    for i, v in enumerate(axes):
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise ValueError(f"pos[{i}] 必须是数值，收到 {type(v).__name__}")
        if not math.isfinite(v):
            raise ValueError(f"pos[{i}] 必须是有限数，收到 {v}")
        if v < 0:
            raise ValueError(f"pos[{i}] 不能为负，收到 {v}")
        vals.append(float(v))
    return vals[0], vals[1], vals[2], vals[3]


def _axis_for_sector(sector: int, sections: Sequence[int]) -> int:
    """按 IMROPE 规则返回轴序号：0=t，1=h，2=w，3=extra（ops.cpp:6026-6040）。"""
    if sector % 3 == 0 and sector < 3 * sections[0]:
        return 0
    if sector % 3 == 1 and sector < 3 * sections[1]:
        return 1
    if sector % 3 == 2 and sector < 3 * sections[2]:
        return 2
    return 3


def rope(
    x: Sequence[float],
    pos: Position,
    n_dims_rot: int = 64,
    freq_base: float = 1e7,
    sections: Optional[Sequence[int]] = None,
) -> List[float]:
    """对一个 token 的头向量做部分 IMROPE，返回长度与 ``x`` 相同的新列表。

    参数：
        x          — 单个头的向量（长度 ``n``，每元素为 Python float；数据中的
                      NaN/Inf 按 IEEE 规则传播，不拦截）。
        pos        — 位置。标量表示四轴同值 ``[pos,pos,pos,pos]``；长度 4 的
                      序列按源码顺序表示时间/高度/宽度/额外轴。
        n_dims_rot — 参与旋转的维度数（默认 64）；必须是 0..len(x) 的偶数，
                      其余 ``len(x)-n_dims_rot`` 维原样返回。
        freq_base  — RoPE 频率基（默认 1e7）；必须是正有限数。
        sections   — IMROPE 的旋转对配额；4 个非负整数，和必须等于
                      ``n_dims_rot/2``。主模型用 ``[11,11,10,0]``；``None``
                      按 ``[n_pairs,0,0,0]`` 处理。

    返回：
        ``list[float]``，长度 = ``len(x)``：前 ``n_dims_rot`` 维按半分对
        ``(j, j+n_dims_rot/2)`` 旋转，其余维原样拷贝；``pos=0`` 时恒等返回。

    失败方式：
        参数非法时抛 ``ValueError``，信息包含实际位置（``pos``/``x`` 长度/
        ``sections`` 下标）。数据值本身不按非法处理，NaN/Inf 会传播。

    副作用：无（纯计算，不读写文件、不联网）。

    实现说明（与源码对照）：
        对每个旋转对 ``j``，``sector = j % sum(sections)``，IMROPE 轴选择见
        ``ops.cpp:6026-6040``；角度为 ``freq_scale * pos[axis] *
        freq_base**(-2*j/n_dims_rot)``。``freq_scale=1``、``ext_factor=0``
        的依据见模块 docstring 的模型 KV 实测。
    """
    p_t, p_h, p_w, p_e = _validate(x, pos, n_dims_rot, freq_base, sections)
    out: List[float] = list(x)
    n_pairs = n_dims_rot // 2
    if n_pairs == 0 or (p_t == 0 and p_h == 0 and p_w == 0 and p_e == 0):
        return out

    sec = _validate_sections(sections, n_pairs)  # 与 _validate 内校验合并为同一份
    positions = (p_t, p_h, p_w, p_e)
    half = n_pairs
    sect_total = sum(sec)
    for j in range(half):
        sector = j % sect_total
        axis = _axis_for_sector(sector, sec)
        theta = positions[axis] * math.pow(freq_base, -2.0 * j / n_dims_rot)
        c = math.cos(theta)
        s = math.sin(theta)
        i0 = j
        i1 = j + half
        x0 = x[i0]
        x1 = x[i1]
        out[i0] = x0 * c - x1 * s
        out[i1] = x0 * s + x1 * c
    return out
