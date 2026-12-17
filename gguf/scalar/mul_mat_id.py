"""MUL_MAT_ID（MoE 专家分散矩阵乘）小尺寸 CPU 数值参照（卡 D06，实例 D06.mul_mat_id.01）。

本模块是 MoE 专家矩阵乘的**高精度参照**：给后续 f32 内核当对照基准用。
计算全部在 IEEE-754 binary64（Python ``float``）下做；矩阵乘本体**不重写**，
逐 ``(t, k)`` 复用已合入的 ``gguf.scalar.matmul``（MUL_MAT 语义与失败口径见
该模块头注释），本模块只做「按 id 取专家 + 循环组织」。

权威源（主管已核，D06.mul_mat_id.01 任务书）：

1. 图侧语义——主模型 MoE 层每层三次专家矩阵乘都走 ``ggml_mul_mat_id``
   （gate_up / gate / down；``llama-graph.cpp:1550`` 与 ``:2304`` 的
   ``build_lora_mm_id``）。专家权重 ``ffn_*_exps`` 是 Q4_K
   ``[n_embd, n_ff_exp, n_expert]``（down_exps ``[2048, 512, 256]``）；
   选中的专家 id 来自已合入的 ``gguf.scalar.moe_route``（top_k=8）。
2. 输出形状——ggml 的 ``ggml_mul_mat_id`` 输出是
   ``[n_embd, n_expert_used, n_tokens]``，之后由调用方按路由权重加权求和。
   **加权求和不在本卡范围**（那是 MoE 前馈的组合层，不是 mul_mat_id 本身）。

数值口径（与源码对齐）：

``y[t][k][o] = Σ_i x[t][i] · w[ids[t][k]][o][i]``，i 从 0 到 in-1 顺序累加，
全程 f64（由 ``matmul`` 的 f64 顺序累加保证）。

行为细则：

- ids 按给定顺序使用：**不排序、不去重、不做加权求和**；同一 token 的
  重复 id 产生重复输出行；
- ``n_tokens = 0`` 返回 ``[]``；``n_used = 0`` 返回每个 token 一个空列表；
- NaN/Inf 不拦截，按 IEEE 754 直接传播（0×inf=NaN、inf×有限=±inf、
  NaN 参与=NaN），与 C 的 IEEE 默认行为一致。

失败方式（一律抛 ``ValueError``，信息带位置；不抛其他异常类型）：

- id 不是 ``int`` 或是 ``bool`` → 指明 ``(t, k)``（bool 是 int 子类，
  但语义上不是专家号，按非法拒绝——与 matmul 拒绝 bool 元素同理由）；
- id 越界（``<0`` 或 ``>= n_expert``）→ 指明 ``(t, k, id, n_expert)``；
- 各 token 的 id 个数不一致 → 指明 ``t``；
- ids 的 token 数与 x 的 token 数不一致 → 指明两侧数量；
- x/w/ids 整体与它们内部作为「行」的每一层只接受 ``list`` 或 ``tuple``
  （与已合入 rope.py 的容器口径一致）；dict / set / frozenset / bytes /
  bytearray / str / 生成器等一律 ValueError，信息带位置（如
  ``x[2] 必须是 list 或 tuple，实际是 dict``）——dict 迭代出键、
  bytes 迭代出整数，放行会被当成数据行静默算错；
- x/w 的形状或元素类型问题沿用 ``matmul`` 的口径（ValueError 带下标）：
  x 各行长度一致且等于专家矩阵行长（in）；每个专家矩阵行长相等、行非空、
  元素为数值（含拒绝 bool）。

一个例外：元素是超出 float 范围的整数（如 ``10**400``）时，Python 的
``float()`` 抛 ``OverflowError``——与已合入的 ``matmul`` 同行为，
本模块不把它转成 ValueError。

副作用：无（纯计算，不读写文件、不联网、不改全局状态）。
"""
from __future__ import annotations

from typing import List, Sequence

from .matmul import matmul

__all__ = ["mul_mat_id"]


def _as_list(obj: object, name: str) -> list:
    """只接受 ``list`` 或 ``tuple``（与 rope.py 的容器口径一致）。

    dict/set/bytes/str/生成器等其它类型一律 ValueError：dict 迭代出键、
    bytes 迭代出整数，会静默通过元素校验被当成数据行算出错误结果，
    必须在容器层拒绝。tuple 照常接受并统一转成 list。
    """
    if isinstance(obj, (list, tuple)):
        return list(obj)
    raise ValueError(
        f"mul_mat_id: {name} 必须是 list 或 tuple，实际是 {type(obj).__name__}"
    )


def _check_float(value: object, where: str) -> float:
    """与 matmul._check_float 同口径：非数值（含 bool）抛带位置的 ValueError。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"mul_mat_id: {where} 不是数值（实际类型 {type(value).__name__}）"
        )
    return float(value)


def mul_mat_id(
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[Sequence[float]]],
    ids: Sequence[Sequence[int]],
) -> List[List[List[float]]]:
    """MoE 专家分散矩阵乘参照：``y[t][k][o] = Σ_i x[t][i] · w[ids[t][k]][o][i]``。

    对应 ggml 的 ``ggml_mul_mat_id``：按每个 token 选中的专家 id 从
    ``[n_expert, out, in]`` 权重里取 ``[out, in]`` 切片做 MUL_MAT。
    ids 不排序、不去重、不做加权求和；重复 id 产生重复输出行。

    参数：
        x — 输入行序列，形状 ``[n_tokens, in]``；n_tokens 允许为 0（返回 []）。
        w — 专家权重，形状 ``[n_expert, out, in]``；每个专家是一张
            ``[out, in]`` 矩阵（与 matmul 的 W 同口径）。
        ids — 每个 token 选中的专家号，形状 ``[n_tokens, n_used]``，
              按给定顺序使用；n_used 允许为 0（该 token 输出空列表）。

    返回：
        ``list[list[list[float]]]``，形状 ``[n_tokens, n_used, out]``；
        NaN/Inf 按 IEEE 754 直接传播。

    失败方式（一律 ValueError，信息带位置）：
        - id 不是 int 或是 bool → 指明 (t, k)；
        - id 越界（<0 或 >= n_expert）→ 指明 (t, k, id, n_expert)；
        - 各 token 的 id 个数不一致 → 指明 t；
        - x/w/ids 整体及内部各「行」只接受 list 或 tuple，其它容器
          （dict/set/bytes/str/生成器等）→ 指明位置与实际类型；
        - x/w 的形状或元素类型问题沿用 matmul 的口径（ValueError 带下标）。

    例外：元素是超出 float 范围的整数（如 10**400）时 float() 抛
    OverflowError，与已合入 matmul 同行为，不转成 ValueError。

    副作用：无。
    """
    if x is None:
        raise ValueError("mul_mat_id: x 不能为 None")
    if w is None:
        raise ValueError("mul_mat_id: w 不能为 None")
    if ids is None:
        raise ValueError("mul_mat_id: ids 不能为 None")

    x_rows = [_as_list(row, f"x[{t}]") for t, row in enumerate(_as_list(x, "x"))]
    w_exps = [_as_list(exp, f"w[{e}]") for e, exp in enumerate(_as_list(w, "w"))]
    ids_rows = [_as_list(row, f"ids[{t}]") for t, row in enumerate(_as_list(ids, "ids"))]

    n_tokens = len(x_rows)
    if len(ids_rows) != n_tokens:
        raise ValueError(
            f"mul_mat_id: ids 的 token 数 {len(ids_rows)} 与 x 的 token 数 "
            f"{n_tokens} 不一致"
        )
    if n_tokens == 0:
        return []

    # --- ids 结构：各 token 的专家个数必须一致（ids[0] 定 n_used；0 合法）--
    n_used = len(ids_rows[0])
    for t, row in enumerate(ids_rows):
        if len(row) != n_used:
            raise ValueError(
                f"mul_mat_id: ids 各 token 的专家个数不一致：ids[0] 有 {n_used} 个，"
                f"ids[{t}] 有 {len(row)} 个"
            )

    # --- ids 取值：bool 不是专家号；越界带 (t, k, id, n_expert) ------------
    n_expert = len(w_exps)
    for t, row in enumerate(ids_rows):
        for k, eid in enumerate(row):
            if isinstance(eid, bool):
                raise ValueError(
                    f"mul_mat_id: ids[{t}][{k}] = {eid!r} 是 bool，专家号需要 int"
                )
            if not isinstance(eid, int):
                raise ValueError(
                    f"mul_mat_id: ids[{t}][{k}] = {eid!r} 类型 "
                    f"{type(eid).__name__}，专家号需要 int"
                )
            if eid < 0 or eid >= n_expert:
                raise ValueError(
                    f"mul_mat_id: ids[{t}][{k}] = {eid} 越界：专家号必须在 "
                    f"[0, {n_expert}) 内（n_expert = {n_expert}）"
                )

    # --- 校验 w（[n_expert, out, in]）：沿用 matmul 对 [out, in] 的口径 -----
    expert_rows: List[List[List[float]]] = []
    in_dim = None
    for e, exp in enumerate(w_exps):
        if len(exp) == 0:
            raise ValueError(f"mul_mat_id: w[{e}] 不能为空（out 必须 >= 1）")
        rows: List[List[float]] = []
        exp_in = None
        for o, w_row in enumerate(exp):
            row = _as_list(w_row, f"w[{e}][{o}]")
            if exp_in is None:
                exp_in = len(row)
                if exp_in == 0:
                    raise ValueError(f"mul_mat_id: w[{e}][0] 不能为空（in 必须 >= 1）")
            elif len(row) != exp_in:
                raise ValueError(
                    f"mul_mat_id: w[{e}] 各行长度不一致：w[{e}][0] 长 {exp_in}，"
                    f"w[{e}][{o}] 长 {len(row)}"
                )
            rows.append(
                [_check_float(v, f"w[{e}][{o}][{i}]") for i, v in enumerate(row)]
            )
        if in_dim is None:
            in_dim = exp_in
        elif exp_in != in_dim:
            raise ValueError(
                f"mul_mat_id: w[{e}] 的行长 {exp_in} 与 w[0] 的行长 {in_dim} 不符"
                f"（所有专家的收缩维 in 必须一致）"
            )
        expert_rows.append(rows)

    # --- 校验 x（[n_tokens, in]）：行长一致且等于 w 的 in -------------------
    x0_len = None
    for t, x_row in enumerate(x_rows):
        if x0_len is None:
            x0_len = len(x_row)
            if x0_len == 0:
                raise ValueError("mul_mat_id: x[0] 不能为空（in 必须 >= 1）")
        elif len(x_row) != x0_len:
            raise ValueError(
                f"mul_mat_id: x 各行长度不一致：x[0] 长 {x0_len}，"
                f"x[{t}] 长 {len(x_row)}"
            )
        if in_dim is not None and len(x_row) != in_dim:
            raise ValueError(
                f"mul_mat_id: x[{t}] 长 {len(x_row)} 与 w 的行长 {in_dim} 不符"
                f"（收缩维 in 必须一致）"
            )
        # 元素校验放在本模块（n_used=0 也查）：输入是否合法不取决于 n_used，
        # 且报错前缀始终是 mul_mat_id:，与 w 的写法一致。
        for i, v in enumerate(x_row):
            _check_float(v, f"x[{t}][{i}]")

    # --- 计算：逐 (t, k) 复用已合入的 matmul（f64 顺序累加）-----------------
    out: List[List[List[float]]] = []
    for t, x_row in enumerate(x_rows):
        token_out: List[List[float]] = []
        for k in range(n_used):
            eid = ids_rows[t][k]
            # x 与 w 的形状和元素类型都已在校验段完成；matmul 内部还会再
            # 校验一遍并做 float 转换，直接传入结果一致。
            token_out.append(matmul([x_row], expert_rows[eid])[0])
        out.append(token_out)
    return out
