"""MUL_MAT 小尺寸 CPU 数值参照（卡 D06，实例 D06.matmul.01）。

本模块是**高精度参照**：给后续要写的 f32 内核当对照基准用。计算全部在
IEEE-754 binary64（Python ``float``）下做，与 ggml CPU 实现的 MUL_MAT 语义
逐字对应，因此 f32 内核的舍入误差可以直接相对本模块的输出判定。

权威源（本机本地源码树，已逐行核对）：

1. 图侧语义——``ggml/src/ggml.c:3333-3339``（``ggml_can_mul_mat``）与
   ``:3341-3356``（``ggml_mul_mat``）::

       return (t0->ne[0] == t1->ne[0]) &&          // 收缩维（in）相等
              (t1->ne[2]%t0->ne[2] == 0) &&          // src0 高维可广播
              (t1->ne[3]%t0->ne[3] == 0);
       const int64_t ne[4] = { a->ne[1], b->ne[1], b->ne[2], b->ne[3] };
       // dst[o] = Σ_i src1[i] * src0[i][o]

   即 MUL_MAT 是 ``y = x @ Wᵀ``：src0（权重 W）按 ggml 行序存成
   ``[out, in]``（``ne0=in`` 是收缩维、``ne1=out``），src1（输入 x）是
   ``[n_tokens, in]``，结果 ``[n_tokens, out]``。小模型张量趟实证
   （D06-prep.01 §1.2 M2）：MUL_MAT(ffn_down.weight{2560,896}, ffn_swiglu)
   ={896,17}——ffn_down.weight 是 [out=896, in=2560]，乘 17 个 token 得
   [17, 896] 形状 {896, 17}（GGUF 的 {2560,896} 记法是 [ne0=896, ne1=2560]
   即 [in=2560, out=896]；ggml 结果 ne={a->ne[1]=896, b->ne[1]=17}）。

2. CPU 计算核——``ggml/src/ggml-cpu/ggml-cpu.c:1165-1253``
   （``ggml_compute_forward_mul_mat_one_chunk``）::

       const void * wdata = ...;                         // 权重行数据
       const size_t row_size = ggml_row_size(vec_dot_type, ne10);
       ...
       const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);
       const char * src1_col = ...;                       // 输入的一行（长度 ne00=in）
       ...
       vec_dot(ne00, &tmp[...], ..., src0_row + ir0 * nb01, ..., src1_col, ...);

   每个输出元是「权重的一行」与「输入的一行」在收缩维上的点积。

3. 点积实现——``ggml/src/ggml-cpu/vec.cpp:11-135``
   （``ggml_vec_dot_f32``）。标量回退（无 SIMD，vec.cpp:129-133）::

       ggml_float sumf = 0.0;                             // ggml_float = double
       for (int i = 0; i < n; ++i) {
           sumf += (ggml_float)(x[i]*y[i]);               // f32 乘，升 f64 累加
       }

   SIMD 路径（含 ARM ``GGML_USE_ACCELERATE`` 与 x86 AVX2）是同一数学式
   ``Σ x[i]·y[i]`` 的向量化：FMA 逐步舍入，标量路径是每步 f32 乘再 f64
   累加。本模块在 f64 下做同一顺序的求和，比两条 f32 路径都精确，作为
   高精度参照。

4. 类型特征——``ggml/src/ggml-cpu/ggml-cpu.c:218``（F32 行）::

       .vec_dot = (ggml_vec_dot_t) ggml_vec_dot_f32,

   本实例只收**已解码的浮点行**（F32/BF16 语义），不碰量化字节；量化
   权重的解码由 D02 各类型卡负责（Q4_K 见 ``gguf/types/q4_k.py``）。

5. 模型侧使用点——``src/models/qwen4exp.cpp`` 里 attn.q/k/v/output、
   ffn_gate_inp、ssm_out、output、token_embd 等 MUL_MAT 节点（D06-prep.01
   §1.2 M2 权重清单）。

数值口径（与源码对齐）：

``y[t][o] = Σ_i x[t][i] · W[o][i]``，i 从 0 到 in-1 顺序累加，全程 f64。
输入是「已解码的浮点行」——量化字节不在本模块处理范围。

``mul_mat_id``（按选中专家取行，llama-graph.cpp:2304）**不在本卡范围**：
那是「专家分散」的 gather+matmul 组合，不是纯 matmul；本模块只实现
MUL_MAT 本身。专家权重的解码与行选择由调用方（MoE 路由卡）负责，调用
好选出的 ``[n_tokens, in]`` 行块与对应 ``[out, in]`` 权重行后，MUL_MAT
语义与本模块一致。

非有限输入（NaN/Inf）不做拦截，按 IEEE 754 直接传播：0×inf 得 NaN 是
合法结果，与 C 的 IEEE 默认行为一致；±inf 参与点积按 IEEE 逐元素规则
传播（inf×有限=±inf、inf×0=NaN、NaN 参与=NaN）。

失败方式（均抛 ``ValueError``，信息带位置）：

- ``x`` 或 ``W`` 为空；
- ``x`` 与 ``W``（整体及每一行）必须是 ``list``/``tuple``，其它容器
  （dict/set/bytes/str/生成器等）按非法容器拒绝——否则 ``list()`` 会把
  dict 的键、bytes 的字节静默当行/元素算错；
- ``x`` 各行长度必须一致且等于 ``W`` 每行长度（in）；``W`` 各行长度
  必须一致；
- 元素非数值（含 ``bool``——``bool`` 是 ``int`` 子类，但语义上不是
  浮点输入，按非法拒绝）。

例外：元素是超出 ``float`` 范围的 ``int``（如 ``10**400``）时，
``float()`` 抛 ``OverflowError``（现状，不做拦截）。

副作用：无（纯计算，不读写文件、不联网、不改全局状态）。
"""
from __future__ import annotations

from typing import List, Sequence

__all__ = ["matmul"]


def _check_float(value: object, where: str) -> float:
    """把输入元素转成 ``float``；非数值（含 ``bool``）抛带位置的 ValueError。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{where} 不是数值（实际类型 {type(value).__name__}）"
        )
    return float(value)


def matmul(x: Sequence[Sequence[float]], W: Sequence[Sequence[float]]) -> List[List[float]]:
    """小尺寸 MUL_MAT 参照：``y = x @ Wᵀ``，全程 f64 顺序累加。

    对应 ggml 的 ``ggml_mul_mat``（W 是 src0、按 ggml 行序存成 [out, in]；
    x 是 src1、形状 [n_tokens, in]；结果 [n_tokens, out]）。

    参数：
        x — 输入行序列，形状 ``[n_tokens, in]``；每行长度必须一致且等于
            ``W`` 的每行长度。``n_tokens >= 1``。
        W — 权重行序列，形状 ``[out, in]``；按 ggml 行序：第 o 行是
            输出 o 的权重向量，长度 = in。``out >= 1``。

    返回：
        ``list[list[float]]``，形状 ``[n_tokens, out]``；
        ``y[t][o] = Σ_{i=0}^{in-1} x[t][i] * W[o][i]``（f64 顺序累加）。

    失败方式（均抛 ``ValueError``，信息带位置）：
        - ``x`` 或 ``W`` 为空；
        - ``x`` 与 ``W``（整体及每一行）必须是 ``list``/``tuple``，其它容器
          （dict/set/bytes/str/生成器等）按非法容器拒绝；
        - ``x`` 各行长度不一致，或与 ``W`` 的行长度（in）不符；
        - ``W`` 各行长度不一致；
        - 元素非数值（含 ``bool``）。

        例外：元素是超出 ``float`` 范围的 ``int``（如 ``10**400``）时
        ``float()`` 抛 ``OverflowError``（现状，不改行为）。

    副作用：无。
    """
    if x is None:
        raise ValueError("matmul: x 不能为 None")
    if W is None:
        raise ValueError("matmul: W 不能为 None")
    if not isinstance(x, (list, tuple)):
        raise ValueError(
            f"matmul: x 必须是 list 或 tuple，实际是 {type(x).__name__}"
        )
    if not isinstance(W, (list, tuple)):
        raise ValueError(
            f"matmul: W 必须是 list 或 tuple，实际是 {type(W).__name__}"
        )
    x_rows = list(x)
    w_rows = list(W)
    if len(x_rows) == 0:
        raise ValueError("matmul: x 不能为空（n_tokens 必须 >= 1）")
    if len(w_rows) == 0:
        raise ValueError("matmul: W 不能为空（out 必须 >= 1）")

    # --- 校验 W（[out, in]）：整体与每行必须是 list/tuple，行长一致 -------
    w0_len = None
    for o, w_row in enumerate(w_rows):
        if not isinstance(w_row, (list, tuple)):
            raise ValueError(
                f"matmul: W[{o}] 必须是 list 或 tuple，实际是 {type(w_row).__name__}"
            )
        row = list(w_row)
        if w0_len is None:
            w0_len = len(row)
            if w0_len == 0:
                raise ValueError("matmul: W[0] 不能为空（in 必须 >= 1）")
        elif len(row) != w0_len:
            raise ValueError(
                f"matmul: W 各行长度不一致：W[0] 长 {w0_len}，W[{o}] 长 {len(row)}"
            )
        w_rows[o] = [_check_float(v, f"W[{o}][{i}]") for i, v in enumerate(row)]

    in_dim = w0_len

    # --- 校验 x（[n_tokens, in]）：整体与每行必须是 list/tuple，行长一致 --
    x0_len = None
    for t, x_row in enumerate(x_rows):
        if not isinstance(x_row, (list, tuple)):
            raise ValueError(
                f"matmul: x[{t}] 必须是 list 或 tuple，实际是 {type(x_row).__name__}"
            )
        row = list(x_row)
        if x0_len is None:
            x0_len = len(row)
            if x0_len == 0:
                raise ValueError("matmul: x[0] 不能为空（in 必须 >= 1）")
        elif len(row) != x0_len:
            raise ValueError(
                f"matmul: x 各行长度不一致：x[0] 长 {x0_len}，x[{t}] 长 {len(row)}"
            )
        if len(row) != in_dim:
            raise ValueError(
                f"matmul: x[{t}] 长 {len(row)} 与 W 的行长 {in_dim} 不符（收缩维 in 必须一致）"
            )
        x_rows[t] = [_check_float(v, f"x[{t}][{i}]") for i, v in enumerate(row)]

    # --- 计算：y[t][o] = Σ_i x[t][i] * W[o][i]（f64 顺序累加）------------
    # 先按 o 展开权重行，再按 t 累加；顺序与 ggml_vec_dot_f32 的标量回退
    # （vec.cpp:129-133）一致：收缩维 i 从 0 到 in-1。
    out: List[List[float]] = []
    for x_row in x_rows:
        y_row: List[float] = []
        for w_row in w_rows:
            s = 0.0
            for i in range(in_dim):
                s += x_row[i] * w_row[i]
            y_row.append(s)
        out.append(y_row)
    return out
