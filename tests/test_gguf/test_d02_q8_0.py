"""Q8_0 类型卡（D02）的专属单测。

全部用合成 Q8_0 字节跑，不依赖真实模型；真模型抽查在
test_d02_q8_0_real.py，由 D02_RUN_REAL 门控（缺文件即跳过）。

覆盖 D02 专属验收：
① 手写小样例：构造 2 个块（含负值、d≠1），按公式 v = qs[i]*d 独立手算期望
   值逐元素比对（容差 1e-6）；
② 首末块边界切片一致：整块解码与「只切首块 / 只切末块」子切片解码逐元素一致；
③ 非整块形状行为如实声明并测：n 非 32 整数倍时按末块实际存在元素解码，缺字节抛错；
④ nbytes / stride 与 D01 块表交叉断言（_BLOCK_TABLE[8]=(32,34)）；
⑤ 真模型抽查（D02_RUN_REAL 门控）：主模型任一 Q8_0 张量首块解码与独立手算比对。
"""
from __future__ import annotations

import struct

import pytest

from gguf.spec import _BLOCK_TABLE, tensor_nbytes
from gguf.types import (
    Q8_0_BLOCK_ELEMS,
    Q8_0_BLOCK_SIZE,
    Q8_0_TYPE_ID,
    dequantize_row_q8_0,
)

pytestmark = pytest.mark.usefixtures("tmp_path")  # noqa: 仅占位，实际用 tmp_path 形参注入
TOL = 1e-6

# 用到临时目录的测试直接以 tmp_path 形参注入（不用 usefixtures，避免名字不注入）。


# --- 合成 Q8_0 块工具 -------------------------------------------------------

def _pack_block(d_float: float, qs) -> bytes:
    """把一个块打包成 34 字节：fp16 小端标度 d + 32 个 int8。"""
    assert len(qs) == Q8_0_BLOCK_ELEMS
    half = struct.pack("<e", d_float)
    return half + bytes(q & 0xFF for q in qs)


def _two_blocks_bytes():
    """构造 2 个块：块0 d=1.0、qs=-3..28；块1 d=0.5、含负值与极值。"""
    b0 = _pack_block(1.0, list(range(-3, 29)))
    qs1 = [-128, -1, 0, 1, 127] + [5] * 27
    b1 = _pack_block(0.5, qs1)
    return b0 + b1, b0, b1


def _expected_two_blocks():
    """与解码公式 v = qs[i]*d 完全一致的独立手算期望值。"""
    exp0 = [(i - 3) * 1.0 for i in range(32)]
    qs1 = [-128, -1, 0, 1, 127] + [5] * 27
    exp1 = [q * 0.5 for q in qs1]
    return exp0 + exp1


# --- 块布局常量与 D01 块表交叉一致 -----------------------------------------

def test_block_constants_cross_check_d01_block_table():
    """D02 的块常量与 D01 块表 _BLOCK_TABLE[8]=(32,34) 逐项一致。"""
    assert Q8_0_TYPE_ID == 8
    assert Q8_0_BLOCK_ELEMS == 32
    assert Q8_0_BLOCK_SIZE == 34
    assert _BLOCK_TABLE[Q8_0_TYPE_ID] == (32, 34)


def test_stride_and_nbytes_cross_check():
    """步长 34 字节/块；nbytes 估算与块表一致（64 元素 -> 2 块 -> 68 字节）。"""
    assert tensor_nbytes([64], Q8_0_TYPE_ID) == 2 * Q8_0_BLOCK_SIZE == 68
    assert tensor_nbytes([32], Q8_0_TYPE_ID) == 34
    assert tensor_nbytes([1], Q8_0_TYPE_ID) == 34      # 不足一块按一块计
    assert tensor_nbytes([96], Q8_0_TYPE_ID) == 3 * 34


# --- 验收①：手写样例逐元素手算比对 -----------------------------------------

def test_dequantize_two_blocks_matches_hand_computed():
    """2 个块（含负值、d≠1），逐元素与手算期望一致，容差 1e-6。"""
    data, _b0, _b1 = _two_blocks_bytes()
    out = dequantize_row_q8_0(data, 64)
    exp = _expected_two_blocks()
    assert len(out) == 64
    for i, (got, want) in enumerate(zip(out, exp)):
        assert abs(got - want) <= TOL, (i, got, want)
    # 含负值与极值的代表点核对
    assert abs(out[0] - (-3.0)) <= TOL          # 块0 首元素 -3*1.0
    assert abs(out[32] - (-64.0)) <= TOL        # 块1 首元素 -128*0.5
    assert abs(out[36] - (63.5)) <= TOL         # 块1 第 5 元素 127*0.5
    assert out[3] == 0.0 and out[34] == 0.0     # 两个 0（块0 qs[3]=0；块1 qs[2]=0）


def test_dequantize_values_are_float():
    out = dequantize_row_q8_0(_two_blocks_bytes()[0], 64)
    assert all(isinstance(v, float) for v in out)


# --- 验收②：首末块边界切片一致 ---------------------------------------------

def test_first_and_last_block_slice_consistent():
    """整块解码与「只切首块 / 只切末块」子切片解码逐元素一致（边界切片）。"""
    data, b0, b1 = _two_blocks_bytes()
    whole = dequantize_row_q8_0(data, 64)
    first_only = dequantize_row_q8_0(b0, 32)         # 只喂首块 34 字节
    last_only = dequantize_row_q8_0(b1, 32)          # 只喂末块 34 字节
    # 首块切片 == 整块前 32
    assert whole[:32] == pytest.approx(first_only, abs=TOL)
    # 末块切片 == 整块后 32
    assert whole[32:] == pytest.approx(last_only, abs=TOL)


def test_middle_slice_consistent_for_three_blocks():
    """扩展到 3 块：只切中间块与整块中间 32 逐元素一致。"""
    b0 = _pack_block(2.0, [1] * 32)
    b1 = _pack_block(-1.5, list(range(-16, 16)))
    b2 = _pack_block(0.25, [100] * 32)
    data = b0 + b1 + b2
    whole = dequantize_row_q8_0(data, 96)
    mid = dequantize_row_q8_0(b1, 32)
    assert whole[32:64] == pytest.approx(mid, abs=TOL)
    assert whole[0] == pytest.approx(2.0, abs=TOL)
    assert whole[64] == pytest.approx(25.0, abs=TOL)


# --- 验收③：非整块形状行为如实声明并测 -------------------------------------

def test_partial_trailing_block_uses_present_elements():
    """n 非 32 整数倍：末块只解码实际存在的元素，不越界、返回长度 n。"""
    data, _b0, _b1 = _two_blocks_bytes()
    out = dequantize_row_q8_0(data, 40)   # 32(整块) + 8(末块残余)
    assert len(out) == 40
    assert out[:32] == pytest.approx(_expected_two_blocks()[:32], abs=TOL)
    # 末块前 8 个：qs=[-128,-1,0,1,127,5,5,5] * 0.5
    exp_tail = [q * 0.5 for q in [-128, -1, 0, 1, 127, 5, 5, 5]]
    assert out[32:] == pytest.approx(exp_tail, abs=TOL)


def test_zero_elements_returns_empty():
    assert dequantize_row_q8_0(b"", 0) == []


def test_insufficient_bytes_raises_valueerror():
    """字节不足以覆盖 n 个元素（含末块残余）时抛 ValueError，信息含缺字节数。"""
    data, _b0, _b1 = _two_blocks_bytes()
    with pytest.raises(ValueError) as ei:
        dequantize_row_q8_0(data, 65)   # 需 3 块 102 字节，实有 68
    msg = str(ei.value)
    assert "需要 102 字节" in msg and "仅 68 字节" in msg


def test_negative_n_raises():
    with pytest.raises(ValueError):
        dequantize_row_q8_0(b"\x00" * 34, -1)


# --- 验收④（补充）：与 TensorReader 读路径集成 ------------------------------

def test_decode_integrates_with_tensor_reader(tmp_path):
    """经 D01 视图读张量原始字节后解码，与直接切片解码一致。

    build_gguf 会先补 auto-pad 零把数据区填到张量声明大小，再把 extra_tail
    追加在数据区末尾。因此张量（offset 0）读到的首 nbytes 是零，extra_tail
    落在文件末尾 len(data) 字节处。这里从末尾取回构造的 68 字节解码，验证
    解码与 D01 只读视图取字节的集成一致。
    """
    from gguf.view import _parse
    from .gguf_synth import build_gguf

    data, _b0, _b1 = _two_blocks_bytes()
    p = build_gguf(tmp_path / "q8.gguf",
                   tensors=[("blk.0.attn_q.weight", [64], "Q8_0", 0)],
                   extra_tail=data)
    view = _parse(p)
    try:
        t = view.tensor("blk.0.attn_q.weight")
        assert t.type == "Q8_0" and t.type_id == 8
        # extra_tail 恒在文件末尾 len(data) 字节处。
        raw = view.read_bytes(view.file_size - len(data), len(data))
        assert raw == data
        decoded = dequantize_row_q8_0(raw, 64)
        assert decoded == pytest.approx(_expected_two_blocks(), abs=TOL)
    finally:
        view.close()
