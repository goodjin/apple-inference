"""G02 真 GGUF 切片对拍（找茬 B1/B2 修订，卡 G02 小修）。

证据链（先读）：
- oracle：``.worktrees/integration/.runs/G00-oracle-g4/logs/gen-clean.out``
  （llama-debug 1.1.1，Qwen4-35B-A3B-Q4_K_M，prompt "hello" 单 token 位置 0，
  整图 debug dump；f32 按 ``%.4f`` 打印 4 位小数，``sum`` 6 位小数）。
- 真实权重：主模型三分片里本层需要的切片（只读 mmap，不整表加载）：
    token_embd.weight          Q8_0 [2048, 248320]  行 14556 = "hello"
    blk.0.hc_attn_norm.weight  F32  [8192]
    blk.0.hc_attn_down_inject  Q8_0 [8192, 260]    行 [0,256)=down，行 [256,260)=inject
    blk.0.hc_attn_up.weight    Q8_0 [256, 8192]
    blk.1.ple_conv1d.weight    BF16 [4, 8192]      ne0=K=4 最快（(ch*K+k) 行主序）
- 冻结参照：``gguf/scalar/hc.py``（``hc_mix`` 与 ``mul_mat``/``scale``）、
  ``gguf/scalar/rmsnorm.py``（``rms_norm``）、``gguf/scalar/activation.py``（``silu``）。

覆盖（对应找茬 B1/B2 / Q1）：
1. ``test_real_hc_layer0_frozen_reference_*``：用真 GGUF 切片 + 冻结 ``hc_mix``
   现算 mixed / inject，对拍 dump 的 ``hc_mixed-0`` / ``hc_inject-0``（首/末边界元素
   与 sum）。冻结参照按 f32 激活算，而二进制在 Q8_0 权重上会把激活量化成 Q8_0，
   差额是量化分量（档 Q，实测见用例内常数）；同时钉住 H1 列序（inject 在融合张量
   尾 4 行）、HC 归约方向与 Q8_0 反量化路径。
2. ``test_real_hc_layer0_q8_activation_path_*``：按 ggml ``quantize_row_q8_0_ref``
   （ggml-quants.c:276-298）复刻二进制的激活量化路径，逐级对拍 dump 的
   ``hc_norm-0``（4 流首/末边界 + sum）、``node_15``（silu(lo/hc)）、
   ``hc_gate-0``、``hc_inject-0``、``hc_mixed-0``，按打印精度 1e-4 判定——
   把用例 1 的量化分量解释清楚（残余全被激活量化规则解释）。
3. ``test_real_ple_conv1d_weight_against_dump``：真 ``blk.1.ple_conv1d.weight``
   （BF16）对 dump 的卷积输入 ``node_184``（IM2COL，通道行 4 tap）与输出
   ``node_186`` / ``node_190``（silu），钉住 (a) 通道行主序 (ch*K+k)、(b) tap 3 =
   当前输入、(c) BF16 反量化 + silu 路径。单 token/零历史 dump 的 tap0..tap2 恒为
   0，多 tap 相对顺序不可区分（见用例注释；留 G09 多步端到端）。

缺主模型任一分片或 dump 不在场时全部 SKIP（门控照 G00-pre 真值用例模式）。
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

from gguf.lookup.embd import lookup_token_embedding, tensor_data_base
from gguf.scalar.activation import silu
from gguf.scalar.hc import hc_mix, mul_mat
from gguf.scalar.rmsnorm import rms_norm
from gguf.types.bf16 import dequantize_row_bf16
from gguf.types.q8_0 import dequantize_row_q8_0
from gguf.view import _parse

MODEL_DIR = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
MAIN_SHARDS = [
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]

# dump 位置：合入 main 后在仓库根；在 G02 等 worktree 下在兄弟 worktree integration 里。
_DUMP_CANDIDATES = [
    _REPO_ROOT / ".runs/G00-oracle-g4/logs/gen-clean.out",
    _REPO_ROOT.parent / "integration/.runs/G00-oracle-g4/logs/gen-clean.out",
]


# ---------------------------------------------------------------- 读数与门控


def _require_dump():
    for p in _DUMP_CANDIDATES:
        if p.exists():
            return p
    pytest.skip("缺 gen-clean.out（G00-oracle-g4 整图 dump），跳过真 GGUF 对拍")


def _require_model():
    paths = [MODEL_DIR / s for s in MAIN_SHARDS]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"缺 Qwen4 主模型分片，跳过真 GGUF 对拍：{missing}")
    _require_dump()
    return paths


@pytest.fixture
def views():
    paths = _require_model()
    vs = [_parse(p) for p in paths]
    try:
        yield vs
    finally:
        for v in vs:
            v.close()


def _find(views, name):
    for v in views:
        try:
            return v, v.tensor(name)
        except KeyError:
            continue
    raise AssertionError(f"主模型里找不到张量 {name}")


def _kv(views, key):
    for v in views:
        val = v.kv_get(key, None)
        if val is not None:
            return val
    raise AssertionError(f"主模型 KV 里找不到 {key}")


def _read_raw(views, name):
    v, entry = _find(views, name)
    base = tensor_data_base(v)
    return v.read_bytes(base + entry.offset, entry.nbytes), entry


def _dequant(views, name):
    """按张量类型反量化整张量（F32/Q8_0/BF16 三种，够本卡用）。"""
    raw, entry = _read_raw(views, name)
    n = entry.numel
    if entry.type == "F32":
        return list(struct.unpack(f"<{n}f", raw[: 4 * n]))
    if entry.type == "Q8_0":
        return dequantize_row_q8_0(raw, n)
    if entry.type == "BF16":
        return dequantize_row_bf16(raw, n)
    raise AssertionError(f"{name}: 不支持的类型 {entry.type}")


# ---------------------------------------------------------------- 冻结参照辅助


def _sigmoid(v):
    if v < 0.0:
        e = math.exp(v)
        return e / (1.0 + e)
    return 1.0 / (1.0 + math.exp(-v))


def _f16(v):
    return struct.unpack("<e", struct.pack("<e", v))[0]


def _q8_roundtrip(vals):
    """ggml ``quantize_row_q8_0_ref``（ggml-quants.c:276-298）+ ``dequantize_row_q8_0``
    （:553-566）的逐步复刻：每 32 块取 amax；d = amax/127（fp16 存标度）；
    id = 1/d；q = roundf(x*id)（半值远离 0）；值 = q * fp16(d)。

    说明：C 侧 d/id 是 f32，这里用 double 计算；与 f32 的差额在 1e-7 量级，远小于
    dump 的 4 位小数打印精度（用例实测与 dump 逐位到打印位一致）。
    """
    out = []
    for b in range(0, len(vals), 32):
        blk = vals[b:b + 32]
        amax = max(abs(v) for v in blk)
        d = amax / 127.0
        inv = (1.0 / d) if d else 0.0
        dh = _f16(d)
        for v in blk:
            x0 = v * inv
            if x0 >= 0.0:
                q = int(math.floor(x0 + 0.5))
            else:
                q = -int(math.floor(-x0 + 0.5))
            out.append(q * dh)
    return out


def _layer0_hc_slice(views):
    """单 token "hello" 的层 0 attn 侧 HC 输入与真实权重（切成 hc.py 约定的形状）。"""
    v_emb, _ = _find(views, "token_embd.weight")
    inp = lookup_token_embedding(v_emb, 14556)  # "hello"（G00-oracle-g4 report §1）
    assert len(inp) == 2048
    eps = _kv(views, "qwen4exp.attention.layer_norm_rms_epsilon")
    assert eps == pytest.approx(1e-6, rel=0.0, abs=1e-12)

    _, e_norm = _find(views, "blk.0.hc_attn_norm.weight")
    _, e_di = _find(views, "blk.0.hc_attn_down_inject.weight")
    _, e_up = _find(views, "blk.0.hc_attn_up.weight")
    assert e_norm.type == "F32" and e_norm.dims == [8192]
    assert e_di.type == "Q8_0" and e_di.dims == [8192, 260]
    assert e_up.type == "Q8_0" and e_up.dims == [256, 8192]

    n_embd, hc, hc_lr = 2048, 4, 256
    k_dim = n_embd * hc  # 8192
    w_norm = _dequant(views, "blk.0.hc_attn_norm.weight")
    di = _dequant(views, "blk.0.hc_attn_down_inject.weight")  # 260 行 × 8192
    up = _dequant(views, "blk.0.hc_attn_up.weight")  # 8192 行 × 256

    # hc.py 约定：w_down=[hc_dim, r]、w_inject=[hc_dim, hc]、w_up=[r, hc_dim]，
    # 均按 [输入下标][输出下标] 排。GGUF 行主序是 [输出行, 输入列] → 转置。
    # H1 列序（hc.py docstring 定案）：down_inject 行 [0,hc_lr)=down、[hc_lr, 260)=inject。
    w_down = [[di[i * k_dim + k] for i in range(hc_lr)] for k in range(k_dim)]
    w_inject = [[di[(hc_lr + c) * k_dim + k] for c in range(hc)] for k in range(k_dim)]
    w_up = [[up[j * hc_lr + k] for j in range(k_dim)] for k in range(hc_lr)]
    return inp, eps, w_norm, w_down, w_inject, w_up


# ============================================================
# 1. 冻结参照 hc.py:hc_mix 对拍真 GGUF 切片（档 Q 量化路径容差）
# ============================================================

# dump 期望值（gen-clean.out，层 0 attn 侧；行号注明出处）：
#   hc_mixed-0 = {2048,1,1,1}（:148-154）：首 3 [0.8511, 0.6435, -0.3814]
#     （:150）、末 3 [0.8030, 1.3475, 0.0443]（:150）、sum -35.437172（:154）。
#   hc_inject-0 = VIEW(node_13) 尾 4 行（:813-819）：[-26.1067, -23.5747,
#     -26.6237, -2.4076]，sum -78.712700。它是 node_12/hc 之后的值
#     （node_13 = SCALE(node_12, 1/hc)，:110-116），即 hc.py:hc_mix 返回的
#     inject 再除以 hc 才与它同口径。
_DUMP_HC_MIXED_FIRST3 = [0.8511, 0.6435, -0.3814]
_DUMP_HC_MIXED_LAST3 = [0.8030, 1.3475, 0.0443]
_DUMP_HC_MIXED_SUM = -35.437172
_DUMP_HC_INJECT = [-26.1067, -23.5747, -26.6237, -2.4076]
_DUMP_HC_INJECT_SUM = -78.712700

# 档 Q（量化路径分量，Q1）：冻结参照按 f32 激活算，二进制在 Q8_0 权重上把激活
# 量化成 Q8_0（ggml vec_dot_type），差额全程是量化噪声。
# 实测最大偏差（本机，2026-12-23）：
#   mixed 元素 0.0130（末 3 第 2 个），mixed sum 0.892；
#   inject 元素 0.0061，inject sum 0.0091。
# 冻结限值取实测的 ~1.5 倍；G09 真模型路径不能直接套档 A（rtol 2e-6）。
_QUANT_TOL_ELEM_MIXED = 0.02
_QUANT_TOL_SUM_MIXED = 1.0
_QUANT_TOL_ELEM_INJECT = 0.01
_QUANT_TOL_SUM_INJECT = 0.05


def test_real_hc_layer0_frozen_reference_quant_path_tolerance(views):
    """真 GGUF 切片走冻结 hc_mix，对拍 gen-clean.out 的 hc_mixed-0 / hc_inject-0。

    输入：inpL = token_embd 行 14556（"hello"，dump model.input_embed :21-27），
    x = repeat(inpL, hc=4)（dump hc_init :56-70，4 条流同值）。
    权重：blk.0.hc_attn_norm(F32)、hc_attn_down_inject(Q8_0, 行 0..255=down /
    256..259=inject)、hc_attn_up(Q8_0)。
    判定：mixed 与 inject（/hc 后）各自对拍首/末边界元素与 sum，容差=档 Q。
    """
    inp, eps, w_norm, w_down, w_inject, w_up = _layer0_hc_slice(views)
    n_embd, hc = 2048, 4
    x = [[[inp[e]] for _ in range(hc)] for e in range(n_embd)]  # [n_embd, hc, T=1]
    mixed, inject = hc_mix(x, w_norm, w_down, w_up, w_inject, eps, hc)

    m = [mixed[e][0] for e in range(n_embd)]
    assert m[:3] == pytest.approx(_DUMP_HC_MIXED_FIRST3, abs=_QUANT_TOL_ELEM_MIXED)
    assert m[-3:] == pytest.approx(_DUMP_HC_MIXED_LAST3, abs=_QUANT_TOL_ELEM_MIXED)
    assert sum(m) == pytest.approx(_DUMP_HC_MIXED_SUM, abs=_QUANT_TOL_SUM_MIXED)

    # inject：hc.py 返回 w_inject·xn（未缩放）；dump 的 hc_inject-0 = (w_inject·xn)/hc
    # （node_13 = SCALE(node_12, 1/hc) 后取尾 4 行）；hc_combine 用 inject*(1/hc)。
    inj_scaled = [inject[c][0] / hc for c in range(hc)]
    assert inj_scaled == pytest.approx(_DUMP_HC_INJECT, abs=_QUANT_TOL_ELEM_INJECT)
    assert sum(inj_scaled) == pytest.approx(_DUMP_HC_INJECT_SUM, abs=_QUANT_TOL_SUM_INJECT)

    # 结构反证：H1 列序钉死。若把 down/inject 行切反，inject 会是 down 的值（量级
    # 差 ~4 倍且分量不同），mixed 的近零值也会完全错位——上面两条断言即随之失败。
    assert len(mixed) == n_embd and len(inject) == hc


# ============================================================
# 2. Q8_0 激活量化路径逐级对拍 dump（打印精度 1e-4）
# ============================================================

# dump 逐级期望值（gen-clean.out）：
#   hc_norm-0 (reshaped) {2048,4}（:93-102）：按流行 c=0..3 的首 3 / 末 3
#     （:95-98）与 sum -99.584740（:102）——即 grouped RMSNorm 输出 xn。
_DUMP_XN_STREAM_FIRST3 = [
    [0.7655, 0.8268, -0.4019],
    [1.0247, 0.8444, -0.4118],
    [1.1570, 0.8171, -0.4267],
    [0.7775, 0.8356, -0.4195],
]
_DUMP_XN_STREAM_LAST3 = [
    [0.6497, 1.4017, 0.1583],
    [1.0555, 1.8357, 0.1451],
    [0.9816, 1.6239, 0.3011],
    [0.6123, 1.6654, 0.3390],
]
_DUMP_XN_SUM = -99.584740
#   node_15 = SILU(VIEW(node_13, 256))（:124-130）：首 3 [-0.0854, -0.2077, -0.2708]、
#     末 3 [-0.1489, -0.0581, -0.1079]、sum 73.084869。
_DUMP_NODE15_FIRST3 = [-0.0854, -0.2077, -0.2708]
_DUMP_NODE15_LAST3 = [-0.1489, -0.0581, -0.1079]
_DUMP_NODE15_SUM = 73.084869
#   hc_gate-0 = {8192,1,1,1}（:131-137）：首 3 [0.7068, 5.4301, 1.2751]、
#     末 3 [2.0742, 5.2328, -12.0311]、sum 32810.808594。
_DUMP_GATE_FIRST3 = [0.7068, 5.4301, 1.2751]
_DUMP_GATE_LAST3 = [2.0742, 5.2328, -12.0311]
_DUMP_GATE_SUM = 32810.808594

_PRINT_TOL = 1e-4  # dump 打印 4 位小数（±5e-5）+ 累加顺序差余量


def test_real_hc_layer0_q8_activation_path_matches_dump(views):
    """按 ggml 的 Q8_0 激活量化规则复刻二进制路径，逐级对拍 dump 到打印精度。

    链路（qwen4exp.cpp:281-318，非融合路径）：
      xn     = grouped rms_norm(inp, eps, w_norm)          → dump hc_norm-0
      lo     = (w_down · Q8(xn)) / hc  → silu(lo)           → dump node_15
      gate   = w_up · Q8(node_15)                           → dump hc_gate-0
      inject = (w_inject · Q8(xn)) / hc                     → dump hc_inject-0
      mixed  = (1/hc) Σ_c xn · sigmoid(gate)                 → dump hc_mixed-0
    权重 Q8_0 → ggml mul_mat 先把 f32 激活量化为 Q8_0（vec_dot_type），
    Q8_0 量化规则见 ggml-quants.c:276-298（_q8_roundtrip）。
    """
    inp, eps, w_norm, w_down, w_inject, w_up = _layer0_hc_slice(views)
    n_embd, hc, hc_lr = 2048, 4, 256
    k_dim = n_embd * hc

    # ---- xn：逐流 rms_norm（复用冻结 rmsnorm），对拍 dump hc_norm-0 ----
    xn = []
    for c in range(hc):
        xn.extend(rms_norm(inp, eps, w_norm[c * n_embd:(c + 1) * n_embd]))
    assert len(xn) == k_dim
    for c in range(hc):
        seg = xn[c * n_embd:(c + 1) * n_embd]
        assert seg[:3] == pytest.approx(_DUMP_XN_STREAM_FIRST3[c], abs=_PRINT_TOL)
        assert seg[-3:] == pytest.approx(_DUMP_XN_STREAM_LAST3[c], abs=_PRINT_TOL)
    assert sum(xn) == pytest.approx(_DUMP_XN_SUM, rel=1e-5, abs=1e-3)

    # ---- lo = silu((w_down · Q8(xn)) * 1/hc) → node_15 ----
    xn_q = _q8_roundtrip(xn)
    lo = mul_mat(w_down, [[v] for v in xn_q])  # [256][1]
    lo_s = silu([lo[r][0] * 0.25 for r in range(hc_lr)])
    assert lo_s[:3] == pytest.approx(_DUMP_NODE15_FIRST3, abs=_PRINT_TOL)
    assert lo_s[-3:] == pytest.approx(_DUMP_NODE15_LAST3, abs=_PRINT_TOL)
    assert sum(lo_s) == pytest.approx(_DUMP_NODE15_SUM, rel=1e-5, abs=1e-3)

    # ---- gate = w_up · Q8(node_15) → hc_gate-0 ----
    gate = mul_mat(w_up, [[v] for v in _q8_roundtrip(lo_s)])  # [8192][1]
    g = [gate[j][0] for j in range(k_dim)]
    assert g[:3] == pytest.approx(_DUMP_GATE_FIRST3, abs=_PRINT_TOL)
    assert g[-3:] == pytest.approx(_DUMP_GATE_LAST3, abs=_PRINT_TOL)
    assert sum(g) == pytest.approx(_DUMP_GATE_SUM, rel=1e-5, abs=1e-3)

    # ---- inject = (w_inject · Q8(xn)) / hc → hc_inject-0 ----
    inj = mul_mat(w_inject, [[v] for v in xn_q])  # [4][1]
    inj_s = [inj[c][0] * 0.25 for c in range(hc)]
    assert inj_s == pytest.approx(_DUMP_HC_INJECT, abs=_PRINT_TOL)
    assert sum(inj_s) == pytest.approx(_DUMP_HC_INJECT_SUM, rel=1e-5, abs=1e-3)

    # ---- mixed = (1/hc) Σ_c xn * sigmoid(gate) → hc_mixed-0 ----
    mixed = []
    for e in range(n_embd):
        acc = 0.0
        for c in range(hc):
            idx = c * n_embd + e
            acc += xn[idx] * _sigmoid(g[idx])
        mixed.append(acc * 0.25)
    assert mixed[:3] == pytest.approx(_DUMP_HC_MIXED_FIRST3, abs=_PRINT_TOL)
    assert mixed[-3:] == pytest.approx(_DUMP_HC_MIXED_LAST3, abs=_PRINT_TOL)
    assert sum(mixed) == pytest.approx(_DUMP_HC_MIXED_SUM, rel=1e-5, abs=1e-3)


# ============================================================
# 3. 真 ple_conv1d 权重（BF16）对拍 dump 的 IM2COL 输入/卷积输出
# ============================================================

# gen-clean.out：
#   node_184 = IM2COL(leaf_43{4}, node_179{10,8192})（:1697-1719）：每通道 4 个 tap
#     （ne0=4 最快，内存 = (ch*K+k) 行主序）。零历史 + 单 token → tap0..2 全 0，
#     tap3 = 当前输入（= node_175 归一后 gated，:1597-1606）。
#     通道 0/1/2 的 tap3：[0.2111, -0.0312, -0.0631]（:1700-1708）；
#     通道 8189/8190/8191 的 tap3：[-0.4256, -0.2028, 0.4817]（:1712-1719）。
#   node_186 = MUL_MAT(blk.1.ple_conv1d.weight{4,1,8192}, node_184)（:1743-1765）：
#     首 3 [-0.0001, 0.0001, 0.0001]、末 3 [0.0046, 0.0024, -0.0033]、
#     sum -5.626296（:1765）。
#   node_190 = SILU(...)（:1787-1793）→ ple_conv_out-1（:1794-1803）：
#     首 3 [-0.0001, 0.0000, 0.0000]、末 3 [0.0023, 0.0012, -0.0017]、
#     sum -1.981574（:1803）。
_PLE_CONV_CHANNELS = [0, 1, 2, 8189, 8190, 8191]
_PLE_CONV_TAPS = [
    [0.0000, 0.0000, 0.0000, 0.2111],
    [0.0000, 0.0000, 0.0000, -0.0312],
    [0.0000, 0.0000, 0.0000, -0.0631],
    [0.0000, 0.0000, 0.0000, -0.4256],
    [0.0000, 0.0000, 0.0000, -0.2028],
    [0.0000, 0.0000, 0.0000, 0.4817],
]
_PLE_CONV_NODE186 = [-0.0001, 0.0001, 0.0001, 0.0046, 0.0024, -0.0033]
_PLE_CONV_NODE190 = [-0.0001, 0.0000, 0.0000, 0.0023, 0.0012, -0.0017]


def test_real_ple_conv1d_weight_against_dump(views):
    """真 BF16 ple_conv1d 权重 × dump node_184 的 taps → 对拍 node_186 / node_190。

    钉住：通道行主序（GGUF ne0=K=4 最快 → (ch*K+k)）、tap 3 = 当前输入、
    BF16 反量化路径、silu 步。
    局限（如实）：单 token/零历史（hello-world.out 的 T=2 预填仍为零历史）时
    tap0..tap2 恒为 0，tap 0/1/2 的相对顺序在此 dump 里不可区分 → 多 tap 顺序
    留 G09 多步端到端对拍（REPORT.md 记录）。
    """
    _, e_conv = _find(views, "blk.1.ple_conv1d.weight")
    assert e_conv.type == "BF16" and e_conv.dims == [4, 8192]
    w = _dequant(views, "blk.1.ple_conv1d.weight")
    assert len(w) == 4 * 8192

    out_calc = []
    silu_calc = []
    for ch, taps in zip(_PLE_CONV_CHANNELS, _PLE_CONV_TAPS):
        assert taps[:3] == [0.0, 0.0, 0.0]  # 零历史：tap0..2 不参与
        row = w[ch * 4:(ch + 1) * 4]  # 通道行主序 (ch*K + k)
        v = sum(row[k] * taps[k] for k in range(4))
        out_calc.append(v)
        silu_calc.append(silu([v])[0])

    # node_184/taps 与 node_186 都是 4 位小数打印 → 容差 1e-4（打印 ±5e-5 + 权重×tap
    # 舍入）。ch1/ch2 的值在 5e-5~6e-5，与打印 0.0001 的差完全来自四舍五入。
    assert out_calc == pytest.approx(_PLE_CONV_NODE186, abs=_PRINT_TOL)
    assert silu_calc == pytest.approx(_PLE_CONV_NODE190, abs=_PRINT_TOL)
