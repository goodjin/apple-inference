"""F-pre.spec.export.01 —— spec.json 导出器测试（``gguf/spec_export.py``）。

分两部分：

1. **合成模型**（默认就跑，不读真模型、不联网）——自建带 F32/数组 KV 的
   GGUF 小文件，覆盖：成功导出的字段与取值、重复导出逐字节相同、架构不在
   白名单拒收、必需 KV 缺失/类型非法拒收、qwen4exp 的
   ``feed_forward_length`` 导出 null（MoE 语义差异）、CLI 用法错误与错误码
   （2 用法 / 3 模型被拒）、``--out`` 落盘与 stdout 两种输出形态。
2. **真模型**（门控 ``F_PRE_SPEC_RUN_REAL=1``）——小模型
   ``MNN-Pocket-0.3B-Instruct-Q4_1.gguf``（qwen3）逐项核对字段值（28 层 /
   896 / 2560 / 14 / 2 / 64 / 64 / 40960 / rms_eps≈1e-6 / rope_freq_base=1e6 /
   rope_sections=null / eos=65512 / 310 条张量 / 分片 SHA-256），重复导出
   逐字节相同；主模型 qwen4exp 三分片至少导出成功并可被解析。

真模型用例的门控名是 ``F_PRE_SPEC_RUN_REAL``（与 D04 的 ``D04_RUN_REAL``
同一风格）：环境变量没设时这些用例 skip，其余用例照跑。
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from gguf.spec import GGML_TYPES
from gguf.spec_export import (
    EXIT_IO,
    EXIT_MODEL_REJECTED,
    EXIT_OK,
    EXIT_USAGE,
    SPEC_VERSION,
    SpecExportError,
    export_spec,
    main,
    spec_to_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# GGML 类型名 → 枚举 id（用仓库既有映射 gguf.spec.GGML_TYPES 反查，不手写魔数）。
GGML_TYPES_BY_NAME = {name: tid for tid, name in GGML_TYPES.items()}

# 真模型门控（本卡专用；不设则真模型用例 skip）。
REAL_GATE = "F_PRE_SPEC_RUN_REAL"

SMALL_MODEL = Path(
    "/Users/good/local-ai/models/mnn-pocket-0.3b-gguf/"
    "MNN-Pocket-0.3B-Instruct-Q4_1.gguf")
SMALL_MODEL_SHA256 = (
    "a281c127e388b16537fd3f5d31ab32d3f87739e6dc514ac1093c80d9eac8d097")

MAIN_MODEL_DIR = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
MAIN_MODEL_SHARDS = [
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]

# ---------------------------------------------------------------------------
# 合成 GGUF 构造器（本文件自带，支持 F32 与 u32 数组 KV —— 现有
# gguf_synth.build_gguf 只支持 u32/i32/bool/str/str 数组，够不上
# rms_eps / rope.freq_base 这类浮点 KV）。只写 tmp_path，不碰真模型。
# ---------------------------------------------------------------------------

_T_U32, _T_F32, _T_BOOL, _T_STR, _T_ARR_U32 = 4, 6, 7, 8, 9
_TYPE_F32, _TYPE_Q4_1 = 0, 3


def _kv_bytes(key: str, value) -> bytes:
    kb = key.encode("utf-8")
    out = bytearray()
    out += struct.pack("<Q", len(kb)) + kb
    if isinstance(value, bool):
        out += struct.pack("<I", _T_BOOL) + struct.pack("<B", 1 if value else 0)
    elif isinstance(value, int):
        out += struct.pack("<I", _T_U32) + struct.pack("<I", value)
    elif isinstance(value, float):
        out += struct.pack("<I", _T_F32) + struct.pack("<f", value)
    elif isinstance(value, str):
        vb = value.encode("utf-8")
        out += struct.pack("<I", _T_STR) + struct.pack("<Q", len(vb)) + vb
    elif isinstance(value, (list, tuple)):
        # 布尔数组（如 recurrent_layers）按 bool 元素写；其余按 u32 写。
        if value and all(isinstance(item, bool) for item in value):
            out += struct.pack("<I", 9) + struct.pack("<I", _T_BOOL)
            out += struct.pack("<Q", len(value))
            for item in value:
                out += struct.pack("<B", 1 if item else 0)
        else:
            out += struct.pack("<I", _T_ARR_U32) + struct.pack("<I", _T_U32)
            out += struct.pack("<Q", len(value))
            for item in value:
                out += struct.pack("<I", int(item))
    else:
        raise ValueError(f"test builder: 不支持的 KV 类型 {type(value).__name__}")
    return bytes(out)


def _tensor_bytes(name: str, dims, type_id: int, offset: int) -> bytes:
    nb = name.encode("utf-8")
    out = bytearray()
    out += struct.pack("<Q", len(nb)) + nb
    out += struct.pack("<I", len(dims))
    for dim in dims:
        out += struct.pack("<Q", dim)
    out += struct.pack("<I", type_id)
    out += struct.pack("<Q", offset)
    return bytes(out)


def build_model(path: Path, kv, tensors) -> Path:
    """写一个合成 GGUF（头 + KV + 张量目录 + 零尾巴），返回路径。

    ``kv`` 为 dict（值支持 int/float/bool/str/整型数组）；``tensors`` 为
    ``(name, dims, type_id, offset)`` 列表。
    """
    from gguf.spec import tensor_nbytes

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", len(kv))
    for key, value in kv.items():
        buf += _kv_bytes(key, value)
    for name, dims, type_id, offset in tensors:
        buf += _tensor_bytes(name, dims, type_id, offset)
    # 数据区补零到「张量 offset + nbytes」刚好落在文件尾（视图的越界检查
    # 以文件尾为准），否则会被判偏移溢出。
    header_end = len(buf)
    max_end = 0
    for _name, dims, type_id, offset in tensors:
        nbytes = tensor_nbytes(dims, type_id)
        max_end = max(max_end, offset + (nbytes or 0))
    if header_end + max_end > len(buf):
        buf += b"\x00" * (header_end + max_end - len(buf))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


def qwen3_kv(**overrides):
    """一份齐全的 qwen3 头部 KV（值为小模型形状，便于与真模型对照）。"""
    kv = {
        "general.architecture": "qwen3",
        "qwen3.block_count": 28,
        "qwen3.embedding_length": 896,
        "qwen3.feed_forward_length": 2560,
        "qwen3.attention.head_count": 14,
        "qwen3.attention.head_count_kv": 2,
        "qwen3.attention.key_length": 64,
        "qwen3.attention.value_length": 64,
        "qwen3.context_length": 40960,
        "qwen3.attention.layer_norm_rms_epsilon": 9.999999974752427e-07,
        "qwen3.rope.freq_base": 1000000.0,
        "tokenizer.ggml.eos_token_id": 65512,
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.add_eos_token": False,
    }
    kv.update(overrides)
    return kv


SYNTH_TENSORS = [
    ("blk.0.attn_norm.weight", [896], _TYPE_F32, 0),
    ("blk.0.attn_q.weight", [896, 128], _TYPE_Q4_1, 3584),
    ("token_embd.weight", [896, 256], _TYPE_Q4_1, 76288),
]


# ---------------------------------------------------------------------------
# 合成模型：成功路径
# ---------------------------------------------------------------------------


def test_export_synthetic_qwen3_fields(tmp_path):
    """字段与取值：kv 子表、tokenizer 子表、分片哈希、张量目录逐项核对。"""
    model = build_model(tmp_path / "m.gguf", qwen3_kv(), SYNTH_TENSORS)
    spec = export_spec(model)

    assert spec["spec_version"] == SPEC_VERSION
    assert spec["model_label"] == "m"
    assert spec["architecture"] == "qwen3"
    assert spec["tensor_count"] == 3
    assert len(spec["tensors"]) == 3

    # kv 子表：键名与取值都按设计稿 §1.2 的冻结表
    assert spec["kv"] == {
        "block_count": 28,
        "embedding_length": 896,
        "feed_forward_length": 2560,
        "head_count": 14,
        "head_count_kv": 2,
        "head_dim": 64,
        "value_length": 64,
        "context_length": 40960,
        "rms_eps": pytest.approx(9.999999974752427e-07, rel=1e-12),
        "rope_freq_base": 1e6,
        "rope_sections": None,
    }

    # tokenizer 子表
    assert spec["tokenizer"] == {"eos_id": 65512, "add_bos": False, "add_eos": False}

    # 分片：名字、字节数、整文件 SHA-256
    assert len(spec["shards"]) == 1
    shard = spec["shards"][0]
    assert shard["name"] == "m.gguf"
    assert shard["bytes"] == model.stat().st_size
    assert shard["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()

    # 张量目录：按名排序，字段齐（dims/type/type_id/offset/nbytes/shard）
    names = [t["name"] for t in spec["tensors"]]
    assert names == sorted(names)
    first = spec["tensors"][0]
    assert first["name"] == "blk.0.attn_norm.weight"
    assert first["dims"] == [896]
    assert first["type"] == "F32"
    assert first["nbytes"] == 896 * 4
    assert first["shard"] == "m.gguf"
    # type_id 与 type 一一对应（取 gguf.spec.GGML_TYPES 这张既有映射，不手写魔数）
    for entry in spec["tensors"]:
        assert entry["type_id"] == GGML_TYPES_BY_NAME[entry["type"]], entry


def test_export_synthetic_qwen3_bool_array_kv(tmp_path):
    """qwen3 + 布尔数组 KV：构造器 `_kv_bytes` 的布尔数组编码与解析端一致。

    构造端把布尔数组写成 GGUF 数组（type 9、元素类型 bool=7，每个元素 1
    字节），解析端（``gguf.view._parse``）读回应为等值 ``bool`` 列表。
    同时导出 qwen3 spec 成功，且 qwen3 输出不受该 KV 影响（无 qwen4exp 段）。
    """
    bool_key = "qwen3.attention.layer_flags"
    kv = qwen3_kv(**{bool_key: [True, False, True]})
    model = build_model(tmp_path / "m.gguf", kv, SYNTH_TENSORS)

    # 解析端读回：逐元素相等且元素类型是 bool（不是 int 0/1）
    from gguf.view import _parse

    view = _parse(model)
    try:
        flags = view.kv_get(bool_key)
        assert flags == [True, False, True]
        assert [type(v) for v in flags] == [bool, bool, bool]
    finally:
        view.close()

    # 导出端：qwen3 照常导出，布尔数组 KV 不进入 spec
    spec = export_spec(model)
    assert spec["architecture"] == "qwen3"
    assert spec["kv"]["head_count"] == 14
    assert "qwen4exp" not in spec


def test_export_type_id_matches_ggml_type_table(tmp_path):
    """type_id 取自文件里的 GGML 类型码，与 gguf.spec.GGML_TYPES 同表。"""
    model = build_model(tmp_path / "m.gguf", qwen3_kv(), SYNTH_TENSORS)
    spec = export_spec(model)
    by_name = {t["name"]: t for t in spec["tensors"]}
    assert by_name["blk.0.attn_norm.weight"]["type"] == "F32"
    assert by_name["blk.0.attn_norm.weight"]["type_id"] == 0
    assert by_name["blk.0.attn_q.weight"]["type"] == "Q4_1"
    assert by_name["blk.0.attn_q.weight"]["type_id"] == 3
    # GGML_TYPES 反查也一致（不依赖本测试写死的数字）
    for entry in spec["tensors"]:
        assert GGML_TYPES[entry["type_id"]] == entry["type"]


def test_export_synthetic_is_byte_stable(tmp_path):
    """同一输入重复导出 → 两份 spec.json 逐字节相同。"""
    model = build_model(tmp_path / "m.gguf", qwen3_kv(), SYNTH_TENSORS)
    first = spec_to_bytes(export_spec(model))
    second = spec_to_bytes(export_spec(model))
    assert first == second
    # 再验一次「写文件」这条路径：两次落盘的文件内容也相同
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    main([str(model), "--out", str(a)])
    main([str(model), "--spec-out", str(b)])
    assert a.read_bytes() == b.read_bytes()


def test_export_synthetic_qwen4exp_feed_forward_null(tmp_path):
    """qwen4exp 没有 feed_forward_length 键（MoE 语义不同）→ 导出 null，不拒收。

    rope.dimension_sections 有值时按原样导出成整型数组。
    """
    kv = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 40,
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "qwen4exp.context_length": 1048576,
        "qwen4exp.attention.layer_norm_rms_epsilon": 9.999999974752427e-07,
        "qwen4exp.rope.freq_base": 10000000.0,
        "qwen4exp.rope.dimension_sections": [11, 11, 10, 0],
        "tokenizer.ggml.eos_token_id": 248046,
    }
    model = build_model(tmp_path / "main.gguf", kv, SYNTH_TENSORS)
    spec = export_spec(model)
    assert spec["architecture"] == "qwen4exp"
    assert spec["kv"]["feed_forward_length"] is None
    assert spec["kv"]["rope_sections"] == [11, 11, 10, 0]
    assert spec["tokenizer"]["eos_id"] == 248046
    # add_bos / add_eos 键缺失 → 按 GGUF 惯例取 False
    assert spec["tokenizer"]["add_bos"] is False
    assert spec["tokenizer"]["add_eos"] is False


def test_export_synthetic_qwen4exp_section(tmp_path):
    """qwen4exp 专属段（G01 层描述表用）：有键原样导出、缺键导出 null、不拒收。"""
    kv = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 4,
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "qwen4exp.context_length": 1048576,
        "qwen4exp.attention.layer_norm_rms_epsilon": 9.999999974752427e-07,
        "qwen4exp.rope.freq_base": 10000000.0,
        "tokenizer.ggml.eos_token_id": 248046,
        "qwen4exp.attention.recurrent_layers": [True, False, True, True],
        "qwen4exp.attention.compress_ratios": [0, 4, 0, 0],
        "qwen4exp.ple.layers": [2],
        "qwen4exp.ple.ngram_size": 3,
        "qwen4exp.hyper_connection.count": 4,
        "qwen4exp.ssm.inner_size": 4096,
    }
    model = build_model(tmp_path / "main.gguf", kv, SYNTH_TENSORS)
    spec = export_spec(model)
    q = spec["qwen4exp"]
    assert q["recurrent_layers"] == [True, False, True, True]
    assert q["compress_ratios"] == [0, 4, 0, 0]
    assert q["ple_layers"] == [2]
    assert q["ple_ngram_size"] == 3
    assert q["hyper_connection_count"] == 4
    assert q["ssm_inner_size"] == 4096
    # 未给的自段键导出 null（不拒收）
    assert q["ple_head_offsets"] is None
    assert q["expert_count"] is None
    assert "spec_version" in spec and spec["spec_version"] == SPEC_VERSION


def test_export_missing_eos_id_is_null(tmp_path):
    """tokenizer.ggml.eos_token_id 缺失 → eos_id 为 null（generate 需显式 --eos-id）。"""
    kv = qwen3_kv()
    kv.pop("tokenizer.ggml.eos_token_id")
    model = build_model(tmp_path / "m.gguf", kv, SYNTH_TENSORS)
    spec = export_spec(model)
    assert spec["tokenizer"]["eos_id"] is None


# ---------------------------------------------------------------------------
# 合成模型：失败路径
# ---------------------------------------------------------------------------


def test_export_rejects_unsupported_architecture(tmp_path):
    """架构不在白名单（gguf.spec.SUPPORTED_ARCHITECTURES）→ 拒收，退出码 3。"""
    kv = qwen3_kv()
    kv["general.architecture"] = "llama"
    model = build_model(tmp_path / "m.gguf", kv, SYNTH_TENSORS)
    with pytest.raises(SpecExportError) as excinfo:
        export_spec(model)
    assert excinfo.value.code == "UNSUPPORTED_ARCHITECTURE"
    assert excinfo.value.stage == "spec"
    assert excinfo.value.exit_code == EXIT_MODEL_REJECTED


def test_export_rejects_missing_required_kv(tmp_path):
    """必需 KV 缺失 → 拒收（MISSING_KV），退出码 3。"""
    kv = qwen3_kv()
    kv.pop("qwen3.block_count")
    model = build_model(tmp_path / "m.gguf", kv, SYNTH_TENSORS)
    with pytest.raises(SpecExportError) as excinfo:
        export_spec(model)
    assert excinfo.value.code == "MISSING_KV"
    assert excinfo.value.object == "qwen3.block_count"
    assert excinfo.value.exit_code == EXIT_MODEL_REJECTED


def test_export_rejects_invalid_kv_type(tmp_path):
    """KV 类型非法（block_count 写成字符串）→ 拒收（INVALID_KV_VALUE）。"""
    kv = qwen3_kv()
    kv["qwen3.block_count"] = "28"
    model = build_model(tmp_path / "m.gguf", kv, SYNTH_TENSORS)
    with pytest.raises(SpecExportError) as excinfo:
        export_spec(model)
    assert excinfo.value.code == "INVALID_KV_VALUE"
    assert excinfo.value.exit_code == EXIT_MODEL_REJECTED


def test_export_rejects_non_positive_int_kv(tmp_path):
    """必需整数 KV 必须 > 0：0 即拒收（退出码 3，错误对象给出 KV 键名）。"""
    kv = qwen3_kv()
    kv["qwen3.block_count"] = 0
    model = build_model(tmp_path / "m.gguf", kv, SYNTH_TENSORS)
    with pytest.raises(SpecExportError) as excinfo:
        export_spec(model)
    assert excinfo.value.code == "KV_VALUE_OUT_OF_RANGE"
    assert excinfo.value.object == "qwen3.block_count"
    assert excinfo.value.exit_code == EXIT_MODEL_REJECTED


def test_export_rejects_non_positive_float_kv(tmp_path):
    """rms_eps / rope_freq_base 必须 > 0。"""
    for key in ("qwen3.attention.layer_norm_rms_epsilon", "qwen3.rope.freq_base"):
        kv = qwen3_kv()
        kv[key] = 0.0
        model = build_model(tmp_path / "m.gguf", kv, SYNTH_TENSORS)
        with pytest.raises(SpecExportError) as excinfo:
            export_spec(model)
        assert excinfo.value.code == "KV_VALUE_OUT_OF_RANGE"
        assert excinfo.value.object == key
        assert excinfo.value.exit_code == EXIT_MODEL_REJECTED


def test_export_rejects_non_finite_float_kv(tmp_path):
    """rms_eps 必须是有限数（inf 拒收）。"""
    kv = qwen3_kv()
    kv["qwen3.attention.layer_norm_rms_epsilon"] = float("inf")
    model = build_model(tmp_path / "m.gguf", kv, SYNTH_TENSORS)
    with pytest.raises(SpecExportError) as excinfo:
        export_spec(model)
    assert excinfo.value.code == "KV_VALUE_OUT_OF_RANGE"
    assert excinfo.value.object == "qwen3.attention.layer_norm_rms_epsilon"


def test_export_rejects_missing_architecture(tmp_path):
    """头部没有 general.architecture → 拒收（MISSING_KV）。"""
    kv = qwen3_kv()
    kv.pop("general.architecture")
    model = build_model(tmp_path / "m.gguf", kv, SYNTH_TENSORS)
    with pytest.raises(SpecExportError) as excinfo:
        export_spec(model)
    assert excinfo.value.code == "MISSING_KV"
    assert excinfo.value.object == "general.architecture"


# ---------------------------------------------------------------------------
# CLI 行为与退出码
# ---------------------------------------------------------------------------


def test_cli_missing_argument(capsys):
    """没给路径 → 用法错误，退出码 2，stdout 是 JSON 错误对象。"""
    assert main([]) == EXIT_USAGE
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["error"]["stage"] == "input"
    assert report["error"]["code"] == "MISSING_ARGUMENT"
    assert report["error"]["retryable"] is False


def test_cli_path_not_found(capsys):
    """路径不存在 → 用法错误，退出码 2。"""
    assert main(["/nonexistent/path/model.gguf"]) == EXIT_USAGE
    report = json.loads(capsys.readouterr().out)
    assert report["error"]["code"] == "PATH_NOT_FOUND"


def test_cli_extra_arguments(capsys, tmp_path):
    """多余参数 → 用法错误，退出码 2。"""
    model = build_model(tmp_path / "m.gguf", qwen3_kv(), SYNTH_TENSORS)
    assert main([str(model), str(model)]) == EXIT_USAGE
    report = json.loads(capsys.readouterr().out)
    assert report["error"]["code"] == "EXTRA_ARGUMENTS"


def test_cli_unknown_option(capsys):
    """未知选项 → 用法错误，退出码 2。"""
    assert main(["model.gguf", "--spec"]) == EXIT_USAGE
    report = json.loads(capsys.readouterr().out)
    assert report["error"]["code"] == "UNKNOWN_OPTION"


def test_cli_not_a_gguf_file(capsys, tmp_path):
    """不是 GGUF 的文件 → 模型被拒，退出码 3。"""
    bad = tmp_path / "bad.gguf"
    bad.write_text("not a gguf file")
    assert main([str(bad)]) == EXIT_MODEL_REJECTED
    report = json.loads(capsys.readouterr().out)
    assert report["error"]["stage"] == "view"
    assert report["error"]["code"] == "GGUF_FORMAT"


def test_cli_writes_spec_file_and_prints_summary(capsys, tmp_path):
    """``--out``：文件写出来、stdout 是摘要 JSON、退出码 0。"""
    model = build_model(tmp_path / "m.gguf", qwen3_kv(), SYNTH_TENSORS)
    out = tmp_path / "nested" / "spec.json"
    assert main([str(model), "--out", str(out)]) == EXIT_OK
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert summary["architecture"] == "qwen3"
    assert summary["tensor_count"] == 3
    assert summary["shard_count"] == 1
    spec = json.loads(out.read_text())
    assert spec["architecture"] == "qwen3"
    assert spec["kv"]["block_count"] == 28
    # 临时文件不留残渣
    assert not out.with_name(out.name + ".tmp").exists()


def test_cli_stdout_prints_spec(capsys, tmp_path):
    """不给 ``--out``：spec.json 本身打到 stdout（stdout 只有 JSON），提示走 stderr。"""
    model = build_model(tmp_path / "m.gguf", qwen3_kv(), SYNTH_TENSORS)
    assert main([str(model)]) == EXIT_OK
    captured = capsys.readouterr()
    spec = json.loads(captured.out)
    assert spec["spec_version"] == SPEC_VERSION
    assert spec["architecture"] == "qwen3"
    assert "建议用 --out" in captured.err


def test_cli_subprocess_exit_codes(tmp_path):
    """子进程跑 ``python -m gguf.spec_export``：退出码与 stdout 形态符合约定。"""
    model = build_model(tmp_path / "m.gguf", qwen3_kv(), SYNTH_TENSORS)
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    ok = subprocess.run(
        [sys.executable, "-m", "gguf.spec_export", str(model)],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert ok.returncode == EXIT_OK, ok.stderr
    assert json.loads(ok.stdout)["architecture"] == "qwen3"

    bad = subprocess.run(
        [sys.executable, "-m", "gguf.spec_export", str(tmp_path / "nope.gguf")],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert bad.returncode == EXIT_USAGE, bad.stdout
    assert json.loads(bad.stdout)["ok"] is False


def test_exit_code_table_matches_exit_codes_h():
    """本模块退出码与 ``src/exit_codes.h`` 的既有语义一致（0/2/3/4）。"""
    assert (EXIT_OK, EXIT_USAGE, EXIT_MODEL_REJECTED, EXIT_IO) == (0, 2, 3, 4)
    header = (REPO_ROOT / "src" / "exit_codes.h").read_text()
    assert "kExitOk = 0" in header
    assert "kExitInvalidUsage = 2" in header
    assert "kExitRuntimeError = 3" in header
    assert "kExitTestFailure = 4" in header


# ---------------------------------------------------------------------------
# 真模型（门控 F_PRE_SPEC_RUN_REAL=1）
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get(REAL_GATE),
    reason=f"设 {REAL_GATE}=1 且模型就位才跑真模型 spec 导出")
def test_real_small_model_spec_fields():
    """小模型 qwen3：字段与值逐项核对（对照设计稿 §1.2 与 KV 实测）。"""
    if not SMALL_MODEL.exists():
        pytest.skip(f"真模型缺失：{SMALL_MODEL}")
    spec = export_spec(SMALL_MODEL)

    assert spec["spec_version"] == SPEC_VERSION
    assert spec["architecture"] == "qwen3"
    assert spec["tensor_count"] == 310
    assert len(spec["tensors"]) == 310

    kv = spec["kv"]
    assert kv["block_count"] == 28
    assert kv["embedding_length"] == 896
    assert kv["feed_forward_length"] == 2560
    assert kv["head_count"] == 14
    assert kv["head_count_kv"] == 2
    assert kv["head_dim"] == 64
    assert kv["value_length"] == 64
    assert kv["context_length"] == 40960
    assert kv["rms_eps"] == pytest.approx(9.999999974752427e-07, rel=1e-12)
    assert kv["rope_freq_base"] == 1e6
    assert kv["rope_sections"] is None

    assert spec["tokenizer"]["eos_id"] == 65512
    assert spec["tokenizer"]["add_bos"] is False
    assert spec["tokenizer"]["add_eos"] is False

    assert len(spec["shards"]) == 1
    assert spec["shards"][0]["name"] == SMALL_MODEL.name
    assert spec["shards"][0]["bytes"] == SMALL_MODEL.stat().st_size
    assert spec["shards"][0]["sha256"] == SMALL_MODEL_SHA256

    names = [t["name"] for t in spec["tensors"]]
    assert names == sorted(names)
    assert len(set(names)) == 310

    # type_id 与 type 一一对应（抽样：F32 与 Q4_1 两种类型都要有）
    by_name = {t["name"]: t for t in spec["tensors"]}
    assert by_name["blk.0.attn_norm.weight"]["type"] == "F32"
    assert by_name["blk.0.attn_norm.weight"]["type_id"] == GGML_TYPES_BY_NAME["F32"]
    assert by_name["blk.0.attn_q.weight"]["type"] == "Q4_1"
    assert by_name["blk.0.attn_q.weight"]["type_id"] == GGML_TYPES_BY_NAME["Q4_1"]
    for entry in spec["tensors"]:
        assert GGML_TYPES[entry["type_id"]] == entry["type"], entry["name"]


@pytest.mark.skipif(
    not os.environ.get(REAL_GATE),
    reason=f"设 {REAL_GATE}=1 且模型就位才跑真模型 spec 导出")
def test_real_small_model_export_repeatable():
    """小模型重复导出逐字节相同。"""
    if not SMALL_MODEL.exists():
        pytest.skip(f"真模型缺失：{SMALL_MODEL}")
    assert spec_to_bytes(export_spec(SMALL_MODEL)) == spec_to_bytes(
        export_spec(SMALL_MODEL))


@pytest.mark.skipif(
    not os.environ.get(REAL_GATE),
    reason=f"设 {REAL_GATE}=1 且模型就位才跑真模型 spec 导出")
def test_real_main_model_qwen4exp_export(tmp_path):
    """主模型 qwen4exp 三分片：导出成功、可被解析，分片哈希齐。"""
    shards = [MAIN_MODEL_DIR / name for name in MAIN_MODEL_SHARDS]
    missing = [str(p) for p in shards if not p.exists()]
    if missing:
        pytest.skip(f"真模型缺分片，跳过：{missing}")
    out = tmp_path / "spec.json"
    assert main([str(MAIN_MODEL_DIR), "--out", str(out)]) == EXIT_OK
    spec = json.loads(out.read_text())
    assert spec["architecture"] == "qwen4exp"
    assert spec["tensor_count"] == 882
    assert len(spec["shards"]) == 3
    for shard in spec["shards"]:
        assert len(shard["sha256"]) == 64
        assert shard["bytes"] > 0
    assert spec["kv"]["block_count"] == 40
    assert spec["kv"]["embedding_length"] == 2048
    assert spec["kv"]["rope_sections"] == [11, 11, 10, 0]
    # qwen4exp 没有稠密 feed_forward_length（MoE）→ null
    assert spec["kv"]["feed_forward_length"] is None
    # type_id 与 type 一一对应（主模型上的 Q4_K / F32 / BF16 抽样）
    types = {t["type"] for t in spec["tensors"]}
    assert "Q4_K" in types
    for entry in spec["tensors"]:
        assert GGML_TYPES[entry["type_id"]] == entry["type"], entry["name"]
