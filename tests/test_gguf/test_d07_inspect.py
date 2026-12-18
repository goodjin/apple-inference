"""D07a inspect 入口测试（``gguf/imports.py``），全用合成文件。

覆盖本卡专属验收（D07 工具这一半）：

1. **成功路径** —— 合成 qwen4exp 形状模型（单文件与两分片各一例），
   ``inspect_model()`` 返回的 dict 满足报告字段约定：``required_total ==
   bound``、``unbound == []``、tensors 全列出且按名排序；CLI 子进程退出码
   0 且 stdout 能 ``json.loads``；目录里分片组与散片并存时选组，散片文件名
   只出现在 ``model.ignored_in_directory``。
2. **失败路径** —— 每条都断言退出码非零、stdout 是 JSON、``error.stage``
   与 ``error.code`` 是预期值（``retryable`` 为 False、``message`` 非空）。
   退出码 2（input）：路径不存在、路径存在但既非普通文件也非目录（fifo）、
   ``.gguf`` 后缀的子目录、目录里没有 gguf、目录里有多个候选、分片组缺片、
   没给参数、多余参数、目录列不出来（带 errno 取错误码、不带 errno
    记 OS_ERROR）。退出码 3（模型被拒，stage=view|spec）：非 GGUF
   文件、截断文件、未知架构、MTP sidecar（只有 nextn 张量、以及真实形状
   ——同层普通张量与 ``nextn.*`` 混合）、主模型文件带 nextn 预测层、缺必需
   张量、形状转置、必需张量带未实现解码器的类型。

合成模型搭法沿用 ``test_spec.py`` 的办法（``gguf_synth.build_gguf`` +
qwen4exp 行布局，同名的层槽位与 KV 键），只改两处以满足 D05 按行取数的
块布局约束：``token_embd.weight`` 用 Q8_0 且 ``n_embd`` 为 32 的倍数；
``per_layer_token_embd.weight`` 用 IQ4_NL 且行内元素数为 32 的倍数。
不联网、不读真模型、临时文件只写 ``tmp_path``。
"""
from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import gguf.imports as gguf_imports
from gguf.imports import main
from gguf.spec import SpecArchitectureError, tensor_nbytes
from gguf.view import build_sharded_view

from .gguf_synth import GGML, build_gguf

# gguf_synth 的类型码表只登记了它现有用例用到的类型；本卡 PLE 表走 D05 的
# IQ4_NL 行取数，这里在内存里补登记一个类型码（不改动共享文件）。IQ4_NL
# 在 GGUF 规范里的类型码是 20；build_gguf 只用该表算块数与声明类型，数据
# 区仍是全零字节，行取数结果为 0.0。
GGML.setdefault("IQ4_NL", 20)

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# 合成小模型尺寸（同 test_spec.py 的口径，n_embd 抬到 32 以满足 Q8_0/IQ4_NL
# 按 32 元素一块的行取数约束；PLE_HEAD_DIM 同理取 32）。
# ---------------------------------------------------------------------------
N_EMBD = 32
N_VOCAB = 32
HC = 4            # hc 数（KV qwen4exp.hyper_connection.count）
HC_LR = 2         # low_rank（KV qwen4exp.hyper_connection.low_rank）
HC_FUSED = HC_LR + HC
HC_DIM = HC * N_EMBD
N_EXPERT = 8
N_FF_EXP = 4
N_FF_SHEXP = 4
SSM_D_CONV = 4
SSM_DT_RANK = 2
SSM_N_GROUP = 4
SSM_D_STATE = 4
CONV_DIM = SSM_N_GROUP * SSM_D_STATE * 2 + SSM_DT_RANK * SSM_N_GROUP
VALUE_DIM = SSM_DT_RANK * SSM_N_GROUP
N_HEAD = 4
N_EMBD_HEAD_K = 4
ATTN_OUT_DIM = 40
IDX_DIM = 8
IDX_Q_DIM = 24
PLE_CONV_KERNEL = 4
PLE_HEAD_DIM = 32
PLE_ROWS = 64
EH_PROJ_DIM = 16

# 分词表（含固定短串 "ok" 的字节 token 与一条 merge，保证往返一致）。
VOCAB_TOKENS = ["<bos>", "<eos>", "o", "k", "ok"]
VOCAB_MERGES = ["o k"]
ROUNDTRIP_TEXT = "ok"


def _t(name, dims, typ="F32", offset=0):
    return (name, list(dims), typ, offset)


def _global_tensors():
    """全局张量（主模型；token_embd 必须 Q8_0、PLE 表必须 IQ4_NL 走 D05 取数）。"""
    return [
        _t("token_embd.weight", [N_EMBD, N_VOCAB], "Q8_0"),
        _t("output.weight", [N_EMBD, N_VOCAB], "F32"),
        _t("output_hc_norm.weight", [HC_DIM], "F32"),
        _t("output_hc_down.weight", [HC_DIM, HC_LR], "BF16"),
        _t("output_hc_up.weight", [HC_LR, HC_DIM], "BF16"),
        _t("per_layer_token_embd.weight", [PLE_HEAD_DIM, PLE_ROWS], "IQ4_NL"),
    ]


def _ssm_tensors(il):
    p = f"blk.{il}."
    return [
        _t(p + "hc_attn_norm.weight", [HC_DIM]),
        _t(p + "hc_attn_down_inject.weight", [HC_DIM, HC_FUSED], "Q8_0"),
        _t(p + "hc_attn_up.weight", [HC_LR, HC_DIM], "Q8_0"),
        _t(p + "hc_ffn_norm.weight", [HC_DIM]),
        _t(p + "hc_ffn_down_inject.weight", [HC_DIM, HC_FUSED], "BF16"),
        _t(p + "hc_ffn_up.weight", [HC_LR, HC_DIM], "BF16"),
        _t(p + "attn_qkv_gate.weight", [N_EMBD, VALUE_DIM], "Q8_0"),
        _t(p + "ssm_conv1d.weight", [SSM_D_CONV, CONV_DIM]),
        _t(p + "ssm_dt.bias", [SSM_DT_RANK]),
        _t(p + "ssm_a", [SSM_DT_RANK]),
        _t(p + "ssm_beta_alpha.weight", [N_EMBD, SSM_N_GROUP], "BF16"),
        _t(p + "ssm_norm.weight", [SSM_D_STATE]),
        _t(p + "ssm_out.weight", [VALUE_DIM, N_EMBD], "Q8_0"),
    ]


def _ple_extra(il):
    p = f"blk.{il}."
    return [
        _t(p + "ple_key.weight", [N_EMBD, HC_DIM], "Q8_0"),
        _t(p + "ple_value.weight", [N_EMBD, N_EMBD], "Q8_0"),
        _t(p + "ple_norm_key.weight", [HC_DIM]),
        _t(p + "ple_norm_query.weight", [HC_DIM]),
        _t(p + "ple_norm_conv.weight", [HC_DIM]),
        _t(p + "ple_conv1d.weight", [PLE_CONV_KERNEL, HC_DIM], "BF16"),
    ]


def _attn_tensors(il):
    p = f"blk.{il}."
    return [
        _t(p + "hc_attn_norm.weight", [HC_DIM]),
        _t(p + "hc_attn_down_inject.weight", [HC_DIM, HC_FUSED], "Q8_0"),
        _t(p + "hc_attn_up.weight", [HC_LR, HC_DIM], "Q8_0"),
        _t(p + "hc_ffn_norm.weight", [HC_DIM]),
        _t(p + "hc_ffn_down_inject.weight", [HC_DIM, HC_FUSED], "BF16"),
        _t(p + "hc_ffn_up.weight", [HC_LR, HC_DIM], "BF16"),
        _t(p + "attn_q.weight", [N_EMBD, N_EMBD_HEAD_K * N_HEAD], "Q8_0"),
        _t(p + "attn_k.weight", [N_EMBD, N_EMBD_HEAD_K * N_HEAD], "Q8_0"),
        _t(p + "attn_v.weight", [N_EMBD, N_EMBD_HEAD_K * N_HEAD], "Q8_0"),
        _t(p + "attn_output.weight", [ATTN_OUT_DIM, N_EMBD], "Q8_0"),
        _t(p + "attn_q_norm.weight", [N_EMBD_HEAD_K]),
        _t(p + "attn_k_norm.weight", [N_EMBD_HEAD_K]),
        _t(p + "indexer.q_proj.weight", [N_EMBD, IDX_Q_DIM], "BF16"),
        _t(p + "indexer.k_proj.weight", [N_EMBD, IDX_DIM], "BF16"),
        _t(p + "indexer.q_norm.weight", [IDX_DIM]),
        _t(p + "indexer.k_norm.weight", [IDX_DIM]),
    ]


def _moe_tensors(il):
    p = f"blk.{il}."
    return [
        _t(p + "ffn_gate_inp.weight", [N_EMBD, N_EXPERT]),
        _t(p + "ffn_gate_inp_shexp.weight", [N_EMBD]),
        _t(p + "ffn_gate_exps.weight", [N_EMBD, N_FF_EXP, N_EXPERT], "Q4_K"),
        _t(p + "ffn_up_exps.weight", [N_EMBD, N_FF_EXP, N_EXPERT], "Q4_K"),
        _t(p + "ffn_down_exps.weight", [N_FF_EXP, N_EMBD, N_EXPERT], "Q4_K"),
        _t(p + "ffn_gate_shexp.weight", [N_EMBD, N_FF_SHEXP], "Q8_0"),
        _t(p + "ffn_up_shexp.weight", [N_EMBD, N_FF_SHEXP], "Q8_0"),
        _t(p + "ffn_down_shexp.weight", [N_FF_SHEXP, N_EMBD], "Q8_0"),
    ]


def _full_rows():
    """三层主模型全量行：层 0=SSM、层 1=PLE、层 2=ATTENTION + 全局。"""
    rows = list(_global_tensors())
    rows += _ssm_tensors(0) + _moe_tensors(0)
    rows += _ssm_tensors(1) + _ple_extra(1) + _moe_tensors(1)
    rows += _attn_tensors(2) + _moe_tensors(2)
    return rows


def _with_offsets(rows):
    """给行按顺序分配不重叠的 offset（真实分片内布局的最小模拟）。"""
    out = []
    off = 0
    for (name, dims, typ, _off) in rows:
        out.append((name, dims, typ, off))
        off += tensor_nbytes(dims, GGML[typ]) or 0
    return out


def _kv(with_template=False):
    kv = {
        "general.architecture": "qwen4exp",
        "qwen4exp.block_count": 3,
        "qwen4exp.expert_count": N_EXPERT,
        "qwen4exp.expert_feed_forward_length": N_FF_EXP,
        "qwen4exp.expert_shared_feed_forward_length": N_FF_SHEXP,
        "qwen4exp.hyper_connection.count": HC,
        "qwen4exp.hyper_connection.low_rank": HC_LR,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.tokens": VOCAB_TOKENS,
        "tokenizer.ggml.merges": VOCAB_MERGES,
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
    }
    if with_template:
        kv["tokenizer.chat_template"] = "D07A-CHAT-TEMPLATE-MARKER"
    return kv


CHAT_TEMPLATE_MARKER = "D07A-CHAT-TEMPLATE-MARKER"


def _write_single(path: Path, rows=None, kv=None, **kw) -> Path:
    """单文件合成模型。"""
    rows = _with_offsets(rows if rows is not None else _full_rows())
    # 数据区起点按 general.alignment(32) 对齐，行取数按对齐后的绝对偏移读；
    # 多垫 32 字节保证任何对齐余量下最后一张表的末行仍落在文件内。
    kw.setdefault("extra_tail", b"\x00" * 32)
    return build_gguf(path, rows, kv if kv is not None else _kv(), **kw)


def _write_two_shards(dir_path: Path) -> tuple[Path, Path]:
    """两分片合成模型：片 0 = 全局(除 PLE 表)+层0+层1，片 1 = 层2+PLE 表。

    分片文件名按 llama.cpp 惯例（1 起编号），GGUF 内部 split.no 0 起。
    """
    main_rows = [t for t in _global_tensors() if t[0] != "per_layer_token_embd.weight"]
    main_rows += _ssm_tensors(0) + _moe_tensors(0)
    main_rows += _ssm_tensors(1) + _ple_extra(1) + _moe_tensors(1)
    tail_rows = _attn_tensors(2) + _moe_tensors(2) + [
        _t("per_layer_token_embd.weight", [PLE_HEAD_DIM, PLE_ROWS], "IQ4_NL"),
    ]
    # 两片都多垫 32 字节：数据区起点按 32 对齐，末行取数的绝对偏移要落在文件内
    p0 = build_gguf(
        dir_path / "model-00001-of-00002.gguf", _with_offsets(main_rows),
        _kv(with_template=True), split_no=0, split_count=2,
        extra_tail=b"\x00" * 32,
    )
    p1 = build_gguf(
        dir_path / "model-00002-of-00002.gguf", _with_offsets(tail_rows),
        {"general.architecture": "qwen4exp"}, split_no=1, split_count=2,
        extra_tail=b"\x00" * 32,
    )
    return p0, p1


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


def _run_cli(args, extra_env=None) -> subprocess.CompletedProcess:
    """子进程跑 python -m gguf.imports，cwd 固定在仓库根。"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "gguf.imports", *args],
        capture_output=True, text=True, cwd=str(REPO_ROOT), env=env, timeout=120,
    )


def _assert_fail(proc, stage: str, code: str) -> dict:
    """失败路径统一断言：退出码非零、stdout 是一份 JSON 错误对象。"""
    assert proc.returncode != 0, f"期望非零退出码，实际 {proc.returncode}\n{proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["ok"] is False
    err = data["error"]
    assert err["task"] == "D07"
    assert err["stage"] == stage, f"stage={err.get('stage')} msg={err.get('message')}"
    assert err["code"] == code, f"code={err.get('code')} msg={err.get('message')}"
    assert err["retryable"] is False
    assert isinstance(err["message"], str) and err["message"]
    return data


# ---------------------------------------------------------------------------
# 成功路径
# ---------------------------------------------------------------------------


def test_inspect_single_file_success(tmp_path):
    from gguf.imports import inspect_model

    path = _write_single(tmp_path / "synth-qwen4exp.gguf",
                         kv=_kv(with_template=True))
    report = inspect_model(path)

    assert report["ok"] is True
    model = report["model"]
    assert model["architecture"] == "qwen4exp"
    assert model["layer_count"] == 3
    assert model["tensor_count"] == len(_full_rows())
    assert [s["name"] for s in model["shards"]] == [path.name]
    assert model["shards"][0]["bytes"] == path.stat().st_size
    assert model["type_counts"]["Q8_0"] > 0

    spec = report["spec"]
    assert spec["required_total"] == spec["bound"] == len(_full_rows())
    assert spec["unbound"] == []
    assert spec["layer_kinds"] == {"attention": 1, "ple": 1, "ssm": 1}
    # 本链已有解码器、且本次绑定里出现过的类型（F32 无需解码器不列）
    assert spec["decoder_types"] == ["BF16", "IQ4_NL", "Q4_K", "Q8_0"]

    tensors = report["tensors"]
    assert len(tensors) == len(_full_rows())
    assert [t["name"] for t in tensors] == sorted(t["name"] for t in tensors)
    embd = next(t for t in tensors if t["name"] == "token_embd.weight")
    assert embd == {
        "name": "token_embd.weight", "dims": [N_EMBD, N_VOCAB], "type": "Q8_0",
        "nbytes": (N_EMBD * N_VOCAB + 31) // 32 * 34,
        "shard": path.name, "offset": 0,
    }

    tok = report["tokenizer"]
    assert tok["vocab_size"] == len(VOCAB_TOKENS)
    assert tok["bos"] == 0 and tok["eos"] == 1
    assert tok["roundtrip_ok"] is True
    assert tok["has_chat_template"] is True
    # 长字符串（聊天模板全文）不进报告
    dumped = json.dumps(report, ensure_ascii=False)
    assert CHAT_TEMPLATE_MARKER not in dumped

    lookup = report["lookup"]
    assert lookup["token_embd"]["first_row"] == [0.0, 0.0, 0.0]
    assert lookup["token_embd"]["last_row"] == [0.0, 0.0, 0.0]
    assert lookup["ple"]["first_row"] == [0.0, 0.0, 0.0]
    assert lookup["ple"]["last_row"] == [0.0, 0.0, 0.0]


def test_inspect_two_shard_success(tmp_path):
    from gguf.imports import inspect_model

    p0, p1 = _write_two_shards(tmp_path)
    report = inspect_model(tmp_path)

    assert report["ok"] is True
    assert report["model"]["layer_count"] == 3
    assert [s["name"] for s in report["model"]["shards"]] == [p0.name, p1.name]
    assert report["spec"]["required_total"] == report["spec"]["bound"]
    assert report["spec"]["unbound"] == []
    assert report["tokenizer"]["roundtrip_ok"] is True
    # PLE 表在第二片：lookup 仍能按分片归属找到它（D05 约定）
    assert report["lookup"]["ple"]["first_row"] == [0.0, 0.0, 0.0]


def test_cli_success_exit_zero_and_json(tmp_path):
    path = _write_single(tmp_path / "synth-qwen4exp.gguf")
    proc = _run_cli([str(path)])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["model"]["architecture"] == "qwen4exp"
    assert data["spec"]["required_total"] == data["spec"]["bound"]


# ---------------------------------------------------------------------------
# 失败路径
# ---------------------------------------------------------------------------


def test_fail_non_gguf_file(tmp_path):
    path = tmp_path / "not-a-model.bin"
    path.write_bytes(b"hello, this is definitely not a GGUF file" * 4)
    proc = _run_cli([str(path)])
    _assert_fail(proc, "view", "GGUF_FORMAT")


def test_fail_truncated_file(tmp_path):
    path = _write_single(tmp_path / "synth-qwen4exp.gguf", truncate_to=30)
    proc = _run_cli([str(path)])
    _assert_fail(proc, "view", "GGUF_TRUNCATED")


def test_fail_unknown_architecture(tmp_path):
    kv = _kv()
    kv["general.architecture"] = "llama"
    path = _write_single(tmp_path / "synth-qwen4exp.gguf", kv=kv)
    proc = _run_cli([str(path)])
    _assert_fail(proc, "spec", "UNSUPPORTED_ARCHITECTURE")


def test_fail_mtp_sidecar(tmp_path):
    rows = [
        _t("token_embd.weight", [N_EMBD, N_VOCAB]),
        _t("output.weight", [N_EMBD, N_VOCAB]),
        _t("blk.40.nextn.eh_proj.weight", [EH_PROJ_DIM, N_EMBD]),
        _t("blk.40.nextn.enorm.weight", [N_EMBD]),
        _t("blk.40.nextn.hnorm.weight", [HC_DIM]),
        _t("blk.40.nextn.hc_head_down.weight", [HC_DIM, HC_LR]),
    ]
    path = _write_single(tmp_path / "mtp.gguf", rows=rows,
                         kv={"general.architecture": "qwen4exp"})
    proc = _run_cli([str(path)])
    data = _assert_fail(proc, "spec", "MTP_SIDECAR_NOT_A_MODEL")
    assert data["error"]["object"] == "blk.40.nextn.eh_proj.weight"


def test_fail_missing_required_tensor(tmp_path):
    rows = [t for t in _full_rows() if t[0] != "blk.2.attn_output.weight"]
    path = _write_single(tmp_path / "synth-qwen4exp.gguf", rows=rows)
    proc = _run_cli([str(path)])
    _assert_fail(proc, "spec", "SPEC_MISSING_TENSOR")


def test_fail_transposed_tensor(tmp_path):
    rows = []
    for t in _full_rows():
        if t[0].endswith("blk.0.ffn_gate_exps.weight"):
            rows.append(_t(t[0], list(reversed(t[1])), t[2]))
        else:
            rows.append(t)
    path = _write_single(tmp_path / "synth-qwen4exp.gguf", rows=rows)
    proc = _run_cli([str(path)])
    _assert_fail(proc, "spec", "SPEC_SHAPE")


def test_fail_required_tensor_without_decoder(tmp_path):
    # Q4_0 是合法 GGML 类型码，但 gguf/types/ 没有 q4_0 模块（无解码器）→ 拒绝
    rows = []
    for t in _full_rows():
        if t[0].endswith("blk.0.ssm_conv1d.weight"):
            rows.append(_t(t[0], t[1], "Q4_0"))
        else:
            rows.append(t)
    path = _write_single(tmp_path / "synth-qwen4exp.gguf", rows=rows)
    proc = _run_cli([str(path)])
    data = _assert_fail(proc, "spec", "UNKNOWN_REQUIRED_TYPE")
    assert data["error"]["object"] == "blk.0.ssm_conv1d.weight"


def test_fail_directory_without_gguf(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "readme.txt").write_text("nothing to see")
    proc = _run_cli([str(tmp_path / "d")])
    _assert_fail(proc, "input", "NO_GGUF_IN_DIRECTORY")


def test_fail_directory_multiple_candidates(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    _write_single(d / "a.gguf")
    _write_single(d / "b.gguf")
    proc = _run_cli([str(d)])
    _assert_fail(proc, "input", "AMBIGUOUS_GGUF_CANDIDATES")


def test_fail_shard_group_missing_piece(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    rows = [t for t in _global_tensors() if t[0] != "per_layer_token_embd.weight"]
    build_gguf(d / "model-00001-of-00002.gguf", _with_offsets(rows),
               _kv(), split_no=0, split_count=2)
    # 缺 model-00002-of-00002.gguf：缺片即报错，不猜
    proc = _run_cli([str(d)])
    _assert_fail(proc, "input", "SHARD_GROUP_INCOMPLETE")


def test_fail_path_not_found(tmp_path):
    proc = _run_cli([str(tmp_path / "no-such-model.gguf")])
    _assert_fail(proc, "input", "PATH_NOT_FOUND")


def test_fail_no_arguments():
    proc = _run_cli([])
    _assert_fail(proc, "input", "MISSING_ARGUMENT")


@pytest.mark.parametrize("args", [["a.gguf", "b.gguf"]])
def test_fail_extra_arguments(tmp_path, args):
    proc = _run_cli(args)
    _assert_fail(proc, "input", "EXTRA_ARGUMENTS")


def test_directory_unreadable_reports_errno(monkeypatch, tmp_path, capsys):
    """目录 iterdir 抛带 errno 的 OSError → 退出 2 / input / EACCES。

    monkeypatch 只在本进程生效，_run_cli 起的子进程会绕过补丁，所以这两
    条用例走进程内 main()：patch 目标是 pathlib.Path.iterdir（imports.py
    里 `from pathlib import Path` 用的是同一类），除目标目录外照常放行，
    不会误伤 tmp_path 的其它文件操作。
    """
    guarded = tmp_path / "locked"
    guarded.mkdir()
    real_iterdir = Path.iterdir

    def fake_iterdir(self):
        if self == guarded:
            raise OSError(errno.EACCES, "Permission denied")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", fake_iterdir)
    rc = main([str(guarded)])
    assert rc == 2
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["task"] == "D07"
    assert err["stage"] == "input"
    assert err["code"] == "EACCES"
    assert err["object"]
    assert err["retryable"] is False
    assert err["message"]


def test_directory_unreadable_without_errno_reports_os_error(
        monkeypatch, tmp_path, capsys):
    """目录 iterdir 抛不带 errno 的 OSError → 退出 2 / input / OS_ERROR。"""
    guarded = tmp_path / "locked-no-errno"
    guarded.mkdir()
    real_iterdir = Path.iterdir

    def fake_iterdir(self):
        if self == guarded:
            raise OSError("boom")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", fake_iterdir)
    rc = main([str(guarded)])
    assert rc == 2
    err = json.loads(capsys.readouterr().out)["error"]
    assert err["task"] == "D07"
    assert err["stage"] == "input"
    assert err["code"] == "OS_ERROR"
    assert err["object"]
    assert err["retryable"] is False
    assert err["message"]


# ---------------------------------------------------------------------------
# 返修 D07a-fix 补的盲区（input 段系统级错误 / nextn 层号集合判定 /
# 目录选片透明度）
# ---------------------------------------------------------------------------


def test_fail_fifo_path(tmp_path):
    fifo = tmp_path / "pipe.gguf"
    os.mkfifo(str(fifo))
    proc = _run_cli([str(fifo)])
    _assert_fail(proc, "input", "NOT_A_FILE_OR_DIRECTORY")


def test_fail_gguf_named_subdirectory(tmp_path):
    (tmp_path / "subdir.gguf").mkdir()
    proc = _run_cli([str(tmp_path)])
    _assert_fail(proc, "input", "NOT_A_REGULAR_FILE")


def test_shard_group_ignores_stray_gguf(tmp_path):
    """目录里完整分片组 + 一个散片：选组，散片只进 ignored_in_directory。"""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_two_shards(model_dir)
    (model_dir / "loose.gguf").write_bytes(b"not even a gguf header")
    proc = _run_cli([str(model_dir)])
    assert proc.returncode == 0, proc.stdout
    data = json.loads(proc.stdout)
    assert data["model"]["ignored_in_directory"] == ["loose.gguf"]


def test_fail_mtp_sidecar_mixed_layers(tmp_path):
    """真实 sidecar 形状：blk.40 同层里既有普通张量又有 nextn.* 张量。"""
    rows = [
        _t("token_embd.weight", [N_EMBD, N_VOCAB]),
        _t("output.weight", [N_EMBD, N_VOCAB]),
        _t("blk.40.attn_q.weight", [N_EMBD, N_EMBD]),
        _t("blk.40.hc_attn_norm.weight", [HC_DIM]),
        _t("blk.40.hc_prev.weight", [HC_DIM, N_EMBD]),
        _t("blk.40.hc_indexer.weight", [HC_LR, N_EMBD]),
        _t("blk.40.nextn.eh_proj.weight", [EH_PROJ_DIM, N_EMBD]),
        _t("blk.40.nextn.enorm.weight", [N_EMBD]),
        _t("blk.40.nextn.hnorm.weight", [HC_DIM]),
        _t("blk.40.nextn.hc_head_down.weight", [HC_DIM, HC_LR]),
        _t("blk.40.nextn.hc_head_norm.weight", [HC_DIM]),
        _t("blk.40.nextn.hc_head_up.weight", [HC_LR, HC_DIM]),
    ]
    kv = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41}
    path = _write_single(tmp_path / "sidecar.gguf", rows=rows, kv=kv)
    proc = _run_cli([str(path)])
    data = _assert_fail(proc, "spec", "MTP_SIDECAR_NOT_A_MODEL")
    assert data["error"]["object"] == "blk.40.nextn.eh_proj.weight"


def test_fail_nextn_in_main_model(tmp_path):
    rows = _full_rows() + [_t("blk.0.nextn.enorm.weight", [N_EMBD])]
    path = _write_single(tmp_path / "main-with-nextn.gguf", rows=rows)
    proc = _run_cli([str(path)])
    data = _assert_fail(proc, "spec", "NEXTN_IN_MAIN_MODEL")
    assert data["error"]["object"] == "blk.0.nextn.enorm.weight"


def test_fail_spec_architecture_error_keeps_unsupported_code(tmp_path, monkeypatch):
    """评审小修 1 的构造性验证：入口架构闸放行后，build_model_spec 若仍抛
    SpecArchitectureError（例如 spec 内部名单与入口闸不一致），必须落成文档
    化的 UNSUPPORTED_ARCHITECTURE、stage 为 spec，而不是通用转码出来的
    SPEC_ARCHITECTURE。

    CLI 级「llama 架构」假视图复用不了：_run_cli 起子进程，monkeypatch 进
    不去，且闸先拒根本走不到防御分支。这里改为同进程单元级构造——合成
    qwen4exp 文件过闸后，monkeypatch 入口模块的 build_model_spec 抛错
    （imports.py 是 from gguf.spec import ... 的值绑定，patch 目标必须是
    gguf.imports 的模块属性），再直调 gguf.imports._build_spec。
    """
    path = _write_single(tmp_path / "guard-bypass.gguf")
    view = build_sharded_view([path])

    def _raise(view, **kwargs):
        raise SpecArchitectureError(
            "qwen4exp", ("qwen4exp",), model_label=view.label)

    monkeypatch.setattr(gguf_imports, "build_model_spec", _raise)
    with pytest.raises(gguf_imports.InspectError) as ei:
        gguf_imports._build_spec(view)
    assert ei.value.stage == "spec"
    assert ei.value.code == "UNSUPPORTED_ARCHITECTURE"
    assert ei.value.object == "guard-bypass.gguf"
