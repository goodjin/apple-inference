"""D07b — inspect 入口（``python -m gguf.imports``）真模型验收与错误模型拒绝。

整份文件由环境变量 ``D07_RUN_REAL`` 门控：未设时跳过并写明原因；模型文件
缺失时逐条跳过并写明缺哪个文件。所有用例一律通过子进程跑入口
（``sys.executable -m gguf.imports <路径>``，工作目录为仓库根），不导入内部
函数走捷径。只用标准库；临时文件只写 pytest 的 ``tmp_path``，模型目录只读。

覆盖：

1. 主模型目录 ``qwen4-35b-a3b-gguf/``：退出 0；``spec.required_total ==
   spec.bound == 882``、``spec.unbound == []``；``model.tensor_count == 882``、
   ``model.layer_count == 40``；``model.ignored_in_directory`` 恰为 mmproj 与
   mtp 两个 sidecar 文件名；``model.shards`` 是三个分片；``tensors`` 长度 882
   且按名字升序；``tokenizer`` 与 ``lookup`` 两段都在。
2. 错误输入都返回非零，且 stage / code 与 ``gguf/imports.py`` 模块 docstring
   的失败路径清单一致；``error`` 对象六个键齐全、``retryable`` 为 False、
   ``message`` 非空：同目录 mmproj 文件（3 / spec /
   UNSUPPORTED_ARCHITECTURE）、mtp 文件（3 / spec / MTP_SIDECAR_NOT_A_MODEL）、
   README.md（3 / view / GGUF_FORMAT）、不存在的路径（2 / input /
   PATH_NOT_FOUND）、命名管道（2 / input / NOT_A_FILE_OR_DIRECTORY）、单文件
   形态的截断副本（3 / view / GGUF_TRUNCATED）、分片组缺片（2 / input /
   SHARD_GROUP_INCOMPLETE）。
3. 报告不泄漏私有文本：成功报告里任何字符串值的长度都 ≤ 500；真模型的
   ``tokenizer.chat_template``（约 1.17 万字符）按 40 字符切窗，任何一窗都不
   出现在报告的任何字符串里；小模型的 ``tokenizer.chat_template``（2630 字符）
   同样逐窗比对。
4. 小模型目录 ``mnn-pocket-0.3b-gguf/``（qwen3、输入嵌入表为 Q4_1）：退出 0；
   ``spec.required_total == spec.bound == 310``、``spec.unbound == []``；
   ``model.tensor_count == 310``、``model.layer_count == 28``、
   ``model.type_counts == {"F32": 113, "Q4_1": 197}``、
   ``model.ignored_in_directory == []``（目录里只有那一个 .gguf）；
   ``lookup.token_embd`` 的 ``first_row`` / ``last_row`` 与「独立切片原始字节 +
   仓库 Q4_1 解码器」逐值相等。
5. 副作用为零：用例只读模型目录，不在其中写任何东西。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("D07_RUN_REAL"),
    reason="未设 D07_RUN_REAL：真模型验收与错误模型拒绝用例默认跳过（模型体积大，需显式开启）",
)

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = Path("/Users/good/local-ai/models/qwen4-35b-a3b-gguf")
MAIN_SHARDS = [
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]
MMPROJ = MODEL_DIR / "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
MTP = MODEL_DIR / "mtp-Qwen4-35B-A3B-Q4_0.gguf"
README = MODEL_DIR / "README.md"
FIRST_SHARD = MODEL_DIR / MAIN_SHARDS[0]
FIRST_SHARD_NAME = FIRST_SHARD.name

# 小模型目录：只有一个 .gguf（Q4_1 输入嵌入表），无子目录、无 sidecar。
SMALL_MODEL_DIR = Path("/Users/good/local-ai/models/mnn-pocket-0.3b-gguf")
SMALL_MODEL_SHARDS = ["MNN-Pocket-0.3B-Instruct-Q4_1.gguf"]
SMALL_MODEL_BYTES = 191896672
# token_embd.weight 是 (896, 65536) 的 Q4_1 张量：每行 896 元素 / 560 字节。
SMALL_EMBD_NAME = "token_embd.weight"
SMALL_N_EMBD = 896
SMALL_N_VOCAB = 65536
SMALL_ROW_BYTES = 560
SMALL_TYPE_COUNTS = {"F32": 113, "Q4_1": 197}

ERROR_KEYS = {"task", "stage", "code", "object", "retryable", "message"}


# ---------------------------------------------------------------------------
# 跑入口的帮手：子进程、仓库根工作目录、不写字节码。
# ---------------------------------------------------------------------------

def _run_imports(target) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, "-m", "gguf.imports", str(target)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _require(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"真模型缺文件，跳过：{missing}")


def _ok_json(proc) -> dict:
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    return report


def _error_json(proc) -> dict:
    assert proc.returncode != 0, proc.stdout
    report = json.loads(proc.stdout)
    assert report["ok"] is False
    error = report["error"]
    assert set(error) == ERROR_KEYS, sorted(error)
    assert error["task"] == "D07"
    assert error["retryable"] is False
    assert isinstance(error["message"], str) and error["message"]
    return error


def _iter_strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _iter_strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _iter_strings(value)


# ---------------------------------------------------------------------------
# 1. 主模型目录：成功路径全量断言。
# ---------------------------------------------------------------------------

def test_main_model_directory_full_report():
    _require([MODEL_DIR] + [MODEL_DIR / s for s in MAIN_SHARDS] + [MMPROJ, MTP])
    proc = _run_imports(MODEL_DIR)
    report = _ok_json(proc)

    spec = report["spec"]
    assert spec["required_total"] == 882
    assert spec["bound"] == 882
    assert spec["unbound"] == []

    model = report["model"]
    assert model["tensor_count"] == 882
    assert model["layer_count"] == 40
    assert model["ignored_in_directory"] == [
        "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "mtp-Qwen4-35B-A3B-Q4_0.gguf",
    ]
    assert [s["name"] for s in model["shards"]] == MAIN_SHARDS

    tensors = report["tensors"]
    assert len(tensors) == 882
    names = [t["name"] for t in tensors]
    assert names == sorted(names)

    assert "tokenizer" in report
    assert "lookup" in report


# ---------------------------------------------------------------------------
# 2. 错误模型拒绝：每条都断退出码非零、stage / code 与 docstring 一致，
#    error 对象结构由 _error_json 统一校验。
# ---------------------------------------------------------------------------

def test_mmproj_file_rejected_as_unsupported_architecture():
    _require([MMPROJ])
    proc = _run_imports(MMPROJ)
    error = _error_json(proc)
    assert proc.returncode == 3, proc.stdout
    assert error["stage"] == "spec"
    assert error["code"] == "UNSUPPORTED_ARCHITECTURE"


def test_mtp_file_rejected_as_sidecar():
    _require([MTP])
    proc = _run_imports(MTP)
    error = _error_json(proc)
    assert proc.returncode == 3, proc.stdout
    assert error["stage"] == "spec"
    assert error["code"] == "MTP_SIDECAR_NOT_A_MODEL"


def test_readme_rejected_as_bad_gguf_format():
    _require([README])
    proc = _run_imports(README)
    error = _error_json(proc)
    assert proc.returncode == 3, proc.stdout
    assert error["stage"] == "view"
    assert error["code"] == "GGUF_FORMAT"


def test_nonexistent_path_rejected():
    proc = _run_imports("/nonexistent/definitely-not-here.gguf")
    error = _error_json(proc)
    assert proc.returncode == 2, proc.stdout
    assert error["stage"] == "input"
    assert error["code"] == "PATH_NOT_FOUND"


def test_named_pipe_rejected(tmp_path):
    fifo = tmp_path / "not-a-file.gguf"
    os.mkfifo(fifo)
    proc = _run_imports(fifo)
    error = _error_json(proc)
    assert proc.returncode == 2, proc.stdout
    assert error["stage"] == "input"
    assert error["code"] == "NOT_A_FILE_OR_DIRECTORY"


def test_truncated_single_file_rejected(tmp_path):
    """截断副本走单文件形态：文件头不完整，view 解析报 GGUF_TRUNCATED。"""
    _require([FIRST_SHARD])
    trunc = tmp_path / "truncated-copy.gguf"
    trunc.write_bytes(FIRST_SHARD.read_bytes()[:4096])
    proc = _run_imports(trunc)
    error = _error_json(proc)
    assert proc.returncode == 3, proc.stdout
    assert error["stage"] == "view"
    assert error["code"] == "GGUF_TRUNCATED"


def test_incomplete_shard_group_directory_rejected(tmp_path):
    """目录里只有分片组的第一片（截断的同名副本）：input 段先判缺片。"""
    _require([FIRST_SHARD])
    trunc = tmp_path / FIRST_SHARD_NAME
    trunc.write_bytes(FIRST_SHARD.read_bytes()[:4096])
    proc = _run_imports(tmp_path)
    error = _error_json(proc)
    assert proc.returncode == 2, proc.stdout
    assert error["stage"] == "input"
    assert error["code"] == "SHARD_GROUP_INCOMPLETE"


# ---------------------------------------------------------------------------
# 3. 报告不泄漏私有文本：长度上限 + 聊天模板逐窗比对。
# ---------------------------------------------------------------------------

def test_success_report_leaks_no_long_private_text():
    _require([MODEL_DIR] + [MODEL_DIR / s for s in MAIN_SHARDS])
    proc = _run_imports(MODEL_DIR)
    report = _ok_json(proc)
    report_strings = list(_iter_strings(report))
    longest = max(report_strings, key=len)
    assert len(longest) <= 500, (len(longest), longest[:120])


def test_success_report_omits_chat_template_text():
    _require([MODEL_DIR] + [MODEL_DIR / s for s in MAIN_SHARDS])
    proc = _run_imports(MODEL_DIR)
    report = _ok_json(proc)

    from gguf.view import build_sharded_view

    sv = build_sharded_view([MODEL_DIR / s for s in MAIN_SHARDS])
    try:
        template = sv.views[0].kv_get("tokenizer.chat_template")
    finally:
        sv.close()
    assert isinstance(template, str) and template

    windows = [template[i:i + 40] for i in range(0, len(template), 40)]
    report_strings = list(_iter_strings(report))
    hits = [w for w in windows if any(w in s for s in report_strings)]
    assert not hits, (len(hits), hits[:3])


# ---------------------------------------------------------------------------
# 4. 副作用为零：模型目录在用例前后逐字节一致，临时文件只落 tmp_path。
# ---------------------------------------------------------------------------

def test_model_directory_untouched():
    _require([MODEL_DIR] + [MODEL_DIR / s for s in MAIN_SHARDS] + [MMPROJ, MTP])
    before = {p.name: p.stat().st_mtime_ns for p in sorted(MODEL_DIR.iterdir())}
    proc = _run_imports(MODEL_DIR)
    _ok_json(proc)
    after = {p.name: p.stat().st_mtime_ns for p in sorted(MODEL_DIR.iterdir())}
    assert before == after
    assert not list(MODEL_DIR.rglob("*.pyc")), "模型目录里出现了字节码文件"


# ---------------------------------------------------------------------------
# 5. 小模型目录：mnn-pocket-0.3b-gguf/（qwen3，输入嵌入表为 Q4_1）。
#    目录形态与「.gguf 分片形态」分开断言：入口只把目录里那一个 .gguf
#    选进 shards，README / LICENSE 都不是分片。
# ---------------------------------------------------------------------------

def test_small_model_directory_full_report():
    """成功路径全量：退出 0；spec 310/310/unbound 空；model 28 层 310 张量。"""
    _require([SMALL_MODEL_DIR / s for s in SMALL_MODEL_SHARDS])
    proc = _run_imports(SMALL_MODEL_DIR)
    report = _ok_json(proc)

    spec = report["spec"]
    assert spec["required_total"] == 310
    assert spec["bound"] == 310
    assert spec["unbound"] == []

    model = report["model"]
    assert model["tensor_count"] == 310
    assert model["layer_count"] == 28
    assert model["architecture"] == "qwen3"
    assert model["type_counts"] == SMALL_TYPE_COUNTS
    # ignored_in_directory 的语义是「目录里没被选中的 .gguf」：这里只有一个
    # .gguf 且被选中了，README / LICENSE.txt 不是 .gguf，所以必须是空列表。
    assert model["ignored_in_directory"] == []
    assert [s["name"] for s in model["shards"]] == SMALL_MODEL_SHARDS
    assert model["shards"][0]["bytes"] == SMALL_MODEL_BYTES

    tensors = report["tensors"]
    assert len(tensors) == 310
    names = [t["name"] for t in tensors]
    assert names == sorted(names)

    assert "tokenizer" in report
    assert "lookup" in report


def test_small_model_embedding_preview_matches_independent_decode():
    """嵌入预览值对照独立解码：报告里的 first_row / last_row 与「自己切片原始
    字节 + 仓库 Q4_1 解码器」逐值相等（严格相等，不放容差）。

    取数口径照 gguf/lookup/embd.py 的 ``lookup_token_embedding``：
    ``tensor_data_base(view) + entry.offset + token_id * row_bytes`` → 切片；
    但不调用 ``lookup_token_embedding`` 本身（否则是自我指涉），也不另写一份
    对齐算法（``tensor_data_base`` 由产品模块提供）。
    """
    _require([SMALL_MODEL_DIR / s for s in SMALL_MODEL_SHARDS])
    proc = _run_imports(SMALL_MODEL_DIR)
    report = _ok_json(proc)

    from gguf.lookup.embd import tensor_data_base, TOKEN_EMBD_NAME
    from gguf.types.q4_1 import dequantize_row_q4_1
    from gguf.view import build_sharded_view

    shard = SMALL_MODEL_DIR / SMALL_MODEL_SHARDS[0]
    sv = build_sharded_view([shard])
    try:
        view = sv.views[0]
        entry = view.tensor(TOKEN_EMBD_NAME)
        assert int(entry.dims[0]) == SMALL_N_EMBD
        assert int(entry.dims[1]) == SMALL_N_VOCAB
        assert entry.type == "Q4_1"

        # 行宽按「张量字节数 ÷ 行数」推出（与 _lookup_q4_1_row 同口径）；
        # 896 元素 × 20 字节/32 元素 = 560 字节/行。
        row_bytes = entry.nbytes // SMALL_N_VOCAB
        assert row_bytes == SMALL_ROW_BYTES
        base = tensor_data_base(view)

        preview = report["lookup"]["token_embd"]
        assert set(preview) == {"first_row", "last_row"}
        for token_id, key in ((0, "first_row"), (SMALL_N_VOCAB - 1, "last_row")):
            abs_offset = base + entry.offset + token_id * row_bytes
            raw = view.read_bytes(abs_offset, row_bytes)
            want = dequantize_row_q4_1(raw, SMALL_N_EMBD)[:3]
            got = preview[key]
            assert got == want, (key, token_id, got, want)
    finally:
        sv.close()


def test_small_model_report_leaks_no_long_private_text():
    """小模型报告同样受 500 字符上限约束。"""
    _require([SMALL_MODEL_DIR / s for s in SMALL_MODEL_SHARDS])
    proc = _run_imports(SMALL_MODEL_DIR)
    report = _ok_json(proc)
    report_strings = list(_iter_strings(report))
    longest = max(report_strings, key=len)
    assert len(longest) <= 500, (len(longest), longest[:120])


def test_small_model_report_omits_chat_template_text():
    """小模型的 chat_template（2630 字符）按 40 字符切窗，任何一窗都不出现在
    报告的任何字符串里。"""
    _require([SMALL_MODEL_DIR / s for s in SMALL_MODEL_SHARDS])
    proc = _run_imports(SMALL_MODEL_DIR)
    report = _ok_json(proc)

    from gguf.view import build_sharded_view

    sv = build_sharded_view([SMALL_MODEL_DIR / SMALL_MODEL_SHARDS[0]])
    try:
        template = sv.views[0].kv_get("tokenizer.chat_template")
    finally:
        sv.close()
    assert isinstance(template, str) and template
    assert 40 < len(template) <= 500 * 40  # 确实需要多窗口比对，不是短串特例

    windows = [template[i:i + 40] for i in range(0, len(template), 40)]
    report_strings = list(_iter_strings(report))
    hits = [w for w in windows if any(w in s for s in report_strings)]
    assert not hits, (len(hits), hits[:3])


def test_small_model_directory_untouched():
    """小模型目录在用例前后逐项 mtime 一致，且没有写出任何文件。"""
    _require([SMALL_MODEL_DIR / s for s in SMALL_MODEL_SHARDS])
    before = {p.name: p.stat().st_mtime_ns for p in sorted(SMALL_MODEL_DIR.iterdir())}
    proc = _run_imports(SMALL_MODEL_DIR)
    _ok_json(proc)
    after = {p.name: p.stat().st_mtime_ns for p in sorted(SMALL_MODEL_DIR.iterdir())}
    assert before == after
    assert not list(SMALL_MODEL_DIR.rglob("*.pyc")), "小模型目录里出现了字节码文件"
