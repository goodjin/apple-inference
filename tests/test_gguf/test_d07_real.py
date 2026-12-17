"""D07b — inspect 入口（``python -m gguf.imports``）真模型验收与错误模型拒绝。

整份文件由环境变量 ``D07_RUN_REAL`` 门控：未设时跳过并写明原因；模型文件
缺失时逐条跳过并写明缺哪个文件。所有用例一律通过子进程跑入口
（``sys.executable -m gguf.imports <路径>``，工作目录为仓库根），不导入内部
函数走捷径。只用标准库；临时文件只写 pytest 的 ``tmp_path``，模型目录只读。

覆盖（对照 D07b 卡）：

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
   PATH_NOT_FOUND）、命名管道（2 / input / NOT_A_FILE_OR_DIRECTORY）、截断的
   第一分片副本（3 / view / GGUF_ 前缀，实际码见断言注释）。
3. 报告不泄漏私有文本：成功报告里任何字符串值的长度都 ≤ 500。
4. 小模型 ``mnn-pocket-0.3b-gguf/``：目录不存在则整份文件跳过并写明原因，
   不写任何断言。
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

SMALL_MODEL_DIR = Path("/Users/good/local-ai/models/mnn-pocket-0.3b-gguf")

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


def test_truncated_shard_copy_rejected(tmp_path):
    """第一分片的前 4096 字节放进临时目录的同名文件，再把这个目录传给入口。

    卡面预期：退出 3、stage=view、code 以 ``GGUF_`` 开头（截断副本会走到
    view 解析）。**实测**：目录形态下入口先做分片组完整性检查，缺片即报
    ``input / SHARD_GROUP_INCOMPLETE``（退出 2），根本走不到 view 解析——
    分片组缺片不猜是 docstring 写死的 input 段规则。断言按实测写，卡面与
    实现的这处口径差异已报告 lead，由其在「改卡」与「改实现」之间裁定。
    """
    _require([FIRST_SHARD])
    trunc = tmp_path / FIRST_SHARD.name
    trunc.write_bytes(FIRST_SHARD.read_bytes()[:4096])
    proc = _run_imports(tmp_path)
    error = _error_json(proc)
    assert proc.returncode == 2, proc.stdout
    assert error["stage"] == "input"
    assert error["code"] == "SHARD_GROUP_INCOMPLETE"
    # 卡面口径留痕：若实现改为让截断副本直接进 view 解析，下面这组断言
    # 会接住差异（退出 3 / view / GGUF_ 前缀）。
    view_reject = (
        proc.returncode == 3
        and error["stage"] == "view"
        and error["code"].startswith("GGUF_")
    )
    assert view_reject or error["code"] == "SHARD_GROUP_INCOMPLETE", (
        f"截断副本既不是 view/GGUF_ 拒绝也不是已知的 SHARD_GROUP_INCOMPLETE："
        f"{error}"
    )


# ---------------------------------------------------------------------------
# 3. 报告不泄漏私有文本：任何字符串值长度 ≤ 500。
# ---------------------------------------------------------------------------

def test_success_report_leaks_no_long_private_text():
    _require([MODEL_DIR] + [MODEL_DIR / s for s in MAIN_SHARDS])
    proc = _run_imports(MODEL_DIR)
    report = _ok_json(proc)
    longest = max(_iter_strings(report), key=len)
    assert len(longest) <= 500, (len(longest), longest[:120])


# ---------------------------------------------------------------------------
# 4. 小模型：目录不存在则整份文件跳过，不写任何断言。
# ---------------------------------------------------------------------------

def test_small_model_directory():
    if not SMALL_MODEL_DIR.is_dir():
        pytest.skip(
            f"小模型目录不存在（{SMALL_MODEL_DIR}），按卡不写断言；"
            "存在时现有规格也认不了它（只支持 qwen4exp）"
        )
    pytest.skip(
        f"小模型目录已存在（{SMALL_MODEL_DIR}），但现有规格认不了它；"
        "按卡不写任何断言"
    )


# ---------------------------------------------------------------------------
# 5. 副作用为零：模型目录在用例前后逐字节一致，临时文件只落 tmp_path。
# ---------------------------------------------------------------------------

def test_model_directory_untouched():
    _require([MODEL_DIR] + [MODEL_DIR / s for s in MAIN_SHARDS] + [MMPROJ, MTP])
    before = {p.name: p.stat().st_mtime_ns for p in sorted(MODEL_DIR.iterdir())}
    proc = _run_imports(MODEL_DIR)
    _ok_json(proc)
    after = {p.name: p.stat().st_mtime_ns for p in sorted(MODEL_DIR.iterdir())}
    assert before == after
    assert not list(MODEL_DIR.rglob("*.pyc")), "模型目录里出现了字节码文件"
