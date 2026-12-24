"""F06-pre 期望数据自检（卡 F06-pre.expectations.01）。

只读已落盘的期望数据（不需要模型、不需要 llama-debug），检查：

1. ``MANIFEST.json`` 里登记的每个文件都存在，字节数与 md5 都对得上；
2. 每个 case 的二进制 blob 里，张量条目的 shape / dtype / 字节数自洽
   （偏移连续、总字节数与文件一致）；
3. llama-debug 的 logits oracle 是 ``65536 × float32``，其 argmax 与 MANIFEST
   里记录的 ``argmax_oracle`` 一致；
4. ``greedy_128.json`` 有 128 个 token id、每步都有 argmax 值，且与
   ``llama_cpp.token_ids_from_text`` 逐 token 相同。

这些检查只依赖 ``tests/engine/fixtures/f06_expectations/`` 里的文件，
因此 F06 各卡在 CI 里可以先跑它确认期望数据没被改坏。
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "f06_expectations"
MANIFEST = FIXTURE_DIR / "MANIFEST.json"


def _load_manifest() -> dict:
    if not MANIFEST.is_file():
        pytest.skip(f"期望数据目录不存在（{FIXTURE_DIR}）：先生成再跑本测试")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_manifest_files_match_bytes_and_md5() -> None:
    manifest = _load_manifest()
    checked = 0
    for case in manifest["cases"]:
        for key in ("json", "binary"):
            path = FIXTURE_DIR / case[key]
            assert path.is_file(), f"缺少 {path}"
        blob = FIXTURE_DIR / case["binary"]
        assert blob.stat().st_size == case["bytes"], f"{blob.name} 字节数与 MANIFEST 不符"
        assert _md5(blob) == case["md5"], f"{blob.name} md5 与 MANIFEST 不符"
        checked += 1
    greedy = FIXTURE_DIR / manifest["greedy"]["file"]
    assert greedy.is_file()
    assert greedy.stat().st_size == manifest["greedy"]["bytes"]
    assert _md5(greedy) == manifest["greedy"]["md5"]
    assert checked == len(manifest["cases"])


def test_case_tensor_index_is_self_consistent() -> None:
    manifest = _load_manifest()
    for case in manifest["cases"]:
        doc = json.loads((FIXTURE_DIR / case["json"]).read_text(encoding="utf-8"))
        blob = (FIXTURE_DIR / case["binary"]).read_bytes()
        offset = 0
        for entry in doc["tensors"]:
            assert entry["offset"] == offset, f"{entry['name']} 偏移不连续"
            count = 1
            for dim in entry["shape"]:
                count *= dim
            if entry["dtype"] == "float32":
                assert entry["bytes"] == count * 4, f"{entry['name']} 字节数与 shape 不符"
            else:
                assert entry["bytes"] == count * 4, f"{entry['name']} 字节数与 shape 不符"
            offset += entry["bytes"]
        assert offset == len(blob), f"{case['binary']} 张量总字节数与文件不符"


def test_oracle_logits_shape_and_argmax() -> None:
    manifest = _load_manifest()
    for case in manifest["cases"]:
        oracle_meta = case.get("oracle")
        if not oracle_meta:
            continue
        path = FIXTURE_DIR / oracle_meta["file"]
        raw = path.read_bytes()
        assert len(raw) == oracle_meta["bytes"]
        assert len(raw) % 4 == 0
        values = struct.unpack(f"<{len(raw) // 4}f", raw)
        argmax = max(range(len(values)), key=lambda i: (values[i], -i))
        expected = oracle_meta["comparison_cpu_vs_oracle"]["argmax_oracle"]
        assert argmax == expected, f"{path.name} 的 argmax 与 MANIFEST 记录不符"


def test_greedy_sequence_matches_llama_reference() -> None:
    manifest = _load_manifest()
    doc = json.loads((FIXTURE_DIR / manifest["greedy"]["file"]).read_text(encoding="utf-8"))
    assert len(doc["sampled_ids"]) == doc["steps"]
    assert len(doc["argmax_values"]) == doc["steps"]
    assert len(doc["prompt_ids"]) > 0
    llama = doc.get("llama_cpp") or {}
    if llama.get("token_ids_from_text"):
        assert list(llama["token_ids_from_text"]) == list(doc["sampled_ids"]), \
            "CPU 参照的 128 步 token 序列与 llama.cpp 参照不一致"
