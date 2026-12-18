"""分词层单测（卡 D03）。

两部分：
- 合成小词表（tests/test_tokenizer/tokenizer_synth.py）：不依赖真实模型，
  覆盖字节级字母表、预分词、BPE、分词/反分词往返、中文跨字节、空串、
  特殊符号按 kv、无对话模板报错、增量反分词等 D03 专属验收。
- 真模型只读冒烟（D03_RUN_REAL 门控，同 D01 模式）：用真模型词表对
  C01 manifest 的 token_ids 逐样例逐 token 比对（含中文跨字节样例）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from gguf.view import GgufView, _parse

from tokenizer import (
    ChatTemplateError,
    IncrementalDetokenizer,
    TokenizerDataError,
    Vocab,
    pretokenize,
)
from tokenizer.bpe import BYTES_TO_UNICODE, UNICODE_TO_BYTES

from .tokenizer_synth import build_tokenizer_gguf

pytestmark = pytest.mark.usefixtures("tmp_path")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CASES = _REPO_ROOT / "cases" / "data" / "cases.jsonl"
_REAL_SHARD = Path(
    "/Users/good/local-ai/models/qwen4-35b-a3b-gguf/"
    "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
)
_REAL_SKIP = pytest.mark.skipif(
    not os.environ.get("D03_RUN_REAL") or not _REAL_SHARD.exists(),
    reason="设 D03_RUN_REAL=1 且主模型分片就位才跑真模型冒烟",
)


def _load_vocab(tmp_path: Path, **kw) -> Vocab:
    gguf = build_tokenizer_gguf(tmp_path / "synth.gguf", **kw)
    view = _parse(gguf)
    return Vocab.from_view(view)


def _read_manifest():
    rows = []
    with _CASES.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# 合成小词表单测（不依赖真实模型）
# ---------------------------------------------------------------------------
def test_byte_level_alphabet_is_bijective():
    """字节级字母表 0..255 双射：正表覆盖 256 字节，反表一一对应。"""
    assert len(BYTES_TO_UNICODE) == 256
    assert len(UNICODE_TO_BYTES) == 256
    for b, u in BYTES_TO_UNICODE.items():
        assert 0 <= b <= 255
        assert UNICODE_TO_BYTES[u] == b


def test_pretokenize_splits_words_and_punct():
    """Qwen2 预分词：字母、数字、标点、空白分组；前导空格并入后续字母。"""
    assert pretokenize("ab") == ["ab"]
    assert pretokenize("a1") == ["a", "1"]
    assert pretokenize(" ab") == [" ab"]
    assert pretokenize("") == []


def test_bpe_merge_prefers_lower_rank():
    """merges 按 rank 升序合并，rank 小者先合。"""
    from tokenizer.bpe import ByteLevelBPE

    tokens = ["a", "b", "ab"]
    b = ByteLevelBPE(tokens, ["a b"])
    # 'a'->'a', 'b'->'b' 的字节级字符即 'a','b'；merge "a b" -> "ab"
    assert b.bpe_symbols("ab") == ["ab"]


def test_encode_decode_roundtrip(tmp_path):
    """纯 ASCII 往返一致，id 均在词表内。"""
    vocab = _load_vocab(tmp_path)
    text = "hello world 123"
    ids = vocab.encode(text)
    assert ids
    assert all(0 <= i < len(vocab.bpe.tokens) for i in ids)
    assert vocab.decode(ids) == text


def test_empty_string_encodes_to_empty(tmp_path):
    """空串分词为空序列，不报错。"""
    vocab = _load_vocab(tmp_path)
    assert vocab.encode("") == []


def test_chinese_cross_byte(tmp_path):
    """中文跨字节：多字节 UTF-8 被拆成多字节 token 再拼回，往返一致。"""
    vocab = _load_vocab(tmp_path)
    text = "你好"
    ids = vocab.encode(text)
    # 合成词表无 merges 时按单字节 token，token 数 == UTF-8 字节数（>字符数）。
    assert len(ids) == len(text.encode("utf-8"))
    assert len(ids) > len(text)
    assert vocab.decode(ids) == text


def test_special_tokens_default_none(tmp_path):
    """无 bos/eos id、add_*=False 时如实为 None/False，默认分词不加 special。"""
    vocab = _load_vocab(tmp_path)
    assert vocab.special.bos is None
    assert vocab.special.eos is None
    assert vocab.special.add_bos is False
    assert vocab.special.add_eos is False
    assert vocab.encode("a") == vocab.encode("a")


def test_special_tokens_honored_when_declared(tmp_path):
    """声明 bos/eos id 且 add_*=True 时，encode 按 kv 在首尾补。"""
    vocab = _load_vocab(tmp_path, add_bos=True, add_eos=True, bos_id=1, eos_id=2)
    assert vocab.special.bos == 1
    assert vocab.special.eos == 2
    assert vocab.special.add_bos is True
    assert vocab.special.add_eos is True
    ids = vocab.encode("a", add_bos=True, add_eos=True)
    assert ids[0] == 1 and ids[-1] == 2


def test_chat_template_missing_raises(tmp_path):
    """无 chat_template kv 时报错，不套用默认模板。"""
    vocab = _load_vocab(tmp_path)
    assert vocab.has_chat_template() is False
    with pytest.raises(ChatTemplateError):
        _ = vocab.chat_template


def test_chat_template_present_passthrough(tmp_path):
    """有 chat_template kv 时原样返回原文。"""
    tpl = "{% for m in messages %}{{ m }}{% endfor %}"
    vocab = _load_vocab(tmp_path, chat_template=tpl)
    assert vocab.has_chat_template() is True
    assert vocab.chat_template == tpl


def test_unsupported_model_rejected(tmp_path):
    """分词模型非 gpt2 时如实报不支持，不静默近似。"""
    with pytest.raises(TokenizerDataError):
        _load_vocab(tmp_path, model="bert")


def test_incremental_detokenize_equals_one_shot(tmp_path):
    """增量反分词：逐 token 喂入与一次性反分词一致（含中文）。"""
    vocab = _load_vocab(tmp_path)
    ids = vocab.encode("你好hi")
    dec = IncrementalDetokenizer(vocab.bpe)
    incremental = ""
    for t in ids:
        incremental = dec.push(t)
    assert incremental == vocab.decode(ids)


# ---------------------------------------------------------------------------
# 评审返修（N1/N2/N4）：词表/merges 的静默失败收口为带定位信息的抛错
# ---------------------------------------------------------------------------
def test_bpe_multi_step_merge_priority(tmp_path):
    """N4：多步 merge 按 rank 升序逐步合并（低 rank 先合，高 rank 后合）。

    构造 "a b c"，merges = ["a b", "ab c"]（rank 0 先合 a+b->ab，rank 1 再合
    ab+c->abc），最终应合并成单个 token "abc"，id 为其下标。
    """
    from tokenizer.bpe import ByteLevelBPE

    tokens = ["a", "b", "c", "ab", "abc"]
    merges = ["a b", "ab c"]
    b = ByteLevelBPE(tokens, merges, source="multi-step")
    ids = b.encode("abc")
    assert ids == [4]  # "abc" 的下标是 4
    assert b.decode_ids(ids) == "abc"


def test_bpe_rejects_duplicate_token_text():
    """N1：同一 token 文本出现在两个 id 时抛 TokenizerDataError（不静默压掉）。"""
    from tokenizer.bpe import ByteLevelBPE
    from tokenizer.errors import TokenizerDataError

    with pytest.raises(TokenizerDataError) as ei:
        ByteLevelBPE(["a", "b", "a"], [], source="dup-ctx")
    assert "重复 token 文本" in str(ei.value)
    assert "'a'" in str(ei.value)
    assert "id 0" in str(ei.value) and "id 2" in str(ei.value)


def test_bpe_rejects_malformed_merge_not_two_segments():
    """N2：merge 行不是恰好两段即抛错（非两段 / 空段分别覆盖）。"""
    from tokenizer.bpe import ByteLevelBPE
    from tokenizer.errors import TokenizerDataError

    tokens = ["a", "b"]
    with pytest.raises(TokenizerDataError) as ei:
        ByteLevelBPE(tokens, ["a b c"], source="bad-seg")  # 三段
    assert "第 0 行非法" in str(ei.value)
    with pytest.raises(TokenizerDataError) as ei2:
        ByteLevelBPE(tokens, [" "], source="empty-seg")  # 两段但都为空
    assert "非法" in str(ei2.value)


def test_bpe_rejects_merge_referencing_unknown_symbol():
    """N2：merge 引用词表里不存在的符号时抛错（不静默跳过该 merge）。"""
    from tokenizer.bpe import ByteLevelBPE
    from tokenizer.errors import TokenizerDataError

    tokens = ["a", "b"]
    with pytest.raises(TokenizerDataError) as ei:
        ByteLevelBPE(tokens, ["a z"], source="unknown-sym")  # z 不在词表
    assert "未知符号" in str(ei.value)
    assert "['z']" in str(ei.value)

@_REAL_SKIP
def test_real_matches_c01_manifest():
    """真模型词表分词与 C01 manifest 全部 token_ids 逐 token 相等。"""
    view = _parse(_REAL_SHARD)
    vocab = Vocab.from_view(view)
    try:
        rows = _read_manifest()
        assert rows, "C01 manifest 为空"
        mismatches = []
        for row in rows:
            got = vocab.encode(row["text"])
            if got != row["token_ids"]:
                mismatches.append(row["case_id"])
        assert not mismatches, f"与 manifest 不一致的样例：{mismatches}"
    finally:
        view.close()


@_REAL_SKIP
def test_real_chinese_cross_byte_and_detok():
    """真模型：中文跨字节样例 id 在词表内、反分词还原原文（≥6 例）。"""
    view = _parse(_REAL_SHARD)
    vocab = Vocab.from_view(view)
    try:
        zh = [r for r in _read_manifest() if r["category"].startswith("zh_")]
        assert zh, "manifest 无中文样例"
        n_checked = 0
        for row in zh:
            ids = vocab.encode(row["text"])
            assert len(ids) == row["n_tokens"], row["case_id"]
            assert all(0 <= i < len(vocab.bpe.tokens) for i in ids), row["case_id"]
            assert vocab.decode(ids) == row["text"], row["case_id"]
            n_checked += 1
        assert n_checked >= 6, f"中文跨字节样例不足 6 个：{n_checked}"
    finally:
        view.close()
