"""tokenizer — 分词层：分词 / 对话模板只读 / 特殊符号 / 增量反分词（卡 D03）。

只依赖 GGUF 内嵌的 ``tokenizer.ggml.*`` 表（vocab / merges / 特殊符号 KV /
chat_template KV），复用 D01 的 ``gguf.GgufView`` 只读解析；不加载权重、不做
推理、不调 llama-tokenize、不联网。

边界与失败方式见各模块：
- ``errors``      — 分词层错误类型（数据缺失 / 无对话模板）。
- ``bpe``         — 字节级字母表、Qwen2 预分词正则、BPE、分词/反分词。
- ``vocab``       — 从 ``GgufView`` 装载 ``Vocab``（词表 / 特殊符号 / 模板原文）。
- ``incremental`` — 增量反分词，累计输出与一次性反分词一致。

关于对话模板：D03 忠实暴露 ``tokenizer.chat_template`` KV **原文**；缺失即
报错、不套用默认模板。真正的 Jinja 渲染不在本卡（模板用到 macros/namespace/
tojson 等 Jinja 特性，需专门的模板引擎，留待后续卡）。
"""
from __future__ import annotations

from .bpe import (
    BYTES_TO_UNICODE,
    UNICODE_TO_BYTES,
    ByteLevelBPE,
    decode,
    encode,
    pretokenize,
)
from .errors import (
    ChatTemplateError,
    TokenizerDataError,
    TokenizerError,
)
from .incremental import IncrementalDetokenizer
from .vocab import SpecialTokens, Vocab

__all__ = [
    "TokenizerError",
    "TokenizerDataError",
    "ChatTemplateError",
    "ByteLevelBPE",
    "encode",
    "decode",
    "pretokenize",
    "BYTES_TO_UNICODE",
    "UNICODE_TO_BYTES",
    "Vocab",
    "SpecialTokens",
    "IncrementalDetokenizer",
]
