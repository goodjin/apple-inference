"""分词层的错误类型（卡 D03）。

与 ``gguf/errors`` 的取向一致：每个错误都尽量携带**可定位**信息。
分词层只依赖 GGUF 内嵌的 tokenizer 表（vocab / merges / 特殊符号 KV /
chat_template KV），不加载权重、不做推理；凡是要不到真值的地方一律抛错，
绝不编造 token id 或默认模板（见 D03 专属验收「BOS/EOS 按 kv、无模板报错」）。
"""
from __future__ import annotations


class TokenizerError(Exception):
    """分词层所有错误的基类。"""


class TokenizerDataError(TokenizerError):
    """GGUF 里的 tokenizer 表缺失或不可用。

    例如缺 ``tokenizer.ggml.tokens`` / ``tokenizer.ggml.merges``，或词表
    大小与 ``tokenizer.ggml.model`` 声明不一致。消息里带出键名，便于定位。
    """


class ChatTemplateError(TokenizerError):
    """对话模板缺失或不可用。

    D03 口径：GGUF 无 ``tokenizer.chat_template`` 时**报错而不套用默认模板**，
    避免「悄悄用错模板」产出错误 id。消息里明确缺的是哪个键。
    """
