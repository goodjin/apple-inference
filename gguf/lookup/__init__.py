"""lookup — GGUF 大表的按行取数层（卡 D05）。

本包只提供「给定 token id，取出大表里对应那一行」的只读入口。当前实现两例：

- ``errors`` — 取数层的错误类型（``GgufLookupError``）。
- ``embd``   — 输入嵌入表 ``token_embd.weight`` 的按行取数。

约定：包级 ``__init__`` 只放模块说明，**不 import 子模块**（避免 import 期
加载无谓模块、也便于下游按需引入）。调用方显式 import 具体入口，例如::

    from gguf.lookup.embd import lookup_token_embedding, tensor_data_base
    from gguf.lookup.errors import GgufLookupError

取数的共同口径：数据区起点按 ``general.alignment`` 对齐、张量 offset 相对该
起点、按行只读该行字节——全表既不读入也不分配浮点副本。
"""
from __future__ import annotations
