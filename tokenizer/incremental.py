"""增量反分词（卡 D03）。

逐 token 喂入，输出累计的完整文本；任一时刻的累计文本都与「把已喂入的
token id 一次性反分词」完全一致（含中文这类跨字节字符）。做法是始终对
「全部已见 id」做一次完整反分词——字节级 BPE 的反分词是把每个 token 的
字节级字符还原成原始字节再统一解码，只有把跨字节序列拼齐才能正确解出
UTF-8，所以「逐 token 重解累计序列」是与一次性和解等价的最小正确实现。

用法::

    dec = IncrementalDetokenizer(vocab)
    for tok in stream:
        text = dec.push(tok)   # 返回到目前为止的完整文本
"""
from __future__ import annotations

from typing import List, Sequence

from .bpe import ByteLevelBPE


class IncrementalDetokenizer:
    """逐 token 增量反分词，累计输出与一次性反分词一致。

    构造参数：
        bpe — 已装载的 ``ByteLevelBPE``（通常取自 ``Vocab.bpe``）。

    用法：``push(token_id)`` 追加一个 token 并返回到目前为止的完整文本；
    ``text(ids)`` 可对任意 id 序列取累计文本；``reset()`` 清空已见序列。
    """

    def __init__(self, bpe: ByteLevelBPE):
        self._bpe = bpe
        self._ids: List[int] = []

    def push(self, token_id: int) -> str:
        """追加一个 token id，返回累计的完整文本。

        入参 ``token_id`` 为刚产出的 token id；副作用是把它记入已见序列。
        返回值为「已见全部 id 一次性反分词」的文本，与逐次调用保持自洽。
        """
        self._ids.append(int(token_id))
        return self._bpe.decode_ids(self._ids)

    def extend(self, token_ids: Sequence[int]) -> str:
        """追加一批 token id，返回累计完整文本。"""
        self._ids.extend(int(i) for i in token_ids)
        return self._bpe.decode_ids(self._ids)

    def text(self, token_ids: Sequence[int]) -> str:
        """对给定 id 序列（不含已见序列）反分词，返回文本。"""
        return self._bpe.decode_ids(token_ids)

    def reset(self) -> None:
        """清空已见序列。"""
        self._ids.clear()

    @property
    def ids(self) -> List[int]:
        """已见 token id 副本。"""
        return list(self._ids)
