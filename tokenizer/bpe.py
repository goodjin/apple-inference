"""字节级 BPE + Qwen2 预分词 + 分词/反分词（卡 D03）。

只依赖 GGUF 内嵌的 ``tokenizer.ggml.tokens`` / ``tokenizer.ggml.merges``，
不加载权重、不做推理、不调 llama-tokenize。

分词算法与真模型一致（已用 C01 manifest 的 48 个样例逐 token 复现验证）：

1. **预分词**：主模型 ``tokenizer.ggml.pre = qwen4``，对应 llama.cpp 里
   ``LLAMA_VOCAB_PRE_TYPE_QWEN2`` 使用的那条正则（见 llama-vocab.cpp 的
   ``llm_tokenizer_bpe``）。该正则用到了 ``\\p{L}``/``\\p{N}`` 这两个 Unicode
   属性类，而标准库 ``re`` 不支持，故在此按等价语义映射到 ``re``：
   - ``\\p{L}``（任意字母）→ ``[^\\W\\d_]``（Unicode 单词字符里非数字非下划线的部分）；
   - ``\\p{N}``（任意数字）→ ``\\d``；
   - ``[^\\r\\n\\p{L}\\p{N}]``（非换行、非字母、非数字，下划线算此类）→ ``(?:[^\\r\\n\\w]|_)``；
   - ``[^\\s\\p{L}\\p{N}]`` → ``(?:[^\\s\\w]|_)``。
   映射后在 C01 全部样例（中文跨字节 / code / json / prefix_tail）上与真模型
   逐 token 一致。

   已知局限：真正则里的 ``\\p{N}``（任意 Unicode 数字，含 Nd/Nl/No 约 1900 个
   字符）在此映射为 ``\\d``（只匹配 ASCII 及 Unicode 十进制数字），少数非十进制
   数字字符不会被当作数字分组。C01 全部 48 例不含这类字符，已验证与真模型一致；
   若后续语料含它们需改用 ``regex`` 模块（本机当前不可用）。
2. **字节级 BPE**：先把每个预分词片段按 GPT-2 字节级字母表映射到字符，再按
   ``merges`` 的优先级（rank 越小越先合并）迭代合并，最后查 ``tokens`` 得 id。

所有输入都是文本（``str``），输出是 token id 列表（``List[int]``）；反分词
反之。空串分词得空序列，不报错。
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

from .errors import TokenizerDataError

# ---------------------------------------------------------------------------
# GPT-2 字节级字母表：把 0..255 每个字节都映射到一个可打印且互异的字符，
# 使任意 UTF-8 文本都能走同一套 BPE。标准构造。
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTES_TO_UNICODE: Dict[int, str] = _bytes_to_unicode()
# 反表：字节级字符 -> 原始字节，用于反分词把 token 还原成字节串。
UNICODE_TO_BYTES: Dict[str, int] = {u: b for b, u in BYTES_TO_UNICODE.items()}


# ---------------------------------------------------------------------------
# Qwen2 预分词正则（映射到 stdlib re，见模块 docstring）。真值来源：
# llama.cpp llama-vocab.cpp 的 LLAMA_VOCAB_PRE_TYPE_QWEN2 分支。
# 词首单字符组（(?:'[sS]|...) 等英文所有格）保留；其余按字母/数字/标点/空白分组。
# ---------------------------------------------------------------------------
_QWEN2_PRETOK = re.compile(
    r"""(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"""
    r"""|(?:[^\r\n\w]|_)?[^\W\d_]+"""          # [^\r\n\p{L}\p{N}]?\p{L}+
    r"""|\d"""                                # \p{N}
    r"""| ?(?:[^\s\w]|_)+[\r\n]*"""          # ?[^\s\p{L}\p{N}]+[\r\n]*
    r"""|\s*[\r\n]+"""                         # \s*[\r\n]+
    r"""|\s+(?!\S)"""                          # \s+(?!\S) 行尾空白
    r"""|\s+""",                               # \s+
    re.UNICODE,
)


def pretokenize(text: str) -> List[str]:
    """把文本切成预分词片段（Qwen2 正则）。空白片段被丢弃。

    入参 ``text`` 为待分词文本；返回按出现顺序排列的片段列表。空串返回空列表。
    """
    return [chunk for chunk in _QWEN2_PRETOK.findall(text) if chunk]


class ByteLevelBPE:
    """基于给定 vocab（token 字符串 -> id）与 merges（合并规则，按 rank 升序）
    的字节级 BPE 分词器。

    构造参数：
        tokens   — ``tokenizer.ggml.tokens`` 列表，索引即 id。
        merges   — ``tokenizer.ggml.merges`` 列表，元素形如 ``"Ġ t"``，
                   列表下标即合并优先级（越小越先合并）。
        source   — 出错信息里标注的来源名（一般是 GGUF 文件名），便于定位。

    失败方式（全部带可定位信息、不静默跳过，见仓内 errors.py 取向）：
        - 空词表：抛 ``ValueError``。
        - 重复 token 文本（同一字符串出现在两个 id）：抛 ``TokenizerDataError``，
          带出重复文本与冲突的两个 id（否则 id<->text 反查会被悄悄压掉一项）。
        - 非法 merge 行（不是恰好两段 / 有空段 / 引用了词表里不存在的符号）：
          抛 ``TokenizerDataError``，带出行内容与行号。
        - 分词时某片段合并后仍不在 vocab：抛 ``KeyError`` 带出该片段。
    """

    def __init__(
        self,
        tokens: Sequence[str],
        merges: Sequence[str],
        *,
        source: str = "<synthetic>",
    ):
        if not tokens:
            raise ValueError("ByteLevelBPE: 空词表")
        self.tokens: List[str] = list(tokens)

        # N1：重复 token 文本检测。词表是「索引即 id」的列表，id 天然唯一；真正
        # 会让 id<->text 反查悄悄出错的是「同一 token 文本出现在两个 id」——那时
        # token_to_id 只会保留最后一个，反分词/分词round-trip 被静默破坏。这里
        # 发现即抛，带出重复文本与首次/再次出现的两个 id。
        token_to_id: Dict[str, int] = {}
        for i, t in enumerate(self.tokens):
            prev = token_to_id.get(t)
            if prev is not None:
                raise TokenizerDataError(
                    f"{source}: tokenizer.ggml.tokens 重复 token 文本 {t!r} "
                    f"（id {prev} 与 id {i} 冲突，词表索引即 id，须唯一）"
                )
            token_to_id[t] = i
        self.token_to_id: Dict[str, int] = token_to_id

        # N2：merges 合法性逐行校验，不做静默跳过。合法行 = 恰好两段、均非空、
        # 且两段都是词表里存在的 token 文本（否则这条 merge 永远不可能被套用，
        # 属静默失败）。行号从 0 起，便于对照原始 merges 列表。
        merge_rank: Dict[str, int] = {}
        for lineno, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2 or parts[0] == "" or parts[1] == "":
                raise TokenizerDataError(
                    f"{source}: tokenizer.ggml.merges 第 {lineno} 行非法 {m!r}"
                    f"（须为恰好两段非空符号，空格分隔）"
                )
            a, b = parts
            if a not in token_to_id or b not in token_to_id:
                unknown = [s for s in (a, b) if s not in token_to_id]
                raise TokenizerDataError(
                    f"{source}: tokenizer.ggml.merges 第 {lineno} 行引用未知符号 "
                    f"{unknown}（merge 两端必须都在词表内）：{m!r}"
                )
            merge_rank[m] = lineno
        self.merge_rank: Dict[str, int] = merge_rank

    # -- 单片段 BPE --------------------------------------------------------
    def _bpe(self, symbols: List[str]) -> List[str]:
        rank = self.merge_rank
        while len(symbols) > 1:
            best_rank = None
            best_i = None
            for i in range(len(symbols) - 1):
                r = rank.get(symbols[i] + " " + symbols[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_i is None:
                break
            symbols[best_i] = symbols[best_i] + symbols[best_i + 1]
            del symbols[best_i + 1]
        return symbols

    def bpe_symbols(self, chunk: str) -> List[str]:
        """把一个预分词片段拆成 BPE 符号序列（未查 vocab，供测试用）。"""
        symbols = [BYTES_TO_UNICODE[b] for b in chunk.encode("utf-8")]
        return self._bpe(symbols)

    # -- 分词 --------------------------------------------------------------
    def encode_chunk(self, chunk: str) -> List[int]:
        """把一个预分词片段编码成 token id 列表。

        失败方式：片段按 merges 合并后仍含不在词表里的符号时，抛 ``KeyError``
        并带出该符号（不静默丢弃）。
        """
        ids: List[int] = []
        for sym in self._bpe([BYTES_TO_UNICODE[b] for b in chunk.encode("utf-8")]):
            idx = self.token_to_id.get(sym)
            if idx is None:
                raise KeyError(f"byte-level BPE 片段 {sym!r} 不在词表内")
            ids.append(idx)
        return ids

    def encode(self, text: str) -> List[int]:
        """分词：先 Qwen2 预分词，再逐片段 BPE 并查 vocab。

        入参 ``text`` 为待分词文本；返回 token id 列表。空串返回空列表。
        """
        ids: List[int] = []
        for chunk in pretokenize(text):
            ids.extend(self.encode_chunk(chunk))
        return ids

    # -- 反分词 ------------------------------------------------------------
    def decode_ids(self, ids: Sequence[int]) -> str:
        """把 token id 列表反分词成文本（还原 UTF-8 字节）。

        入参 ``ids`` 为 token id 序列；返回还原出的 ``str``。id 越界抛
        ``IndexError``。逐 token 还原成字节再统一解码，保证跨字节的中文
        被正确拼回（增量反分词见 ``IncrementalDetokenizer``）。
        """
        out = bytearray()
        n = len(self.tokens)
        for i in ids:
            idx = int(i)
            if idx < 0 or idx >= n:
                raise IndexError(f"token id {idx} 越界（词表大小 {n}）")
            for ch in self.tokens[idx]:
                b = UNICODE_TO_BYTES.get(ch)
                if b is None:
                    # 词表理论上只含字节级字符；出现其它字符按 UTF-8 兜底。
                    out += ch.encode("utf-8", errors="replace")
                else:
                    out.append(b)
        return out.decode("utf-8", errors="replace")


def encode(tokens: Sequence[str], merges: Sequence[str], text: str) -> List[int]:
    """函数式入口：用给定 vocab/merges 分词 ``text``。"""
    return ByteLevelBPE(tokens, merges).encode(text)


def decode(tokens: Sequence[str], ids: Sequence[int]) -> str:
    """函数式入口：用给定 vocab 反分词 ``ids``。"""
    return ByteLevelBPE(tokens, []).decode_ids(ids)
