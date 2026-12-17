"""从 GGUF 只读视图装载分词层所需的表（卡 D03）。

复用 D01 的 ``gguf.GgufView``（已把 KV 只读解析好），从中取出：
- ``tokenizer.ggml.tokens``   — 词表（索引即 id）；
- ``tokenizer.ggml.merges``   — 字节级 BPE 合并规则（按 rank 升序）；
- ``tokenizer.ggml.model``    — 分词模型类型（本层按 ``gpt2`` 字节级 BPE 装载；
  其它类型如实报不支持，不静默）；
- 特殊符号相关 KV（``add_bos_token`` / ``add_eos_token`` / ``eos_token_id`` /
  ``bos_token_id`` / ``unk_token_id``）——**按 KV 如实读取，不硬编码**；
- ``tokenizer.chat_template`` — 对话模板 KV，原样只读暴露（见 ``chat_template``）。

失败方式：缺 ``tokens`` / ``merges`` 抛 ``TokenizerDataError``；``model`` 非
``gpt2`` 抛 ``TokenizerDataError``；chat_template 缺失时 ``chat_template`` 属性
抛 ``ChatTemplateError``（不套用默认模板）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from gguf.view import GgufView

from .bpe import ByteLevelBPE
from .errors import ChatTemplateError, TokenizerDataError

# 本层实现的字节级 BPE 对应的 GGUF 分词模型名。
_GPT2_MODEL_NAME = "gpt2"


@dataclass(frozen=True)
class SpecialTokens:
    """特殊符号 id 与其开关，全部来自 KV（无则相应字段为 None / False）。

    字段含义：
        bos / eos / unk   — 对应 token id（KV 缺失则 None）。
        add_bos / add_eos — KV ``tokenizer.ggml.add_*_token`` 的布尔值（缺失
                             按 False：即「不自动加」如实反映，而非硬编码）。
    """

    bos: Optional[int]
    eos: Optional[int]
    unk: Optional[int]
    add_bos: bool
    add_eos: bool


class Vocab:
    """分词层入口：持有词表、BPE、特殊符号与对话模板原文。

    用法::

        from gguf.view import GgufView  # D01 只读视图
        from tokenizer import Vocab
        view = GgufView(path)          # 只读解析头/KV/目录，不加载权重
        vocab = Vocab.from_view(view)
        ids = vocab.encode("你好")      # 分词
        text = vocab.decode(ids)        # 反分词
        view.close()
    """

    def __init__(self, view: GgufView):
        kv = view.kv
        tokens = kv.get("tokenizer.ggml.tokens")
        merges = kv.get("tokenizer.ggml.merges")
        if not isinstance(tokens, list) or not tokens:
            raise TokenizerDataError(
                f"{view.path.name}: 缺 tokenizer.ggml.tokens 或为空，无法装载词表"
            )
        if not isinstance(merges, list):
            raise TokenizerDataError(
                f"{view.path.name}: 缺 tokenizer.ggml.merges，无法装载 BPE 合并规则"
            )
        model = kv.get("tokenizer.ggml.model")
        if model != _GPT2_MODEL_NAME:
            raise TokenizerDataError(
                f"{view.path.name}: 分词模型 {model!r} 本层只实现 {_GPT2_MODEL_NAME!r} "
                "字节级 BPE，其它类型如实报不支持（不静默近似）"
            )
        self._view = view
        self.model_name: str = model
        self.bpe: ByteLevelBPE = ByteLevelBPE(tokens, merges, source=view.path.name)

        # 特殊符号：全部按 KV 读，缺失则 None / False。
        self.special: SpecialTokens = SpecialTokens(
            bos=_as_optional_int(kv.get("tokenizer.ggml.bos_token_id")),
            eos=_as_optional_int(kv.get("tokenizer.ggml.eos_token_id")),
            unk=_as_optional_int(kv.get("tokenizer.ggml.unk_token_id")),
            add_bos=bool(kv.get("tokenizer.ggml.add_bos_token", False)),
            add_eos=bool(kv.get("tokenizer.ggml.add_eos_token", False)),
        )

        self._chat_template = kv.get("tokenizer.chat_template")
        # 预建 id->token 反查，供特殊符号 token 文本等使用。
        self._id_to_token = self.bpe.tokens

    # -- 构造 --------------------------------------------------------------
    @classmethod
    def from_view(cls, view: GgufView) -> "Vocab":
        """从一个已打开的 ``GgufView`` 装载词表。"""
        return cls(view)

    # -- 分词 / 反分词 -----------------------------------------------------
    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """分词：文本 -> token id 列表。

        入参 ``text`` 为待分词文本；``add_bos`` / ``add_eos`` 为 True 且 KV 已声明
        对应 special 时，才在首尾补该 id（KV 未声明则该端不补，不报错、不伪造）。
        默认不自动补任何 special，忠实反映 ``tokenizer.ggml.add_*_token`` 由调用方
        决定。空串返回空列表。

        副作用：无（纯读 vocab/merges）。失败方式：预分词片段合并后仍不在词表
        抛 ``KeyError`` 带出该片段；词表本身重复/merges 非法在构造 ``Vocab`` 时
        即抛 ``TokenizerDataError``（见 ``ByteLevelBPE``）。
        """
        ids = self.bpe.encode(text)
        if add_bos and self.special.bos is not None:
            ids = [self.special.bos] + ids
        if add_eos and self.special.eos is not None:
            ids = ids + [self.special.eos]
        return ids

    def decode(self, ids) -> str:
        """反分词：token id 列表 -> 文本（还原 UTF-8）。id 越界抛 ``IndexError``。"""
        return self.bpe.decode_ids(ids)

    def token_text(self, token_id: int) -> str:
        """取某个 token 的字符串形式（不做反分词，仅返回词表原项）。"""
        return self._id_to_token[int(token_id)]

    # -- 对话模板 ---------------------------------------------------------
    @property
    def chat_template(self) -> str:
        """对话模板原文（``tokenizer.chat_template`` KV）。

        D03 口径：缺失即抛 ``ChatTemplateError``，不套用默认模板。本卡只忠实
        暴露原文，**不**做 Jinja 渲染（渲染留待后续卡，见模块说明）。
        """
        if not isinstance(self._chat_template, str) or not self._chat_template:
            raise ChatTemplateError(
                f"{self._view.path.name}: 缺 tokenizer.chat_template KV，"
                "本层不套用默认模板（Jinja 渲染留待后续卡）"
            )
        return self._chat_template

    def has_chat_template(self) -> bool:
        """是否存在可用的对话模板 KV（不抛错）。"""
        return isinstance(self._chat_template, str) and bool(self._chat_template)


def _as_optional_int(v) -> Optional[int]:
    """把 KV 值规整为 int 或 None（bool 不算 int id）。"""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    return None
