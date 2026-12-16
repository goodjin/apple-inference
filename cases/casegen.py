"""Deterministic, stdlib-only synthetic corpus generator (card C01).

The generator is deliberately pure: it takes an explicit ``random.Random(seed)``
and never reads the clock, the network, or any global RNG state. This is what
makes the corpus byte-for-byte reproducible across runs and machines (the C01
acceptance requirement that two generations are identical).

Every sample is tagged with:

* ``category``  -- one of the C01 categories (see ``CaseCategory``);
* ``length_tier`` -- ``"short"`` or ``"long"``;
* ``seed``       -- the exact per-sample seed, so any single sample can be
  regenerated in isolation;
* ``text``       -- the public synthetic content;
* ``fingerprint_content`` -- SHA-256 of the UTF-8 text (stable, computed here).

Token IDs are NOT filled in here: tokenization depends on the model tokenizer,
so it is a separate step (``cases.tokenizer``) and is recorded in the manifest.
Keeping content generation free of the tokenizer also lets the reproducibility
test run without llama.cpp installed.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List


def _stable_hash(s: str) -> int:
    """Process-independent stable hash for a string.

    Python's builtin ``hash()`` is salted per process (PYTHONHASHSEED), so it
    cannot be used for reproducible per-sample seeds. We derive a stable int
    from the first 8 hex chars of the string's SHA-256 instead.
    """
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)


class CaseCategory(str, Enum):
    """The categories required by C01."""

    ZH_SHORT = "zh_short"            # 中文短文
    ZH_LONG = "zh_long"              # 中文长文
    CODE = "code"                    # 代码片段
    JSON_STRUCT = "json_struct"      # 结构化 JSON
    MULTITURN = "multiturn"          # 多轮对话 (>=4 轮)
    PREFIX_TAIL = "prefix_tail"      # 重复前缀 + 不同尾部


CATEGORY_ORDER: List[CaseCategory] = [
    CaseCategory.ZH_SHORT,
    CaseCategory.ZH_LONG,
    CaseCategory.CODE,
    CaseCategory.JSON_STRUCT,
    CaseCategory.MULTITURN,
    CaseCategory.PREFIX_TAIL,
]


def category_short_names() -> List[str]:
    """Short stable names for each category (used in test ids and logs)."""
    return [c.value for c in CATEGORY_ORDER]


# ---------------------------------------------------------------------------
# Building blocks. Each returns a single string for the given RNG.
# ---------------------------------------------------------------------------

# A public-domain-ish bank of Chinese topic fragments. Nothing here is private;
# these are generic sentences about everyday subjects so the corpus is fully
# synthetic and shareable.
_ZH_SUBJECTS = [
    "清晨的公园", "老街的咖啡馆", "周末的市场", "午后的图书馆",
    "山间的小路", "海边的灯塔", "城市的黄昏", "雨后的小巷",
    "校园的操场", "夜行的列车", "果园的午后", "雪后的庭院",
    "河边的芦苇", "山顶的云雾", "巷口的面馆", "深秋的银杏道",
    "午夜的急诊室", "清晨的渡口", "废弃的火车站", "夏夜的蝉鸣",
]
_ZH_PREDICATES = [
    "格外安静", "人来人往", "透着温柔的光", "只剩下风声",
    "慢慢苏醒", "藏着许多故事", "显得生机勃勃", "飘着淡淡的花香",
    "记录着日常", "通向远方", "铺满落叶", "映出孩子的笑脸",
    "泛着金色的余晖", "回荡着低沉的钟声", "落满灰尘", "透出暖意",
    "挤满了食客", "回荡着孩子的笑声", "显得格外清冷", "悄悄换上了新装",
]
_ZH_CLOSERS = [
    "一切都恰到好处。",
    "时间在这里慢了下来。",
    "人们轻声交谈，不忍打破这份宁静。",
    "日子就这样一天天流过。",
    "远处的钟声敲了三下。",
    "风轻轻翻动着路边的树叶。",
    "灯一盏盏亮了起来。",
    "故事还没有讲完。",
    "谁也没有急着离开。",
    "空气里有一种久违的松弛。",
    "仿佛整个世界都屏住了呼吸。",
    "连影子都被拉得很长很长。",
]

# Code snippet templates. Plain, generic, self-contained -- no real secrets.
_CODE_TEMPLATES = [
    (
        "def add(a, b):\n"
        "    # return the sum of two numbers\n"
        "    return a + b\n"
    ),
    (
        "class Counter:\n"
        "    def __init__(self):\n"
        "        self.count = 0\n"
        "    def increment(self):\n"
        "        self.count += 1\n"
        "        return self.count\n"
    ),
    (
        "for i in range({n}):\n"
        "    total += i * i\n"
        "print(total)\n"
    ),
    (
        "import math\n"
        "values = [1, 4, 9, 16]\n"
        "roots = [math.sqrt(v) for v in values]\n"
    ),
    (
        "def is_even(n):\n"
        "    return n % 2 == 0\n"
    ),
]

# JSON building blocks. Generic key/value pools for structured documents.
_JSON_KEYS = ["id", "name", "score", "active", "tags", "meta", "created", "note"]
_JSON_NAMES = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "theta"]
_JSON_TAGS = ["red", "green", "blue", "fast", "slow", "warm", "cool"]


def _zh_sentence(rng: random.Random) -> str:
    subject = rng.choice(_ZH_SUBJECTS)
    predicate = rng.choice(_ZH_PREDICATES)
    return f"{subject}{predicate}"


def _zh_sentences_unique(rng: random.Random, n: int) -> list:
    """Pick ``n`` (subject, predicate) pairs without repeating a subject, so
    consecutive sentences read differently and tokenize distinctly."""
    subjects = rng.sample(_ZH_SUBJECTS, k=min(n, len(_ZH_SUBJECTS)))
    preds = [rng.choice(_ZH_PREDICATES) for _ in subjects]
    out = []
    for s, p in zip(subjects, preds):
        out.append(f"{s}{p}")
    # If more sentences than unique subjects were requested, top up with fresh
    # random ones (still deterministic).
    while len(out) < n:
        out.append(_zh_sentence(rng))
    return out


def _gen_zh_short(rng: random.Random) -> str:
    n_sent = rng.randint(1, 2)
    parts = _zh_sentences_unique(rng, n_sent)
    parts.append(rng.choice(_ZH_CLOSERS))
    return "".join(parts)


def _gen_zh_long(rng: random.Random) -> str:
    n_sent = rng.randint(6, 10)
    parts = _zh_sentences_unique(rng, n_sent)
    parts.append(rng.choice(_ZH_CLOSERS))
    return "".join(parts)


def _gen_code(rng: random.Random) -> str:
    template = rng.choice(_CODE_TEMPLATES)
    if "{n}" in template:
        return template.format(n=rng.randint(3, 20))
    return template


def _gen_json(rng: random.Random) -> str:
    n_fields = rng.randint(2, 6)
    keys = rng.sample(_JSON_KEYS, k=min(n_fields, len(_JSON_KEYS)))
    obj = {}
    for k in keys:
        if k == "id":
            obj[k] = rng.randint(1, 10000)
        elif k == "name":
            obj[k] = rng.choice(_JSON_NAMES)
        elif k == "score":
            obj[k] = round(rng.uniform(0, 100), 2)
        elif k == "active":
            obj[k] = rng.random() < 0.5
        elif k == "tags":
            obj[k] = rng.sample(_JSON_TAGS, k=rng.randint(1, 3))
        elif k == "meta":
            obj[k] = {"version": rng.randint(1, 5), "stable": rng.random() < 0.7}
        elif k == "created":
            obj[k] = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
        elif k == "note":
            obj[k] = rng.choice(_ZH_CLOSERS)
    # Compact, deterministic key order (insertion order is deterministic in py3.7+).
    return "{" + ", ".join(f'"{k}": {_json_value(v)}' for k, v in obj.items()) + "}"


def _json_value(v) -> str:
    if isinstance(v, str):
        return '"' + v + '"'
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "[" + ", ".join(_json_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f'"{k}": {_json_value(x)}' for k, x in v.items()) + "}"
    return str(v)


_MT_USER_TOPICS = [
    "今天天气怎么样？",
    "帮我推荐一本书。",
    "解释一下什么是对照实验。",
    "周末有什么好的去处？",
    "简单说说水的循环。",
    "怎样在家做简单的烘焙？",
    "介绍三种常见的数据库索引。",
    "为什么天空是蓝色的？",
    "如何规划一次家庭旅行？",
    "谈谈你对远程办公的看法。",
    "怎样煮出一杯好咖啡？",
    "解释什么是边际效应。",
]
_MT_ASSISTANT_LINES = [
    "这是个不错的问题，我来简单说说。",
    "好的，以下是我的建议，供你参考。",
    "我们可以一步步来看这个思路。",
    "希望这些对你有帮助。",
    "如果需要更详细的内容，我可以再展开。",
    "大致情况是这样的，先抓主要矛盾。",
    "这一点值得展开讲讲，请听我细说。",
    "结论先行，然后再补充几点理由。",
    "我分三步来解释，便于你理解。",
    "这个问题可以从几个角度切入。",
    "简单来说就是如此，细节可以再聊。",
    "关键在于抓住本质，不被表象迷惑。",
]


def _gen_multiturn(rng: random.Random, tier: str = "short") -> str:
    """A multi-turn dialogue rendered as USER/ASSISTANT lines.

    The category contract requires >= 4 turns. A "turn" here is one speaking
    turn, so the short tier emits exactly 4 turns (2 user+assistant exchanges)
    and the long tier emits 6 turns (3 exchanges). We assert the >=4 invariant
    so it cannot silently regress.

    Each sample draws its own user topics and assistant lines via ``sample``
    (without replacement where possible), so two different seeds produce
    token-distinct dialogues -- this is what makes the per-sample token
    fingerprint unique across the category.
    """
    n_exchanges = 3 if tier == "long" else 2
    n_turns = n_exchanges * 2
    n_user = n_exchanges
    n_assist = n_exchanges
    user_topics = rng.sample(_MT_USER_TOPICS, k=min(n_user, len(_MT_USER_TOPICS)))
    assistant_lines = rng.sample(
        _MT_ASSISTANT_LINES, k=min(n_assist, len(_MT_ASSISTANT_LINES))
    )
    lines = []
    for i in range(n_turns):
        if i % 2 == 0:
            topic = user_topics[(i // 2) % len(user_topics)]
            lines.append(f"USER: {topic}")
        else:
            line = assistant_lines[(i // 2) % len(assistant_lines)]
            lines.append(f"ASSISTANT: {line}")
    assert n_turns >= 4, f"multiturn must have >=4 turns, got {n_turns}"
    return "\n".join(lines)


# The shared prefix is long enough to exceed a merge window so that the
# shared-prefix token structure is meaningful for downstream cards.
_PREFIX = (
    "系统架构评审记录：本次评审围绕推理引擎的输入处理流水线展开，"
    "重点讨论测试输入集的构造原则、指纹稳定性、token 覆盖范围以及与下游"
    "指标卡的接口约定。评审成员一致确认，所有测试语料必须公开可合成，"
    "不得包含任何私有提示、真实凭据或用户敏感数据；语料应当按类别分层，"
    "覆盖中英文、代码、结构化数据、多轮对话与重复前缀等场景；每个样例都"
    "要能通过固定随机种子逐字节复现生成结果，并记录内容与 token 序列的稳定"
    "指纹，以便下游在固定输入上重复计算结果。评审还要求，重复前缀类样例用于"
    "考察共享前缀的分摊与缓存行为，不同尾部类样例用于隔离尾部长度的影响。"
    "在此共识之上，以下为具体样例正文：\n\n"
)
_TAILS = [
    "第一条尾部：请说明短输入下的首字延迟口径。",
    "第二条尾部：请说明长输入下的吞吐与间隔分位数口径。",
    "第三条尾部：请说明取消与超时事件的时间定义。",
    "第四条尾部：请说明前缀命中如何不计入新算输入。",
    "第五条尾部：请说明采样分布检验所需样本量与置信区间。",
]


def _gen_prefix_tail(rng: random.Random, tier: str = "short", k: int = 0) -> str:
    """Shared prefix + a distinct tail, so token sequences differ within a tier.

    The prefix is identical across all samples (the whole point: exercise shared
    prefix handling); the tail is drawn per-sample. The tail *index* is derived
    from the sample's ordinal ``k`` (not from ``randrange``) so that within a
    (category, tier) group the ``per_category_count`` samples always get
    distinct tails -> distinct token sequences, deterministically and without
    collision. The long tier uses a longer tail than the short tier.
    """
    n = len(_TAILS)
    if tier == "long":
        idx = k % n
        extra = _ZH_CLOSERS[k % len(_ZH_CLOSERS)]
        return _PREFIX + _TAILS[idx] + "\n补充说明：" + extra
    idx = k % n
    return _PREFIX + _TAILS[idx]


_GENERATORS: dict[CaseCategory, Callable[[random.Random], str]] = {
    CaseCategory.ZH_SHORT: _gen_zh_short,
    CaseCategory.ZH_LONG: _gen_zh_long,
    CaseCategory.CODE: _gen_code,
    CaseCategory.JSON_STRUCT: _gen_json,
    CaseCategory.MULTITURN: _gen_multiturn,
    CaseCategory.PREFIX_TAIL: _gen_prefix_tail,
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class SampleCase:
    """One generated sample (content + tokenization fields filled later)."""

    case_id: str
    category: str
    length_tier: str
    seed: int
    text: str
    n_chars: int
    fingerprint_content: str
    # Filled by the tokenizer step; empty when --no-tokens is used.
    token_ids: List[int] = field(default_factory=list)
    n_tokens: int = 0
    fingerprint_tokens: str = ""

    def to_json_obj(self) -> dict:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "length_tier": self.length_tier,
            "seed": self.seed,
            "text": self.text,
            "n_chars": self.n_chars,
            "fingerprint_content": self.fingerprint_content,
            "token_ids": list(self.token_ids),
            "n_tokens": self.n_tokens,
            "fingerprint_tokens": self.fingerprint_tokens,
        }


@dataclass
class BuildConfig:
    """Knobs for corpus construction. Fixed defaults keep builds reproducible."""

    master_seed: int = 20261216
    per_category_count: int = 4          # samples per (category, tier)
    tiers: tuple[str, ...] = ("short", "long")


def build_corpus(config: BuildConfig | None = None) -> List[SampleCase]:
    """Build the full corpus deterministically.

    For each category and each length tier we emit ``per_category_count``
    samples. Long-tier prose (zh) is extended with extra sentences so it is
    measurably longer than the short tier; other categories get a small
    padding tail for the long tier to keep the two tiers distinguishable.
    """
    cfg = config or BuildConfig()
    cases: List[SampleCase] = []
    idx = 0
    for category in CATEGORY_ORDER:
        gen = _GENERATORS[category]
        for tier in cfg.tiers:
            for k in range(cfg.per_category_count):
                # Per-sample seed derived from master seed + category + tier + k.
                # Deterministic and independent of iteration order; uses a
                # process-independent stable hash so seeds are identical across
                # runs regardless of PYTHONHASHSEED.
                seed = (
                    (cfg.master_seed * 1_000_003)
                    ^ (_stable_hash(category.value) & 0xFFFFFFFF)
                    ^ (0 if tier == "short" else 1)
                    ^ ((k + 1) * 2654435761)
                ) & 0xFFFFFFFF
                rng = random.Random(seed)
                if category is CaseCategory.MULTITURN:
                    text = _gen_multiturn(rng, tier=tier)
                elif category is CaseCategory.PREFIX_TAIL:
                    text = _gen_prefix_tail(rng, tier=tier, k=k)
                else:
                    text = gen(rng)
                    if tier == "long":
                        text = _extend_for_long(category, text, rng)
                idx += 1
                case_id = f"C01-{category.value}-{tier}-{k+1:02d}"
                cases.append(
                    SampleCase(
                        case_id=case_id,
                        category=category.value,
                        length_tier=tier,
                        seed=seed,
                        text=text,
                        n_chars=len(text),
                        fingerprint_content=_sha256_text(text),
                    )
                )
    return cases


def _extend_for_long(category: CaseCategory, text: str, rng: random.Random) -> str:
    if category in (CaseCategory.ZH_SHORT, CaseCategory.ZH_LONG):
        extra = rng.randint(4, 8)
        pad = "".join(_zh_sentence(rng) for _ in range(extra))
        return text + pad
    if category == CaseCategory.MULTITURN:
        extra_turns = rng.randint(2, 4)
        more = []
        for i in range(extra_turns):
            more.append(f"USER: 追问第{i+1}个问题")
            more.append("ASSISTANT: 补充说明，希望能解答你的疑问。")
        return text + "\n" + "\n".join(more)
    if category == CaseCategory.PREFIX_TAIL:
        # Add another tail variant so the long tier is a distinct longer text.
        return text + "\n" + rng.choice(_TAILS)
    # CODE / JSON: append benign extra content to lengthen.
    if category == CaseCategory.CODE:
        return text + f"\n# note: generated sample, extra line {rng.randint(1,99)}\n"
    if category == CaseCategory.JSON_STRUCT:
        return text[:-1] + f', "extra_{rng.randint(1,99)}": {rng.randint(1,999)}}}'
    return text
