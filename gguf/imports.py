"""D07a — Python 参照链的 inspect 入口（``python -m gguf.imports <模型路径>``）。

只做一件事：读入一个模型（单文件或分片目录），按
**view → spec → lookup → tokenizer** 四步走完 D 模块的导入链，向 stdout
输出一份 JSON 结构报告；任一步失败则输出一份 JSON 错误对象并以非零码退出。

输入单位与选片规则（写死，不猜）：

- 恰好一个参数：单个 ``.gguf`` 文件，或含分片的目录。多参数即用法错误。
- **目录选片规则**：目录里存在形如 ``<stem>-00001-of-<NNNNN>.gguf`` 的分片组
  时，取**同一 stem**、声明分片数一致的全部分片（文件名按 1 起编号，缺任何
  一片即报错，不猜；多出一个同名形态的编号也报错）；有多组分片组时报歧义。
  没有分片组时：目录里只有一个 ``.gguf`` 就用它；一个都没有、或多个候选时
  报错并列出候选文件名，要求显式给文件。有分片组时选组，同目录其它 ``.gguf``
  文件不参与解析，只以 ``ignored_in_directory`` 列在报告里。
- 退出码沿用 ``src/exit_codes.h``：0 正常；2 用法错误（没给路径、路径不存在、
  多余参数，以及输入选片类问题）；3 模型被拒（view 解析 / spec 拒绝 /
  lookup / tokenizer 失败）。

成功报告（stdout 一份 JSON，退出码 0）顶层键：``ok``、``model``（label、
architecture、shards 每片文件名与字节数、tensor_count、layer_count、
type_counts、ignored_in_directory：目录输入里没被选中的 .gguf 文件名，
按名排序，单文件输入为空列表）、``spec``（required_total、bound、unbound、
layer_kinds、decoder_types）、``tensors``（每个已绑定张量一条，按名字排序
全部列出）、``tokenizer``（vocab_size、BOS/EOS 等特殊符号 id（没有的键不
写）、has_chat_template、固定短串 encode→decode 往返是否一致）、``lookup``
（token_embd 首末行前 3 个值；PLE 表存在时同样给出，没有就不写该键）。
KV 里的长字符串（聊天模板全文等）不写进报告。

失败报告（stdout 一份 JSON，退出码非零）：
``{"ok": false, "error": {"task": "D07", "stage": ..., "code": ..., "object": ...,
"retryable": false, "message": ...}}``。``stage`` ∈ input|view|spec|lookup|
tokenizer；``code`` 为稳定的机器可读码，失败路径清单：

- input（退出 2）：``MISSING_ARGUMENT``、``EXTRA_ARGUMENTS``、
  ``PATH_NOT_FOUND``、``NOT_A_FILE_OR_DIRECTORY``（存在但既非普通文件也非
  目录）、目录列不出时取 errno 名（``EACCES``/``EPERM``/``ENOTDIR``…，取
  不到则 ``OS_ERROR``）、``NOT_A_REGULAR_FILE``（``.gguf`` 后缀但非普通
  文件）、``NO_GGUF_IN_DIRECTORY``、``AMBIGUOUS_GGUF_CANDIDATES``、
  ``SHARD_GROUP_INCOMPLETE``。
- view（退出 3）：解析类错误按错误类名转大写下划线码，如
  ``GgufFormatError`` → ``GGUF_FORMAT``、``GgufTruncatedError`` →
  ``GGUF_TRUNCATED``。
- spec（退出 3）：``UNSUPPORTED_ARCHITECTURE``、``MTP_SIDECAR_NOT_A_MODEL``
  （只有 nextn 层或普通层全在 nextn 层里）、``NEXTN_IN_MAIN_MODEL``（主
  模型文件带 nextn 预测层张量）、``UNKNOWN_REQUIRED_TYPE``（必需张量用了
  本链无解码器的类型，F32 豁免），以及 spec 绑定错误按类名转码
  （``SPEC_MISSING_TENSOR``、``SPEC_SHAPE``、``SPEC_EXTRA_TENSOR``…）。
- lookup / tokenizer（退出 3）：按错误类名转码。

错误对象不带原始私有文本（KV 长串、张量数据），``message`` 只含定位所需
的简短描述；目录列不出的 ``message`` 直接带系统 ``strerror``。

失败方式：错误一律经 ``InspectError``（或直接异常映射）转成 JSON 错误对象；
未预期异常也按所在 stage 转码输出，不裸退。副作用：无——只读模型文件，
不写任何路径、不联网、不改视图状态。
"""
from __future__ import annotations

import errno
import json
import pkgutil
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gguf.types as _types_pkg
from gguf.lookup.embd import lookup_token_embedding
from gguf.lookup.ple import lookup_ple_embedding
from gguf.spec import (
    SUPPORTED_ARCHITECTURES,
    SpecArchitectureError,
    build_model_spec,
)
from gguf.view import ShardedGgufView, TensorEntry, build_sharded_view
from tokenizer.errors import TokenizerError
from tokenizer.vocab import Vocab

# 退出码（对照 src/exit_codes.h：kExitOk=0、kExitInvalidUsage=2、
# kExitRuntimeError=3；本卡语义：3 = 模型被拒）。
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_MODEL_REJECTED = 3

# 本链当前支持的架构集合见 gguf.spec.SUPPORTED_ARCHITECTURES（单一事实源，
# spec 层选择器同表）；不在名单里的架构一律拒绝（不猜字段硬绑）。

# 固定短串：encode → decode 往返探针（往返不一致只写报告，不让入口失败）。
ROUNDTRIP_TEXT = "ok"

# 本链 CPU 解码器的类型名集合：gguf/types/ 里每个模块对应一种类型
# （q8_0 / q4_k / q4_1 / iq4_nl / bf16，随类型卡增补）。F32 无需解码器。
_DECODER_MODULE_NAMES = frozenset(
    m.name for m in pkgutil.iter_modules(_types_pkg.__path__)
)

# 目录里的分片文件名形态：<stem>-<五位序号>-of-<五位总数>.gguf（序号 1 起）。
_SHARD_NAME_RE = re.compile(r"^(?P<stem>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")

_TOKEN_EMBD_NAME = "token_embd.weight"
_PLE_NAME = "per_layer_token_embd.weight"


class InspectError(Exception):
    """inspect 的结构化错误：直接对应输出里的 JSON 错误对象字段。

    ``stage`` ∈ input|view|spec|lookup|tokenizer；``code`` 为稳定机器可读码；
    ``object`` 为文件名或张量名；``exit_code`` 按段决定（input → 2，其余 → 3）。
    """

    def __init__(self, stage: str, code: str, obj: str, message: str,
                 exit_code: int = EXIT_MODEL_REJECTED):
        super().__init__(message)
        self.stage = stage
        self.code = code
        self.object = obj
        self.exit_code = exit_code


def _code_from_exception(exc: BaseException) -> str:
    """错误类名 → 大写下划线码：``GgufTruncatedError`` → ``GGUF_TRUNCATED``。"""
    name = type(exc).__name__
    if name.endswith("Error"):
        name = name[: -len("Error")]
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).upper()


def _has_decoder(type_name: str) -> bool:
    """该 GGML 类型在本链是否有 CPU 解码器（gguf/types/ 有对应模块）。

    F32 按契约视为无需解码器，本函数对它固定返回 False；调用方在
    「未实现解码器即拒绝」的判断里显式豁免 F32，在 decoder_types 汇总里
    用本函数过滤（F32 因此不出现在 decoder_types 里）。
    """
    if type_name == "F32":
        return False
    return type_name.lower() in _DECODER_MODULE_NAMES


# ---------------------------------------------------------------------------
# 输入解析（stage=input；失败退出码 2）
# ---------------------------------------------------------------------------


def _resolve_input(argv: Sequence[str]) -> Tuple[List[Path], str, List[str]]:
    """把命令行参数解析成模型文件列表、label 与未选中文件名（选片规则见模块 docstring）。"""
    if not argv:
        raise InspectError(
            "input", "MISSING_ARGUMENT", "",
            "用法：python -m gguf.imports <模型路径>（未给路径）", EXIT_USAGE)
    if len(argv) > 1:
        raise InspectError(
            "input", "EXTRA_ARGUMENTS", argv[1],
            f"多余参数：只接受一个模型路径，实际给了 {len(argv)} 个", EXIT_USAGE)
    raw = Path(argv[0])
    if not raw.exists():
        raise InspectError(
            "input", "PATH_NOT_FOUND", argv[0],
            f"路径不存在：{raw}", EXIT_USAGE)
    if raw.is_file():
        return [raw], raw.stem, []
    if not raw.is_dir():
        raise InspectError(
            "input", "NOT_A_FILE_OR_DIRECTORY", argv[0],
            f"路径既不是普通文件也不是目录：{raw}", EXIT_USAGE)
    return _resolve_directory(raw)


def _resolve_directory(directory: Path) -> Tuple[List[Path], str, List[str]]:
    """目录选片：分片组优先（缺片即报错），否则恰一个 .gguf，否则报歧义。

    目录列不出来（权限等 OSError）→ 取 errno 对应的错误码；名字以 .gguf
    结尾但不是普通文件的条目（子目录等）→ NOT_A_REGULAR_FILE，不静默过滤。
    """
    try:
        listing = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        code = errno.errorcode.get(exc.errno, "OS_ERROR") if exc.errno else "OS_ERROR"
        raise InspectError(
            "input", code, directory.name, str(exc), EXIT_USAGE) from exc
    ggufs = [p for p in listing if p.suffix == ".gguf"]
    non_regular = [p.name for p in ggufs if not p.is_file()]
    if non_regular:
        raise InspectError(
            "input", "NOT_A_REGULAR_FILE", non_regular[0],
            f"目录里 .gguf 后缀的条目不是普通文件：{non_regular}", EXIT_USAGE)
    files = ggufs
    groups: Dict[str, List[Tuple[int, int, Path]]] = {}
    for p in files:
        m = _SHARD_NAME_RE.match(p.name)
        if m:
            groups.setdefault(m.group("stem"), []).append(
                (int(m.group("no")), int(m.group("count")), p))
    ignored: List[str] = []
    if groups:
        if len(groups) > 1:
            raise InspectError(
                "input", "AMBIGUOUS_GGUF_CANDIDATES", directory.name,
                f"目录里有多个分片组候选 {sorted(groups)}，请显式给文件", EXIT_USAGE)
        stem, members = next(iter(groups.items()))
        counts = {count for _, count, _ in members}
        if len(counts) != 1:
            raise InspectError(
                "input", "SHARD_GROUP_INCOMPLETE", f"{stem}-*-of-*.gguf",
                f"分片组 {stem} 各片声明的分片总数不一致：{sorted(counts)}", EXIT_USAGE)
        count = counts.pop()
        expected = [f"{stem}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
        have = {p.name for _, _, p in members}
        missing = [name for name in expected if name not in have]
        extra = sorted(have - set(expected))
        if missing or extra:
            raise InspectError(
                "input", "SHARD_GROUP_INCOMPLETE", f"{stem}-*-of-{count:05d}.gguf",
                f"分片组 {stem} 缺片即报错不猜：缺 {missing}，多出 {extra}", EXIT_USAGE)
        selected = [directory / name for name in expected]
        ignored = sorted(p.name for p in files if p.name not in set(expected))
        return selected, stem, ignored
    if len(files) == 1:
        return [files[0]], files[0].stem, []
    if not files:
        raise InspectError(
            "input", "NO_GGUF_IN_DIRECTORY", directory.name,
            f"目录里没有 .gguf 文件：{directory.name}", EXIT_USAGE)
    raise InspectError(
        "input", "AMBIGUOUS_GGUF_CANDIDATES", directory.name,
        f"目录里有多个 .gguf 候选 {[p.name for p in files]}，请显式给文件", EXIT_USAGE)


# ---------------------------------------------------------------------------
# 四步链（view → spec → lookup → tokenizer；失败退出码 3）
# ---------------------------------------------------------------------------


def _open_view(files: List[Path], label: str) -> ShardedGgufView:
    """step 1（view）：建分片合并只读视图。解析类错误 → stage=view。"""
    try:
        return build_sharded_view([str(f) for f in files], label=label)
    except InspectError:
        raise
    except Exception as exc:
        raise InspectError(
            "view", _code_from_exception(exc), files[0].name, str(exc))


def _build_spec(view: ShardedGgufView):
    """step 2（spec）：按架构选 spec 并绑定张量。

    - 支持架构见 ``gguf.spec.SUPPORTED_ARCHITECTURES``（qwen4exp 主模型 /
      qwen3 稠密主模型），选择逻辑在 ``build_model_spec``；不在名单里的
      架构一律拒绝（不猜字段硬绑），错误码与 stage 不变。
    - nextn（MTP sidecar）判定只对 qwen4exp（qwen3 没有 nextn 层约定）：
      按 ``blk.<n>.nextn.*`` 张量所在层号与其它 ``blk.<n>.*`` 层号比较——
      存在 nextn 层且普通层号都在 nextn 层号集合里（含只有 nextn 的文件）
      → MTP sidecar 拒绝；存在 nextn 层且还有 nextn 之外的普通层 →
      主模型文件带 nextn 预测层，拒绝（NEXTN_IN_MAIN_MODEL）。
    - ``<架构>.block_count`` KV（如 ``qwen4exp.block_count`` /
      ``qwen3.block_count``）存在且为整数时作为期望层数传给
      ``build_model_spec``。
    - 绑定到的必需张量里出现本链没有解码器的类型（gguf/types 无对应模块，
      F32 除外）→ 拒绝；object 给按名排序后的第一处张量名。
    """
    v0 = view.views[0]
    arch = v0.kv_get("general.architecture")
    if arch not in SUPPORTED_ARCHITECTURES:
        raise InspectError(
            "spec", "UNSUPPORTED_ARCHITECTURE", view.views[0].path.name,
            f"架构 {arch!r} 不支持，本链支持 {sorted(SUPPORTED_ARCHITECTURES)}")
    if arch == "qwen4exp":
        # nextn 判定只对 qwen4exp：qwen3 没有 nextn 层约定。
        nextn_layers: set = set()
        normal_layers: set = set()
        nextn_names: List[str] = []
        for t in view.tensors:
            if not t.name.startswith("blk."):
                continue
            head, _, tail = t.name[4:].partition(".")
            if not head.isdigit():
                continue
            if tail.startswith("nextn."):
                nextn_layers.add(int(head))
                nextn_names.append(t.name)
            else:
                normal_layers.add(int(head))
        if nextn_layers:
            if normal_layers - nextn_layers:
                raise InspectError(
                    "spec", "NEXTN_IN_MAIN_MODEL", sorted(nextn_names)[0],
                    "主模型文件里带 nextn 预测层张量，本链不支持：nextn 层号 "
                    f"{sorted(nextn_layers)}，普通层号 {sorted(normal_layers)}")
            raise InspectError(
                "spec", "MTP_SIDECAR_NOT_A_MODEL", sorted(nextn_names)[0],
                "文件只有 MTP 预测层（blk.<n>.nextn.* 张量都在这些层里），不是主模型")
    block_count = v0.kv_get(f"{arch}.block_count")
    kwargs: Dict[str, object] = {}
    if isinstance(block_count, int) and not isinstance(block_count, bool):
        kwargs["expect_layer_count"] = int(block_count)
    try:
        spec = build_model_spec(view, label=view.label, **kwargs)
    except InspectError:
        raise
    except SpecArchitectureError as exc:
        # 防御分支：入口架构闸与 build_model_spec 用同一张支持列表，正常
        # 走不到这里（闸先拒）。万一 spec 内部名单收窄抛出，也落成文档化
        # 的 UNSUPPORTED_ARCHITECTURE（stage/code/object 与架构闸一致），
        # 不落进通用转码的 SPEC_ARCHITECTURE。
        raise InspectError(
            "spec", "UNSUPPORTED_ARCHITECTURE", view.views[0].path.name,
            str(exc)) from exc
    except Exception as exc:
        obj = getattr(exc, "tensor_name", None) or view.label
        raise InspectError("spec", _code_from_exception(exc), obj, str(exc))
    for name in sorted(spec.bindings):
        entry = spec.bindings[name]
        if entry.type != "F32" and not _has_decoder(entry.type):
            raise InspectError(
                "spec", "UNKNOWN_REQUIRED_TYPE", name,
                f"必需张量 {name} 的类型 {entry.type} 在本链没有解码器"
                f"（gguf/types 无对应模块），拒绝")
    return spec


def _holder_view(view: ShardedGgufView, tensor_name: str):
    """按 D05 约定找持有该表的分片：逐分片试 ``view.tensor(name)``。"""
    for v in view.views:
        try:
            v.tensor(tensor_name)
        except KeyError:
            continue
        return v
    raise InspectError(
        "lookup", "GGUF_LOOKUP", tensor_name,
        f"所有分片都没有张量 {tensor_name!r}，无法按行取数")


def _first_last_rows(view: ShardedGgufView, tensor_name: str, fn) -> Dict[str, List[float]]:
    """一张表的首行与末行各自前 3 个值（走 D05 取数接口，不整表展开）。"""
    holder = _holder_view(view, tensor_name)
    entry = holder.tensor(tensor_name)
    if len(entry.dims) < 2 or int(entry.dims[1]) <= 0:
        raise InspectError(
            "lookup", "GGUF_LOOKUP", tensor_name,
            f"张量 {tensor_name} 的维度 {entry.dims} 非法，无法按行取数")
    n_rows = int(entry.dims[1])
    return {
        "first_row": fn(holder, 0)[:3],
        "last_row": fn(holder, n_rows - 1)[:3],
    }


def _lookup_section(view: ShardedGgufView) -> Dict[str, Dict[str, List[float]]]:
    """step 3（lookup）：token_embd 首末行；PLE 表存在时同样给出。"""
    try:
        section = {_TOKEN_EMBD_NAME.split(".")[0]: _first_last_rows(
            view, _TOKEN_EMBD_NAME, lookup_token_embedding)}
    except InspectError:
        raise
    except Exception as exc:
        raise InspectError("lookup", _code_from_exception(exc), _TOKEN_EMBD_NAME, str(exc))
    if any(t.name == _PLE_NAME for t in view.tensors):
        try:
            section["ple"] = _first_last_rows(view, _PLE_NAME, lookup_ple_embedding)
        except InspectError:
            raise
        except Exception as exc:
            raise InspectError("lookup", _code_from_exception(exc), _PLE_NAME, str(exc))
    return section


def _tokenizer_section(view: ShardedGgufView) -> Dict[str, object]:
    """step 4（tokenizer）：Vocab 载入 + 固定短串往返（分词器 KV 在首片）。"""
    v0 = view.views[0]
    try:
        vocab = Vocab.from_view(v0)
    except InspectError:
        raise
    except Exception as exc:
        raise InspectError(
            "tokenizer", _code_from_exception(exc), v0.path.name, str(exc))
    section: Dict[str, object] = {"vocab_size": len(vocab.bpe.tokens)}
    special = vocab.special
    for key, value in (("bos", special.bos), ("eos", special.eos), ("unk", special.unk)):
        if value is not None:
            section[key] = int(value)
    section["has_chat_template"] = bool(vocab.has_chat_template())
    roundtrip_ok = True
    try:
        roundtrip_ok = vocab.decode(vocab.encode(ROUNDTRIP_TEXT)) == ROUNDTRIP_TEXT
    except Exception:
        roundtrip_ok = False  # 往返不一致只如实写进报告，不让入口失败
    section["roundtrip_ok"] = roundtrip_ok
    return section


# ---------------------------------------------------------------------------
# 汇总报告
# ---------------------------------------------------------------------------


def _inspect_argv(argv: Sequence[str], stage_holder: Optional[List[str]] = None) -> dict:
    """走完导入链并返回 JSON 报告 dict（``argv`` 为命令行参数原样）。

    参数：``argv`` — 恰好一个模型路径（单个 .gguf 文件或含分片的目录，
    选片规则见模块 docstring）；``stage_holder`` — 可选的单元素列表，
    每进入一步前把当前 stage（input/view/spec/lookup/tokenizer）写进
    ``stage_holder[0]``，供 ``main`` 的兜底异常处理取「最近一次进入的
    stage」。返回：模块 docstring 描述的报告 dict（``ok`` 为 True）。

    失败方式：抛 ``InspectError``（带 stage/code/object/exit_code），由
    ``main`` 转成 stdout 的 JSON 错误对象与非零退出码。副作用：无。
    """
    stage = "input"
    if stage_holder is not None:
        stage_holder[0] = stage
    files, label, ignored = _resolve_input(list(argv))
    if stage_holder is not None:
        stage_holder[0] = "view"
    view = _open_view(files, label)
    try:
        if stage_holder is not None:
            stage_holder[0] = "spec"
        spec = _build_spec(view)
        required_total = len(spec.global_slots) + sum(
            len(ls.slots) for ls in spec.layers)
        layer_kinds = dict(sorted(Counter(
            ls.kind.value for ls in spec.layers).items()))
        if stage_holder is not None:
            stage_holder[0] = "lookup"
        lookup_section = _lookup_section(view)
        if stage_holder is not None:
            stage_holder[0] = "tokenizer"
        tokenizer_section = _tokenizer_section(view)
        report = {
            "ok": True,
            "model": {
                "label": view.label,
                "architecture": view.views[0].kv_get("general.architecture"),
                "shards": [
                    {"name": v.path.name, "bytes": int(v.file_size)}
                    for v in view.views
                ],
                "tensor_count": len(view.tensors),
                "layer_count": spec.layer_count,
                "type_counts": dict(sorted(view.type_counts().items())),
                "ignored_in_directory": ignored,
            },
            "spec": {
                "required_total": required_total,
                "bound": spec.bound_count,
                "unbound": list(spec.unbound),
                "layer_kinds": layer_kinds,
                "decoder_types": sorted({
                    t.type for t in spec.bindings.values() if _has_decoder(t.type)
                }),
            },
            "tensors": [
                {
                    "name": entry.name,
                    "dims": [int(d) for d in entry.dims],
                    "type": entry.type,
                    "nbytes": entry.nbytes,
                    "shard": entry.shard,
                    "offset": int(entry.offset),
                }
                for _, entry in sorted(spec.bindings.items())
            ],
            "tokenizer": tokenizer_section,
            "lookup": lookup_section,
        }
        return report
    finally:
        view.close()


def inspect_model(model_path) -> dict:
    """单路径便捷入口：等价于 ``_inspect_argv([str(model_path)])``。

    ``model_path`` 为单个 .gguf 文件或含分片的目录；用法错误（没给路径、
    多余参数）属于 CLI 层，由 ``main`` 经 ``_inspect_argv`` 检查。
    """
    return _inspect_argv([str(model_path)])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _error_report(stage: str, code: str, obj: str, message: str) -> dict:
    """失败时的 JSON 错误对象（不带原始私有文本）。"""
    return {
        "ok": False,
        "error": {
            "task": "D07",
            "stage": stage,
            "code": code,
            "object": obj,
            "retryable": False,
            "message": message,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """入口：``python -m gguf.imports <模型路径>``。

    成功 → stdout 一份 JSON 报告，退出码 0；失败 → stdout 一份 JSON 错误
    对象，退出码 2（input）或 3（模型被拒）。无其它副作用。
    """
    args = list(sys.argv[1:] if argv is None else argv)
    stage_holder = ["input"]  # 最近一次进入的 stage，兜底异常按它归类
    try:
        report = _inspect_argv(args, stage_holder)
        exit_code = EXIT_OK
    except InspectError as exc:
        report = _error_report(exc.stage, exc.code, exc.object, str(exc))
        exit_code = exc.exit_code
    except Exception as exc:  # 未预期异常也按 JSON 错误对象输出，不裸退
        report = _error_report(
            stage_holder[0], _code_from_exception(exc), "", str(exc))
        exit_code = EXIT_MODEL_REJECTED
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
