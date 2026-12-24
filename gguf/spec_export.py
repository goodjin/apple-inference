"""F-pre.spec.export.01 — spec.json 导出器（``python -m gguf.spec_export <模型路径> [--out <spec.json>]``）。

做一件事：把一个 GGUF 模型（单文件或分片目录）导成一份 **spec.json**，
供 F 阶段 C++ 编译层（``compiler/``，F01/F03）读取。字段清单见
``docs/engine/design/F-engine.md`` §1.2（v2.1 冻结版）。

设计要点：

- **只读**：只解析模型头 KV 与张量目录（复用 ``gguf.view``），另外对每个
  分片文件整体算一次 SHA-256（compile 指纹用）。不读张量数据块、不解码
  权重、不联网。
- **复用既有能力**：模型选片规则（单文件 / 分片目录）与错误码沿用
  ``gguf.imports``（D07a 已验收），本模块只在其上加「头部 KV 导出 +
  分片 SHA-256」；``gguf.spec.SUPPORTED_ARCHITECTURES`` 是架构白名单的
  单一事实源，本模块不另立名单。
- **不扩 ``ModelSpec``**：``gguf.spec.ModelSpec``（六字段）装不下 compile
  需要的 eos / eps / context_length / rope.freq_base / 分片 SHA-256，
  spec.json 是独立导出格式。

用法：

    python -m gguf.spec_export <模型路径> [--out <spec.json>]

- ``--out`` 与 ``--spec-out`` 等价（同一参数的两个名字）；都不给时把
  spec.json 本身打到 stdout（**stdout 只有这份 JSON，可直接管道给解析器**），
  同时在 **stderr** 另打一行提示「spec.json 体积较大，建议用 --out <路径>
  写文件」——提示走 stderr，不污染 stdout。给了 ``--out`` 时 stdout 打印一份
  摘要 JSON（``ok``/``spec_out``/``model_label``/``architecture``/
  ``tensor_count``/``shard_count``）。
- 同一输入重复导出，两份 spec.json **逐字节相同**（字段顺序固定、张量按名
  排序、JSON 缩进与行尾固定）。

失败方式与退出码（对齐 ``src/exit_codes.h`` 的既有语义，与
``gguf.imports`` 的用法错误/模型被拒划分一致）：

- 0 —— 成功。
- 2 —— 用法错误（没给路径、路径不存在、多余参数、未知选项）。
- 3 —— 模型被拒（GGUF 解析失败、架构不在白名单、必需 KV 缺失或非法）。
- 4 —— IO 失败（读分片算 SHA-256 失败、写 spec.json 失败）。

失败时 stdout 打印一份 JSON 错误对象
``{"ok": false, "error": {"task": "F-pre.spec.export", "stage": ..., "code": ...,
"object": ..., "retryable": false, "message": ...}}``，``stage`` ∈
input|view|spec|io。副作用：只有 ``--out`` 指定的路径被写（先写临时文件再
``os.replace`` 原子替换）；不改动模型文件、不写其它路径。

字段取值口径（与 §1.2 冻结表一致）：

- ``tensors`` 每条除 ``type``（GGML 类型名字符串，如 "Q4_1"、"F32"）外还带
  ``type_id``（同一枚举的整数 id，如 Q4_1=3、BF16=30），两者一一对应；
  ``type_id`` 取自 ``gguf.view.TensorEntry.type_id``（即 GGUF 文件里写的类型
  码，与 ``gguf.spec.GGML_TYPES`` 同表），不另写魔数表。
- ``kv`` 子表的键一律按 ``<arch>.<后缀>`` 取（不跨架构照抄键名）；
  ``head_dim`` 取 ``attention.key_length``，``value_length`` 另列（两者由
  F01 在加载时校验一致，导出器不做拒绝）。
- ``rope_sections`` 取 ``rope.dimension_sections``；没有该键时导出 ``null``
  （qwen3 走 §14.2 的退化约定）。
- ``tokenizer.add_bos`` / ``add_eos`` 取 ``tokenizer.ggml.add_bos_token`` /
  ``add_eos_token``；键缺失时取 ``False``——**沿用本仓库 ``tokenizer/vocab.py``
  的既有口径**（``bool(kv.get("tokenizer.ggml.add_bos_token", False))``，见
  vocab.py:88）：这是 GGUF 转换器的常见惯例，**本卡未对照 GGUF 规范做实测
  核对**，两个真模型上键都存在（小模型 add_bos=false、主模型 add_bos=false 且
  add_eos=false），故「缺失取 False」这一分支只由约定支撑。
- ``tokenizer.eos_id`` 取 ``tokenizer.ggml.eos_token_id``；键缺失时导出
  ``null``（此时 generate 必须显式给 ``--eos-id``，见设计稿 §1.3）。
- 必需 KV 缺失（按架构判定）→ 拒收并退出 3。
- **值域校验**：``block_count`` / ``embedding_length`` /
  ``feed_forward_length`` / ``head_count`` / ``head_count_kv`` /
  ``head_dim`` / ``value_length`` / ``context_length`` 必须 > 0；
  ``rms_eps`` 与 ``rope_freq_base`` 必须 > 0 且有限。违反 → 拒收并退出 3
  （错误对象给出具体 KV 键名）。
- ``tensor_count`` 与 ``tensors`` 长度恒等（同一个列表的长度，写入时即成立，
  无独立校验分支）。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .imports import InspectError, _open_view, _resolve_input
from .spec import SUPPORTED_ARCHITECTURES
from .view import ShardedGgufView

# spec.json 格式版本：加字段时 +1（设计稿 §1.2）。
SPEC_VERSION = 1

# 退出码（对齐 src/exit_codes.h：kExitOk=0、kExitInvalidUsage=2、
# kExitRuntimeError=3、kExitTestFailure=4——本模块用它表示「进程级有错」，
# 与设计稿 §1.3 的映射一致）。
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_MODEL_REJECTED = 3
EXIT_IO = 4

# SHA-256 分块读取大小（1 MiB）。
_HASH_CHUNK = 1 << 20

# kv 子表：整数来源字段（spec 字段名, KV 后缀, 各架构是否必需）。
# 「必需」按架构判定：qwen4exp 的稠密 FFN 宽度没有 ``feed_forward_length``
# 这个键（MoE 模型给的是 ``expert_feed_forward_length``，语义不同，不照搬），
# 因此该字段对 qwen4exp 导出 null、对 qwen3 必需。
_KV_INT_FIELDS: Tuple[Tuple[str, str, bool], ...] = (
    ("block_count", "block_count", True),
    ("embedding_length", "embedding_length", True),
    ("feed_forward_length", "feed_forward_length", True),
    ("head_count", "attention.head_count", True),
    ("head_count_kv", "attention.head_count_kv", True),
    ("head_dim", "attention.key_length", True),
    ("value_length", "attention.value_length", True),
    ("context_length", "context_length", True),
)

# kv 子表：浮点来源字段（spec 字段名, KV 后缀, 是否必需）。
_KV_FLOAT_FIELDS: Tuple[Tuple[str, str, bool], ...] = (
    ("rms_eps", "attention.layer_norm_rms_epsilon", True),
    ("rope_freq_base", "rope.freq_base", True),
)

# 各架构对必需字段的例外（字段名 -> 允许缺失并导出 null 的架构集合）。
# 只有 qwen4exp 命中（见上面 _KV_INT_FIELDS 的说明）。
_OPTIONAL_INT_FIELDS: Dict[str, frozenset] = {
    "feed_forward_length": frozenset({"qwen4exp"}),
}


class SpecExportError(Exception):
    """导出失败的结构化错误：字段与 ``gguf.imports.InspectError`` 对齐。

    ``stage`` ∈ input|view|spec|io；``code`` 为稳定机器可读码；``object``
    为文件名或 KV 键名；``exit_code`` 决定进程退出码（input → 2，
    view/spec → 3，io → 4）。
    """

    def __init__(self, stage: str, code: str, obj: str, message: str,
                 exit_code: int = EXIT_MODEL_REJECTED):
        super().__init__(message)
        self.stage = stage
        self.code = code
        self.object = obj
        self.exit_code = exit_code


def _error_report(stage: str, code: str, obj: str, message: str) -> dict:
    """失败时的 JSON 错误对象（不带原始私有文本）。"""
    return {
        "ok": False,
        "error": {
            "task": "F-pre.spec.export",
            "stage": stage,
            "code": code,
            "object": obj,
            "retryable": False,
            "message": message,
        },
    }


def _code_from_exception(exc: BaseException) -> str:
    """错误类名 → 大写下划线码（与 ``gguf.imports`` 同一口径）。"""
    name = type(exc).__name__
    if name.endswith("Error"):
        name = name[: -len("Error")]
    out = []
    for i, ch in enumerate(name):
        if ch.isupper() and i > 0 and (name[i - 1].islower() or name[i - 1].isdigit()):
            out.append("_")
        out.append(ch)
    return "".join(out).upper()


# ---------------------------------------------------------------------------
# KV 取值
# ---------------------------------------------------------------------------


def _kv_int(kv: Dict[str, object], key: str) -> Optional[int]:
    """读整型 KV；键不存在返回 None；类型不对（bool 不算 int）抛错。"""
    if key not in kv:
        return None
    value = kv[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecExportError(
            "spec", "INVALID_KV_VALUE", key,
            f"KV {key} 应为整数，实际是 {type(value).__name__}")
    return int(value)


def _kv_float(kv: Dict[str, object], key: str) -> Optional[float]:
    """读浮点 KV；键不存在返回 None；类型不对抛错。"""
    if key not in kv:
        return None
    value = kv[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecExportError(
            "spec", "INVALID_KV_VALUE", key,
            f"KV {key} 应为数值，实际是 {type(value).__name__}")
    return float(value)


def _kv_bool(kv: Dict[str, object], key: str, default: bool) -> bool:
    """读布尔 KV；键不存在取 ``default``；类型不对抛错。"""
    if key not in kv:
        return default
    value = kv[key]
    if not isinstance(value, bool):
        raise SpecExportError(
            "spec", "INVALID_KV_VALUE", key,
            f"KV {key} 应为布尔，实际是 {type(value).__name__}")
    return bool(value)


def _kv_int_list(kv: Dict[str, object], key: str) -> Optional[List[int]]:
    """读整型数组 KV（如 rope.dimension_sections）；键不存在返回 None。"""
    if key not in kv:
        return None
    value = kv[key]
    if not isinstance(value, (list, tuple)):
        raise SpecExportError(
            "spec", "INVALID_KV_VALUE", key,
            f"KV {key} 应为整型数组，实际是 {type(value).__name__}")
    out: List[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise SpecExportError(
                "spec", "INVALID_KV_VALUE", key,
                f"KV {key} 的元素应为整数，实际出现 {type(item).__name__}")
        out.append(int(item))
    return out


def _kv_bool_list(kv: Dict[str, object], key: str) -> Optional[List[bool]]:
    """读布尔数组 KV（qwen4exp.attention.recurrent_layers）；键不存在返回 None。"""
    if key not in kv:
        return None
    value = kv[key]
    if not isinstance(value, (list, tuple)):
        raise SpecExportError(
            "spec", "INVALID_KV_VALUE", key,
            f"KV {key} 应为布尔数组，实际是 {type(value).__name__}")
    out: List[bool] = []
    for item in value:
        if not isinstance(item, bool):
            raise SpecExportError(
                "spec", "INVALID_KV_VALUE", key,
                f"KV {key} 的元素应为布尔，实际出现 {type(item).__name__}")
        out.append(bool(item))
    return out


def _check_positive_int(key: str, value: int) -> int:
    """整数 KV 的值域：必须 > 0（0 或负数都是坏头部，拒收）。"""
    if value <= 0:
        raise SpecExportError(
            "spec", "KV_VALUE_OUT_OF_RANGE", key,
            f"KV {key} 必须 > 0，实际是 {value}")
    return value


def _check_positive_float(key: str, value: float) -> float:
    """浮点 KV 的值域：必须 > 0 且有限（inf/NaN 拒收）。"""
    if not math.isfinite(value) or value <= 0.0:
        raise SpecExportError(
            "spec", "KV_VALUE_OUT_OF_RANGE", key,
            f"KV {key} 必须是正的有限数，实际是 {value!r}")
    return value


def _kv_section(kv: Dict[str, object], arch: str) -> Dict[str, object]:
    """按 §1.2 的 kv 子表从头部 KV 取构图超参（含值域校验）。"""
    section: Dict[str, object] = {}
    for field_name, suffix, required in _KV_INT_FIELDS:
        key = f"{arch}.{suffix}"
        value = _kv_int(kv, key)
        if value is None:
            if required and arch not in _OPTIONAL_INT_FIELDS.get(field_name, frozenset()):
                raise SpecExportError(
                    "spec", "MISSING_KV", key,
                    f"必需 KV {key} 缺失，架构 {arch} 不满足导出条件")
            section[field_name] = None
            continue
        section[field_name] = _check_positive_int(key, value)
    for field_name, suffix, required in _KV_FLOAT_FIELDS:
        key = f"{arch}.{suffix}"
        value = _kv_float(kv, key)
        if value is None:
            if required:
                raise SpecExportError(
                    "spec", "MISSING_KV", key,
                    f"必需 KV {key} 缺失，架构 {arch} 不满足导出条件")
            section[field_name] = None
            continue
        section[field_name] = _check_positive_float(key, value)
    section["rope_sections"] = _kv_int_list(kv, f"{arch}.rope.dimension_sections")
    return section


def _tokenizer_section(kv: Dict[str, object]) -> Dict[str, object]:
    """按 §1.2 的 tokenizer 子表取停止条件相关字段。"""
    return {
        "eos_id": _kv_int(kv, "tokenizer.ggml.eos_token_id"),
        "add_bos": _kv_bool(kv, "tokenizer.ggml.add_bos_token", False),
        "add_eos": _kv_bool(kv, "tokenizer.ggml.add_eos_token", False),
    }


# qwen4exp 专属 KV（G01 层描述表用；qwen3 不导出该段，输出与旧版逐字节相同）。
# 字段缺失时导出 null（不拒收）：是否必需由消费方（G01 的 plan 加载器）判定，
# 与 qwen3 对 feed_forward_length 的「按架构可选」口径一致。
# 这些键都在模型头 KV 里实测存在（主模型三分片，见 G-engine.md §1 实测节）。
_QWEN4EXP_INT_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("hyper_connection_count", "hyper_connection.count"),
    ("hyper_connection_low_rank", "hyper_connection.low_rank"),
    ("expert_count", "expert_count"),
    ("expert_used_count", "expert_used_count"),
    ("expert_feed_forward_length", "expert_feed_forward_length"),
    ("expert_shared_feed_forward_length",
     "expert_shared_feed_forward_length"),
    ("embedding_length_per_layer_input",
     "embedding_length_per_layer_input"),
    ("full_attention_interval", "full_attention_interval"),
    ("ssm_conv_kernel", "ssm.conv_kernel"),
    ("ssm_inner_size", "ssm.inner_size"),
    ("ssm_state_size", "ssm.state_size"),
    ("ssm_time_step_rank", "ssm.time_step_rank"),
    ("ssm_group_count", "ssm.group_count"),
    ("indexer_head_count", "attention.indexer.head_count"),
    ("indexer_key_length", "attention.indexer.key_length"),
    ("indexer_top_k", "attention.indexer.top_k"),
    ("ple_ngram_size", "ple.ngram_size"),
    ("ple_heads_per_ngram", "ple.heads_per_ngram"),
    ("ple_conv_kernel", "ple.conv_kernel"),
    ("ple_eos_token_id", "ple.eos_token_id"),
    ("ple_image_token_id", "ple.image_token_id"),
)

_QWEN4EXP_LIST_FIELDS: Tuple[Tuple[str, str, bool], ...] = (
    ("recurrent_layers", "attention.recurrent_layers", True),
    ("compress_ratios", "attention.compress_ratios", False),
    ("ple_layers", "ple.layers", False),
    ("ple_layer_multipliers", "ple.layer_multipliers", False),
    ("ple_head_offsets", "ple.head_offsets", False),
    ("ple_head_vocab_sizes", "ple.head_vocab_sizes", False),
)


def _qwen4exp_section(kv: Dict[str, object]) -> Dict[str, object]:
    """qwen4exp 专属 KV 段（架构专属扩展；字段缺失导出 None，不拒收）。"""
    section: Dict[str, object] = {}
    for field_name, suffix in _QWEN4EXP_INT_FIELDS:
        section[field_name] = _kv_int(kv, f"qwen4exp.{suffix}")
    for field_name, suffix, is_bool in _QWEN4EXP_LIST_FIELDS:
        key = f"qwen4exp.{suffix}"
        if is_bool:
            section[field_name] = _kv_bool_list(kv, key)
        else:
            section[field_name] = _kv_int_list(kv, key)
    return section


# ---------------------------------------------------------------------------
# 分片 SHA-256
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    """整个文件字节流的 SHA-256（十六进制小写）；读失败抛 SpecExportError。"""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(_HASH_CHUNK), b""):
                digest.update(block)
    except OSError as exc:
        raise SpecExportError(
            "io", "READ_FAILED", path.name,
            f"读分片文件失败：{exc.strerror or exc}", EXIT_IO) from exc
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------


def export_spec(model_path) -> dict:
    """导出 spec dict（纯函数式：只读模型，不写任何路径）。

    参数：``model_path`` —— 单个 .gguf 文件或含分片的目录（选片规则与
    ``gguf.imports`` 一致）。

    返回：spec.json 对应的 dict（字段顺序固定，见模块 docstring）。

    失败方式：抛 ``SpecExportError``（stage/code/object/exit_code 齐备）；
    输入层与视图层的失败沿用 ``gguf.imports`` 的错误码（PATH_NOT_FOUND、
    GGUF_FORMAT 等），这里原样透传，便于下游按同一张码表处理。副作用：无。
    """
    try:
        files, label, _ignored = _resolve_input([str(model_path)])
    except InspectError as exc:
        raise SpecExportError(exc.stage, exc.code, exc.object, str(exc),
                              exc.exit_code) from exc
    try:
        view = _open_view(files, label)
    except InspectError as exc:
        raise SpecExportError(exc.stage, exc.code, exc.object, str(exc),
                              exc.exit_code) from exc
    try:
        return _spec_from_view(view, label)
    finally:
        view.close()


def _spec_from_view(view: ShardedGgufView, label: str) -> dict:
    """把合并视图转成 spec dict（架构白名单 + 必需 KV 校验 + 分片哈希）。"""
    head = view.views[0]
    arch = head.kv_get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise SpecExportError(
            "spec", "MISSING_KV", "general.architecture",
            "头部 KV 缺 general.architecture，无法判定架构")
    if arch not in SUPPORTED_ARCHITECTURES:
        raise SpecExportError(
            "spec", "UNSUPPORTED_ARCHITECTURE", head.path.name,
            f"架构 {arch!r} 不支持，spec 导出只支持 {sorted(SUPPORTED_ARCHITECTURES)}")

    kv = head.kv
    shards = [
        {
            "name": v.path.name,
            "bytes": int(v.file_size),
            "sha256": file_sha256(v.path),
        }
        for v in view.views
    ]
    tensors = []
    for entry in sorted(view.tensors, key=lambda t: t.name):
        if entry.nbytes is None:
            raise SpecExportError(
                "spec", "TENSOR_NBYTES_UNAVAILABLE", entry.name,
                f"张量 {entry.name} 的类型 {entry.type} 没有字节数估算，拒绝导出")
        tensors.append({
            "name": entry.name,
            "dims": [int(d) for d in entry.dims],
            "type": entry.type,
            "type_id": int(entry.type_id),
            "offset": int(entry.offset),
            "nbytes": int(entry.nbytes),
            "shard": entry.shard,
        })

    spec = {
        "spec_version": SPEC_VERSION,
        "model_label": label,
        "architecture": arch,
        "shards": shards,
        "tensor_count": len(tensors),
        "tensors": tensors,
        "kv": _kv_section(kv, arch),
        "tokenizer": _tokenizer_section(kv),
    }
    # 架构专属段：只在 qwen4exp 导出（qwen3 的 spec 字节与旧版完全相同）。
    # spec_version 保持 1：F 的 compiler/ir.cpp:635 与 engine/dense.cpp:1002
    # 都要求 spec_version == 1，加顶层可选段不改变既有字段语义。
    if arch == "qwen4exp":
        spec["qwen4exp"] = _qwen4exp_section(kv)
    return spec


def spec_to_bytes(spec: dict) -> bytes:
    """spec dict → 落盘字节（UTF-8、缩进 2、行尾 ``\\n``、末尾换行）。

    同一 spec 生成的字节恒定（字段顺序由构造顺序决定、张量已按名排序），
    因此重复导出可逐字节比较。
    """
    text = json.dumps(spec, ensure_ascii=False, indent=2)
    return (text + "\n").encode("utf-8")


def write_spec(spec: dict, out_path) -> Path:
    """把 spec 写到 ``out_path``（先写同目录临时文件再原子替换）。

    返回写出的路径。失败方式：写失败抛 ``SpecExportError``（stage=io，
    退出码 4）。副作用：创建 ``out_path`` 的父目录（如不存在）并写该文件。
    """
    path = Path(out_path)
    tmp = path.with_name(path.name + ".tmp")
    data = spec_to_bytes(spec)
    try:
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except OSError as exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise SpecExportError(
            "io", "WRITE_FAILED", path.name,
            f"写 spec.json 失败：{exc.strerror or exc}", EXIT_IO) from exc
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


_USAGE = "用法：python -m gguf.spec_export <模型路径> [--out <spec.json>]"


def _parse_args(argv: Sequence[str]) -> Tuple[str, Optional[str]]:
    """解析命令行：恰好一个模型路径 + 可选 ``--out``/``--spec-out``。

    返回：``(模型路径, 输出路径或 None)``。失败方式：抛 ``SpecExportError``
    （stage=input，退出码 2）。
    """
    model: Optional[str] = None
    out: Optional[str] = None
    i = 0
    argv = list(argv)
    while i < len(argv):
        arg = argv[i]
        if arg in ("--out", "--spec-out"):
            if i + 1 >= len(argv):
                raise SpecExportError(
                    "input", "MISSING_ARGUMENT", arg,
                    f"{arg} 后面要跟输出文件路径", EXIT_USAGE)
            if out is not None:
                raise SpecExportError(
                    "input", "EXTRA_ARGUMENTS", arg,
                    "输出路径只能给一次（--out 与 --spec-out 等价）", EXIT_USAGE)
            out = argv[i + 1]
            i += 2
            continue
        if arg.startswith("--"):
            raise SpecExportError(
                "input", "UNKNOWN_OPTION", arg,
                f"未知选项 {arg}；{_USAGE}", EXIT_USAGE)
        if model is not None:
            raise SpecExportError(
                "input", "EXTRA_ARGUMENTS", arg,
                f"多余参数：只接受一个模型路径，实际给了 {len(argv)} 个", EXIT_USAGE)
        model = arg
        i += 1
    if model is None:
        raise SpecExportError(
            "input", "MISSING_ARGUMENT", "", f"未给模型路径；{_USAGE}", EXIT_USAGE)
    return model, out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """入口：``python -m gguf.spec_export <模型路径> [--out <spec.json>]``。

    成功 → 退出码 0；给了 ``--out`` 时 stdout 打印摘要 JSON，没给时 stdout
    打印 spec.json 本身。失败 → stdout 打印 JSON 错误对象，退出码 2/3/4。
    副作用：只写 ``--out`` 指定的文件。
    """
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        model, out = _parse_args(args)
        spec = export_spec(model)
        if out is None:
            # stdout 只放 spec.json 本身（可直接管道给解析器）；提示走 stderr。
            sys.stderr.write(
                "提示：spec.json 体积较大（张量目录全量展开），"
                "建议用 --out <spec.json> 写文件。\n")
            sys.stdout.write(spec_to_bytes(spec).decode("utf-8"))
            return EXIT_OK
        path = write_spec(spec, out)
        summary = {
            "ok": True,
            "spec_out": str(path),
            "model_label": spec["model_label"],
            "architecture": spec["architecture"],
            "tensor_count": spec["tensor_count"],
            "shard_count": len(spec["shards"]),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return EXIT_OK
    except SpecExportError as exc:
        print(json.dumps(_error_report(exc.stage, exc.code, exc.object, str(exc)),
                         ensure_ascii=False, indent=2))
        return exc.exit_code
    except Exception as exc:  # 未预期异常也走 JSON 错误对象，不裸退
        print(json.dumps(_error_report("spec", _code_from_exception(exc), "", str(exc)),
                         ensure_ascii=False, indent=2))
        return EXIT_MODEL_REJECTED


if __name__ == "__main__":
    sys.exit(main())
