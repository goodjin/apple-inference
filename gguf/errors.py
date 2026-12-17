"""GGUF 只读视图的解析错误类型（卡 D01）。

每个错误都尽量携带**可定位**的信息：出错字段名 / 张量名 / 偏移值 /
文件字节位置，方便下游按出错对象定位，而不是给一个含糊的 "解析失败"。

继承关系：所有错误都是 ``GgufError``（调用方按它一网打尽），并按
D01 专属验收的四类拒绝（截断 / 重复名 / 超长字段 / 偏移溢出）细分，
另设 ``GgufFormatError`` 收口其余结构性非法（magic / 版本 / 未知类型码等）。
"""
from __future__ import annotations


class GgufError(Exception):
    """GGUF 只读视图所有解析错误的基类。"""


class GgufFormatError(GgufError):
    """结构性非法：magic 不符、版本不支持、维度/类型码未知等。"""


class GgufTruncatedError(GgufError):
    """文件被截断：头部、键值区或张量目录在声明边界内读不到所需字节。"""


class GgufDuplicateTensorError(GgufError):
    """同一分片内出现重复的张量名。"""


class GgufFieldTooLargeError(GgufError):
    """超长字段：键名、字符串值或数组长度超过安全上限（疑似损坏 / 构造攻击）。"""


class GgufOffsetOverflowError(GgufError):
    """偏移溢出：某张量 offset+字节数越过所属分片文件末尾。"""
