"""按行取数层的错误类型（卡 D05）。

``GgufLookupError`` 继承 D01 的 ``GgufError``：调用方既可以按基类一网打尽
所有 GGUF 相关错误，也可以单独捕获取数层的输入/布局错误。
"""
from __future__ import annotations

from ..errors import GgufError


class GgufLookupError(GgufError):
    """按行取数的输入非法或布局不自洽。

    典型触发场景：
    - ``token_id`` 不是整数，或不在该表的合法行号范围内；
    - 张量字节数除不尽行数，行宽无法确定；
    - 张量量化类型不是本实例支持的类型；
    - 视图里没有所需张量。
    """
