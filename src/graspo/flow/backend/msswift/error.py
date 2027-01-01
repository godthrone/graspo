"""共享异常类型：单类文件的文件名必须编码类名的功能部分）。"""

from typing import Any


class ArdContractError(ValueError):
    """ARD 样本不符合共享基座契约时抛出（边界校验，防线）。"""


class LogpsShapeGuardError(RuntimeError):
    """per-token logps 的形状在进入切片/gather 前已可判定不自洽（fail-closed）。

    只报告，不修复：持有六个量 + 两个 file:line 位置 + 可复算的预测形状。
    """

    def __init__(self, message: str, *, context: dict[str, Any]) -> None:
        super().__init__(message)
        self.context = context


class ShardingError(RuntimeError):
    """整组分片不满足 G1 不变量（V1–V3）。"""
