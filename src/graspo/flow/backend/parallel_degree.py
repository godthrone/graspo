"""flow.backend.parallel_degree — ★ 并行度（dp/tp/pp 的规模与秩）的**单一真相源**。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ParallelDegree:
    """一次 native 运行的并行度（不可变值对象）。

    字段语义与 ``GraspoFlowState`` 逐字对齐；``world_size == tp_size × pp_size × dp_size``。
    """

    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    tp_size: int = 1
    tp_rank: int = 0
    pp_size: int = 1
    pp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0

    @property
    def dp_groups(self) -> int:
        """DP 维度的组数（= ``dp_size``，保留具名读数口，避免调用点重推）。"""
        return self.dp_size

    @classmethod
    def from_config(cls, config: Any) -> ParallelDegree:
        """setup 之前的静态规模（秩一律为 0）。

        与旧实现 ``TransformerModelAdapter.__init__`` 逐字同值：
        ``tp_size=config.native.tp_size``、``dp_size=config.native.dp_size``、
        ``pp_size=config.native.pp_size``，其余秩为 0、``world_size=1``。
        """
        return cls(
            tp_size=int(config.native.tp_size),
            dp_size=int(config.native.dp_size),
            pp_size=int(config.native.pp_size),
        )

    @classmethod
    def from_state(cls, state: Any) -> ParallelDegree:
        """setup 之后的真实规模与秩（``GraspoFlowState`` 的只读投影）。"""
        return cls(
            rank=int(state.rank),
            local_rank=int(state.local_rank),
            world_size=int(state.world_size),
            tp_size=int(state.tp_size),
            tp_rank=int(state.tp_rank),
            pp_size=int(state.pp_size),
            pp_rank=int(state.pp_rank),
            dp_size=int(state.dp_size),
            dp_rank=int(state.dp_rank),
        )


__all__ = ["ParallelDegree"]
