"""层放置规划：minimax/手动区间 → 每层的 stage 分布。

纯计算件（宪法 §1.3 计算与设施分离），现位于 ``graspo.core``：flow 训练栈与
eval 评测链路共用这一份真相源，且都不反向依赖对方。

本文件同时是**分片层归属判据**的唯一真相源（``assert_layer_ownership`` /
``stage_local_to_global_layer`` / ``NativeShardError``）：同一判据有三个消费者 ——
``flow``（分片产出方）、``eval.sharded_merge``（LoRA 分片 → 唯一 adapter）与
``export.exporters.native_full_param``（全参分片 → merged-hf），三者互不 import。

## ``pp>1`` 的层号契约（唯一容易踩的一条）

分片 payload 的 ``placement.local_layer_indices`` 记的是**全局**层号，而权重/模块的键用
**本 stage 的局部**层号（每个 stage 都从 ``layers.0.`` 起）：

=======================  =========================================  =============================
字段                      ``pp_rank=1``（真件，pp=4）               含义
=======================  =========================================  =============================
``local_layer_indices``   ``[9 … 17]``                              持有哪些**全局**层
``layers.0.*``（键名）    对应全局第 9 层                          本 stage 的第 0 个 decoder 层
``hf_module_path``        ``…layers.9.…``                          全局路径（仅 LoRA 元数据里有）
=======================  =========================================  =============================

⇒ 两个 stage 会出现**同名不同层**的 ``layers.0.mlp.down_proj``，按下标名聚合会把它们并成
一个（静默拼错）。层号必须经 :func:`stage_local_to_global_layer` 重映射。
⚠ ``manifest.json`` 只记 ``rank 0`` 的 placement（``transformer_model_adapter.save_checkpoint``
里 ``if self.rank == 0 and self.dp_rank == 0``）⇒ 逐 stage 的 placement 只能从**分片自己**的
payload 读。
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class NativePlacementPlan:
    strategy: str
    model_family: str
    tp_size: int
    pp_size: int
    pp_rank: int
    tp_rank: int
    local_layer_indices: tuple[int, ...]
    include_embeddings: bool
    include_lm_head: bool

    @property
    def is_pipeline(self) -> bool:
        return self.pp_size > 1


def _validate_manual_ranges(
    ranges: list[list[int]],
    num_hidden_layers: int,
    pp_size: int,
) -> None:
    """Validate manual layer_ranges cover all layers exactly once."""
    # Check contiguous coverage from 0 to num_hidden_layers
    flat: list[int] = []
    for i, (start, end) in enumerate(ranges):
        if start >= end:
            raise ValueError(f"layer_ranges[{i}]=[{start},{end}) is invalid: start must be < end")
        flat.extend(range(start, end))
    expected = set(range(num_hidden_layers))
    actual = set(flat)
    if actual != expected:
        missing = expected - actual
        extra = actual - expected
        msg = f"layer_ranges covers {len(actual)} layers, but model has {num_hidden_layers} layers."
        if missing:
            msg += f" Missing: {sorted(missing)[:20]}..."
        if extra:
            msg += f" Extra: {sorted(extra)[:20]}..."
        raise ValueError(msg)
    # Check no gaps or overlaps
    for i in range(len(ranges) - 1):
        if ranges[i][1] != ranges[i + 1][0]:
            raise ValueError(
                f"layer_ranges[{i}] ends at {ranges[i][1]} but "
                f"layer_ranges[{i + 1}] starts at {ranges[i + 1][0]}: "
                f"ranges must be contiguous without gaps or overlaps"
            )


def build_placement_plan(
    *,
    strategy: str,
    model_family: str,
    num_hidden_layers: int,
    tp_size: int,
    pp_size: int,
    tp_rank: int,
    pp_rank: int,
    layer_types: list[str] | tuple[str, ...] | None = None,
    manual_ranges: list[list[int]] | None = None,
) -> NativePlacementPlan:
    requested = (strategy or "auto").strip()
    if requested == "auto":
        requested = (
            "qwen36_pp8_static" if model_family == "qwen3_5_text" and pp_size > 1 else "qwen3_tp"
        )
    if pp_size == 1:
        return NativePlacementPlan(
            strategy=requested,
            model_family=model_family,
            tp_size=int(tp_size),
            pp_size=1,
            pp_rank=0,
            tp_rank=int(tp_rank),
            local_layer_indices=tuple(range(int(num_hidden_layers))),
            include_embeddings=True,
            include_lm_head=True,
        )

    # ── manual layer ranges (from config) ──
    if manual_ranges is not None and len(manual_ranges) == int(pp_size):
        requested = "manual"
        _validate_manual_ranges(manual_ranges, num_hidden_layers, pp_size)
        start, end = manual_ranges[int(pp_rank)]
        local_layers = tuple(range(start, end))
        return NativePlacementPlan(
            strategy=requested,
            model_family=model_family,
            tp_size=int(tp_size),
            pp_size=int(pp_size),
            pp_rank=int(pp_rank),
            tp_rank=int(tp_rank),
            local_layer_indices=local_layers,
            include_embeddings=int(pp_rank) == 0,
            include_lm_head=int(pp_rank) == int(pp_size) - 1,
        )

    supported_pipeline_strategies = {"qwen36_pp8_static", "qwen36_pp8_lm_head_only_final", "manual"}
    if requested not in supported_pipeline_strategies:
        raise ValueError(f"Unsupported pipeline placement strategy: {requested}")
    if model_family != "qwen3_5_text":
        raise ValueError(f"{requested} placement requires qwen3_5_text model family")
    # NOTE: As of GraspoFlow, tp_size>1 + pp_size>1 is allowed.
    # TP shards attention heads per layer; PP divides layers across stages.
    # The placement only cares about layer-to-stage assignment (PP); TP is
    # handled inside TensorParallelQwen35DecoderLayer.
    if requested == "qwen36_pp8_lm_head_only_final":
        ranges = _qwen36_lm_head_only_final_ranges(
            num_hidden_layers=int(num_hidden_layers),
            pp_size=int(pp_size),
            layer_types=tuple(layer_types or ()),
        )
    else:
        ranges = _balanced_qwen36_layer_ranges(
            num_hidden_layers=int(num_hidden_layers),
            pp_size=int(pp_size),
            layer_types=tuple(layer_types or ()),
        )
    local_layers = tuple(range(*ranges[int(pp_rank)]))
    return NativePlacementPlan(
        strategy=requested,
        model_family=model_family,
        tp_size=int(tp_size),
        pp_size=int(pp_size),
        pp_rank=int(pp_rank),
        tp_rank=int(tp_rank),
        local_layer_indices=local_layers,
        include_embeddings=int(pp_rank) == 0,
        include_lm_head=int(pp_rank) == int(pp_size) - 1,
    )


def _balanced_qwen36_layer_ranges(
    *,
    num_hidden_layers: int,
    pp_size: int,
    layer_types: tuple[str, ...],
) -> list[tuple[int, int]]:
    if num_hidden_layers <= 0:
        raise ValueError("num_hidden_layers must be positive")
    if pp_size <= 0:
        raise ValueError("pp_size must be positive")
    if len(layer_types) != num_hidden_layers:
        layer_types = tuple("linear_attention" for _ in range(num_hidden_layers))
    costs = [1.18 if layer_type == "full_attention" else 1.0 for layer_type in layer_types]
    stage_overheads = [0.0 for _ in range(pp_size)]
    # Overheads scale inversely with pp_size: with fewer (larger) stages the
    # fixed-cost components (embed, lm_head) represent a smaller fraction of
    # total stage work.  Calibrated at pp=8 (embed=1.5, lm_head=8.0).
    scale = float(pp_size) / 8.0
    stage_overheads[0] = 1.5 * scale
    # The final stage owns final norm and lm_head. It consistently has much
    # higher memory pressure and backward cost, so keep fewer decoder layers
    # there than a pure layer-count balance would choose.
    stage_overheads[-1] = 8.0 * scale
    return _minimax_contiguous_ranges(costs, stage_overheads)


def _qwen36_lm_head_only_final_ranges(
    *,
    num_hidden_layers: int,
    pp_size: int,
    layer_types: tuple[str, ...],
) -> list[tuple[int, int]]:
    if pp_size < 2:
        raise ValueError("lm-head-only final placement requires at least two pipeline stages")
    if len(layer_types) != num_hidden_layers:
        layer_types = tuple("linear_attention" for _ in range(num_hidden_layers))
    costs = [1.18 if layer_type == "full_attention" else 1.0 for layer_type in layer_types]
    stage_overheads = [0.0 for _ in range(pp_size - 1)]
    stage_overheads[0] = 1.5
    return [
        *_minimax_contiguous_ranges(costs, stage_overheads),
        (num_hidden_layers, num_hidden_layers),
    ]


def _minimax_contiguous_ranges(
    costs: list[float], stage_overheads: list[float]
) -> list[tuple[int, int]]:
    num_layers = len(costs)
    pp_size = len(stage_overheads)
    if pp_size > num_layers:
        raise ValueError("pp_size cannot exceed num_hidden_layers")
    prefix = [0.0]
    for cost in costs:
        prefix.append(prefix[-1] + float(cost))

    best: dict[tuple[int, int], tuple[float, list[tuple[int, int]]]] = {}

    def solve(layer_start: int, stage_idx: int) -> tuple[float, list[tuple[int, int]]]:
        key = (layer_start, stage_idx)
        if key in best:
            return best[key]
        if stage_idx == pp_size - 1:
            load = prefix[num_layers] - prefix[layer_start] + stage_overheads[stage_idx]
            result = (load, [(layer_start, num_layers)])
            best[key] = result
            return result
        remaining_stages = pp_size - stage_idx - 1
        best_value = float("inf")
        best_ranges: list[tuple[int, int]] | None = None
        max_stop = num_layers - remaining_stages
        for layer_stop in range(layer_start + 1, max_stop + 1):
            local_load = prefix[layer_stop] - prefix[layer_start] + stage_overheads[stage_idx]
            rest_load, rest_ranges = solve(layer_stop, stage_idx + 1)
            value = max(local_load, rest_load)
            if value < best_value:
                best_value = value
                best_ranges = [(layer_start, layer_stop), *rest_ranges]
        assert best_ranges is not None
        result = (best_value, best_ranges)
        best[key] = result
        return result

    return solve(0, 0)[1]


def placement_summary(plan: NativePlacementPlan) -> dict[str, Any]:
    return {
        "placement_strategy": plan.strategy,
        "model_family": plan.model_family,
        "tp_size": plan.tp_size,
        "pp_size": plan.pp_size,
        "tp_rank": plan.tp_rank,
        "pp_rank": plan.pp_rank,
        "local_layer_indices": list(plan.local_layer_indices),
        "include_embeddings": plan.include_embeddings,
        "include_lm_head": plan.include_lm_head,
    }


# ── 分片层归属判据（flow / eval / export 共用；⛔ 不各写一份）───────────────────


class NativeShardError(Exception):
    """native 分片拓扑/层归属不一致（fail-closed）。消息必须说清**哪一类不一致**。

    ``eval.sharded_merge.ShardMergeError`` 与它是**同一个类**（那侧只是保留既有名字）。
    """


def assert_layer_ownership(
    stage_layers: dict[int, tuple[int, ...]],
    module_layers: dict[int, tuple[int | None, ...]],
) -> None:
    """PP 各 stage 的层归属必须①铺满 ②无重叠 ③模块落在本 stage 的层里。

    ``stage_layers``: ``pp_rank -> local_layer_indices``（分片自带 placement 记录）。
    ``module_layers``: ``pp_rank -> 该 stage 实际出现模块的**全局**层号``（见
    :func:`stage_local_to_global_layer`；``None`` = 无层号模块如视觉塔）。
    """
    if not stage_layers:
        raise NativeShardError("没有任何 pp stage 的 placement 记录 ⇒ 无法判定层归属")
    seen: dict[int, int] = {}
    for pp_rank, layers in sorted(stage_layers.items()):
        if not layers:
            raise NativeShardError(f"pp stage {pp_rank} 的 local_layer_indices 为空")
        for idx in layers:
            if idx in seen:
                raise NativeShardError(
                    f"层 {idx} 同时出现在 pp stage {seen[idx]} 与 {pp_rank} ⇒ 层归属重叠"
                )
            seen[idx] = pp_rank
    n_layers = len(seen)
    missing = sorted(set(range(n_layers)) - set(seen))
    if missing:
        raise NativeShardError(f"层归属有空洞：缺层 {missing[:8]}（共 {n_layers} 层）")
    for pp_rank, layers_present in sorted(module_layers.items()):
        allowed = set(stage_layers.get(pp_rank, ()))
        stray = sorted(idx for idx in layers_present if idx is not None and idx not in allowed)
        if stray:
            raise NativeShardError(
                f"pp stage {pp_rank} 带着不属于它的层 {stray[:8]} 的模块"
                f"（该 stage 声明持有层 {sorted(allowed)[:8]}…，共 {len(allowed)} 层）"
                f" ⇒ 分片与 placement 不符"
            )


def stage_local_to_global_layer(
    local_layer_indices: Sequence[int], local_index: int, *, where: str
) -> int:
    """stage 局部层号 → **全局**层号（``layers.<local>`` ↔ ``local_layer_indices[local]``）。

    依据是产出方：native 文本塔按 ``placement.local_layer_indices`` 的**顺序**建
    ``nn.ModuleList``（``flow/backend/native/models/qwen35_36/model.py``），故该列表的第 i 项
    就是 ``layers.i`` 的全局层号。连续区间下它与 ``min(列表) + 局部号`` 同值
    （``eval.sharded_merge.resolve_module_identity`` 用后者对照 ``hf_module_path``）。

    局部层号落在声明的范围之外 ⇒ 分片与 placement 不符 ⇒ fail-closed。
    """
    index = int(local_index)
    if not 0 <= index < len(local_layer_indices):
        raise NativeShardError(
            f"{where}: 分片带 layers.{index}，但 placement 只声明了 "
            f"{len(local_layer_indices)} 层（{list(local_layer_indices)[:8]}）"
            "⇒ 分片与 placement 不符"
        )
    return int(local_layer_indices[index])
