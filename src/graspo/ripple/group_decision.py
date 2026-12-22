"""组分类决策与 reward 工具函数（GRASPO 算法核心，纯 CPU、零 torch）。

注意：历史上曾有"公式 A 质量加权 z-score advantage"（整个 completion 给一个
标量 advantage），已被 v0.20.0 起的**字符级标注驱动的 token 级 advantage**
（`ripple.annotation.advantages.compute_group_advantages`）取代——它只能给整条
completion 一个标量推力，无法像 token 级那样在错误的 token 上给负梯度。该旧函数
已移除，本模块只保留组分类决策与 reward 工具函数。

## ★★ P5（2026-12-21 口径，2026-12-22 转正）：组**不再是**判定单位

口径只有一处解释：``ripple.annotation.advantages`` 模块 docstring 的 P5 段（含出处）。
本模块读到的差别是：

- :func:`classify_group` **不再**产出 ``perfect_skip`` / ``invalid`` / ``retry`` —— 它只记录
  「最高分是否达标」（``trainable_max_correct`` / ``trainable_not_correct``）；
- 判"这组训不训"的唯一判据变成 :func:`has_trainable_tokens`（该组有没有非零 advantage 的
  token），由调用方（native ``_finalize_sample`` / msswift ``_compute_graspo_token_advantages``）
  在 advantage 算完之后判；
- ⚠ **只说 graspo 的 RETRY 谓词退出**：``plan_resample``（看 ``RETRY``）与 native 的
  ``_sample_queue`` 不再被它触发；msswift 的**上游**重采样（``dynamic_sample``，schema
  默认 ``True``、``max_resample_times=3``、谓词看 ``std == 0``）仍在，两臂对称。
"""

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class GroupDecision(StrEnum):
    """组决策取值。⚠ 只有最后两个 + 空组的 ``INVALID`` 还有产出者。

    ``RETRY`` 是**无产出者的保留位**：它被 msswift 的重采样谓词
    （``flow/backend/msswift/retry.py`` 的 ``is_resample_needed`` / ``plan_resample``）与
    native 的 ``_sample_queue`` 重试预算读着；那两处机构已在 2026-12-22 挂账（下一轮清）
    ⇒ 本次只删掉零引用的 ``perfect_skip`` / ``invalid_no_preference_gap``。
    """

    #: ⚠ 无产出者（2026-12-22 转正）；保留只为让挂账的重采样谓词还有得比。
    RETRY = "retry"
    #: 唯一还有产出者的"不训"取值：空 ``rewards``（没有组可判 = 接线/配置错误）。
    INVALID = "invalid"
    TRAINABLE_MAX_CORRECT = "trainable_max_correct"
    TRAINABLE_NOT_CORRECT = "trainable_not_correct"


class GroupSampleDecision(BaseModel):
    """组分类决策结果（不可变数据模型）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: GroupDecision
    reward_min: float
    reward_median: float
    reward_max: float
    reward_mean: float
    content_mean: float | None
    retry_count: int

    @property
    def should_retry(self) -> bool:
        """⚠ 恒 ``False``：``RETRY`` 已无产出者（2026-12-22 转正），见 ``GroupDecision`` 的说明。"""
        return self.decision == GroupDecision.RETRY

    @property
    def should_train(self) -> bool:
        return self.decision in {
            GroupDecision.TRAINABLE_MAX_CORRECT,
            GroupDecision.TRAINABLE_NOT_CORRECT,
        }

    @property
    def reward_max_median_gap(self) -> float:
        return self.reward_max - self.reward_median


def lower_median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sorted(float(value) for value in values)[(len(values) - 1) // 2]


def has_trainable_tokens(ragged_advantages: Sequence[Sequence[float]]) -> bool:
    """该组是否**至少有一个非零 advantage 的 token**（★ P5 下唯一的跳过理由）。

    负责人裁定：「理论上一组 8 个 rollout 可能产生不了几个能训练的 token，但这个不应该
    影响优化方向。」⇒ 组少 token 不是不训的理由；**一个都没有**才是不训的理由。

    判据与 loss 的分母**同一个**（``ripple/loss.py``：「参与训练的 token 数」
    = ``advantage != 0`` 的个数）⇒ 「跳过」与「分母为 0」不会各说各话。

    :param ragged_advantages: 组内逐条 per-token advantage（``compute_group_advantages`` 的
        输出，ragged）。空列表 / 全 0 ⇒ ``False``。
    """
    return any(float(value) != 0.0 for row in ragged_advantages for value in row)


def classify_group(
    rewards: Sequence[float],
    content_scores: Sequence[float],
    *,
    retry_count: int,
    rollout_max_retries: int,
    perfect_skip_reward_threshold: float = 1.0,
    best_completion_has_parse_error: bool = False,
    reject_unparseable_groups: bool = True,
) -> GroupSampleDecision:
    """Classify a rollout group into a training decision.

    When ``reject_unparseable_groups`` is True and the best-scoring completion
    has parse errors (invalid JSON, unclosed fences, tool-call count mismatch,
    etc.), the group is rejected — this is a **defense line** (fail-closed),
    not a fallback.  Unparseable completions are invalid data that cannot produce
    meaningful training signals; blocking them at the boundary prevents noise
    from entering the training pipeline.

    ★★ **2026-12-22 转正**：上面这套组判据（perfect-skip /
    retry / invalid）**全部退出决策**，本函数只回答"最高分达没达标"（``should_train`` 恒真）。
    空 `rewards` 照旧返回 ``invalid``（没有组可判，属配置/接线错误）。
    口径与"唯一跳过理由"见:func:`has_trainable_tokens` 与 ``advantages`` 的 P5 段。
    """
    values = [float(reward) for reward in rewards]
    if not values:
        return GroupSampleDecision(
            decision=GroupDecision.INVALID,
            reward_min=0.0,
            reward_median=0.0,
            reward_max=0.0,
            reward_mean=0.0,
            content_mean=None,
            retry_count=retry_count,
        )

    reward_min = min(values)
    reward_max = max(values)
    reward_median = lower_median(values)
    reward_mean = sum(values) / len(values)
    content_mean = (
        sum(float(score) for score in content_scores) / len(content_scores)
        if content_scores
        else None
    )

    # ★★ 组**不是**判定单位（2026-12-21 口径，2026-12-22 转正）：perfect-skip / retry /
    #   invalid 三条组判据全部退出 ⇒ 本函数只回答"最高分达没达标"（``should_train`` 恒真）。
    #   「该不该训这组」的问法整个消失：唯一的跳过理由 = 该组没有任何非零 advantage 的
    #   token（:func:`has_trainable_tokens`），由调用方在 advantage 算完之后判。
    #   ⚠ msswift 侧上游的 `std == 0` 重采样（``dynamic_sample``）仍在，与 graspo 无关。
    decision = (
        GroupDecision.TRAINABLE_MAX_CORRECT
        if reward_max >= perfect_skip_reward_threshold
        else GroupDecision.TRAINABLE_NOT_CORRECT
    )

    return GroupSampleDecision(
        decision=decision,
        reward_min=reward_min,
        reward_median=reward_median,
        reward_max=reward_max,
        reward_mean=reward_mean,
        content_mean=content_mean,
        retry_count=retry_count,
    )


def replay_buffer_optimize_threshold(
    rollout_queue_batch_size: int,
    rollout_group_size: int,
) -> int:
    """Replay 触发阈值 = 一次 rollout queue 的 prompt 数 × 每组 completion 数。

    语义：一个 rollout queue（rollout_queue_batch_size 个 prompt × G 条/组）恰好
    触发一次 optimize——队列节奏与训练微批大小（gradient_accumulation_micro_batches）
    解耦：队列可保持大吞吐（rollout 显存由 micro_batch_size 决定），训练
    forward 微批可单独调小（显存由 micro_batch_size 决定）。
    """
    return int(rollout_queue_batch_size) * int(rollout_group_size)


def replay_ready(
    replay_size: int,
    rollout_queue_batch_size: int,
    rollout_group_size: int,
) -> bool:
    return int(replay_size) >= replay_buffer_optimize_threshold(
        rollout_queue_batch_size,
        rollout_group_size,
    )


def group_stats(rewards: list[float]) -> dict[str, float | int]:
    """计算一组 reward 的统计摘要。"""
    if not rewards:
        return {"count": 0, "min": 0.0, "median": 0.0, "max": 0.0, "mean": 0.0, "range": 0.0}
    minimum = min(rewards)
    maximum = max(rewards)
    return {
        "count": len(rewards),
        "min": minimum,
        "median": lower_median(rewards),
        "max": maximum,
        "mean": sum(rewards) / len(rewards),
        "range": maximum - minimum,
    }
