"""Tests for training stats data structures —"""

import pytest

from graspo.core.schema import Sample
from graspo.ripple.monitoring.stats import (
    AttemptRecord,
    GraspoFlowEpochStats,
    GraspoFlowTrainStats,
    QueuedSample,
)


def _make_sample(msg: str = "hello"):
    return Sample(
        messages=[{"role": "user", "content": msg}],
        targets=[{"id": "t1", "output": {"content": {"key": "value"}}}],
    )


# ── GraspoFlowTrainStats ──────────────────────────────────────────────────


def test_train_stats_defaults():
    stats = GraspoFlowTrainStats()
    assert stats.total_groups == 0
    assert stats.retries == 0
    assert stats.invalid == 0
    assert stats.trainable == 0
    assert stats.no_trainable_token_groups == 0
    assert stats.optimized_steps == 0


def test_train_stats_can_be_updated():
    stats = GraspoFlowTrainStats()
    stats.total_groups += 10
    stats.trainable += 3
    stats.optimized_steps += 5
    assert stats.total_groups == 10
    assert stats.trainable == 3
    assert stats.optimized_steps == 5


def test_train_stats_skip_decomposition():
    """★ 分解只剩两桶 + token 判据的跳过数（`perfect_skipped` /
    `invalid_no_preference_gap` 已随组判据退出删除，2026-12-22 转正）。"""
    stats = GraspoFlowTrainStats(
        total_groups=100,
        trainable=70,
        invalid=30,
        no_trainable_token_groups=12,
    )
    assert stats.trainable + stats.invalid == 100, "组层面的两桶（其余桶已无产出者）"
    # ⚠ `no_trainable_token_groups` 是 **token 判据**的跳过数，与上面的组层面两桶
    #   不是同一个划分（那些组在 decision 层面仍记 trainable）⇒ 不参与加和。
    assert stats.no_trainable_token_groups == 12


# ── GraspoFlowEpochStats ──────────────────────────────────────────────────


def test_epoch_stats_defaults():
    stats = GraspoFlowEpochStats()
    assert stats.epoch == 0
    assert stats.samples_seen == 0
    assert stats.best_reward == 0.0


def test_epoch_stats_accumulate_reward():
    stats = GraspoFlowEpochStats()
    stats.reward_mean_sum += 0.8
    stats.reward_mean_sum += 0.9
    stats.content_mean_sum += 0.7
    assert stats.reward_mean_sum == pytest.approx(1.7)
    assert stats.content_mean_sum == pytest.approx(0.7)


def test_epoch_stats_tracks_best_reward():
    stats = GraspoFlowEpochStats()
    stats.best_reward = 0.0
    stats.best_reward = max(stats.best_reward, 0.5)
    stats.best_reward = max(stats.best_reward, 0.9)
    assert stats.best_reward == 0.9


def test_epoch_stats_counts_increment():
    stats = GraspoFlowEpochStats()
    stats.attempt_groups += 20
    stats.completion_count += 160  # G=8
    assert stats.attempt_groups == 20
    assert stats.completion_count == 160


# ── QueuedSample ──────────────────────────────────────────────────────────


def test_queued_sample_holds_reference():
    sample = _make_sample()
    queued = QueuedSample(sample=sample, retry_count=0)
    assert queued.sample is sample
    assert queued.retry_count == 0
    assert queued.attempts == []


def test_queued_sample_tracks_retry():
    queued = QueuedSample(sample=_make_sample(), retry_count=3)
    assert queued.retry_count == 3


# ── AttemptRecord ────────────────────────────────────────────────────────


def test_attempt_record_stores_rewards():
    record = AttemptRecord(
        sample=_make_sample(),
        generation=None,
        parsed_completions=[],
        rewards=[0.8, 0.9, 0.5, 1.0],
        content_scores=[0.8, 0.9, 0.5, 1.0],
        base_content_scores=[0.8, 0.9, 0.5, 1.0],
        all_right=[False, True, False, True],
        reward_details=[],
        decision="trainable_max_correct",
        retry_count=0,
        readable={},
        timing={},
    )
    assert len(record.rewards) == 4
    assert record.rewards[1] == 0.9
    assert record.all_right[1] is True
    assert record.all_right[0] is False


def test_attempt_record_decision():
    record = AttemptRecord(
        sample=_make_sample(),
        generation=None,
        parsed_completions=[],
        rewards=[1.0, 1.0, 1.0, 1.0],
        content_scores=[1.0, 1.0, 1.0, 1.0],
        base_content_scores=[1.0, 1.0, 1.0, 1.0],
        all_right=[True, True, True, True],
        reward_details=[],
        decision="perfect_skip",
        retry_count=0,
        readable={},
        timing={},
    )
    assert record.decision == "perfect_skip"


def test_train_stats_carry_the_token_gating_skip_counter():
    """★ token 判据的跳过数（转正后唯一的跳过理由）要能在检查点/摘要里活下来。

    转正后 ``decision.should_train`` 恒真（组判据退出）⇒「该跳的组跳了没」只剩
    ``no_trainable_token_groups`` 这一个读数 ⇒ 序列化必须带上它。
    """
    from graspo.ripple.monitoring.stats import (
        GraspoFlowEpochStats,
        GraspoFlowTrainStats,
        epoch_stats_from_dict,
        epoch_stats_to_dict,
        train_stats_from_dict,
        train_stats_to_dict,
    )

    train = GraspoFlowTrainStats()
    train.no_trainable_token_groups = 2
    assert train_stats_to_dict(train)["no_trainable_token_groups"] == 2
    assert train_stats_from_dict({"no_trainable_token_groups": 2}).no_trainable_token_groups == 2

    epoch = GraspoFlowEpochStats()
    epoch.no_trainable_token_groups = 3
    assert epoch_stats_to_dict(epoch)["no_trainable_token_groups"] == 3
    restored = epoch_stats_from_dict({"no_trainable_token_groups": 3})
    assert restored.no_trainable_token_groups == 3
    # ⛔ 既有字段的语义不变：默认仍是 0（老检查点读进来就是 0）
    assert GraspoFlowTrainStats().no_trainable_token_groups == 0
