"""公式 A 纯 CPU 算法（graspo.ripple.group_decision，零 torch）的单元测试。"""

from graspo.ripple.group_decision import (
    GroupDecision,
    classify_group,
    lower_median,
    replay_buffer_optimize_threshold,
    replay_ready,
)


def test_lower_median_matches_original_even_group_rule():
    assert lower_median([0.0, 0.2, 0.4, 1.0]) == 0.2


def test_no_right_preference_gap_trains_before_retry():
    decision = classify_group(
        [0.1, 0.2],
        [0.1, 0.2],
        retry_count=0,
        rollout_max_retries=5,
    )

    assert decision.decision == GroupDecision.TRAINABLE_NOT_CORRECT
    assert decision.should_train


def test_trainable_max_correct_after_retry_success():
    decision = classify_group(
        [0.1, 1.0],
        [0.1, 1.0],
        retry_count=1,
        rollout_max_retries=5,
    )

    assert decision.decision == GroupDecision.TRAINABLE_MAX_CORRECT
    assert decision.should_train


def test_reject_unparseable_groups_when_false_trains_despite_parse_error():
    """When defense line is off, parse errors don't trigger retry/invalid."""
    decision = classify_group(
        [0.1, 0.2],
        [0.1, 0.2],
        retry_count=5,
        rollout_max_retries=5,
        best_completion_has_parse_error=True,
        reject_unparseable_groups=False,
    )
    # Falls through to normal decision logic (not RETRY/INVALID from parse error)
    assert decision.decision not in (GroupDecision.RETRY, GroupDecision.INVALID)


def test_replay_buffer_optimize_threshold_uses_queue_batch_times_rollout_group():
    # 阈值 = rollout queue 的 prompt 数 × 每组 completion 数（与训练微批解耦）
    assert (
        replay_buffer_optimize_threshold(
            rollout_queue_batch_size=4,
            rollout_group_size=8,
        )
        == 32
    )
    assert (
        replay_buffer_optimize_threshold(
            rollout_queue_batch_size=8,
            rollout_group_size=8,
        )
        == 64
    )
    assert replay_ready(
        replay_size=32,
        rollout_queue_batch_size=4,
        rollout_group_size=8,
    )
    assert not replay_ready(
        replay_size=31,
        rollout_queue_batch_size=4,
        rollout_group_size=8,
    )
