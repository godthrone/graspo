"""End-to-end smoke test —  (CPU-only pipeline validation)."""

import json
from pathlib import Path

from graspo.core.schema import GraspoConfig
from graspo.flow.data_io import load_jsonl
from graspo.ripple.group_decision import (
    GroupDecision,
    classify_group,
    replay_ready,
)
from graspo.ripple.parsing.qwen_tool_parser import parse_qwen_tool_completion
from graspo.ripple.reward.reward import GraspoReward, RewardConfig

# ── Full pipeline: YAML config → data → reward → decision ───────────────────


def test_smoke_config_load_from_yaml():
    """Config loads and validates from the example YAML file."""
    config_path = Path("samples/configs/config_example.yaml")
    assert config_path.exists(), "samples/configs/config_example.yaml not found"
    cfg = GraspoConfig.from_yaml(config_path)
    assert cfg.backend == "native"
    assert cfg.training.seed == 42
    assert cfg.training.rollout_group_size == 8


def test_smoke_data_load():
    """Sample JSONL loads into valid Sample objects（现役冒烟数据集）。

    ★ 2026-09-28 夹具迁移：``samples/data/sample.jsonl`` 已在 c448696 被有意删除；
    README 指明的替代是 ``samples/data/json_output/train.jsonl``。本用例的断言本就是
    通用的（不依赖具体正文），故只换路径。
    """
    samples = load_jsonl(Path("samples/data/json_output/train.jsonl"))
    assert len(samples) >= 1
    for sample in samples:
        assert sample.messages
        assert sample.targets
        assert isinstance(sample.targets, list)
        assert len(sample.targets) >= 1
        output = sample.targets[0]["output"]
        assert "content" in output or "tool_calls" in output


def test_smoke_reward_on_sample_data():
    """Reward scoring runs on content-type targets."""
    config = RewardConfig(check_json_markdown=True, content_reward_weight=100.0)
    reward_fn = GraspoReward(config)

    targets = [
        {
            "id": "expected",
            "output": {"content": {"APN": "apn01", "fault_number": "99999000000"}},
        }
    ]

    # A "correct" completion that should score well
    good_completion = '```json\n{"APN":"apn01","fault_number":"99999000000"}\n```'
    result = reward_fn.score(good_completion, targets)
    assert result.reward >= 0.5, f"Good completion should score >= 0.5, got {result.reward}"
    assert result.all_right is True

    # A wrong completion should score lower
    wrong_completion = '```json\n{"APN":"wrong","fault_number":"wrong"}\n```'
    wrong_result = reward_fn.score(wrong_completion, targets)
    assert wrong_result.reward < result.reward, "Wrong completion should score lower"


def test_smoke_reward_poor_format_scores_lower():
    """Completions without JSON fences score lower."""
    config = RewardConfig(check_json_markdown=True)
    reward_fn = GraspoReward(config)

    targets = [
        {
            "id": "expected",
            "output": {"content": {"APN": "apn01", "fault_number": "99999000000"}},
        }
    ]

    good = '```json\n{"APN":"apn01","fault_number":"99999000000"}\n```'
    no_fence = '{"APN":"apn01","fault_number":"99999000000"}'  # missing ```

    good_result = reward_fn.score(good, targets)
    no_fence_result = reward_fn.score(no_fence, targets)
    assert no_fence_result.reward < good_result.reward, (
        f"Missing JSON fence should score lower: {no_fence_result.reward} >= {good_result.reward}"
    )


def test_smoke_reward_anti_useless_penalty():
    """Extra filler text reduces reward."""
    config = RewardConfig(check_json_markdown=True)
    reward_fn = GraspoReward(config)

    targets = [
        {
            "id": "expected",
            "output": {"content": {"APN": "apn01", "fault_number": "99999000000"}},
        }
    ]

    clean = '```json\n{"APN":"apn01","fault_number":"99999000000"}\n```'
    verbose = (
        "Let me think about this carefully...\n\n"
        "I believe the answer should be...\n\n"
        '```json\n{"APN":"apn01","fault_number":"99999000000"}\n```\n\n'
        "I hope this helps! Let me know if you need anything else."
    )

    clean_result = reward_fn.score(clean, targets)
    verbose_result = reward_fn.score(verbose, targets)
    # Verbose should score lower due to anti-useless penalty (same content)
    assert verbose_result.reward <= clean_result.reward, (
        f"Verbose should not score higher: {verbose_result.reward} > {clean_result.reward}"
    )


def test_smoke_reward_on_tool_call_sample():
    """Reward works on tool-call data（用现役工具调用样例）。

    ★ 2026-09-28 夹具迁移：``samples/data/sample_tool_call.jsonl`` 已在 c448696 被
    有意删除，现役样例是 ``samples/data/tool_call_mm/train.jsonl``。原用例把被删文件的
    正文（``query_device_status`` + 固定参数）写死成"正确回答"，迁移后必然不匹配。
    这里改为**从样例自身的 target 生成正确回答**——既证明奖励链路与真实样例一致，
    也不会随样例内容漂移而失效。
    """
    config = RewardConfig(check_json_markdown=False)
    reward_fn = GraspoReward(config)

    samples = load_jsonl(Path("samples/data/tool_call_mm/train.jsonl"))
    assert len(samples) >= 1
    sample = samples[0]
    assert sample.expects_tool_calls

    expected_call = sample.targets[0]["output"]["tool_calls"][0]
    good = f"<tool_call>{json.dumps(expected_call, ensure_ascii=False)}</tool_call>"
    # 必须过**真解析器**再评分：`score_parsed` 只看 `parsed.tool_calls`，喂裸字符串
    # 会得到空 tool_calls ⇒ `all_right` 恒 False，那样的断言是空断言。
    parsed = parse_qwen_tool_completion(good, expect_tool_calls=True)
    result = reward_fn.score_parsed(parsed, sample.targets, is_tool_call=True)
    assert result.all_right is True, f"照样例 target 作答必须判对，实际：{result}"
    assert result.reward >= 0, f"Tool call reward should be non-negative, got {result.reward}"


# ── Group classification pipeline ────────────────────────────────────────────


def test_smoke_group_classification_all_perfect_is_still_trainable():
    """★ All-perfect group: the group verdict no longer skips it (组不再是判定单位).

    2026-12-22 转正后 ``classify_group`` 只回答"最高分达没达标"（``trainable_max_correct``）；
    "这组训不训"由 token 判据 ``has_trainable_tokens`` 在 advantage 算完之后回答
    （全对组会被它整组跳过 —— 见 ``tests/ripple/annotation/test_token_gating.py``）。
    """
    rewards = [1.0, 1.0, 1.0, 1.0]
    content_scores = [1.0, 1.0, 1.0, 1.0]
    decision = classify_group(
        rewards,
        content_scores,
        retry_count=0,
        rollout_max_retries=5,
        perfect_skip_reward_threshold=1.0,
        best_completion_has_parse_error=False,
    )
    assert decision.decision == GroupDecision.TRAINABLE_MAX_CORRECT
    assert decision.should_train


def test_smoke_group_classification_trainable():
    """A group with reward variance and no parse error is trainable."""
    rewards = [0.0, 0.3, 0.7, 1.0]
    content_scores = [0.0, 0.3, 0.7, 1.0]
    decision = classify_group(
        rewards,
        content_scores,
        retry_count=0,
        rollout_max_retries=5,
        perfect_skip_reward_threshold=1.0,
        best_completion_has_parse_error=False,
    )
    assert decision.should_train
    assert decision.decision in (
        GroupDecision.TRAINABLE_MAX_CORRECT,
        GroupDecision.TRAINABLE_NOT_CORRECT,
    )


def test_smoke_group_classification_reject_unparseable():
    """An unparseable best completion is rejected (defense line)."""
    rewards = [0.0, 0.0, 0.3, 0.5]
    content_scores = [0.0, 0.0, 0.3, 0.5]
    decision = classify_group(
        rewards,
        content_scores,
        retry_count=0,
        rollout_max_retries=5,
        perfect_skip_reward_threshold=1.0,
        best_completion_has_parse_error=True,
        reject_unparseable_groups=True,
    )
    # ★ 2026-12-22 转正：parse error 不再触发 retry/invalid —— 不可解析组由 token 判据处理
    #   （纯散文拿到一个末尾 EOS 的 −1 ⇒ 仍可训，⛔ 不再整组丢弃）。
    assert not decision.should_retry
    assert decision.should_train


def test_smoke_group_classification_no_variance_is_still_trainable():
    """★ All identical rewards: no longer ``invalid_no_preference_gap`` (that bucket is gone)."""
    rewards = [0.5, 0.5, 0.5, 0.5]
    content_scores = [0.5, 0.5, 0.5, 0.5]
    decision = classify_group(
        rewards,
        content_scores,
        retry_count=0,
        rollout_max_retries=5,
        perfect_skip_reward_threshold=1.0,
        best_completion_has_parse_error=False,
    )
    assert decision.decision == GroupDecision.TRAINABLE_NOT_CORRECT
    assert decision.should_train


def test_smoke_replay_ready():
    """replay_ready triggers when buffer has enough experience."""
    assert replay_ready(0, 8, 8) is False
    assert replay_ready(63, 8, 8) is False
    assert replay_ready(64, 8, 8) is True
    assert replay_ready(100, 8, 8) is True
