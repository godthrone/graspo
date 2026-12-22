"""P5（逐位置门控，2026-12-22 转正为唯一口径）在 **msswift 路径**上的落点。

四条断言（``tests/ripple/annotation/test_token_gating.py`` 管算法层，本文件管接线）：

1. 整组全对 ⇒ 每个位置都被门控掉 ⇒ **没有任何非零 advantage** ⇒ 这组进
   ``_graspo_skipped_keys``（P5 下**唯一**的跳过理由），并记进
   ``_graspo_no_trainable_token_groups``（指标 ``graspo/no_trainable_token_groups``）；
2. 组判据不再拦组（2026-12-22 转正）：同一批 rewards 不再判 ``perfect_skip``，
   判 ``trainable_max_correct``、由 1 的 token 判据决定训不训；
3. 有分歧的组照旧产出非零 advantage（工具名写错那条吃 −1）；
5. 多进程（``world_size > 1``）下 P5 **照常可用**：msswift 按整组分片 ⇒ 整组在本进程
   （native 侧切的是组内 rollout 槽位，那才需要跨卡会合，见 ``advantages`` 的 P5 段）。

⛔ 不改任何阈值/超参：本文件只用环境变量切换开关。
"""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from graspo.ripple.algorithm_core import GraspoAlgorithmCore  # noqa: E402
from graspo.ripple.annotation.labeler import AnnotationInput, annotate  # noqa: E402

TARGETS = [
    {
        "output": {
            "tool_calls": [
                {
                    "name": "robot_atomic_control",
                    "arguments": {"action_type": "逆时针旋转", "angle_deg": 16.9},
                }
            ]
        }
    }
]
GOOD = (
    "<tool_call>\n<function=robot_atomic_control>\n<parameter=action_type>\n"
    "逆时针旋转\n</parameter>\n<parameter=angle_deg>\n16.9\n</parameter>\n</function>\n"
    "</tool_call>"
)
WRONG_NAME = GOOD.replace("robot_atomic_control", "extend_arm")


class _FakeTokenizer:
    """每字符一个 token 的假分词器（与既有 wiring 测试同一模式）。"""

    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) % 1000 for char in text]

    def __call__(self, text: str, return_offsets_mapping: bool = False, **kwargs):
        ids = self.encode(text)
        offsets = [(i, i + 1) for i in range(len(text))]

        class _Encoding:
            input_ids = ids
            offset_mapping = offsets

            @staticmethod
            def get(key, default=None):
                return getattr(_Encoding, key, default)

        return _Encoding()


def _config():
    from graspo.core.schema import GraspoConfig

    return GraspoConfig.model_validate({"backend": "msswift"})


def _annotate(completion: str):
    return annotate(
        AnnotationInput(
            completion_text=completion,
            targets=TARGETS,
            tokenizer=_FakeTokenizer(),
            format_type="tool_call",
        )
    )


def _sample(request_id: str, completion: str, prompt_id: str = "p1") -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        prompt_id=prompt_id,
        is_truncated=False,
        messages=[{"role": "assistant", "content": completion}],
        extra={"targets": json.dumps(TARGETS)},
    )


def _decision_stub() -> SimpleNamespace:
    """只带 ``_compute_graspo_token_advantages`` 所需状态的最小对象（同 skipped 测试）。"""
    from graspo.flow.backend.msswift import trainer as trainer_module

    config = _config()
    stub = SimpleNamespace(
        _graspo_config=config,
        _graspo=GraspoAlgorithmCore(
            reward_config=config.reward,
            policy_ratio_clip_eps=config.training.policy_ratio_clip_eps,
        ),
        num_generations=2,
        reward_weights=torch.ones(1, dtype=torch.float32),
        _graspo_annotations={},
        _graspo_completion_text={},
        _graspo_token_advantages={},
        _graspo_skipped_keys=set(),
        _graspo_group_decisions=[],
        _graspo_injection_failures=0,
        _graspo_retry_counts={},
        _resolve_tokenizer=lambda: _FakeTokenizer(),
        _completion_text=lambda sample: trainer_module.GraspoMsSwiftGRPOTrainer._completion_text(
            stub, sample
        ),
        _warn_injection=lambda reason: trainer_module.GraspoMsSwiftGRPOTrainer._warn_injection(
            stub, reason
        ),
        _annotate_with_graspo=lambda samples: (
            trainer_module.GraspoMsSwiftGRPOTrainer._annotate_with_graspo(stub, samples)
        ),
        _ensure_annotations=lambda samples: (
            trainer_module.GraspoMsSwiftGRPOTrainer._ensure_annotations(stub, samples)
        ),
        _graspo_classify_groups=lambda groups, rewards: (
            trainer_module.GraspoMsSwiftGRPOTrainer._graspo_classify_groups(stub, groups, rewards)
        ),
        _compute=trainer_module.GraspoMsSwiftGRPOTrainer._compute_graspo_token_advantages,
    )
    return stub


def _run(completions: list[str], rewards: list[list[float]]) -> SimpleNamespace:
    stub = _decision_stub()
    samples = [_sample(f"r{index}", text) for index, text in enumerate(completions, start=1)]
    for sample, text in zip(samples, completions, strict=True):
        stub._graspo_annotations[sample.request_id] = _annotate(text)
        stub._graspo_completion_text[sample.request_id] = text
    stub._compute(stub, samples, torch.tensor(rewards, dtype=torch.float32))
    return stub


# ══════════════════════════════════════════════════════════════════════════════
# 1. 整组全对 ⇒ 无任何非零 advantage ⇒ 跳过（P5 下唯一的跳过理由）
# ══════════════════════════════════════════════════════════════════════════════


def test_all_correct_group_is_skipped_by_the_token_criterion() -> None:
    """★ 8 条/2 条全对 ⇒ 每个位置都被门控掉 ⇒ 这组只留下"没 token 可训"这一个跳过理由。"""
    stub = _run([GOOD, GOOD], [[1.0], [1.0]])
    assert stub._graspo_skipped_keys == {"r1", "r2"}, "零可训 token 的组必须登记成跳过"
    assert stub._graspo_token_advantages == {}, "跳过的组不得产出训练信号"


def test_group_judge_no_longer_decides() -> None:
    """★ 组不再是判定单位（2026-12-22 转正）：同一批 rewards 不再判 perfect_skip。

    旧口径下「整组全对 ⇒ perfect_skip（整组不训）」；现在 ``should_train`` 恒真，
    「训不训」由 token 判据（:func:`has_trainable_tokens`）在 advantage 算完后回答。
    """
    decision = _run([GOOD, GOOD], [[1.0], [1.0]])._graspo_group_decisions[0][3]
    assert decision.decision.value == "trainable_max_correct"
    assert decision.should_train is True and decision.should_retry is False


def test_divergent_group_keeps_its_tokens_under_gating() -> None:
    """有分歧的组照旧训：工具名写对 +1、写错 −1（⛔ 不因 token 少而跳过）。"""
    stub = _run([GOOD, WRONG_NAME], [[1.0], [0.0]])
    assert stub._graspo_skipped_keys == set(), "有可训 token 的组不得被跳过"
    assert set(stub._graspo_token_advantages) == {"r1", "r2"}
    advantages = stub._graspo_token_advantages
    assert sum(advantages["r1"]) == pytest.approx(20.0), "写对的那条只剩工具名那 20 个 token"
    assert sum(advantages["r2"]) == pytest.approx(-10.0), "写错的那条只剩名字那段 −1"


def test_gated_group_skip_is_counted() -> None:
    """★ token 判据的跳过必须**能被观测到**（``graspo/no_trainable_token_groups``）。

    转正后 ``decision.should_train`` 恒真 ⇒ decision 层面没有"跳过"这回事，
    这个计数器是唯一读数。
    """
    skipped = _run([GOOD, GOOD], [[1.0], [1.0]])
    assert skipped._graspo_no_trainable_token_groups == 1, "整组全对 ⇒ 按 token 判据跳过 1 组"
    trainable = _run([GOOD, WRONG_NAME], [[1.0], [0.0]])
    assert trainable._graspo_no_trainable_token_groups == 0, "有可训 token 的组不计数"


def test_gating_does_not_depend_on_the_process_group_size() -> None:
    """★ msswift 的 ``dp>1`` 不需要跨进程载荷 ⇒ P5 的判据**不看 world size**。

    理由（不是放水）：msswift 是**整组分片**——``msswift.group_sharding`` 的 V1「每进程本地批
    恰为 k 个完整组」由 ``steps_per_generation_for``（``_config_mapping.py`` 已接线）构造性
    保证，``_rollout_groups`` 也在本地切组并机核每组件数 ⇒ **整组就在本进程**，
    逐位置门控直接可用。（native 侧切的是**组内的 rollout 槽位**，那才需要跨卡会合。）

    ⚠ 这条是**源码级**断言（多进程 msswift 跑不起来：本机未装 ms-swift）；"整组没被切开"
    由 ``tests/flow/backend/msswift/test_p5_group_sharding_alignment_retry.py`` 的 V1 用例钉住。
    """
    from graspo.flow.backend.msswift import trainer as trainer_module

    source = inspect.getsource(
        trainer_module.GraspoMsSwiftGRPOTrainer._compute_graspo_token_advantages
    )
    assert "whole rollout group in one process" not in source, "P5 不再按 world size 拒绝多进程"
    assert "requires the whole rollout group" not in source, "同上：那条守卫已删"
