"""native 后端的 retry：零方差组**真的重新 rollout**，且预算耗尽后必然终结于 ``INVALID``。

native 侧本来就有真重采样循环（``flow/backend/native/trainer/trainer.py::_sample_queue``：
每轮把 ``should_retry`` 的 prompt **整组重新 rollout**，旧组丢弃），但一直没有测试钉住它。
本文件用**可控的假 rollout 源**（逐轮给不同 reward 分布）钉住两件事：

1. 零方差组 ⇒ 触发 retry ⇒ **第二次 rollout 被采用**（旧组不再进训练）；
2. 一直零方差 ⇒ 走满 ``rollout_max_retries`` 后**终结**（不死循环），最终判 ``INVALID``
   且留痕（attempts 全在、retry_count = 上限）。

第 2 条同时是我们对"模型一致做错"这一档的兜底：**要么换到有区分度的组，要么明确判无效**，
⛔ 不许既不换也不判、静默扔掉。
"""

from __future__ import annotations

from types import SimpleNamespace

from graspo.flow.backend.native.trainer import trainer as trainer_module
from graspo.ripple.group_decision import GroupDecision, classify_group
from graspo.ripple.monitoring.stats import QueuedSample

_TRAINER_CLS = trainer_module.GraspoFlowTrainer


class _FakeRolloutSource:
    """假 rollout 源：每次"rollout 一次"按顺序给出下一组 reward（用尽后重复最后一组）。

    组的规模固定为 G=2，内容分恒为 1.0（可解析），因此**判定只由 reward 分布决定**：
    全同分且未满分 ⇒ ``RETRY``；出现满分的差异 ⇒ ``TRAINABLE_MAX_CORRECT``。
    """

    def __init__(self, rounds: list[tuple[float, float]], *, rollout_max_retries: int) -> None:
        self.rounds = list(rounds)
        self.rollout_max_retries = rollout_max_retries
        self.calls = 0

    def __call__(self, active: list[QueuedSample], *, epoch: int) -> list[SimpleNamespace]:
        rewards = self.rounds[min(self.calls, len(self.rounds) - 1)]
        self.calls += 1
        records = []
        for state in active:
            decision = classify_group(
                list(rewards),
                [1.0] * len(rewards),
                retry_count=state.retry_count,
                rollout_max_retries=self.rollout_max_retries,
            )
            records.append(SimpleNamespace(decision=decision, rewards=list(rewards)))
        return records


def _trainer_stub(source: _FakeRolloutSource, *, rollout_max_retries: int):
    """只带 ``_sample_queue`` 所需协作者的最小替身（不触模型/GPU/分布式）。"""
    trainer = SimpleNamespace(
        config=SimpleNamespace(
            training=SimpleNamespace(rollout_max_retries=rollout_max_retries),
        ),
        _rollout_queue_attempt=lambda active, *, epoch: source(active, epoch=epoch),
        # 单卡语义：没有任何跨 rank 的待重试样（真机多卡走 WORLD MAX，见 trainer.py:474）。
        _collective_any_pending=lambda n_pending: False,
    )
    trainer.finished = []
    trainer._finalize_sample = lambda state, *, epoch: trainer.finished.append(state) or False
    trainer._sample_queue = lambda samples, *, epoch: _TRAINER_CLS._sample_queue(
        trainer, samples, epoch=epoch
    )
    return trainer


def test_zero_variance_group_triggers_a_real_rerollout_and_uses_the_second_group():
    """第一次零方差 ⇒ retry；第二次有区分度 ⇒ 被采用（旧组不进训练）。"""
    source = _FakeRolloutSource([(0.4, 0.4), (0.4, 1.0)], rollout_max_retries=5)
    trainer = _trainer_stub(source, rollout_max_retries=5)

    trainer._sample_queue([object()], epoch=0)

    assert source.calls == 2, "零方差组必须被**重新 rollout**（旧实现是直接 skip，只跑 1 次）"
    assert len(trainer.finished) == 1
    state = trainer.finished[0]
    assert state.retry_count == 1
    assert [attempt.decision.decision for attempt in state.attempts] == [
        GroupDecision.RETRY,
        GroupDecision.TRAINABLE_MAX_CORRECT,
    ]
    # 被采用的是**第二次** rollout 的 reward 分布（旧的那组不要了）
    assert list(state.attempts[-1].rewards) == [0.4, 1.0]


def test_retry_budget_terminates_in_invalid_without_looping_forever():
    """一直零方差 ⇒ 走满上限后终结，最终判 ``INVALID``，且每次尝试都留痕。"""
    source = _FakeRolloutSource([(0.4, 0.4)], rollout_max_retries=3)
    trainer = _trainer_stub(source, rollout_max_retries=3)

    trainer._sample_queue([object()], epoch=0)  # 不终结的话这里会一直转

    assert source.calls == 4, f"首跑 + 3 次重试 = 4 次 rollout，实际 {source.calls}"
    assert len(trainer.finished) == 1, "预算耗尽后必须终结（判 INVALID），不许无限重试"
    state = trainer.finished[0]
    assert state.retry_count == 3, "重试次数必须记账（= training.rollout_max_retries）"
    assert len(state.attempts) == 4, "每一次尝试都要留痕（记账，不许静默丢）"
    assert state.attempts[-1].decision.decision is GroupDecision.INVALID
    assert state.attempts[-1].decision.should_train is False
