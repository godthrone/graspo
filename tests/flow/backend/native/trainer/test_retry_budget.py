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


def test_retry_criterion_is_out_of_the_loop(
    monkeypatch,
) -> None:
    """★ 组判据退出（2026-12-22 转正）⇒ 零方差组**不再重采**。

    「丢不丢这组」在 P5 下由 token 判据（``has_trainable_tokens``）决定，**不是** reward 的
    方差 ⇒ 判 ``TRAINABLE_NOT_CORRECT`` 而不是 ``RETRY``，重采样循环跑一次就结束。
    """
    source = _FakeRolloutSource([(0.4, 0.4)], rollout_max_retries=5)
    trainer = _trainer_stub(source, rollout_max_retries=5)

    trainer._sample_queue([object()], epoch=0)

    assert source.calls == 1, f"P5 下不得因为 reward 零方差重采，实际 rollout 了 {source.calls} 次"
    state = trainer.finished[0]
    assert len(state.attempts) == 1, "只有一次尝试（重采预算一次都没用）"
    assert state.attempts[0].decision.decision is GroupDecision.TRAINABLE_NOT_CORRECT
    assert state.attempts[0].decision.should_retry is False
