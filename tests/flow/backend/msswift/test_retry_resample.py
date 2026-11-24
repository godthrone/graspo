"""★ 缺陷 B：``retry`` 必须**真的重新 rollout 一组**（旧组丢弃），而不是静默 skip。

负责人的判据：

    「这啥情况？retry 应该是重新 rollout 一组，之前的组不要了才对，改了。」

改前的机制缺陷：``classify_group`` 判 ``RETRY`` 只意味着"本批不训"——
``_graspo_retry_counts`` 从初始化到结束**从未被写入**，``retry_count`` 恒 0 ⇒ 这一档永远
不重采样、也永远不升级成 ``INVALID`` ⇒ **零方差组（模型一致做错）被永久的 skip 掉**。

改后（复用上游 DAPO 重采样，只换谓词）：
1. ``compute_std`` 把 ``RETRY`` 的组的 std 置 0 ⇒ 上游 ``_dynamic_sampling`` 换掉这一组；
2. ``_graspo_retry_counts`` 在谓词处**真的被写**（每批复位，按组实例键）；
3. 预算耗尽（上游换不到）⇒ 计数顶到上限 ⇒ 下游判 ``INVALID`` 并记账。

本文件只测**逻辑**（CPU、零 ms-swift、不跑生成）：假 rollout 源 = 逐轮给不同 reward 分布。
上游的生成/切片/集合由 ms-swift 自己负责，本机没装它（``import swift`` 缺席），
那些只能在真机上验。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from graspo.core.schema import GraspoConfig  # noqa: E402
from graspo.flow.backend.msswift import trainer as trainer_module  # noqa: E402
from graspo.ripple.algorithm_core import GraspoAlgorithmCore  # noqa: E402
from graspo.ripple.group_decision import GroupDecision  # noqa: E402

_TRAINER_CLS = trainer_module.GraspoMsSwiftGRPOTrainer
_SAMPLE_KEY = trainer_module._sample_key

#: graspo 归一化目标（D4 数据契约）：GT 值放在 ``output.content`` 下。
_TARGETS = [{"id": None, "output": {"content": {"answer": "4"}, "reasoning": None}}]

#: 结构可解析的 completion（标注里有 S/V ⇒ ``content_scores`` 为 1.0，不会走
#: ``is_uniform_partial_content`` 那条无效分支）。内容差异不影响本文件的判据——
#: reward 来自下面显式构造的奖励表，不是真打分。
_PARSEABLE = '```json\n{{"answer": "{value}"}}\n```'


class _FakeTokenizer:
    """每字符一个 token 的假分词器（与既有 wiring 测试同一模式）。"""

    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) % 1000 for c in text]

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


# ── 假 rollout 源：一次"rollout 一组" = 一组同 prompt 的 G 条样本 + 它的奖励行 ──


def _rollout_group(
    prompt_id: str, *, request_ids: tuple[str, str], rewards: tuple[float, float]
) -> SimpleNamespace:
    """造一组 rollout（G=2）与它的奖励表（``[G, 1]``，与上游 ``rewards_per_func`` 同形）。"""
    samples = [
        SimpleNamespace(
            request_id=request_id,
            prompt_id=prompt_id,
            is_truncated=False,
            messages=[{"role": "assistant", "content": _PARSEABLE.format(value=index)}],
            extra={"targets": json.dumps(_TARGETS)},
        )
        for index, request_id in enumerate(request_ids)
    ]
    table = torch.tensor([[reward] for reward in rewards], dtype=torch.float32)
    return SimpleNamespace(samples=samples, table=table)


def _trainer_stub(*, rollout_max_retries: int = 2, trainer_cls=_TRAINER_CLS):
    """只带 retry 链路所需状态的真实 trainer 实例（``__new__`` 绕开 ms-swift ``__init__``）。

    用**真实例**而不是 ``SimpleNamespace``：被测方法内部会 ``self.method(...)``，且
    ``compute_std`` 要 ``super()``（只对真实例成立）。
    """
    config = GraspoConfig.model_validate(
        {"backend": "msswift", "training": {"rollout_max_retries": rollout_max_retries}}
    )
    trainer = trainer_cls.__new__(trainer_cls)
    state = {
        "_graspo_config": config,
        "_graspo": GraspoAlgorithmCore(
            reward_config=config.reward,
            policy_ratio_clip_eps=config.training.policy_ratio_clip_eps,
        ),
        "num_generations": 2,
        "reward_weights": torch.ones(1, dtype=torch.float32),
        "_graspo_annotations": {},
        "_graspo_completion_text": {},
        "_graspo_token_advantages": {},
        "_graspo_skipped_keys": set(),
        "_graspo_group_decisions": [],
        "_graspo_injection_failures": 0,
        "_graspo_retry_counts": {},
        "_graspo_retry_pending_groups": set(),
        "_graspo_retry_resampled_groups": 0,
        "_graspo_retry_exhausted_groups": 0,
        "_resolve_tokenizer": lambda: _FakeTokenizer(),
    }
    for name, value in state.items():
        setattr(trainer, name, value)
    # 绑定被测/被调方法（真实例上绑成实例属性，避免依赖完整 ``__init__`` 的装配）。
    trainer._completion_text = lambda sample: _TRAINER_CLS._completion_text(trainer, sample)
    trainer._warn_injection = lambda reason: _TRAINER_CLS._warn_injection(trainer, reason)
    trainer._annotate_with_graspo = lambda samples: _TRAINER_CLS._annotate_with_graspo(
        trainer, samples
    )
    trainer._ensure_annotations = lambda samples: _TRAINER_CLS._ensure_annotations(
        trainer, samples
    )
    trainer._classify = lambda groups, rewards: _TRAINER_CLS._graspo_classify_groups(
        trainer, groups, rewards
    )
    trainer._retry_flags = lambda samples, rewards: _TRAINER_CLS._graspo_retry_resample_flags(
        trainer, samples, rewards
    )
    trainer._settle = lambda samples: _TRAINER_CLS._graspo_settle_retry_outcome(trainer, samples)
    return trainer


def _groups(samples):
    return trainer_module._rollout_groups(samples, 2)


def _decide(trainer, group: SimpleNamespace):
    """用同一份计数跑分类（= 下游 ``_compute_graspo_token_advantages`` 走的那条）。"""
    rewards = {
        _SAMPLE_KEY(sample): float(row[0])
        for sample, row in zip(group.samples, group.table.tolist(), strict=True)
    }
    return trainer._classify(_groups(group.samples), rewards)[0].decision


# ── ① 零方差 ⇒ 要求重采样；有方差 ⇒ 不动 ─────────────────────────────────────


def test_zero_variance_group_is_flagged_for_resampling():
    """零方差组（8 条同分、都不对）必须被标成"要重采样"，且计数真的被写。"""
    trainer = _trainer_stub()
    group = _rollout_group("p0", request_ids=("a0", "a1"), rewards=(0.4, 0.4))

    flags = trainer._retry_flags(group.samples, group.table)

    assert flags == [True, True], "零方差组没有任何一条被要求重采样 ⇒ retry 又退化成 skip"
    assert trainer._graspo_retry_counts == {_SAMPLE_KEY(group.samples[0]): 1}
    assert trainer._graspo_retry_pending_groups == {_SAMPLE_KEY(group.samples[0])}


def test_group_with_reward_variance_is_not_flagged():
    """★ 阳性对照：有区分度的组（有全对的一条）不得被重采样。"""
    trainer = _trainer_stub()
    group = _rollout_group("p0", request_ids=("b0", "b1"), rewards=(0.4, 1.0))

    assert trainer._retry_flags(group.samples, group.table) == [False, False]
    assert trainer._graspo_retry_counts == {}
    assert _decide(trainer, group).should_train is True


# ── ② 零方差 ⇒ 重采样 ⇒ 第二组被采用（假 rollout 源给两轮不同分布）──────────────


def test_retry_discards_old_group_and_uses_the_second_rollout():
    """第一次零方差 ⇒ 触发 retry；第二次有方差 ⇒ 被采用；``retry_counts`` 递增。"""
    trainer = _trainer_stub()
    first = _rollout_group("p0", request_ids=("c0", "c1"), rewards=(0.4, 0.4))

    assert trainer._retry_flags(first.samples, first.table) == [True, True]
    old_key = _SAMPLE_KEY(first.samples[0])
    assert trainer._graspo_retry_counts[old_key] == 1, "重采样后计数必须递增（旧实现恒 0）"

    # 「上游重采样」= 丢掉旧组、换一整组新的进来（新 prompt、新 request_id、条数不变）
    second = _rollout_group("p1", request_ids=("d0", "d1"), rewards=(0.4, 1.0))
    assert trainer._retry_flags(second.samples, second.table) == [False, False]

    trainer._settle(second.samples)

    assert len(second.samples) == len(first.samples), "重采样是替换而不是追加（V5）"
    assert trainer._graspo_retry_resampled_groups == 1
    assert trainer._graspo_retry_exhausted_groups == 0
    assert _SAMPLE_KEY(first.samples[0]) not in {_SAMPLE_KEY(s) for s in second.samples}
    decision = _decide(trainer, second)
    assert decision.should_train is True
    assert GroupDecision.RETRY != decision.decision


# ── ③ 上限：换不到 ⇒ 判 INVALID 并记账，且不再要求重采样（不死循环）────────────


def test_exhausted_retry_budget_marks_group_invalid_with_accounting():
    """内容攒不到就换不到：上游 ``max_resample_times`` 用完后必须落到 ``INVALID`` 并记账。"""
    trainer = _trainer_stub(rollout_max_retries=2)
    original = _rollout_group("p0", request_ids=("e0", "e1"), rewards=(0.4, 0.4))

    # 首跑 + 两轮重采样，每轮都是零方差（模型"一致做错"，换到哪一批都一样）
    assert trainer._retry_flags(original.samples, original.table) == [True, True]
    for index in range(2):
        rolled = _rollout_group(
            f"p{index + 1}", request_ids=(f"f{index}0", f"f{index}1"), rewards=(0.4, 0.4)
        )
        assert trainer._retry_flags(rolled.samples, rolled.table) == [True, True]

    # 上游换不到 ⇒ 退回原始批
    trainer._settle(original.samples)

    assert trainer._graspo_retry_resampled_groups == 2, "两轮换进来的组都被丢弃，必须记账"
    assert trainer._graspo_retry_exhausted_groups == 1, "预算耗尽必须记账（不许静默 skip）"

    key = _SAMPLE_KEY(original.samples[0])
    assert trainer._graspo_retry_counts[key] == trainer._graspo_config.training.rollout_max_retries

    decision = _decide(trainer, original)
    assert decision.decision is GroupDecision.INVALID
    assert decision.should_train is False
    assert decision.retry_count == trainer._graspo_config.training.rollout_max_retries

    # ★ 不死循环的判据：计数顶到上限后，**不再**要求重采样。
    assert trainer._retry_flags(original.samples, original.table) == [False, False]


# ── ④ 谓词接线：``compute_std`` 返回 0 ⇒ 上游会把这组换掉 ────────────────────


def test_compute_std_zeroes_retry_groups_so_upstream_resamples_them():
    """``compute_std`` 是上游 DAPO 的谓词入口：``0`` = 这组没区分度、换掉。

    上游 ``_dynamic_sampling`` 用 ``valid_mask = rewards_std > 0`` 决定"保留谁"，
    所以"RETRY 的组返回 0"就是"RETRY 的组交给上游重采样"。
    """

    class _UpstreamStandIn:
        """ms-swift ``GRPOTrainer.compute_std`` 的替身（只回一个非零常量 std）。"""

        def compute_std(self, samples, rewards_per_func):
            return torch.full((len(samples),), 0.5, dtype=torch.float64)

    # 子类把上游替身**插在** graspo 训练器之后 ⇒ ``super().compute_std`` 命中替身
    # （不靠改 ``__bases__``：CPython 不许把 object 的基换成普通类，deallocator 不同）。
    class _TrainerWithStandIn(_TRAINER_CLS, _UpstreamStandIn):
        pass

    trainer = _trainer_stub(trainer_cls=_TrainerWithStandIn)
    retry_group = _rollout_group("p0", request_ids=("g0", "g1"), rewards=(0.4, 0.4))
    kept_group = _rollout_group("p1", request_ids=("h0", "h1"), rewards=(0.4, 1.0))

    retry_std = _TrainerWithStandIn.compute_std(trainer, retry_group.samples, retry_group.table)
    kept_std = _TrainerWithStandIn.compute_std(trainer, kept_group.samples, kept_group.table)

    assert retry_std.tolist() == [0.0, 0.0], "零方差组没被置 0 ⇒ 上游不会重采样它"
    assert kept_std.tolist() == [0.5, 0.5], "★ 阳性对照：有区分度的组必须保持原 std"
