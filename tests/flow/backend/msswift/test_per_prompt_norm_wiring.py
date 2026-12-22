"""每题梯度单位范数在 **msswift 路径**上的落点（设施层：取组 + 取 π）。

五条断言，一条对一个行为：
1. 答案位置的**列下标**取自「真拿到 ±1 的首 token」的字段（工具名 / 值字段各一个）；
2. **开关关**（默认）⇒ 一次模型前向都不多跑、一个指标都不多落、loss 与 HEAD 相同；
3. **开关开** ⇒ 这一题那一组行乘上 ``1/|G_RL|``，且 ``grpo_batch.advantages`` 一条都没被改；
4. 开着但映射/入参缺失 ⇒ 显式失败（⛔ 不静默退化成权重恒 1）；
5. ``padding_free`` / 不认识的 logits 帧 ⇒ 显式失败（⛔ 不猜行↔列映射）。
"""

from __future__ import annotations

import math
from collections import defaultdict
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from graspo.flow.adapter.contract import AlignmentError  # noqa: E402
from graspo.flow.backend.msswift import trainer as trainer_module  # noqa: E402
from graspo.flow.backend.msswift.per_prompt_norm import (  # noqa: E402
    attach_row_answer_columns,
    row_answer_columns,
)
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
TOOL_COLUMN = GOOD.index("robot_atomic_control")
VALUE_COLUMN = GOOD.index("逆时针旋转")
#: 这条 completion 还写了第二个参数（M016 的 GT 里没有它 ⇒ 它的 ±1 恒为 0）：
#: 「每个字段一个答案位置」的规则照样给它一个位置，它贡献 0，权重不受影响。
ANGLE_COLUMN = GOOD.index("16.9")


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


def _config(*, enabled: bool):
    from graspo.core.schema import GraspoConfig

    return GraspoConfig.model_validate(
        {"backend": "msswift", "training": {"per_prompt_unit_norm": enabled}}
    )


def _annotation(completion: str):
    return annotate(
        AnnotationInput(
            completion_text=completion,
            targets=TARGETS,
            tokenizer=_FakeTokenizer(),
            format_type="tool_call",
        )
    )


# ── 1. 答案位置的列下标 ────────────────────────────────────────────────────────
def test_row_answer_columns_are_the_first_scoring_token_of_each_field():
    completion = GOOD
    columns = list(range(len(completion)))
    filled = [0.0] * len(completion)
    filled[TOOL_COLUMN] = 1.0
    filled[VALUE_COLUMN] = 1.0
    assert row_answer_columns(
        completion_text=completion,
        annotation=_annotation(completion),
        advantages=filled,
        tokenizer=_FakeTokenizer(),
        format_type="tool_call",
        truncated_by_max=False,
        columns=columns,
    ) == [TOOL_COLUMN, VALUE_COLUMN, ANGLE_COLUMN]


def test_row_answer_columns_survive_a_fully_gated_row():
    """整行 a_t 全 0（位置被门控掉）⇒ 仍是这两个字段的首 token（贡献 0，⛔ 不跳过这题）。"""
    completion = GOOD
    assert row_answer_columns(
        completion_text=completion,
        annotation=_annotation(completion),
        advantages=[0.0] * len(completion),
        tokenizer=_FakeTokenizer(),
        format_type="tool_call",
        truncated_by_max=False,
        columns=list(range(len(completion))),
    ) == [TOOL_COLUMN, VALUE_COLUMN, ANGLE_COLUMN]


# ── 2/3. loss 上的落点 ────────────────────────────────────────────────────────
class _FakeModel:
    """只需要 ``__call__(**model_inputs).logits`` 与 ``.training``；记调用次数。"""

    def __init__(self, logits: torch.Tensor) -> None:
        self._logits = logits
        self.training = True
        self.calls = 0

    def __call__(self, **model_inputs):
        self.calls += 1
        return SimpleNamespace(logits=self._logits)


def _grpo_batch(*, mask, advantages, logits_to_keep, keys=None, columns=None):
    batch = SimpleNamespace(
        completion_mask=mask,
        old_per_token_logps=torch.zeros_like(mask),
        advantages=advantages,
        logits_to_keep=logits_to_keep,
    )
    if keys is not None:
        attach_row_answer_columns(batch, keys, columns)
    return batch


def _loss_stub(*, config, logps, model, padding_free=False):
    stub = SimpleNamespace(
        _graspo_config=config,
        _graspo=GraspoAlgorithmCore(
            reward_config=config.reward,
            policy_ratio_clip_eps=config.training.policy_ratio_clip_eps,
        ),
        _graspo_advantages_injected=True,
        _metrics={"train": defaultdict(list), "eval": defaultdict(list)},
        model=model,
        template=SimpleNamespace(padding_free=padding_free),
        _get_per_token_logps_and_entropies=(lambda m, mi, gb, compute_entropy=False: (logps, None)),
        _record_ratio_metrics=lambda *args, **kwargs: None,
    )
    stub._record_per_prompt_norm_metrics = lambda stats: (
        trainer_module.GraspoMsSwiftGRPOTrainer._record_per_prompt_norm_metrics(stub, stats)
    )
    return stub


def _inputs(*, rows: int, seq_len: int, written: list[int]):
    """``input_ids``：(rows, seq_len)，最后一列起的完成区写进 ``written`` 的 token id。"""
    input_ids = torch.zeros(rows, seq_len, dtype=torch.long)
    for row, token in enumerate(written):
        input_ids[row, -1] = token
    return {"input_ids": input_ids}


PI = [0.5, 0.3, 0.2, 0.0]
LOG_PI = [math.log(0.5), math.log(0.3), math.log(0.2), -100.0]


def _logits(*, rows: int, frame_rows: int):
    """两行的 logits：第 0 行是 π，第 1 行给个别的（它的 a_t 为 0，不参与定标）。"""
    logits = torch.tensor([LOG_PI] * (rows * frame_rows), dtype=torch.float32)
    return logits.reshape(rows, frame_rows, len(PI))


def test_switch_off_adds_no_forward_and_keeps_the_head_loss():
    """⛔ 默认关：不跑 π 前向、不落 per-prompt 指标、loss 与 HEAD 逐位相同。"""
    mask = torch.ones(2, 3)
    advantages = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    batch = _grpo_batch(mask=mask, advantages=advantages, logits_to_keep=3)
    model = _FakeModel(_logits(rows=2, frame_rows=4))
    stub = _loss_stub(config=_config(enabled=False), logps=torch.zeros(2, 3), model=model)
    loss, _ = trainer_module.GraspoMsSwiftGRPOTrainer._compute_loss_and_metrics(
        stub, model, _inputs(rows=2, seq_len=5, written=[0, 0]), batch
    )
    assert model.calls == 0, "开关关着不许有额外前向"
    assert float(loss) == pytest.approx(-1.0)  # ratio≡1 ⇒ 每 token loss = −adv，两行都参与
    assert not any(key.startswith("graspo/per_prompt") for key in stub._metrics["train"])


def test_switch_on_scales_the_prompt_group_and_leaves_the_advantages_alone():
    """开关开 ⇒ 题 A 的两行乘 1/|G_A|=1/√0.38，题 B（a_t 全 0）保持 1；a_t 一条没改。"""
    mask = torch.ones(2, 3)
    advantages = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    before = advantages.clone()
    batch = _grpo_batch(
        mask=mask,
        advantages=advantages,
        logits_to_keep=3,
        keys=["prompt-a", "prompt-b"],
        columns=[[0], [0]],
    )
    model = _FakeModel(_logits(rows=2, frame_rows=4))
    stub = _loss_stub(config=_config(enabled=True), logps=torch.zeros(2, 3), model=model)
    loss, _ = trainer_module.GraspoMsSwiftGRPOTrainer._compute_loss_and_metrics(
        stub, model, _inputs(rows=2, seq_len=5, written=[0, 0]), batch
    )
    assert model.calls == 1, "π 只跑一次前向"
    # 参与的只有第 0 行（题 B 那行 a_t 全 0）⇒ loss = −1 × w_A
    assert float(loss) == pytest.approx(-1.0 / math.sqrt(0.38), rel=1e-5)
    assert torch.equal(batch.advantages, before), "题级标量不许改任何一条 a_t"
    assert stub._metrics["train"]["graspo/per_prompt_norm_groups"] == [2.0]
    assert stub._metrics["train"]["graspo/per_prompt_norm_zero_norm_groups"] == [1.0]
    assert stub._metrics["train"]["graspo/per_prompt_weight_max_over_min"][0] == pytest.approx(
        1.0 / math.sqrt(0.38), rel=1e-5
    )


# ── 4/5. fail-closed ──────────────────────────────────────────────────────────
def test_switch_on_without_the_row_mapping_fails_loudly():
    """映射缺席 ⇒ 显式失败（⛔ 不退化成权重恒 1：那会让开/关的读数不可分）。"""
    mask = torch.ones(2, 3)
    batch = _grpo_batch(
        mask=mask,
        advantages=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        logits_to_keep=3,
    )
    model = _FakeModel(_logits(rows=2, frame_rows=4))
    stub = _loss_stub(config=_config(enabled=True), logps=torch.zeros(2, 3), model=model)
    with pytest.raises(AlignmentError, match="graspo_row_keys"):
        trainer_module.GraspoMsSwiftGRPOTrainer._compute_loss_and_metrics(
            stub, model, _inputs(rows=2, seq_len=5, written=[0, 0]), batch
        )


def test_padding_free_is_refused():
    mask = torch.ones(2, 3)
    batch = _grpo_batch(
        mask=mask,
        advantages=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        logits_to_keep=3,
        keys=["prompt-a", "prompt-b"],
        columns=[[0], [0]],
    )
    model = _FakeModel(_logits(rows=2, frame_rows=4))
    stub = _loss_stub(
        config=_config(enabled=True), logps=torch.zeros(2, 3), model=model, padding_free=True
    )
    with pytest.raises(AlignmentError, match="padding_free"):
        trainer_module.GraspoMsSwiftGRPOTrainer._compute_loss_and_metrics(
            stub, model, _inputs(rows=2, seq_len=5, written=[0, 0]), batch
        )


def test_an_unknown_logits_frame_is_refused():
    """logits 行数既不是 L+1 也不是 S ⇒ 不猜行↔列映射。"""
    mask = torch.ones(2, 3)
    batch = _grpo_batch(
        mask=mask,
        advantages=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        logits_to_keep=3,
        keys=["prompt-a", "prompt-b"],
        columns=[[0], [0]],
    )
    model = _FakeModel(_logits(rows=2, frame_rows=2))
    stub = _loss_stub(config=_config(enabled=True), logps=torch.zeros(2, 3), model=model)
    with pytest.raises(AlignmentError, match="帧不认识"):
        trainer_module.GraspoMsSwiftGRPOTrainer._compute_loss_and_metrics(
            stub, model, _inputs(rows=2, seq_len=5, written=[0, 0]), batch
        )


# ── 配置面的防呆 ──────────────────────────────────────────────────────────────
def test_the_knob_is_refused_where_nothing_consumes_it():
    """开着却没人消费 = 假配置 ⇒ 加载期就拒绝（§2.3）。"""
    from graspo.core.schema import GraspoConfig

    with pytest.raises(Exception, match="per_prompt_unit_norm"):
        GraspoConfig.model_validate(
            {"backend": "native", "training": {"per_prompt_unit_norm": True}}
        )


def test_the_knob_defaults_to_off():
    from graspo.core.schema import GraspoConfig

    config = GraspoConfig.model_validate({"backend": "msswift"})
    assert config.training.per_prompt_unit_norm is False
