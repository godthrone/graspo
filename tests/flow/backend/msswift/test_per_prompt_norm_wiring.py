"""每题梯度单位范数在 **msswift 路径**上的落点（设施层：取组 + 取 π）。

断言与行为一一对应：
1. 答案位置的**列下标**取自「真拿到 ±1 的首 token」的字段（工具名 / 值字段各一个）；
2. **开关关**（默认）⇒ 一次模型前向都不多跑、一个指标都不多落、loss 与 HEAD 相同；
3. **开关开** ⇒ 这一题那一组行乘上 ``1/|G_RL|``，且 ``grpo_batch.advantages`` 一条都没被改；
4. 开着但映射/入参缺失 ⇒ 显式失败（⛔ 不静默退化成权重恒 1）；
5. ``padding_free`` / 不认识的 logits 帧 ⇒ 显式失败（⛔ 不猜行↔列映射）；
6. ★ **同一题的 8 行必须进同一个桶**（⛔ 分桶键不能用逐条 ``request_id``）——
   2026-12-23 真机实测的阻断 bug：``per_prompt_norm_groups=8`` 而 ``groups_seen=1``、
   ``|G_RL|`` 掉到 2.9e-07、``w_max/w_min`` 4.425（应当 1.0）；
7. ★ ``per_prompt_norm_groups == 本批组数``（``groups_seen`` 口径）——分桶数与组数不一致
   就是那个 bug 的签名。
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from graspo.flow.adapter.contract import AlignmentError  # noqa: E402
from graspo.flow.backend.msswift import trainer as trainer_module  # noqa: E402
from graspo.flow.backend.msswift.per_prompt_norm import (  # noqa: E402
    ANSWER_POSITIONS_ATTR,
    ROW_GROUP_KEYS_ATTR,
    AnswerPosition,
    attach_row_answer_positions,
    prompt_unit_norm_row_weights,
    row_answer_positions,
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
def test_row_answer_positions_are_the_first_scoring_token_of_each_field():
    completion = GOOD
    columns = list(range(len(completion)))
    filled = [0.0] * len(completion)
    filled[TOOL_COLUMN] = 1.0
    filled[VALUE_COLUMN] = 1.0
    positions = row_answer_positions(
        completion_text=completion,
        annotation=_annotation(completion),
        advantages=filled,
        tokenizer=_FakeTokenizer(),
        format_type="tool_call",
        truncated_by_max=False,
        text_to_column={index: index for index in columns},
    )
    assert [item.column for item in positions] == [TOOL_COLUMN, VALUE_COLUMN, ANGLE_COLUMN]
    # a_t 从**标注侧**带出来；文本侧期望 token id 也带出来（设施层拿它比对批里的 token）
    assert [item.advantage for item in positions] == [1.0, 1.0, 0.0]
    assert all(item.expected_token_id >= 0 for item in positions)


def test_row_answer_positions_survive_a_fully_gated_row():
    """整行 a_t 全 0（位置被门控掉）⇒ 仍是这两个字段的首 token（贡献 0，⛔ 不跳过这题）。"""
    completion = GOOD
    positions = row_answer_positions(
        completion_text=completion,
        annotation=_annotation(completion),
        advantages=[0.0] * len(completion),
        tokenizer=_FakeTokenizer(),
        format_type="tool_call",
        truncated_by_max=False,
        text_to_column={index: index for index in range(len(completion))},
    )
    assert [item.column for item in positions] == [TOOL_COLUMN, VALUE_COLUMN, ANGLE_COLUMN]
    assert [item.advantage for item in positions] == [0.0, 0.0, 0.0]


def test_row_answer_positions_skip_tokens_without_a_column():
    """★ 对不上批列的 token（前缀 / 批里没有的 token）**跳过**，⛔ 不猜位、不按长度硬塞。

    2026-12-23（WP-X）：文本下标 → 批列的映射来自按 token id 的对齐，可能缺项（例如文本比批
    多出来的前缀 token）。缺项时这一行少一个答案位置（而不是拿文本下标当列号）。
    """
    completion = GOOD
    full = {index: index for index in range(len(completion))}
    partial = {index: column for index, column in full.items() if index != VALUE_COLUMN}
    positions = row_answer_positions(
        completion_text=completion,
        annotation=_annotation(completion),
        advantages=[0.0] * len(completion),
        tokenizer=_FakeTokenizer(),
        format_type="tool_call",
        truncated_by_max=False,
        text_to_column=partial,
    )
    assert [item.column for item in positions] == [TOOL_COLUMN, ANGLE_COLUMN], (
        "映射里没有 VALUE_COLUMN 这一项 ⇒ 该答案位置必须被跳过（宁少不猜位）"
    )
    assert [item.label_index for item in positions] == [TOOL_COLUMN, ANGLE_COLUMN]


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


def _pos(column: int, advantage: float = 1.0, expected: int = 0) -> AnswerPosition:
    """一个答案位置：文本下标（与列同值）/ 张量列 / 标注侧 a_t / 文本侧期望 token id。"""
    return AnswerPosition(
        label_index=column, column=column, advantage=advantage, expected_token_id=expected
    )


def _grpo_batch(*, mask, advantages, logits_to_keep, keys=None, positions=None):
    """``keys`` = **题级（组实例）键**，逐行一个（同一题的 8 行同值）。"""

    batch = SimpleNamespace(
        completion_mask=mask,
        old_per_token_logps=torch.zeros_like(mask),
        advantages=advantages,
        logits_to_keep=logits_to_keep,
    )
    if keys is not None:
        attach_row_answer_positions(batch, keys, positions)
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
        _resolve_tokenizer=lambda: _FakeTokenizer(),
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
        positions=[[_pos(0, advantage=1.0)], [_pos(0, advantage=0.0)]],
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
    with pytest.raises(AlignmentError, match=ROW_GROUP_KEYS_ATTR):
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
        positions=[[_pos(0)], [_pos(0)]],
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
        positions=[[_pos(0)], [_pos(0)]],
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


# ── 6/7. 分桶键必须是**题级**（组实例）键 ─────────────────────────────────────
ARD_TARGETS = [{"id": None, "output": {"content": {"answer": "4"}, "reasoning": None}}]
GOOD_JSON = '```json\n{"answer": "4"}\n```'
BAD_JSON = '```json\n{"answer": "5"}\n```'


def _json_sample(request_id: str, completion: str, prompt_id: str) -> SimpleNamespace:
    """一条 completion：``request_id`` 逐条唯一（真训练里是 uuid4），``prompt_id`` 是题的身份。"""
    return SimpleNamespace(
        request_id=request_id,
        prompt_id=prompt_id,
        is_truncated=False,
        messages=[{"role": "assistant", "content": completion}],
        extra={"targets": json.dumps(ARD_TARGETS)},
    )


def _group(prompt_id: str, offset: int, rows: int = 8) -> list[SimpleNamespace]:
    """一题 ``rows`` 条：前一半写对、后一半写错（有 ±1 可定标）。"""
    return [
        _json_sample(
            f"chatcmpl-{prompt_id}-{offset + row:04d}",
            GOOD_JSON if row < rows // 2 else BAD_JSON,
            prompt_id,
        )
        for row in range(rows)
    ]


def _chain_stub(*, num_generations: int, enabled: bool = True) -> SimpleNamespace:
    """能跑「建组 → 算 token 优势 → 写 grpo_batch → 算 loss」整条链的最小替身。"""
    config = _config(enabled=enabled)
    stub = SimpleNamespace(
        _graspo_config=config,
        _graspo=GraspoAlgorithmCore(
            reward_config=config.reward,
            policy_ratio_clip_eps=config.training.policy_ratio_clip_eps,
        ),
        num_generations=num_generations,
        reward_weights=torch.ones(1),
        _graspo_annotations={},
        _graspo_completion_text={},
        _graspo_token_advantages={},
        _graspo_sample_group_keys={},
        _graspo_skipped_keys=set(),
        _graspo_group_decisions=[],
        _graspo_no_trainable_token_groups=0,
        _graspo_injection_failures=0,
        _graspo_retry_counts={},
        _graspo_advantages_injected=False,
        _graspo_advantage_state="",
        split_by_mini_batches=lambda samples: [samples],
        _metrics={"train": defaultdict(list), "eval": defaultdict(list)},
        model=SimpleNamespace(training=True),
        template=SimpleNamespace(padding_free=False),
        _resolve_tokenizer=lambda: _FakeTokenizer(),
        _record_ratio_metrics=lambda *args: None,
    )
    for name in (
        "_completion_text",
        "_warn_injection",
        "_annotate_with_graspo",
        "_ensure_annotations",
        "_graspo_classify_groups",
        "_graspo_row_group_keys",
        "_graspo_answer_positions",
        "_graspo_text_to_columns",
        "_record_alignment_metrics",
        "_record_per_prompt_norm_metrics",
    ):
        method = getattr(trainer_module.GraspoMsSwiftGRPOTrainer, name)
        setattr(
            stub,
            name,
            (lambda bound, **_: bound)(method.__get__(stub, type(stub))),
        )
    return stub


def _chain_model_inputs(samples: list[SimpleNamespace], tokens: int) -> dict[str, object]:
    """``model_inputs``：每行的 ``input_ids`` = 该行 completion 文本的（假分词器）token id。

    ``_FakeTokenizer`` 一字符一 token（id = ``ord(c) % 1000``）⇒ 掩码全 1 时文本下标与批列
    逐位相同（这条链测试走的是**移位 0** 的情形；移位 4 的情形见
    ``test_the_advantage_lands_on_the_token_the_annotation_means``）。
    """
    input_ids = torch.zeros(len(samples), tokens, dtype=torch.long)
    for row, sample in enumerate(samples):
        text = sample.messages[-1]["content"]
        for column, char in enumerate(text[:tokens]):
            input_ids[row, column] = ord(char) % 1000
    return {"input_ids": input_ids}


def _run_chain(stub: SimpleNamespace, samples: list[SimpleNamespace], batch: SimpleNamespace):
    """走真实路径：建组 → token 级优势 → 覆盖 advantages（+ 挂题级桶键与答案位置）。"""
    trainer = trainer_module.GraspoMsSwiftGRPOTrainer
    trainer._ensure_annotations(stub, samples)  # 真训练里由 _score_completions 先补标注
    trainer._compute_graspo_token_advantages(stub, samples, torch.ones(len(samples), 1))
    trainer._overwrite_advantages(
        stub,
        samples,
        [
            {
                "grpo_batch": batch,
                "model_inputs": _chain_model_inputs(samples, batch.completion_mask.shape[-1]),
            }
        ],
    )
    return batch


def _chain_batch(rows: int, tokens: int) -> SimpleNamespace:
    return SimpleNamespace(
        completion_mask=torch.ones(rows, tokens),
        advantages=torch.zeros(rows, tokens),
        old_per_token_logps=torch.zeros(rows, tokens),
        logits_to_keep=tokens,
    )


def test_eight_completions_of_one_prompt_fall_into_one_bucket():
    """★ 2026-12-23 阻断 bug：8 行同一题（``prompt_id`` 同、``request_id`` 互不相同）⇒
    **只有 1 个桶、1 个权重**。⛔ 分桶键若退回逐条 ``request_id``（= ``_sample_key``）
    这里就是 8 个桶 ⇒ 本条变红。"""
    samples = _group("prompt_0", offset=0)
    tokens = max(len(GOOD_JSON), len(BAD_JSON))
    batch = _run_chain(_chain_stub(num_generations=8), samples, _chain_batch(8, tokens))

    bucket_keys = getattr(batch, ROW_GROUP_KEYS_ATTR)
    assert len(bucket_keys) == 8, "8 行都要有桶键"
    assert len(set(bucket_keys)) == 1, (
        "同一题的 8 行必须同桶；现在是 "
        f"{len(set(bucket_keys))} 个桶（键 = {sorted(set(bucket_keys))[:3]}…）"
    )

    model = _FakeModel(
        torch.zeros(8, tokens + 1, 1000).scatter_(
            -1, torch.zeros(8, tokens + 1, 1, dtype=torch.long), 1.0
        )
    )
    model_inputs = {"input_ids": torch.full((8, tokens + 2), 97, dtype=torch.long)}
    weights, stats = prompt_unit_norm_row_weights(model, model_inputs, batch)
    assert stats["groups"] == 1.0, f"分桶数必须是 1（实测 {stats['groups']}）"
    assert stats["weight_max_over_min"] == 1.0, (
        f"一题一个桶 ⇒ 题间权重没有差（实测 {stats['weight_max_over_min']}）"
    )
    assert len(set(weights.tolist())) == 1, "同一题的 8 行共享同一个题级标量"
    assert stats["grad_norm_mean"] > 0.0, "|G_RL| 不该塌成 0（坍了就是分桶/位置取错）"


def test_bucket_count_matches_the_group_count_of_the_rollout_groups():
    """★ ``per_prompt_norm_groups`` 必须等于**组数**（``groups_seen`` 口径）：
    本 micro-batch 覆盖整批 ⇒ 2 道题 × 8 条 ⇒ 分桶数 2 = 组数 2。
    ⛔ 用 ``_sample_key`` 分桶时它是 16（= 行数）。"""
    samples = _group("prompt_0", offset=0) + _group("prompt_1", offset=100)
    tokens = max(len(GOOD_JSON), len(BAD_JSON))
    stub = _chain_stub(num_generations=8)
    batch = _run_chain(stub, samples, _chain_batch(16, tokens))

    model = _FakeModel(
        torch.zeros(16, tokens + 1, 1000).scatter_(
            -1, torch.zeros(16, tokens + 1, 1, dtype=torch.long), 1.0
        )
    )
    logps = torch.zeros(16, tokens)
    stub._get_per_token_logps_and_entropies = lambda m, mi, gb, compute_entropy=False: (logps, None)
    trainer_module.GraspoMsSwiftGRPOTrainer._compute_loss_and_metrics(
        stub, model, {"input_ids": torch.full((16, tokens + 2), 97, dtype=torch.long)}, batch
    )

    groups_seen = len(stub._graspo_group_decisions)
    assert groups_seen == 2, f"这一批是 2 道题（实测 groups_seen={groups_seen}）"
    assert stub._metrics["train"]["graspo/per_prompt_norm_groups"] == [2.0], (
        "分桶数必须等于组数："
        f"{stub._metrics['train']['graspo/per_prompt_norm_groups']} vs groups_seen={groups_seen}"
    )
    assert len(set(getattr(batch, ROW_GROUP_KEYS_ATTR))) == 2, "16 行 = 2 个题级桶"


# ── 8/9. π 与 y_t 必须取自**同一个位置**；a_t 来自标注侧 ────────────────────────
def test_logits_row_and_token_come_from_the_same_position():
    """★ 2026-12-23 第二次真机排查：``|G_RL|`` 掉到 8.5e-07（离线 ≈5.1）。

    构造：完成区第 2 列写出的 token 是 7，**且**第 2 列的 π 几乎全压在 7 上
    （其余列压在 9 上）⇒ 取对了位置则 ``‖e_y − π‖ ≈ 0``；只要行↔列错开一位
    （``offset`` / ``token_ids`` 任一处不同源），``‖e_y − π‖`` 立刻变成 ≈√2。
    所以这条断言是「π 与 y_t 同源」的探针（改 offset ⇒ 红）。
    """
    mask = torch.ones(2, 3)
    batch = _grpo_batch(
        mask=mask,
        advantages=torch.zeros(2, 3),
        logits_to_keep=3,
        keys=["prompt-a", "prompt-b"],
        positions=[[_pos(2, advantage=1.0, expected=7)], [_pos(2, advantage=1.0, expected=7)]],
    )
    logits = torch.zeros(2, 4, 1000)
    logits[:, 2, 7] = 30.0  # 第 2 列：π 压在 7 上（= 批里那一列写出的 token）
    logits[:, 0, 9] = 30.0
    logits[:, 1, 9] = 30.0
    logits[:, 3, 9] = 30.0
    model = _FakeModel(logits)
    stub = _loss_stub(config=_config(enabled=True), logps=torch.zeros(2, 3), model=model)
    trainer_module.GraspoMsSwiftGRPOTrainer._compute_loss_and_metrics(
        stub, model, _inputs(rows=2, seq_len=5, written=[7, 7]), batch
    )
    metrics = stub._metrics["train"]
    assert metrics["graspo/per_prompt_answer_argmax_hit_rate"] == [1.0]
    assert metrics["graspo/per_prompt_answer_token_match_rate"] == [1.0]
    assert metrics["graspo/per_prompt_answer_pi_y_mean"][0] == pytest.approx(1.0, abs=1e-6)
    assert metrics["graspo/per_prompt_answer_position_norm_mean"][0] < 1e-3, (
        "π 与 y_t 必须取自同一列；错位时 ‖e_y−π‖ ≈ √2（这里是 "
        f"{metrics['graspo/per_prompt_answer_position_norm_mean'][0]}）"
    )
    # 帧数值也落账（现场没有它们就只能靠猜）
    assert metrics["graspo/per_prompt_logits_rows"] == [4.0]
    assert metrics["graspo/per_prompt_logits_offset"] == [0.0]
    assert metrics["graspo/per_prompt_completion_window"] == [3.0]
    assert metrics["graspo/per_prompt_sequence_length"] == [5.0]


def test_advantage_comes_from_the_label_side_and_token_mismatch_is_reported():
    """a_t 用**标注侧**的值（张量里是 0 也不影响）；批里的 token 与文本侧不一致要报出来。"""
    mask = torch.ones(2, 3)
    batch = _grpo_batch(
        mask=mask,
        advantages=torch.zeros(2, 3),  # 张量侧 a_t 全 0（假装 ±1 被写到了别处）
        logits_to_keep=3,
        keys=["prompt-a", "prompt-b"],
        positions=[
            [_pos(0, advantage=1.0, expected=999)],
            [_pos(0, advantage=0.0, expected=999)],
        ],
    )
    model = _FakeModel(torch.zeros(2, 4, 1000))  # π 均匀 ⇒ ‖e_y−π‖ ≈ 1
    stub = _loss_stub(config=_config(enabled=True), logps=torch.zeros(2, 3), model=model)
    trainer_module.GraspoMsSwiftGRPOTrainer._compute_loss_and_metrics(
        stub, model, _inputs(rows=2, seq_len=5, written=[0, 0]), batch
    )
    metrics = stub._metrics["train"]
    # 两个答案位置的 |a_t| = |1.0| 与 |0.0| ⇒ 均值 0.5（取自张量会是 0.0）
    assert metrics["graspo/per_prompt_answer_adv_abs_mean"] == [pytest.approx(0.5)], (
        "a_t 必须来自标注侧（张量侧写的是 0）；取自张量这批会被算成 0"
    )
    # 题 A：均匀 π + a=+1 ⇒ |G| = ‖e_y − π‖ ≈ 1；题 B：a_t=0 ⇒ |G|=0 ⇒ 两桶均值 ≈ 0.5
    assert metrics["graspo/per_prompt_grad_norm_mean"][0] == pytest.approx(0.5, abs=1e-2), (
        "|G_RL| 必须用标注侧的 ±1 算（取自张量会是 0 ⇒ 这里的均值会是 0）"
    )
    assert metrics["graspo/per_prompt_norm_zero_norm_groups"] == [1.0], "题 B 的 |G|=0 ⇒ 计数 1"
    assert metrics["graspo/per_prompt_answer_token_match_rate"] == [0.0], (
        "批里的 token(0) 与文本侧期望(999) 不一致 ⇒ 匹配率必须报 0（真机上 <1 就是位置错位）"
    )


# ── 10/11. 早退分支（2026-12-23 审查 B1）与「标注侧 a_t == 张量侧 a_t」（W2）────────
def test_no_answer_position_branch_does_not_raise_and_uses_a_sentinel():
    """★ 审查 B1：某 micro-batch 一个答案位置都没有（空完成窗 / 没写出字段 / 整组被门控）。

    那时**没有**逐位置读数 —— 必须给**哨兵 -1**（⛔ 不是 0：0 会与「有位置且读数就是 0」
    混起来，而 `‖e_y-π‖≈0` 恰恰是"位置取错"的现场特征）。权重必须恒 1（= 不重排）。
    """
    from graspo.flow.backend.msswift.per_prompt_norm import DIAGNOSTIC_KEYS, NO_ANSWER_POSITION

    mask = torch.ones(2, 3)
    batch = _grpo_batch(
        mask=mask,
        advantages=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        logits_to_keep=3,
        keys=["prompt-a", "prompt-b"],
        positions=[[], []],  # ← 一个答案位置都没有
    )
    model = _FakeModel(_logits(rows=2, frame_rows=4))
    stub = _loss_stub(config=_config(enabled=True), logps=torch.zeros(2, 3), model=model)
    loss, _ = trainer_module.GraspoMsSwiftGRPOTrainer._compute_loss_and_metrics(
        stub, model, _inputs(rows=2, seq_len=5, written=[0, 0]), batch
    )
    # 不抛错（修前这里 KeyError('answer_pi_y_mean')）
    assert float(loss) == pytest.approx(-1.0), "没有答案位置 ⇒ 权重恒 1 ⇒ loss 与 HEAD 相同"
    assert model.calls == 0, "没有答案位置 ⇒ 连那次 π 前向都不跑"
    metrics = stub._metrics["train"]
    for name in DIAGNOSTIC_KEYS:
        assert metrics[f"graspo/per_prompt_{name}"] == [NO_ANSWER_POSITION], (
            f"graspo/per_prompt_{name} 必须是哨兵 {NO_ANSWER_POSITION}（没测到 ≠ 0）"
        )
    assert metrics["graspo/per_prompt_norm_groups"] == [0.0]
    assert metrics["graspo/per_prompt_weight_max_over_min"] == [1.0]


def test_the_two_a_t_sides_agree_when_the_columns_are_aligned():
    """★ W2：`a_t` 改从**标注侧**带出之后，必须与 loss 真乘的那份（张量表）对得上。

    走的正是训练那条链：``_compute_graspo_token_advantages`` 算 ±1 →
    ``_overwrite_advantages`` 把 ``per_token[i]`` 写到 ``mask[row].nonzero()[i]`` 并挂
    ``AnswerPosition``。**两边同源**：标注侧 ``advantage`` 必须逐位等于
    ``grpo_batch.advantages[row, column]``。任一边单独改口径 ⇒ 本条变红。
    """
    samples = _group("prompt_0", offset=0)  # 8 条同题：4 对 4 错（有 ±1 也有被门控的 0）
    tokens = max(len(GOOD_JSON), len(BAD_JSON))
    batch = _run_chain(_chain_stub(num_generations=8), samples, _chain_batch(8, tokens))

    positions = getattr(batch, ANSWER_POSITIONS_ATTR)
    checked = 0
    for row, row_positions in enumerate(positions):
        for position in row_positions:
            assert float(batch.advantages[row, position.column]) == pytest.approx(
                position.advantage
            ), (
                f"第 {row} 行第 {position.column} 列：张量侧 a_t="
                f"{float(batch.advantages[row, position.column])} vs 标注侧 "
                f"{position.advantage} ⇒ 两边口径分叉"
            )
            checked += 1
    assert checked >= 8, f"这一批应当至少 8 个答案位置（实测 {checked}）"
