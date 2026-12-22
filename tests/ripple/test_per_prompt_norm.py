"""每题梯度单位范数（算法层、CPU）：答案位置 / |G_RL| / 题级标量 / 逐行权重的落点。

四条断言，一条对一个行为（⚠ 默认关 ⇒ 与 HEAD 逐位一致）：
1. ``answer_positions``：每个字段取该字段**真拿到 ±1 的首 token**；整段被门控 ⇒ 退回该字段
   首 token（贡献 0）；没有字段 ⇒ 空。
2. ``answer_gradient_norm``：``G_RL = Σ_t a_t (e_{y_t} − π_t)``，范数取整词表（手算对照）。
3. ``prompt_unit_norm_weight``：``w = 1/|G|``；``|G| == 0`` ⇒ 1（不取倒数发散）。
4. ``GRASPORippleLoss`` 的 ``row_weights``：``None`` ⇒ 与 HEAD **逐位**一致；给了 ⇒
   题级标量乘在该题那一组行上，且**任何一条 a_t 都没被改**。
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from graspo.ripple.annotation.char_tag import CharTag  # noqa: E402
from graspo.ripple.annotation.tokenize import TokenLabel  # noqa: E402
from graspo.ripple.loss import GRASPORippleLoss  # noqa: E402
from graspo.ripple.per_prompt_norm import (  # noqa: E402
    answer_gradient_norm,
    answer_positions,
    prompt_unit_norm_weight,
)

TOOL = "__tool_name__"
VALUE = "action_type"


def _labels(*spec: tuple[CharTag, str | None]) -> list[TokenLabel]:
    return [TokenLabel(i, tag, field) for i, (tag, field) in enumerate(spec)]


# ── 1. 答案位置 ────────────────────────────────────────────────────────────────
def test_answer_positions_picks_the_first_token_that_scores():
    """字段的 ±1 落在「整 token 都在 span 内」的位置 ⇒ 那一个才是答案位置。"""
    labels = _labels(
        (CharTag.STRUCTURE, None),  # <function=
        (CharTag.VALUE, TOOL),  # 工具名首 token：写对了 −1（构造：本条写错）
        (CharTag.VALUE, TOOL),
        (CharTag.VALUE, VALUE),  # 值字段首 token
        (CharTag.VALUE, VALUE),
    )
    assert answer_positions(labels, [1.0, -1.0, -1.0, 1.0, 1.0]) == [1, 3]


def test_answer_positions_falls_back_to_first_token_when_the_field_is_gated():
    """整段被门控（a_t 全 0）⇒ 退回该字段首 token（它贡献 0），⛔ 不跳过这题。"""
    labels = _labels((CharTag.VALUE, TOOL), (CharTag.VALUE, TOOL), (CharTag.VALUE, VALUE))
    assert answer_positions(labels, [0.0, 0.0, 0.0]) == [0, 2]


def test_answer_positions_skips_tokens_before_the_first_score():
    """首 token 没分、后面那个才有（跨 span 边界）⇒ 取**有分**的那个。"""
    labels = _labels((CharTag.VALUE, TOOL), (CharTag.VALUE, TOOL), (CharTag.VALUE, VALUE))
    assert answer_positions(labels, [0.0, -1.0, 1.0]) == [1, 2]


def test_answer_positions_is_empty_without_fields():
    labels = _labels((CharTag.STRUCTURE, None), (CharTag.WASTE, None))
    assert answer_positions(labels, [1.0, 0.0]) == []


# ── 2. |G_RL| ─────────────────────────────────────────────────────────────────
def test_answer_gradient_norm_matches_the_hand_computed_vector():
    """一个位置：a=+1, y=0, π=[0.5,0.3,0.2,0] ⇒ ‖e_0 − π‖ = √0.38。"""
    norm = answer_gradient_norm(
        torch.tensor([1.0]),
        torch.tensor([0]),
        torch.tensor([[0.5, 0.3, 0.2, 0.0]]),
    )
    assert float(norm) == pytest.approx(math.sqrt(0.38), rel=1e-6)


def test_answer_gradient_norm_sums_positions_and_signs():
    """两个位置符号相反：G = (e_0−π_0) − (e_1−π_1) = [0.6, −0.7, 0.0, 0.1]。"""
    norm = answer_gradient_norm(
        torch.tensor([1.0, -1.0]),
        torch.tensor([0, 1]),
        torch.tensor([[0.5, 0.3, 0.2, 0.0], [0.1, 0.6, 0.2, 0.1]]),
    )
    assert float(norm) == pytest.approx(math.sqrt(0.86), rel=1e-6)


def test_answer_gradient_norm_is_zero_without_positions():
    norm = answer_gradient_norm(
        torch.zeros(0),
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, 4),
    )
    assert float(norm) == 0.0


def test_answer_gradient_norm_rejects_out_of_range_token_ids():
    with pytest.raises(ValueError, match="越界"):
        answer_gradient_norm(torch.tensor([1.0]), torch.tensor([4]), torch.zeros(1, 4))


# ── 3. 题级标量 ────────────────────────────────────────────────────────────────
def test_prompt_unit_norm_weight_is_reciprocal_and_guards_zero():
    assert float(prompt_unit_norm_weight(torch.tensor(4.0))) == pytest.approx(0.25)
    # |G| == 0 ⇒ w = 1（这一题在答案位置本来就不产生梯度；取倒数会发散）
    assert float(prompt_unit_norm_weight(torch.tensor(0.0))) == 1.0


# ── 4. loss 上的落点 ──────────────────────────────────────────────────────────
def _batch():
    """(B=4, T=3) 的一批：两张题各 2 行；参与位置是第 0 列。"""
    log_probs = torch.zeros(4, 3)
    old_log_probs = torch.zeros(4, 3)  # ratio ≡ 1 ⇒ 每 token 的 loss = −adv
    advantages = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    mask = torch.ones(4, 3)
    return log_probs, old_log_probs, advantages, mask


def test_row_weights_default_is_bit_identical_to_head():
    """⛔ 默认关：``row_weights=None`` 与「全 1 权重」逐位相同（= HEAD 的算式）。"""
    log_probs, old_log_probs, advantages, mask = _batch()
    loss_fn = GRASPORippleLoss()
    headline = loss_fn(log_probs, old_log_probs, advantages, mask)
    assert torch.equal(
        headline, loss_fn(log_probs, old_log_probs, advantages, mask, row_weights=torch.ones(4))
    )


def test_row_weights_scale_the_prompt_group_and_leave_a_t_untouched():
    """题级标量乘在该题那一组行上；分母仍是参与行数（⛔ 不是 Σw）。"""
    log_probs, old_log_probs, advantages, mask = _batch()
    before = advantages.clone()
    weights = torch.tensor([0.25, 0.25, 2.0, 2.0])  # 题 A 两行、题 B 两行
    loss = GRASPORippleLoss()(log_probs, old_log_probs, advantages, mask, row_weights=weights)
    # 每行 = −adv/1 = ∓1 ⇒ 加权后 (−0.25×2 + 2.0×2)/4
    assert float(loss) == pytest.approx((-0.25 * 2 + 2.0 * 2) / 4)
    assert torch.equal(advantages, before), "row_weights 不许改任何一条 a_t"
