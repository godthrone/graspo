"""P2 判据：值 token 只看它自己对不对（+1 / −1），组内均值 μ_f 不再参与。

负责人对 GRASPO 的设计原则（唯一判据）：

    「按 token 算梯度，每个 token 有自己的梯度更新方向。第一个错误的 token 会有负梯度，
    后面的 token 就扔掉。如果这个 token 和前面的所有 token 都正确，那么这些都有正梯度。」

旧式 ``adv(V) = raw − μ_f`` 是 GRPO 的组内比较，违背这条原则：全对组 ``μ=1`` ⇒ 正确
token 优势 ``1−1=0``；全错组 ``μ=0`` ⇒ 错误 token 优势 ``0−0=0``。本文件把「正确必须
+1、错误必须 −1、且与组内其它条无关」钉成机核。

⛔ 本文件不验证任何组内归一化（减均值/z-score/baseline 已被否决）。
"""

from __future__ import annotations

import pytest

from graspo.ripple.annotation.advantages import compute_group_advantages, field_score
from graspo.ripple.annotation.char_tag import CharTag
from graspo.ripple.annotation.labeler import AnnotationInput, annotate

ROBOT = (
    "<tool_call>\n<function=robot_atomic_control>\n<parameter=action_type>\n"
    "{}\n</parameter>\n<parameter=angle_deg>\n{}\n</parameter>\n</function>\n</tool_call>"
)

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

GOOD_ACTION = "逆时针旋转"
BAD_ACTION = "顺时针旋转"

#: 组内同伴：结构从第一个字符就写错（S 字符数 = 0，全 W）⇒ 组内公共结构前缀为空，
#: 被测那条的 S 位置不会被 P3（组内全对的结构位置置 0）清零。
STRUCTURELESS = "从图像上看不出"


class FakeTokenizer:
    """每字符一个 token，offset ``(i, i+1)``（与既有 advantage 测试同一模式）。"""

    def __init__(self, eos_token_id: int = 2):
        self.eos_token_id = eos_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [ord(c) % 1000 for c in text]
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def __call__(self, text: str, return_offsets_mapping: bool = False, **kwargs):
        ids = self.encode(text)
        offsets = [(i, i + 1) for i in range(len(text))]

        class FakeEncoding:
            def __init__(self, input_ids, offset_mapping):
                self.input_ids = input_ids
                self.offset_mapping = offset_mapping

            def get(self, key, default=None):
                return getattr(self, key, default)

            def __getitem__(self, key):
                return getattr(self, key)

        return FakeEncoding(ids, offsets)


def _advantages(completions: list[str], tolerance: float = 0.2) -> list[list[float]]:
    annotations = [
        annotate(
            AnnotationInput(
                completion_text=text,
                targets=TARGETS,
                tokenizer=None,
                format_type="tool_call",
            )
        )
        for text in completions
    ]
    return compute_group_advantages(
        completions=completions,
        annotations=annotations,
        targets=TARGETS,
        tokenizer=FakeTokenizer(),
        format_type="tool_call",
        numeric_tolerance=tolerance,
    )


def _value_positions(completion: str) -> dict[str, list[int]]:
    """字段 → 该字段值所在的字符下标（FakeTokenizer 下字符下标 == token 下标）。"""
    from graspo.ripple.annotation.advantages import value_spans

    result = annotate(
        AnnotationInput(
            completion_text=completion,
            targets=TARGETS,
            tokenizer=None,
            format_type="tool_call",
        )
    )
    out: dict[str, list[int]] = {}
    for start, end, field in value_spans(completion, result.tags, result.fields):
        out.setdefault(field, []).extend(range(start, end))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 全对组 / 全错组：旧式 μ_f 把信号清零，新式必须 ±1
# ══════════════════════════════════════════════════════════════════════════════


def test_all_correct_group_value_tokens_are_gated_to_zero():
    """★ 8 条全对 ⇒ 值 token **一律 0**（逐位置门控：组内都写对就不训）。

    ⚠ 本条替换掉 P2 时代的「全对组正确 token 必须 +1.0」（那是要在 μ_f 时代证明"正确也拿
    不到正梯度"是 bug）。现在「组内全对 ⇒ 不训」是 2026-12-21 的**裁定**；值 token 的 ±1
    只在**有分歧**的字段上出现（见 ``test_mixed_group_direction_follows_each_token_correctness``）。
    """
    completion = ROBOT.format(GOOD_ACTION, "16.9")
    advantages = _advantages([completion] * 8)

    positions = _value_positions(completion)
    assert positions["action_type"], "构造前提：action_type 必须有值 token"
    for row in advantages:
        for token in positions["action_type"] + positions["angle_deg"]:
            assert row[token] == 0.0, f"组内全对的值 token 必须 0.0，实测 {row[token]}"
        assert row[0] == 0.0


def test_all_wrong_group_value_tokens_are_minus_one():
    """★ 8 条全错：错误 token 的优势必须是 **−1.0**（旧式 μ=0 ⇒ 0，正是 bug）。"""
    completion = ROBOT.format(BAD_ACTION, "40")
    advantages = _advantages([completion] * 8)

    positions = _value_positions(completion)
    for row in advantages:
        for token in positions["action_type"]:
            assert row[token] == -1.0, f"全错组里错误 token 必须 −1.0，实测 {row[token]}"
        for token in positions["angle_deg"]:
            assert row[token] == -1.0


def test_value_advantage_is_closed_per_completion_when_the_field_diverges():
    """★ 删掉 μ_f 的判据：**字段有分歧**时，值 token 的优势只看这条自己写得对不对。

    旧式 ``raw − μ_f`` 下每条都随组内均值漂；新式逐条闭合。转正后要加一个限定：字段
    「组内都写对」时它被逐位置门控成 0（= 依赖邻居，**有意**）。所以本断言只在两组里该字段
    都**有分歧**时成立——B 用两条、C 用四条，都在 action_type/angle_deg 上写错。
    """
    good = ROBOT.format(GOOD_ACTION, "16.9")
    two = [good, ROBOT.format(BAD_ACTION, "40")]
    four = [good, good, ROBOT.format(BAD_ACTION, "40"), ROBOT.format(BAD_ACTION, "40")]

    assert _advantages(two)[0] == _advantages(four)[0], (
        "同一字段在两组里都有分歧 ⇒ 这条 completion 的 per-token 优势与邻居无关"
    )

    # 对照：组内**全对**的字段被门控成 0（这是裁定，不是回归）
    alone = _advantages([good] * 4)[0]
    positions = _value_positions(good)
    assert all(alone[token] == 0.0 for token in positions["action_type"] + positions["angle_deg"])


def test_mixed_group_direction_follows_each_token_correctness():
    """★ 有对有错：正确 token +1、错误 token −1，逐条各自成立（方向判据）。"""
    good = ROBOT.format(GOOD_ACTION, "16.9")
    bad = ROBOT.format(BAD_ACTION, "40")
    advantages = _advantages([good, good, bad, bad])

    good_positions = _value_positions(good)
    bad_positions = _value_positions(bad)
    for row in advantages[:2]:
        assert all(row[t] == 1.0 for t in good_positions["action_type"])
        assert all(row[t] == 1.0 for t in good_positions["angle_deg"])
    for row in advantages[2:]:
        assert all(row[t] == -1.0 for t in bad_positions["action_type"])
        assert all(row[t] == -1.0 for t in bad_positions["angle_deg"])


# ══════════════════════════════════════════════════════════════════════════════
# 非二值 raw（数字容差）的映射规则：满分 ⇒ +1，非满分 ⇒ −1
# ══════════════════════════════════════════════════════════════════════════════


def test_numeric_raw_is_continuous_so_mapping_must_be_stated():
    """构造前提：``field_score`` 对数字**不是**二值（容差内满分、容差外连续衰减）。

    所以 ±1 的映射必须有明确规则；本测试把 ``leaf_compare_score`` 的两个取值钉住。
    """
    # 容差内（相对误差 11% < 20% 死区）⇒ 满分 1.0
    assert field_score("15", 16.9, 0.2) == pytest.approx(1.0)
    # 容差外 ⇒ 严格介于 0 与 1 之间（连续衰减，不是 0/1）
    partial = field_score("40", 16.9, 0.2)
    assert 0.0 < partial < 1.0


def test_numeric_within_tolerance_is_plus_one_beyond_is_minus_one():
    """★ 映射规则：``raw == 1.0``（含容差死区内）⇒ +1.0；``raw < 1.0`` ⇒ −1.0。"""
    within = ROBOT.format(GOOD_ACTION, "15")  # 15 vs 16.9：容差内 → raw 1.0
    beyond = ROBOT.format(GOOD_ACTION, "40")  # 40 vs 16.9：raw ≈ 0.462（非满分）

    advantages = _advantages([within] * 2 + [beyond] * 2)
    within_positions = _value_positions(within)
    beyond_positions = _value_positions(beyond)

    for row in advantages[:2]:
        for token in within_positions["angle_deg"]:
            assert row[token] == 1.0, "容差死区内的值算「对」⇒ +1.0"
    for row in advantages[2:]:
        for token in beyond_positions["angle_deg"]:
            assert row[token] == -1.0, "非满分（哪怕是 0.46）算「错」⇒ −1.0"


# ══════════════════════════════════════════════════════════════════════════════
# S / E / T / W / D 不动（负责人明确要求）
# ══════════════════════════════════════════════════════════════════════════════


def test_error_and_waste_tags_keep_their_values_after_the_transition():
    """★ E=−1.0 / W·T·D=0.0 不变；结构位置在**组内全对**时是 0.0（转正后的门控口径）。

    S 的 ``+1.0`` 现在只在「该位置组内有分歧」时出现（本组写对 ⇒ 0.0）。用**值域**错误
    （``angle_deg`` GT 是数字、模型写 ``abc``：T12 ⇒ 值首字符 E、其后 D），它不产生
    ``StructureError``，所以既不会被当作结构错、也不会引入组级覆盖（P4 已逐 rollout）。
    """
    # 值类型错（GT 数字 / 模型非数字）⇒ 前缀 S、值首字符 E(−1)、其后 D(0)
    bad_value = ROBOT.format(GOOD_ACTION, "abc")
    row = _advantages([bad_value, bad_value, STRUCTURELESS])[0]

    # ★ 转正后结构位置按 GT 槽位逐位置门控：这两条写对的结构槽位整组都写对 ⇒ 0.0
    #   （S 的 +1.0 只在「该位置组内有分歧」时出现，见 test_token_gating.py）
    assert row[0] == 0.0, "组内全对的结构位置 ⇒ 0.0"
    error_pos = bad_value.index("abc")
    assert row[error_pos] == -1.0, "值域 E 仍是 −1.0"
    assert all(value == 0.0 for value in row[error_pos + 1 :]), "E 之后仍是 D=0.0"


# ══════════════════════════════════════════════════════════════════════════════
# JSON 格式同样适用（值 token 的判据与格式无关）
# ══════════════════════════════════════════════════════════════════════════════


def test_json_format_value_tokens_are_signed_too():
    """JSON 分支：值对 ⇒ +1.0，值错 ⇒ −1.0。"""
    targets = [{"output": {"content": {"answer": "4"}}}]
    good = '```json\n{"answer": "4"}\n```'
    bad = '```json\n{"answer": "5"}\n```'
    annotations = [
        annotate(
            AnnotationInput(
                completion_text=text, targets=targets, tokenizer=None, format_type="json"
            )
        )
        for text in (good, bad)
    ]
    advantages = compute_group_advantages(
        completions=[good, bad],
        annotations=annotations,
        targets=targets,
        tokenizer=FakeTokenizer(),
        format_type="json",
    )
    good_pos = good.index("4")
    bad_pos = bad.index("5")
    assert advantages[0][good_pos] == 1.0
    assert advantages[1][bad_pos] == -1.0


def test_json_group_composition_does_not_matter():
    """JSON 分支同样逐条闭合：同一条 completion 的**值 token**优势与邻居无关（P3 只管结构）。"""
    targets = [{"output": {"content": {"answer": "4"}}}]
    good = '```json\n{"answer": "4"}\n```'
    bad = '```json\n{"answer": "5"}\n```'
    annotations = [
        annotate(
            AnnotationInput(
                completion_text=text, targets=targets, tokenizer=None, format_type="json"
            )
        )
        for text in (good, bad)
    ]
    # ★ 两组里该字段都**有分歧** ⇒ 逐条闭合（转正后「组内全对」的字段会被门控成 0，
    #   所以不能拿「单条成组」当对照）
    together = compute_group_advantages(
        completions=[good, bad],
        annotations=annotations,
        targets=targets,
        tokenizer=FakeTokenizer(),
        format_type="json",
    )
    more_neighbours = compute_group_advantages(
        completions=[good, bad, bad],
        annotations=annotations + annotations[1:2],
        targets=targets,
        tokenizer=FakeTokenizer(),
        format_type="json",
    )
    assert together[0] == more_neighbours[0], "字段有分歧 ⇒ 值 token 的读数与邻居无关"

    # 对照：只剩 `good` 一条时该字段「组内全对」⇒ 值 token 被门控成 0（结构不门控、仍是 +1.0）
    alone = compute_group_advantages(
        completions=[good],
        annotations=annotations[:1],
        targets=targets,
        tokenizer=FakeTokenizer(),
        format_type="json",
    )
    value_positions = [
        index for index, tag in enumerate(annotations[0].tags) if tag is CharTag.VALUE
    ]
    assert all(alone[0][index] == 0.0 for index in value_positions)
    assert any(
        alone[0][index] == 1.0
        for index, tag in enumerate(annotations[0].tags)
        if tag is CharTag.STRUCTURE
    ), "json 不门控结构 ⇒ 结构位置仍是 +1.0"
