"""Advantage 确定性验证：固定 rollout-group 的 token advantage 等期望值。

验证目标（C1/C2 验收）：
1. 已知 rollout-group 的 token advantage 等于期望值（S→+1.0, E→−1.0, T/W/D→0）
2. 同 seed 两次运行，advantage 结果一致（确定性）
3. n=1 单 completion 组：正确的值 token 仍是 +1.0（P2 起没有"安全零"）
4. 值 token 的优势只看**这条 completion 自己**对不对，与同组其它 completion 无关
   （旧式 ``raw − μ_f`` 组内相对化已随 P2 删除）

测试策略：
- 使用 FakeTokenizer（每字符一个 token，offset 一一对应）
- 构造已知结构的 completion 文本
- 使用 annotate() 获取标注，compute_group_advantages() 计算 advantage
"""

import pytest

from graspo.ripple.annotation.advantages import compute_group_advantages
from graspo.ripple.annotation.char_tag import CharTag
from graspo.ripple.annotation.labeler import AnnotationInput, annotate

# ── FakeTokenizer（与 test_advantages.py 相同模式）───────────────────────────


class FakeTokenizer:
    """每字符一个 token，offset (i, i+1)——字符级标注与 token 一一对应。"""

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

        return FakeEncoding(ids, offsets)


# ── 工具函数 ─────────────────────────────────────────────────────────────────


def _make_targets_tool_call(name: str, **kwargs) -> list[dict]:
    """构造 tool_call 格式的 targets。"""
    return [{"output": {"tool_calls": [{"name": name, "arguments": dict(kwargs)}]}}]


def _annotate_completion(completion: str, targets: list[dict], format_type: str = "tool_call"):
    """标注单条 completion。"""
    return annotate(
        AnnotationInput(
            completion_text=completion,
            targets=targets,
            tokenizer=None,
            format_type=format_type,
        )
    )


def _compute_advantages(
    completions: list[str],
    targets: list[dict],
    format_type: str = "tool_call",
    **kwargs,
) -> list[list[float]]:
    """计算一组 completion 的 per-token advantage。"""
    annotations = [_annotate_completion(c, targets, format_type) for c in completions]
    return compute_group_advantages(
        completions=completions,
        annotations=annotations,
        targets=targets,
        tokenizer=FakeTokenizer(),
        format_type=format_type,
        **kwargs,
    )


def _positions(text: str, literal: str) -> list[int]:
    """``literal`` 在 ``text`` 里占的字符下标（FakeTokenizer 下 token 下标 == 字符下标）。"""
    start = text.index(literal)
    return list(range(start, start + len(literal)))


# ── 正确结构：S/V token 分配 ─────────────────────────────────────────────────


_PERFECT_TOOL_CALL = (
    "<tool_call>\n"
    "<function=robot_atomic_control>\n"
    "<parameter=action_type>\n逆时针旋转\n</parameter>\n"
    "<parameter=angle_deg>\n16.9\n</parameter>\n"
    "</function>\n"
    "</tool_call>"
)

_PERFECT_TARGETS = _make_targets_tool_call(
    "robot_atomic_control", action_type="逆时针旋转", angle_deg=16.9
)


def test_perfect_completion_has_no_trainable_token():
    """★ 完美匹配的 completion（组里只有它）⇒ **全 0**：没有任何可学的信号。

    ⚠ 2026-12-22 转正后逐位置门控是唯一口径：结构与值位置「组内（这里 = 它自己）都写对」
    ⇒ 一律 0。旧断言「S 与 V 都是 +1.0、至少一个 +1.0」是门控之前的口径
    （每条 rollout 无条件拿结构前缀 +1，正是被删掉的那笔恒定偏置）。
    """
    adv = _compute_advantages([_PERFECT_TOOL_CALL], _PERFECT_TARGETS)

    assert len(adv) == 1
    for a in adv[0]:
        assert a >= 0.0, f"expected non-negative advantage, got {a}"
    assert all(a == 0.0 for a in adv[0]), f"全对组不该有任何可训 token，实测 {adv[0]}"


def test_perfect_completion_n1_value_tokens_are_gated_to_zero():
    """★ n=1（组内只有一条）：正确的值 token 是 **0.0**（组内全对 ⇒ 门控 ⇒ 不训）。

    ⚠ 这条替换掉 P2 时代的 "n=1 正确值恒 +1.0"：值 token 的 ±1 只在**有分歧**的字段上出现
    （见 ``test_group_value_advantage_follows_each_completion`` 的三条组）。
    与 W（值前空白）的 0.0 现在同值，但来源不同：W 是"没有信号"，V 是"组内全对 ⇒ 不训"。
    """
    adv = _compute_advantages([_PERFECT_TOOL_CALL], _PERFECT_TARGETS)[0]
    tags = _annotate_completion(_PERFECT_TOOL_CALL, _PERFECT_TARGETS).tags

    value_positions = [i for i, tag in enumerate(tags) if tag == CharTag.VALUE]
    # 构造前提：两个值共 9 个字符 + 工具名 `robot_atomic_control` 20 个字符（B1 起名字段
    # 也算值域：写对 ⇒ 整段 VALUE(__tool_name__)，取值 +1.0）
    assert len(value_positions) == 29, "构造前提：两个值 9 字符 + 工具名 20 字符标 V"
    for position in value_positions:
        assert adv[position] == 0.0, f"组内全对的值 token@{position} 必须 0.0，实测 {adv[position]}"

    waste_positions = [i for i, tag in enumerate(tags) if tag == CharTag.WASTE]
    assert len(waste_positions) == 4, "构造前提：两个值前的空白共 4 个字符标 W"
    for position in waste_positions:
        assert adv[position] == 0.0, f"W token@{position} 必须 0.0，实测 {adv[position]}"

    assert -1.0 not in adv


# ── 错误结构：E token 分配 ────────────────────────────────────────────────────


_BROKEN_TOOL_CALL = (
    "<tool_call>\n"
    "<function=robot_atomic_control>\n"
    "<parameter=action_type>\nWRONG_ACTION\n</parameter>\n"
    "</function>\n"
    "</tool_call>"
)


def test_broken_completion_has_error_token():
    """缺一个参数块的 completion：E 定位在「应出现 ``<parameter=angle_deg>``」处。

    P2（2026-11-18）口径变更：值 token 的错误现在也是 −1.0，所以**不能**再用
    "第一个 −1.0 就是 E"来定位错误点——必须按字符标注（``CharTag.ERROR``）定位。

    ★ P4（2026-11-24，负责人裁定「一组里存在结构错误 ⇒ 只训练最靠前那一个错处的正确
    写法，其它全扔」）：缺参数块是**结构错误**（GT 正确写法 = 该参数名首字符）
    ⇒ 整条只剩错处一个非零值；其余 token 全被 0 覆盖。
    ★ 2026-11-26（43e1100f 裁定「(b) 错处给 −1.0」）：那个非零值是 ``−1.0`` ——
    错处上模型写的是**错字符**，给正分等于奖励错字。
    """
    adv = _compute_advantages([_BROKEN_TOOL_CALL], _PERFECT_TARGETS)
    tags = _annotate_completion(_BROKEN_TOOL_CALL, _PERFECT_TARGETS).tags

    assert len(adv) == 1
    error_positions = [index for index, tag in enumerate(tags) if tag == CharTag.ERROR]
    assert error_positions, "构造前提：该 completion 必须有 E 定位"
    error_pos = error_positions[0]
    assert adv[0][error_pos] == -1.0, f"错处必须 −1.0（惩罚错字符），实测 {adv[0][error_pos]}"
    assert all(value == 0.0 for value in adv[0][error_pos + 1 :]), (
        f"错处之后必须全 0（drop_from），实测 {adv[0][error_pos + 1 :]}"
    )


# ── 值 token 只看自己对不对（P2：μ_f 已删）───────────────────────────────────


def test_group_value_advantage_follows_each_completion():
    """★ 三条一组：值 token 的 ±1 只看**这条自己**对不对，与同组其它 completion 无关。

    P2（2026-11-18）口径变更：旧式 ``adv(V) = raw − μ_f``（组内均值）已删除。
    所以这里钉的是**方向**而不是"相对谁更大"：
    A 完美 ⇒ 值 token 全 +1.0；B 动作错 ⇒ action_type 的 token 全 −1.0（角度对，仍是 +1.0）；
    C 角度错 ⇒ angle_deg 的 token 全 −1.0（动作对，仍是 +1.0）。
    """
    # A: 完美匹配 (action_type="逆时针旋转", angle_deg=16.9)
    perfect = _PERFECT_TOOL_CALL
    # B: 动作错，角度对 (action_type="顺时针旋转", angle_deg=16.9)
    wrong_action = perfect.replace("逆时针旋转", "顺时针旋转")
    # C: 动作对，角度错 (action_type="逆时针旋转", angle_deg=40)
    wrong_angle = perfect.replace("16.9", "40")

    adv = _compute_advantages([perfect, wrong_action, wrong_angle], _PERFECT_TARGETS)
    assert len(adv) == 3

    # A：值全对 ⇒ 两个字段的 token 都是 +1.0
    for position in _positions(perfect, "逆时针旋转") + _positions(perfect, "16.9"):
        assert adv[0][position] == 1.0, f"A 的值 token@{position} 必须 +1.0"

    # B：动作错（每个字符 −1.0）＋ 角度对（+1.0）
    for position in _positions(wrong_action, "顺时针旋转"):
        assert adv[1][position] == -1.0, f"B 的 action_type@{position} 必须 −1.0"
    for position in _positions(wrong_action, "16.9"):
        assert adv[1][position] == 1.0, f"B 的 angle_deg@{position} 必须 +1.0"

    # C：动作对（+1.0）＋ 角度错（40 远超容差 ⇒ −1.0）
    for position in _positions(wrong_angle, "逆时针旋转"):
        assert adv[2][position] == 1.0, f"C 的 action_type@{position} 必须 +1.0"
    for position in _positions(wrong_angle, "40"):
        assert adv[2][position] == -1.0, f"C 的 angle_deg@{position} 必须 −1.0"

    # ⚠ 「逐条闭合」在转正后只在**有分歧**的字段上成立：单条成组时该字段是「组内全对」
    #   ⇒ 被门控成 0（= 主席裁定的「组内全对就不训」）。所以这里改成钉两件真事：
    #   a) 有分歧的字段上，同一条 completion 的值 token 与邻居**无关**；
    #   b) 组内全对时它被门控成 0（依赖邻居是有意的，不是回归）。
    def _value_positions_of(text: str) -> list[int]:
        tags = _annotate_completion(text, _PERFECT_TARGETS).tags
        return [index for index, tag in enumerate(tags) if tag == CharTag.VALUE]

    alone = _compute_advantages([perfect], _PERFECT_TARGETS)[0]
    assert all(alone[position] == 0.0 for position in _value_positions_of(perfect)), (
        "组内全对（n=1）⇒ 值 token 全部被门控成 0"
    )
    # a) 同一个字段在两组里都**有分歧** ⇒ 这条 completion 的值 token 读数相同（逐条闭合）
    with_two = _compute_advantages([perfect, wrong_action], _PERFECT_TARGETS)
    assert with_two[0][_positions(perfect, "逆时针旋转")[0]] == 1.0
    assert adv[0][_positions(perfect, "逆时针旋转")[0]] == 1.0
    # b) 换邻居会改变读数只在「该字段组内是否都写对」这一件事上：
    #    两条组里 angle 都对 ⇒ 门控 0；三条组里 angle 有分歧 ⇒ 回到 +1.0。
    assert with_two[0][_positions(perfect, "16.9")[0]] == 0.0
    assert adv[0][_positions(perfect, "16.9")[0]] == 1.0


# ── 确定性验证 ────────────────────────────────────────────────────────────────


def test_advantage_computation_is_deterministic():
    """同一输入两次运行，advantage 结果完全一致。"""
    completions = [_PERFECT_TOOL_CALL, _BROKEN_TOOL_CALL]
    targets = _PERFECT_TARGETS

    adv1 = _compute_advantages(completions, targets)
    adv2 = _compute_advantages(completions, targets)

    assert len(adv1) == len(adv2)
    for i in range(len(adv1)):
        assert len(adv1[i]) == len(adv2[i])
        for j in range(len(adv1[i])):
            assert adv1[i][j] == pytest.approx(adv2[i][j]), (
                f"position [{i}][{j}]: {adv1[i][j]} != {adv2[i][j]}"
            )


def test_advantage_length_matches_completion_tokens():
    """advantage 列表长度 = completion 的 token 数（FakeTokenizer 下 = 字符数）。"""
    completions = [_PERFECT_TOOL_CALL, _BROKEN_TOOL_CALL]
    targets = _PERFECT_TARGETS
    adv = _compute_advantages(completions, targets)

    for i, c in enumerate(completions):
        expected_len = len(c)  # FakeTokenizer: 每字符一个 token
        assert len(adv[i]) == expected_len, (
            f"completion {i}: expected {expected_len} advantages, got {len(adv[i])}"
        )


# ── 末尾 EOS 惩罚 ─────────────────────────────────────────────────────────────


def test_incomplete_structure_gets_tail_eos():
    """结构不完整（未闭合）且非 max_len 截断：末尾字符标 E（adv=-1.0）。"""
    incomplete = "<tool_call>\n<function=robot_atomic_control>\n<parameter=action_type>\n逆时针旋转"
    # 没有 </tool_call> 闭合

    adv = _compute_advantages([incomplete], _PERFECT_TARGETS)

    assert len(adv) == 1
    # 末尾应有 E token
    assert adv[0][-1] == -1.0, f"expected tail EOS (-1.0), got {adv[0][-1]}"


def test_truncated_by_max_no_tail_eos():
    """max_len 硬截断：不标末尾 EOS（被外力切断，不算"没写完"）。"""
    incomplete = "<tool_call>\n<function=robot_atomic_control>\n<parameter=action_type>\n逆时针旋转"

    adv = _compute_advantages([incomplete], _PERFECT_TARGETS, truncated_by_max=[True])

    assert len(adv) == 1
    # 末尾不应有 E token（被截断保护）
    assert adv[0][-1] != -1.0, f"truncated: expected no tail EOS, got {adv[0][-1]}"


# ── 边界情况 ──────────────────────────────────────────────────────────────────


def test_empty_completion_raises():
    """空 completion 列表应报错。"""
    with pytest.raises(ValueError):
        _compute_advantages([], _PERFECT_TARGETS)


def test_mismatched_completions_and_annotations_raises():
    """completions 与 annotations 数量不匹配应报错。"""
    with pytest.raises(ValueError, match="aligned"):
        compute_group_advantages(
            completions=["a", "b"],
            annotations=[_annotate_completion("a", _PERFECT_TARGETS)],
            targets=_PERFECT_TARGETS,
            tokenizer=FakeTokenizer(),
            format_type="tool_call",
        )


def test_invalid_format_type_raises():
    """无效的 format_type 应报错。"""
    with pytest.raises(ValueError, match="format_type"):
        _compute_advantages([_PERFECT_TOOL_CALL], _PERFECT_TARGETS, format_type="invalid")


def test_think_tokens_have_zero_advantage():
    """THINK token 的 advantage 为 0。"""
    # 构造带 think 的 completion
    think_completion = "thinking\nLet me analyze the request.\nresponse\n" + _PERFECT_TOOL_CALL

    adv = _compute_advantages([think_completion], _PERFECT_TARGETS)

    assert len(adv) == 1
    # think 区域的 token 应全部为 0
    # think 标签 `thinking` 后的内容直到 `response` 都是 THINK
    # 验证至少有一些 advantage 为 0（THINK 区域）
    assert any(a == 0.0 for a in adv[0]), "expected some zero-advantage THINK tokens"
