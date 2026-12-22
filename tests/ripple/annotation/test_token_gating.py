"""P5（落地口径，2026-12-21 收尾）：**token 级门控**——组不再作判定单位。

口径出处（详见 ``graspo.ripple.annotation.advantages`` 模块 docstring 的 P5 段）：
负责人 2026-12-21 17:04 ``f548e197`` / 17:12 ``4d257b51`` 的原话（问句），落地口径由
commander 据此定下。要点：组内结构 token 全对就不训；不因可训 token 少而跳过；
把分组方法整套扔掉、全面聚焦 token 标注训练。

★ **2026-12-22 转正**：``GRASPO_P5_TOKEN_GATING`` 开关已删除，下面这套就是**唯一**口径
（没有"关着＝旧行为"的分支，也就没有那些护栏用例了）。

1. **逐位置门控**：组内每个位置（结构字符位 / 字段值位）看**所有读到它的 rollout**
   （被 ``drop_from`` 砍掉的 rollout 不算"读到"）——全都写对 ⇒ 该位置一律 ``0``；
   有分歧 ⇒ 门控不插手（⛔ 不做组内中心化 / z-score / baseline）。
   ⚠ 结构域里"有分歧 ⇒ 写对 +w / 写错 −1"走不到（结构错由 P4 接管、失配处不记槽位）
   ⇒ 结构域的实际效果是「除末尾 EOS 那条路以外全为 0」；值域照旧 ±1。
2. 门控覆盖**全部** token（结构 + 值），不再只作用于结构。
3. 保留「第一个错误之后全部 0」（``drop_from`` 一字未动）。
4. **删组判据**：不再按 ``perfect_skip`` / ``invalid`` 跳过；graspo 的 RETRY 谓词退出
   （⚠ msswift 上游 ``std==0`` 的重采样仍在，两臂对称），唯一的跳过理由是
   「该组没有任何非零 advantage 的 token」（``has_trainable_tokens``）。

本文件钉住：上面 1–4 四条、新判据的落点（``classify_group`` / ``plan_resample`` /
``compute_group_advantages``），以及转正后的 800 条参考账本（SHA256，见 conftest）。
"""

from __future__ import annotations

import hashlib

import pytest

from graspo.flow.backend.msswift.retry import is_resample_needed, plan_resample
from graspo.ripple.annotation.advantages import (
    all_correct_structure_slots,
    apply_tail_eos,
    compute_group_advantages,
    group_value_spans,
    reached_structure_slots,
    structure_gate_payload,
    value_gate_payload,
)
from graspo.ripple.annotation.char_tag import CharTag
from graspo.ripple.annotation.labeler import AnnotationInput, AnnotationResult, annotate
from graspo.ripple.group_decision import GroupDecision, classify_group, has_trainable_tokens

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

#: 完全正确的输出（结构 + 工具名 + 两个参数值全对）。
GOOD = (
    "<tool_call>\n<function=robot_atomic_control>\n<parameter=action_type>\n"
    "逆时针旋转\n</parameter>\n<parameter=angle_deg>\n16.9\n</parameter>\n</function>\n"
    "</tool_call>"
)
#: 工具名写错（**值**域，不产生 ``StructureError`` ⇒ P4 不触发、``drop_from`` 砍掉名字之后）。
WRONG_NAME = GOOD.replace("robot_atomic_control", "extend_arm")
#: 枚举值写错（值域，结构全对）。
WRONG_ENUM = GOOD.replace("逆时针旋转", "顺时针旋转")
#: 值类型错（T12：GT 是数字、模型写了非数字）⇒ E 在值首字符 + ``drop_from`` 砍掉后面。
BAD_TYPE = GOOD.replace("16.9", "abc")
#: 半截输出：写到第一个 ``</parameter>`` 就停（结构不完整 ⇒ 末尾 EOS 把末字符改判成 E）。
TRUNCATED = GOOD[: GOOD.index("</parameter>") + len("</parameter>")]

NAME_TOKENS = len("robot_atomic_control")
NAME_START = GOOD.index("<function=") + len("<function=")
ENUM_AT = GOOD.index("逆时针旋转")
ANGLE_AT = GOOD.index("16.9")


class FakeTokenizer:
    """每字符一个 token，offset ``(i, i+1)``（与既有 advantage 测试同一模式）。"""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) % 1000 for char in text]

    def __call__(self, text: str, return_offsets_mapping: bool = False, **kwargs):
        offsets = [(i, i + 1) for i in range(len(text))]

        class FakeEncoding:
            def __init__(self, input_ids, offset_mapping):
                self.input_ids = input_ids
                self.offset_mapping = offset_mapping

            def get(self, key, default=None):
                return getattr(self, key, default)

        return FakeEncoding(self.encode(text), offsets)


def _annotate(completion: str):
    return annotate(
        AnnotationInput(
            completion_text=completion, targets=TARGETS, tokenizer=None, format_type="tool_call"
        )
    )


def _advantages(completions: list[str]) -> list[list[float]]:
    """组内逐 token advantage（1 字符 = 1 token ⇒ 下标即字符下标）。"""
    return compute_group_advantages(
        completions=completions,
        annotations=[_annotate(text) for text in completions],
        targets=TARGETS,
        tokenizer=FakeTokenizer(),
        format_type="tool_call",
    )


def _read(completions: list[str]):
    """算这组的逐 token advantage（门控已是唯一口径，不再有"开关状态"）。"""
    return _advantages(completions)


def _tags(text: str) -> list[CharTag]:
    """末尾 EOS 之后的字符标注（= advantage 计算内部用的那份）。"""
    return apply_tail_eos(text, _annotate(text).tags, "tool_call")


def _tail_structure_chars(text: str) -> list[int]:
    """工具名闭合 ``>`` 之后的**结构**字符下标（真实数据里那 17 个 token 的来源）。"""
    name_end = text.index(">", NAME_START)
    tags = _tags(text)
    return [index for index in range(name_end + 1, len(text)) if tags[index] is CharTag.STRUCTURE]


# ══════════════════════════════════════════════════════════════════════════════
# 0. 槽位身份是必需载荷（门控按 GT 槽位判「组内全对」）
# ══════════════════════════════════════════════════════════════════════════════


def test_annotator_always_records_structure_slots() -> None:
    """标注器**恒**产出 ``structure_slots``（转正后不再有"开关都不开就不记"的路径）。

    槽位只是旁挂载荷：``tags`` / ``fields`` 一个字符都没变（改标签就改了 advantage 口径）。
    """
    annotation = _annotate(GOOD)
    assert annotation.structure_slots is not None, "必须产出逐字符 GT 结构槽位身份"
    assert len(annotation.structure_slots) == len(GOOD), "槽位与字符一一对齐"
    without_slots = AnnotationResult(tags=annotation.tags, fields=annotation.fields)
    assert without_slots.tags == annotation.tags and without_slots.fields == annotation.fields


# ══════════════════════════════════════════════════════════════════════════════
# 1. 组内全对的结构位置 ⇒ 0（关键用例：8 条都写对工具名，名字之后的尾段）
# ══════════════════════════════════════════════════════════════════════════════


def test_all_correct_structure_positions_get_zero() -> None:
    """★ 关键用例：8 条 rollout 都写对工具名 ⇒ 名字之后的**全部**结构 token 必须为 0。

    组 = 7 条全对 + 1 条值类型错（T12）。尾段每个位置"读到的 rollout 都写对" ⇒ 一律 0
    （旧口径的 ``k = min(S 字符数)`` 位置代理会把尾段留成白拿 +1，那笔已删）。
    """
    group = [GOOD] * 7 + [BAD_TYPE]
    tags = _tags(GOOD)
    tail = _tail_structure_chars(GOOD)
    assert tail, "构造前提：名字之后有结构字符"

    gating = _read(group)
    for index in range(7):
        assert all(gating[index][i] == 0.0 for i in tail), (
            f"第 {index} 条：名字之后的结构位置组内全对 ⇒ 必须为 0，"
            f"实测 {[gating[index][i] for i in tail]}"
        )
        assert all(
            gating[index][i] == 0.0 for i, tag in enumerate(tags) if tag is CharTag.STRUCTURE
        ), "组内每条都走过的结构位置全部全对 ⇒ 整条结构 token 全 0"


def test_first_error_row_still_zeroes_after_its_error() -> None:
    """T12 那条：E 在值首字符，其后全 0（``drop_from`` 行为一字未动）。"""
    gating = _read([GOOD] * 7 + [BAD_TYPE])
    error_at = BAD_TYPE.index("abc")
    assert all(value == 0.0 for value in gating[7][error_at + 1 :]), "第一个错误之后必须全部 0"
    assert gating[7][error_at] == -1.0, "错处照旧 −1.0"


def test_truncated_rollout_makes_exactly_its_tail_position_divergent() -> None:
    """末尾 EOS 的 E（"该结束却没结束"）让**那一个**位置变成"组内有分歧"。

    组 = 7 条全对 + 1 条半截（写到 ``</parameter>`` 就停）。末尾 EOS 把那条的最后一个非空白
    字符改判成 E ⇒ 该位置（GT 槽位）有 rollout 写错 ⇒ 不走门控（写对的那 7 条仍是 +1），
    而**它没走到的位置**照旧被门控成 0。这就是「至少一条写错 ⇒ 写对的 +1、写错的 −1」。
    """
    gating = _read([GOOD] * 7 + [TRUNCATED])
    tail_eos_char = len(TRUNCATED.rstrip()) - 1
    assert _tags(TRUNCATED)[tail_eos_char] is CharTag.ERROR, "构造前提：末尾 EOS 打了 E"
    assert gating[0][tail_eos_char] == 1.0, "有分歧的位置：写对的那 7 条仍是 +1"
    assert gating[7][tail_eos_char] == -1.0, "写错的那条：−1"
    tail_tags = _tags(GOOD)
    assert all(
        gating[0][i] == 0.0
        for i in range(tail_eos_char + 1, len(GOOD))
        if tail_tags[i] is CharTag.STRUCTURE
    ), "半截那条没走到的结构位置：只有全对的那 7 条读到 ⇒ 门控成 0"
    assert all(value == 0.0 for value in gating[7][tail_eos_char + 1 :]), "半截那条之后全 0"


# ══════════════════════════════════════════════════════════════════════════════
# 2. 有分歧的位置 ⇒ 写对的 +1 / 写错的 −1，幅度不变（无组内归一化）
# ══════════════════════════════════════════════════════════════════════════════


def test_divergent_position_keeps_plus_minus_one() -> None:
    """★ 组内有分歧 ⇒ 正确 +1 / 错误 −1；**没有中心化**（幅度仍是 1）。"""
    gating = _advantages([GOOD] * 7 + [WRONG_NAME])
    name = range(NAME_START, NAME_START + NAME_TOKENS)

    assert all(gating[0][i] == 1.0 for i in name), "工具名写对的 7 条：+1"
    assert all(gating[7][i] == -1.0 for i in range(NAME_START, NAME_START + len("extend_arm"))), (
        "工具名写错的那条：−1（写的 10 个字符）"
    )
    amplitudes = {abs(value) for row in gating for value in row if value != 0.0}
    assert amplitudes == {1.0}, f"幅度必须仍是 1.0（⛔ 不做组内归一化），实测 {amplitudes}"


def test_divergent_value_field_keeps_plus_minus_one() -> None:
    """值域分歧同样保号：枚举写对 +1 / 写错 −1，幅度 1（不动组内均值）。"""
    gating = _advantages([GOOD] * 7 + [WRONG_ENUM])
    enum = range(ENUM_AT, ENUM_AT + len("逆时针旋转"))
    assert all(gating[0][i] == 1.0 for i in enum)
    assert all(gating[7][i] == -1.0 for i in enum)


# ══════════════════════════════════════════════════════════════════════════════
# 3. 第一个错误之后全部 0；错得早的 rollout 不参与后面位置的门控判定
# ══════════════════════════════════════════════════════════════════════════════


def test_drop_from_still_zeroes_everything_after_the_first_error() -> None:
    """``drop_from`` 行为一字未动：工具名写错 ⇒ 名字之后全 0（结构、值一并出局）。"""
    gating = _advantages([GOOD] * 7 + [WRONG_NAME])
    name_end = WRONG_NAME.index(">", NAME_START)
    assert all(value == 0.0 for value in gating[7][name_end + 1 :]), (
        f"名字之后必须全 0，实测 {[v for v in gating[7][name_end + 1 :] if v != 0.0][:5]}"
    )


def test_early_error_row_does_not_take_part_in_later_positions() -> None:
    """★ 错得早的那条**不算"读到"**后面的位置 ⇒ 全对的那 7 条尾段照旧被门控成 0。

    若把被砍掉那条当成"读到且写错"，尾段就变成"有分歧" ⇒ 那 7 条会拿 +1。
    """
    gating = _advantages([GOOD] * 7 + [WRONG_NAME])
    tail = _tail_structure_chars(GOOD)
    assert tail
    assert all(gating[0][i] == 0.0 for i in tail), (
        "被 drop 的那条不参与后面位置的门控判定 ⇒ 尾段仍是组内全对 ⇒ 0"
    )
    # 被 drop 掉的结构字符不带槽位身份 ⇒ 不算"读到"
    slots = _annotate(WRONG_NAME).structure_slots
    name_end = WRONG_NAME.index(">", NAME_START)
    assert slots is not None
    assert all(slot is None for slot in slots[name_end + 1 :])


def test_reached_and_all_correct_slots_are_position_level() -> None:
    """门控判据本身：按**槽位身份**求组内交集，排除被 drop 的与"读到但写错"的。"""
    structures = CharTag.STRUCTURE
    tags_list = [
        [structures, structures, structures],
        [structures, CharTag.ERROR, CharTag.DROPPED],
        [CharTag.DROPPED, CharTag.DROPPED, CharTag.DROPPED],
    ]
    slots = [[0, 1, 2], [0, 1, None], [None, None, None]]
    assert reached_structure_slots(tags_list, slots) == [{0, 1, 2}, {0, 1}, set()], (
        "读到 = 有槽位身份且不是被 drop 的字符（D 不算读到）"
    )
    assert all_correct_structure_slots(tags_list, slots) == {0, 2}, (
        "槽位 1 被第 2 条写错（E）⇒ 不走门控；0 与 2 读到的都写对 ⇒ 门控"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 4. 值 token 也受门控
# ══════════════════════════════════════════════════════════════════════════════


def test_value_tokens_are_gated_too() -> None:
    """★ 8 条都写对同一个参数值 ⇒ 该值 token 一律 0。"""
    group = [GOOD] * 7 + [WRONG_NAME]
    gating = _read(group)
    for value_text, start in (("逆时针旋转", ENUM_AT), ("16.9", ANGLE_AT)):
        positions = range(start, start + len(value_text))
        assert all(gating[0][i] == 0.0 for i in positions), (
            f"组内发过该字段的 rollout 都写对 ``{value_text}`` ⇒ 必须为 0"
        )


def test_all_correct_tool_name_is_gated_when_every_row_gets_it_right() -> None:
    """工具名是**值**（``__tool_name__``）：组内 8 条都写对 ⇒ 名字 token 也归零。"""
    gating = _read([GOOD] * 7 + [BAD_TYPE])
    name = range(NAME_START, NAME_START + NAME_TOKENS)
    assert all(gating[0][i] == 0.0 for i in name), "8 条都写对工具名 ⇒ 名字之后不许再拿 +1"


def test_divergent_name_is_not_gated() -> None:
    """工具名有分歧 ⇒ 名字 token 照旧 ±1（门控只在"全对"时下手）。"""
    gating = _read([GOOD] * 7 + [WRONG_NAME])
    assert gating[0][NAME_START] == 1.0
    assert gating[7][NAME_START] == -1.0


def test_value_gate_reads_fields_from_the_group_spans() -> None:
    """值门控的输入是**组内逐条字段分**：写对=1.0 / 写错=0.0。"""
    completions = [GOOD, WRONG_ENUM]
    spans = group_value_spans(
        completions=completions,
        annotations=[_annotate(text) for text in completions],
        targets=TARGETS,
        numeric_tolerance=0.2,
    )
    raws: dict[str, list[float]] = {}
    for row in spans:
        for _s, _e, field, raw in row:
            raws.setdefault(field, []).append(raw)  # type: ignore[arg-type]
    assert raws["action_type"] == [1.0, 0.0], "一个写对一个写错"
    assert raws["angle_deg"] == [1.0, 1.0]
    assert raws["__tool_name__"] == [1.0, 1.0], "两条都写对工具名"


# ══════════════════════════════════════════════════════════════════════════════
# 5. 整组全对 ⇒ 无任何非零 advantage ⇒ 跳过（新判据）
# ══════════════════════════════════════════════════════════════════════════════


def test_all_correct_group_has_no_trainable_token() -> None:
    """★ 整组全对 ⇒ 每个位置都全对 ⇒ 没有任何非零 advantage ⇒ 被跳过。"""
    gating = _advantages([GOOD] * 8)
    assert all(value == 0.0 for row in gating for value in row), "整组全对 ⇒ 全 0"
    assert has_trainable_tokens(gating) is False, (
        "唯一的跳过理由：该组没有任何非零 advantage 的 token"
    )


def test_group_keeps_the_tokens_that_actually_differ() -> None:
    """有不一致的位置 ⇒ 该组仍可训（"token 少不该影响优化方向"）。"""
    gating = _advantages([GOOD] * 7 + [WRONG_NAME])
    trainable = [sum(1 for value in row if value != 0.0) for row in gating]
    assert has_trainable_tokens(gating) is True
    assert trainable[:7] == [NAME_TOKENS] * 7, "写对工具名的那 7 条只剩工具名那 20 个 token"
    assert trainable[7] == len("extend_arm"), "写错的那条只剩名字那段"


def test_has_trainable_tokens_reads_any_nonzero_advantage() -> None:
    """``has_trainable_tokens`` 的判据：任意一个 ``!= 0`` 的 token 就算可训。"""
    assert has_trainable_tokens([[0.0, 0.0], []]) is False
    assert has_trainable_tokens([[0.0, 0.0], [0.0, -1.0]]) is True
    assert has_trainable_tokens([]) is False


# ══════════════════════════════════════════════════════════════════════════════
# 6. 删组判据：classify_group / retry 在门控下不再拦组
# ══════════════════════════════════════════════════════════════════════════════


def _classify(rewards: list[float], **kwargs) -> object:
    return classify_group(
        rewards,
        [1.0] * len(rewards),
        retry_count=0,
        rollout_max_retries=3,
        **kwargs,
    )


def test_classify_group_never_skips_under_gating() -> None:
    """★ 全对组（旧口径 ``perfect_skip``）⇒ 门控下判"可训"，跳过交给 token 判据。"""
    decision = _classify([1.0] * 8)
    assert decision.decision is GroupDecision.TRAINABLE_MAX_CORRECT
    assert decision.should_train is True
    assert decision.should_retry is False


def test_classify_group_never_retries_or_invalids_under_gating() -> None:
    """零方差 / 不可解析 / 全错 ⇒ 一律不再 retry、不再 invalid。"""
    cases = [
        ([0.0] * 8, {}),
        ([0.5] * 8, {}),
        ([0.0] * 8, {"best_completion_has_parse_error": True}),
        ([1.0] * 8, {"best_completion_has_parse_error": True}),
    ]
    for rewards, kwargs in cases:
        decision = _classify(list(rewards), **kwargs)
        assert decision.should_train is True, f"rewards={rewards} ⇒ 必须可训"
        assert decision.should_retry is False, f"rewards={rewards} ⇒ 不得触发重采"
        assert decision.decision not in {GroupDecision.RETRY, GroupDecision.INVALID}


def test_empty_group_is_still_invalid_under_gating() -> None:
    """空组照旧 ``invalid``：没有 rollout 可判是接线/配置错误，不是"没有 token 可训"。"""
    assert _classify([]).decision is GroupDecision.INVALID


def test_retry_plan_is_noop_under_gating() -> None:
    """graspo 的重采（retry）在新开关下不再被这些判据触发：``plan_resample`` 直接 noop。

    ⚠ 只说 **graspo 的 RETRY 谓词**：msswift 的上游重采样（``dynamic_sample``，谓词看
    ``std == 0``）仍在、两臂对称（P5 臂实测 0 次、基线臂每臂 5–20 次）；native 侧则是
    ``should_retry`` 驱动的循环，真的一轮就退出（见 ``test_retry_budget.py``）。
    """
    decisions = [_classify([0.0] * 8), _classify([1.0] * 8)]
    assert not any(is_resample_needed(decision) for decision in decisions)
    plan = plan_resample(decisions, [0, 0], max_attempts=3)
    assert plan.is_noop is True, f"不得有任何组进 replace/exhausted，实测 {plan}"


# ══════════════════════════════════════════════════════════════════════════════
# 7. 边界：门控要整组；没有槽位身份时结构不门控
# ══════════════════════════════════════════════════════════════════════════════


def test_sharded_call_without_the_whole_group_payload_fails_closed() -> None:
    """★ 分卡（dp>1）⇒ 整组载荷必须由设施层送来；**缺席就显式失败**。

    ``holds_group_shard=True`` 是「本次调用只持切片」的**显式**证据；此时缺
    ``group_structure_slots`` / ``group_value_field_counts`` ⇒ ``ValueError``。
    ⛔ 不退化成「按本卡切片判全对」：那会把「本卡都写对、别的卡写错了」的位置也置 0
    （过度 mask ⇒ dp=1 与 dp≥2 读数不可比）。
    """
    with pytest.raises(ValueError, match="整组载荷缺席"):
        compute_group_advantages(
            completions=[GOOD, GOOD],
            annotations=[_annotate(GOOD)] * 2,
            targets=TARGETS,
            tokenizer=FakeTokenizer(),
            format_type="tool_call",
            holds_group_shard=True,
        )


def test_json_shard_only_needs_the_value_payload() -> None:
    """``json`` 有意不门控结构（无 GT 槽位）⇒ 分片时只要求值那份载荷。"""
    targets = [{"output": {"content": {"answer": "4"}}}]
    text = '```json\n{"answer": "4"}\n```'
    annotations = [annotate(AnnotationInput(text, targets, None, "json")) for _ in range(2)]
    with pytest.raises(ValueError, match="group_value_field_counts"):
        compute_group_advantages(
            completions=[text, text],
            annotations=annotations,
            targets=targets,
            tokenizer=FakeTokenizer(),
            format_type="json",
            holds_group_shard=True,
        )
    counted = compute_group_advantages(
        completions=[text, text],
        annotations=annotations,
        targets=targets,
        tokenizer=FakeTokenizer(),
        format_type="json",
        holds_group_shard=True,
        group_value_field_counts=value_gate_payload(
            completions=[text, text], annotations=annotations, targets=targets
        ),
    )
    assert counted is not None, "给了值载荷 ⇒ 分片路径不炸（结构仍维持 +w）"


def _whole_group_payloads(completions: list[str]) -> dict[str, object]:
    """整组的 ``(读到, 写错)`` 槽位集合与逐字段计数 —— 与设施层会合出来的**同一个形态**。"""
    annotations = [_annotate(text) for text in completions]
    per_rollout = structure_gate_payload(
        completions=completions, annotations=annotations, format_type="tool_call"
    )
    return {
        "annotations": annotations,
        "group_structure_slots": (
            frozenset().union(*(reads for reads, _errors in per_rollout)),
            frozenset().union(*(errors for _reads, errors in per_rollout)),
        ),
        "group_value_field_counts": value_gate_payload(
            completions=completions, annotations=annotations, targets=TARGETS
        ),
    }


def test_whole_group_payloads_reproduce_the_dp1_readings() -> None:
    """★ 整组就在手里（dp=1）时把载荷显式传回 ⇒ 与不传**逐位相同**。

    这是 dp>1 那条路径的判据面：设施层只要把**整组**的两份载荷送回来，算法层的结果就与
    dp=1 一样（真实多卡会合由 ``tests/flow/backend/native/trainer/
    test_token_gating_sharded_gloo.py`` 钉住）。
    """
    group = [GOOD] * 7 + [WRONG_ENUM]
    payloads = _whole_group_payloads(group)
    kwargs = dict(
        completions=group,
        annotations=payloads["annotations"],
        targets=TARGETS,
        tokenizer=FakeTokenizer(),
        format_type="tool_call",
    )
    implicit = compute_group_advantages(**kwargs)
    explicit = compute_group_advantages(
        **kwargs,
        group_structure_slots=payloads["group_structure_slots"],
        group_value_field_counts=payloads["group_value_field_counts"],
    )
    assert implicit == explicit, "整组在场时显式载荷必须与本地判据完全等价（dp=1 逐位不变）"


def test_shard_with_whole_group_payloads_matches_the_dp1_rows() -> None:
    """★★ dp>1 的核心判据：**本卡切片 + 整组载荷** 的结果 == dp=1 整组跑出来那几行。

    切法就是 ``native`` 的切法（卡 r 持槽位 ``[r·G/2, (r+1)·G/2)``）。构造型用例：
    卡 0 = 4 条全对、卡 1 = 4 条枚举值写错 ⇒

    - 结构位置：8 条都写对 ⇒ 整组全对 ⇒ 一律 0；
    - 工具名：8 条都写对 ⇒ 0；
    - ``angle_deg``：8 条都满分 ⇒ 0；
    - ``action_type``：4 对 4 错 ⇒ **有分歧** ⇒ 照旧 ±1（卡 0 那 4 条 +1、卡 1 那 4 条 −1）。

    ⚠ 若按本卡切片判（卡 0 眼里 4 条全对），``action_type`` 也会被门控掉 ⇒ 卡 0 全 0。
    两个读数不同 ⇒ 这条断言**能失败**（阳性对照见下一条）。
    """
    whole = [GOOD] * 4 + [WRONG_ENUM] * 4
    payloads = _whole_group_payloads(whole)
    step = len(whole) // 2
    for shard in (whole[:step], whole[step:]):
        rows = compute_group_advantages(
            completions=shard,
            annotations=[_annotate(text) for text in shard],
            targets=TARGETS,
            tokenizer=FakeTokenizer(),
            format_type="tool_call",
            holds_group_shard=True,
            group_structure_slots=payloads["group_structure_slots"],
            group_value_field_counts=payloads["group_value_field_counts"],
        )
        offset = 0 if shard[0] is whole[0] else step
        reference = compute_group_advantages(
            completions=whole,
            annotations=payloads["annotations"],
            targets=TARGETS,
            tokenizer=FakeTokenizer(),
            format_type="tool_call",
        )[offset : offset + step]
        assert rows == reference, "分卡 + 整组载荷必须与 dp=1 整组的同几行逐位一致"

    # 期望值独立算出（不依赖实现）：只有「有分歧的」那个字段的值 token 还活着。
    expected_positive = [ENUM_AT + offset for offset in range(len("逆时针旋转"))]
    shard = whole[:step]
    rows = compute_group_advantages(
        completions=shard,
        annotations=[_annotate(text) for text in shard],
        targets=TARGETS,
        tokenizer=FakeTokenizer(),
        format_type="tool_call",
        holds_group_shard=True,
        group_structure_slots=payloads["group_structure_slots"],
        group_value_field_counts=payloads["group_value_field_counts"],
    )
    for row in rows:
        assert [index for index, value in enumerate(row) if value != 0.0] == expected_positive, (
            f"卡 0 每条 rollout 只应剩 action_type 那 {len(expected_positive)} 个值 token"
        )
        assert {row[index] for index in expected_positive} == {1.0}

    # ★ 阳性对照：不给载荷（= 只看本卡切片）⇒ 卡 0 的 action_type 也被判「全对」⇒ 全 0。
    local_only = compute_group_advantages(
        completions=whole[:step],
        annotations=[_annotate(text) for text in whole[:step]],
        targets=TARGETS,
        tokenizer=FakeTokenizer(),
        format_type="tool_call",
    )
    assert all(value == 0.0 for row in local_only for value in row), (
        "按本卡切片判全对就会把有分歧的字段也门控掉（过度 mask）——这正是必须会合的理由"
    )


def test_tool_call_without_slots_fails_closed() -> None:
    """★ fail-closed（2026-12-21 审查 #1）：``tool_call`` 拿不到槽位身份 ⇒ **显式失败**。

    静默降级后的形态是最坏的一种：结构那笔 +5168 全额回来（P3 的 ``k`` 也不再遮）、
    值域却被门控、组判据已删 —— ⛔ 不许一路跑完才靠指标发现"这不是 P5"。
    """
    annotation = _annotate(GOOD)
    annotations = [
        AnnotationResult(tags=annotation.tags, fields=annotation.fields) for _ in range(2)
    ]
    with pytest.raises(ValueError, match="per-slot 结构身份"):
        compute_group_advantages(
            completions=[GOOD, GOOD],
            annotations=annotations,
            targets=TARGETS,
            tokenizer=FakeTokenizer(),
            format_type="tool_call",
        )


def test_json_format_is_intentionally_not_gated() -> None:
    """``json`` 是**有意**不门控结构的（没有 GT 槽位可比）⇒ 维持 +w；值门控照常。"""
    targets = [{"output": {"content": {"answer": "4"}}}]
    text = '```json\n{"answer": "4"}\n```'
    annotations = [annotate(AnnotationInput(text, targets, None, "json")) for _ in range(2)]
    assert all(ann.structure_slots is None for ann in annotations), "json 恒无槽位身份"
    gating = compute_group_advantages(
        completions=[text, text],
        annotations=annotations,
        targets=targets,
        tokenizer=FakeTokenizer(),
        format_type="json",
    )
    tags = annotations[0].tags
    structure_values = [
        value for tag, value in zip(tags, gating[0], strict=True) if tag is CharTag.STRUCTURE
    ]
    assert structure_values and all(value == 1.0 for value in structure_values), (
        "json 没有槽位身份 ⇒ 结构位置永不判为「全对」 ⇒ 维持 +w"
    )
    value_values = [
        value for tag, value in zip(tags, gating[0], strict=True) if tag is CharTag.VALUE
    ]
    assert value_values and all(value == 0.0 for value in value_values), (
        "值域照常门控：两条都写对 ``answer`` ⇒ 该字段的值 token 一律 0"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 8. 转正后的参考账本（800 条真实 rollout，逐 token advantage 的 SHA256）
# ══════════════════════════════════════════════════════════════════════════════


def _digest(rows: list[list[float]]) -> str:
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def test_readings_match_the_reference_ledger(
    real_rollout_readings: dict, reference_adv_digest: str
) -> None:
    """★ 护栏：800 条逐 token advantage 必须与**转正后的参考账本**逐位一致（SHA256）。

    ``REFERENCE_ADV_DIGEST``（见 ``conftest.py``）是 2026-12-22 转正那一刻的读数：它与
    P5 开着时的账本**逐位相同**（转正只删开关，不改口径），与本轮 7 臂实验的读数同源。
    改动任何逐位置门控/值规则/末尾 EOS 都会让它变 ⇒ 这就是"口径没被悄悄改"的护栏。
    """
    rows = real_rollout_readings["rows"]
    assert len(rows) == 800
    assert _digest(rows) == reference_adv_digest, "口径被改动了（逐 token advantage 变了）"
    assert sum(sum(row) for row in rows) == pytest.approx(-473.0)
    assert sum(1 for row in rows if sum(row) > 0) == 163
