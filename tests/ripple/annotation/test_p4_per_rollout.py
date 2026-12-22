"""P4 **逐 rollout**（2026-12-22 主席裁定，替换 2026-11-24 的组级口径）。

裁定原话：「**P4 要逐 rollout，新的裁定替换旧的裁定**」——12-21 的「聚焦第一问」按逐 rollout 落地。

## 新口径（本文件钉的就是它）

一条 rollout 有**结构错误**（标注器给出 ``StructureError``）⇒ **只影响它自己**：

- 该条**第一个错处** ``−1.0``、**其后全 0**（标注器的 ``E`` + ``drop_from``，既有 per-token 规则）；
- 错处**之前**的位置按逐位置门控 / 值 ±1 **照常**（12-21 原话：「第一个错误之前的前缀照样
  拿 +1 …… 如果这一组这个位置上都是对的，就不要训了」）；
- ⛔ **不再**出现「组里一条 rollout 结构错 ⇒ 整组（含另外 7 条）的值信号被一起清零」。

## 被替换掉的旧口径（对照，便于看红点）

旧（11-24）：整组任一 rollout 有结构错误 ⇒ 只有 ``rank`` 最小的那一个错处 ``−1.0``，
**整组其余 token 全 0**（``advantages.first_structure_error_chars`` +
``group_first_structure_error_rank`` 的跨卡 ``min`` 归约）。三个函数/参数已删除：
把一个假的 ``first_structure_error_chars`` 塞回 ``advantages`` 并让 ``compute_group_advantages``
用它覆盖 ⇒ 下面第 1、3、4 条立刻红。

⛔ 期望值不用被测实现算：组 = 手写 completion 列表，下标用模板常量算；
错处下标取自标注器的 ``StructureError``（那是标注口径自己的记录），并另断言该处 tag 是 ``E``。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from graspo.ripple.annotation.advantages import compute_group_advantages
from graspo.ripple.annotation.char_tag import CharTag
from graspo.ripple.annotation.labeler import AnnotationInput, annotate

TOKENIZER = Path(__file__).resolve().parents[3] / ".local/p0p1p2-verify/tok"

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

GOOD = ROBOT.format("逆时针旋转", "16.9")
#: 枚举值写错（**值**域 ⇒ 不产生 ``StructureError``）。
WRONG_ENUM = ROBOT.format("顺时针旋转", "16.9")
#: 第一个 ``</parameter>`` 拼错 ⇒ 结构错误在**靠前**那个闭合标签上。
EARLY = GOOD.replace("</parameter>", "</parametr>", 1)
#: 只把**最后**一个 ``</parameter>`` 拼错 ⇒ 结构错误更靠后。
_HEAD, _, _TAIL = GOOD.rpartition("</parameter>")
LATE = _HEAD + "</parametr>" + _TAIL

#: ``<tool_call>``(11) + ``\n``(1) + ``<function=``(10)。
NAME_START = len("<tool_call>") + 1 + len("<function=")
#: 「有分歧的那个字段」的值在 completion 里的起点 / 字符数（自变量，不用实现算）。
ENUM_AT = GOOD.index("逆时针旋转")
ENUM_TOKENS = len("逆时针旋转")
ANGLE_AT = GOOD.index("16.9")
ANGLE_TOKENS = len("16.9")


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
    return compute_group_advantages(
        completions=completions,
        annotations=[_annotate(text) for text in completions],
        targets=TARGETS,
        tokenizer=FakeTokenizer(),
        format_type="tool_call",
    )


def _nonzero(adv: list[float]) -> list[tuple[int, float]]:
    return [(index, value) for index, value in enumerate(adv) if value != 0.0]


def _error_char(completion: str) -> int:
    """本条**第一个错处**的字符下标；并独立断言那一处标签确实是 ``E``。"""
    annotation = _annotate(completion)
    error = annotation.structure_error
    assert error is not None, "构造前提：本条必须有结构错误"
    assert annotation.tags[error.char_index] is CharTag.ERROR, "错处必须标成 E"
    return error.char_index


# ══════════════════════════════════════════════════════════════════════════════
# 1. ★ 核心：一条 rollout 的结构错**不再**清掉同组其它 rollout 的值信号
# ══════════════════════════════════════════════════════════════════════════════


def test_a_structure_error_does_not_clear_the_other_rollouts() -> None:
    """★ 组 = 4 条全对 + 3 条枚举值写错 + 1 条**结构错** ⇒ 前 7 条的值信号照旧。

    旧口径（组级 P4）会把整组清成 0（另外 7 条一个非零都没有）——本条的断言正是它做不到的
    那件事，所以旧口径回来 ⇒ 立刻红。
    """
    completions = [GOOD, WRONG_ENUM, GOOD, WRONG_ENUM, GOOD, WRONG_ENUM, GOOD, EARLY]
    advice = _advantages(completions)
    expected = [ENUM_AT + offset for offset in range(ENUM_TOKENS)]

    for index, sign in ((0, 1.0), (2, 1.0), (4, 1.0), (6, 1.0)):
        assert [position for position, _value in _nonzero(advice[index])] == expected, (
            f"全对那条 #{index} 只应剩有分歧字段的 {ENUM_TOKENS} 个值 token，"
            f"实测 {_nonzero(advice[index])}"
        )
        assert {value for _position, value in _nonzero(advice[index])} == {sign}
    for index in (1, 3, 5):
        assert [position for position, _value in _nonzero(advice[index])] == expected
        assert {value for _position, value in _nonzero(advice[index])} == {-1.0}

    # 出错那条：错处之前的值照样 ±1（它是全对的值 ⇒ +1），错处自己 −1。
    assert _nonzero(advice[7]) == [
        *[(ENUM_AT + offset, 1.0) for offset in range(ENUM_TOKENS)],
        (_error_char(EARLY), -1.0),
    ], f"出错那条 = 错处之前的正常信号 + 错处 −1，实测 {_nonzero(advice[7])}"


# ══════════════════════════════════════════════════════════════════════════════
# 2. ★ 出错那条：第一个错处 −1.0，其后**全 0**
# ══════════════════════════════════════════════════════════════════════════════


def test_the_error_rollout_is_zeroed_after_its_first_error() -> None:
    """8 条里 1 条拼错闭合标签：非零**只有**那一个错处（−1.0），其后一个不剩。

    同组 7 条全对 ⇒ 所有位置都被逐位置门控掉（结构按槽位、值按字段、工具名整组写对）
    ⇒ 它们全 0。所以「只惩罚第一个错处、其后全 0」在这条用例里是可判别的：
    它既是 P4 逐 rollout 的要求，也是 ``drop_from`` 的既有语义。
    """
    completions = [GOOD] * 7 + [EARLY]
    advice = _advantages(completions)
    error_at = _error_char(EARLY)

    assert _nonzero(advice[7]) == [(error_at, -1.0)], (
        f"出错那条只允许错处一个 −1.0，实测 {_nonzero(advice[7])}"
    )
    assert all(value == 0.0 for value in advice[7][error_at + 1 :]), "错处之后必须全 0（drop_from）"
    for index in range(7):
        assert _nonzero(advice[index]) == [], (
            f"同组全对的 rollout #{index} 应为全 0，实测 {_nonzero(advice[index])}"
        )


def test_each_erroring_rollout_punishes_its_own_first_error() -> None:
    """★ 两条 rollout 各有不同位置的结构错 ⇒ **各罚各的**（逐 rollout，不取组内最靠前）。

    旧口径只罚 ``rank`` 最小的那个错处、把另一条也清零（旧用例叫
    ``test_earliest_structural_error_wins_across_rollouts``）——本次裁定把那条**替换**成
    本条：两个错处**同时**是 −1.0，两条都在训练自己那一处。
    """
    completions = [GOOD, EARLY, LATE, GOOD]
    advice = _advantages(completions)
    early_at, late_at = _error_char(EARLY), _error_char(LATE)
    assert early_at != late_at, "构造前提：两个错处不是同一个字符"

    assert _nonzero(advice[1]) == [(early_at, -1.0)]
    assert _nonzero(advice[2]) == [(late_at, -1.0)], (
        f"靠后的那个错处也必须拿到自己那一份 −1.0，实测 {_nonzero(advice[2])}"
    )
    assert _nonzero(advice[0]) == [] and _nonzero(advice[3]) == []


def test_the_p4_signal_is_a_penalty_not_a_reward() -> None:
    """错处是 ``−1.0``（惩罚模型写出的那个错字符），不是 ``+1.0``。

    token 级 advantage 只能作用于**模型已经生成的 token**，而错处上模型写的是**错字符**
    （GT 的正确字符在序列里根本不存在）⇒ ``+1.0`` 奖励的正是那个错字；又因 loss 的分母是
    「参与训练的 token 数」，P4 组的分母可能恰好 = 1 ⇒ 符号反了就是 100% 的反向训练。
    """
    row = _advantages([GOOD] * 7 + [EARLY])[7]
    error_at = _error_char(EARLY)
    assert EARLY[error_at] != _annotate(EARLY).structure_error.correct_char
    assert row[error_at] == -1.0, f"错处必须是 −1.0，实测 {row[error_at]}"


# ══════════════════════════════════════════════════════════════════════════════
# 3. ★ 组级覆盖删掉之后，**门控判定会被查询**（旧口径下 P4 一触发就不查）
# ══════════════════════════════════════════════════════════════════════════════


def test_gating_is_consulted_in_a_group_that_has_a_structure_error() -> None:
    """有结构错的组里，门控的两条分支**同时**可见：

    - ``angle_deg``：读到它的 rollout 全都满分 ⇒ **门控 ⇒ 0**；
    - ``action_type``：读到它的 rollout 有分歧 ⇒ **不门控 ⇒ ±1**。

    旧口径（``structure_first is not None ⇒ gated_fields = ∅`` 且 ``group_correct_chars=None``）
    下这两条分支都查不到、整组全 0 ⇒ 本条立刻红。
    """
    completions = [GOOD, WRONG_ENUM, GOOD, WRONG_ENUM, GOOD, WRONG_ENUM, GOOD, EARLY]
    advice = _advantages(completions)
    row = advice[0]

    assert row[ANGLE_AT : ANGLE_AT + ANGLE_TOKENS] == [0.0] * ANGLE_TOKENS, (
        f"整组都写对的值字段必须被门控到 0，实测 {row[ANGLE_AT : ANGLE_AT + ANGLE_TOKENS]}"
    )
    assert row[ENUM_AT : ENUM_AT + ENUM_TOKENS] == [1.0] * ENUM_TOKENS, (
        "有分歧的值字段照旧 ±1（门控不插手）"
    )
    # 结构位置：8 条都写对 ⇒ 门控到 0（含出错那条错处之前的结构字符）
    good_tags = _annotate(GOOD).tags
    structure_positions = [index for index, tag in enumerate(good_tags) if tag is CharTag.STRUCTURE]
    assert [row[index] for index in structure_positions] == [0.0] * len(structure_positions)
    # 工具名：整组写对 ⇒ 门控到 0
    name_span = range(NAME_START, NAME_START + len("robot_atomic_control"))
    assert [row[index] for index in name_span] == [0.0] * len(name_span)


# ══════════════════════════════════════════════════════════════════════════════
# 4. 值域错误不产生任何「结构覆盖」（旧 P4 的判据边界，逐 rollout 后同样成立）
# ══════════════════════════════════════════════════════════════════════════════


def test_value_errors_keep_the_ordinary_value_rules() -> None:
    """组里只有**工具名写错**（选错 = 值）⇒ 没有任何结构覆盖，值 token 照旧 ±1。

    两种"名字写错"的形态都覆盖（都不是结构错误）：
    a) 名字与 GT 不同（``VALUE`` 段 −1.0）；
    b) 名字是 GT 的**前缀**（模型在"名字该继续"处写了 ``>`` ⇒ E，但那也是**值**）。
    """
    wrong_names = ["lift_arm", "rotate_arm", "move_arm", "stop_arm", "grab_arm", "open_arm"]
    truncated_name = "robot_atomic"  # GT 名 "robot_atomic_control" 的前缀
    completions = (
        [GOOD]
        + [GOOD.replace("robot_atomic_control", name) for name in wrong_names]
        + [GOOD.replace("robot_atomic_control", truncated_name)]
    )
    assert all(_annotate(text).structure_error is None for text in completions), (
        "构造前提：工具名写错不是结构错误"
    )

    advice = _advantages(completions)
    for index in range(1, len(wrong_names) + 1):
        name = wrong_names[index - 1]
        span = advice[index][NAME_START : NAME_START + len(name)]
        assert -1.0 in span, f"工具名写错 ⇒ 名字段必须有 −1.0，实测 {span}（{name!r}）"
        assert len(_nonzero(advice[index])) > 1, "不该出现『只留一个点』"

    cut = NAME_START + len(truncated_name)
    assert advice[-1][cut] == -1.0, f"残缺工具名的 E 仍是 −1.0，实测 {advice[-1][cut]}"
    assert len(_nonzero(advice[-1])) > 1

    # 写对的那条：名字整段 +1.0（值域；该字段有分歧 ⇒ 不门控）
    name_span = range(NAME_START, NAME_START + len("robot_atomic_control"))
    assert [advice[0][index] for index in name_span] == [1.0] * len(name_span)


def test_a_group_without_structure_errors_follows_gating_and_value_rules() -> None:
    """8 条结构全对：结构位置门控到 0；值字段按「组内是否都写对」——全对 ⇒ 0。

    （对照：整组 8 条全对 ⇒ 没有任何可训 token，P5 的唯一跳过理由就是它。）
    """
    advice = _advantages([GOOD] * 8)
    assert all(value == 0.0 for row in advice for value in row), "整组全对 ⇒ 每个位置都被门控掉"


# ══════════════════════════════════════════════════════════════════════════════
# 5. 真实 tokenizer：错处字符落在多字符 token 里时，信号不许凭空消失
# ══════════════════════════════════════════════════════════════════════════════


def test_real_tokenizer_keeps_the_error_signal_inside_a_merged_token() -> None:
    """真实 BPE 下错处字符常与邻居合在一个 token 里 ⇒ 那个 token 拿 −1.0（不许整条全 0）。

    构造前提是"错处字符不是独立 token"（``</parametr>`` 的错处落在 ``"etr"`` 这类 token 里）：
    若判罚条件写成"token 必须完全落在错处字符内"，那唯一一个 −1.0 就会凭空消失。
    """
    if not TOKENIZER.is_dir():
        pytest.skip("本机缺少 tokenizer（.local 下），跳过真实 tokenizer 用例")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER))
    completions = [GOOD] * 7 + [EARLY]
    annotations = [_annotate(text) for text in completions]
    advice = compute_group_advantages(
        completions=completions,
        annotations=annotations,
        targets=TARGETS,
        tokenizer=tokenizer,
        format_type="tool_call",
    )
    error = annotations[7].structure_error
    assert error is not None and annotations[7].tags[error.char_index] is CharTag.ERROR

    nonzero = _nonzero(advice[7])
    assert len(nonzero) == 1 and nonzero[0][1] == -1.0, (
        f"真实 tokenizer 下必须恰好一个 token 拿到 −1.0，实测 {nonzero}"
    )
    offsets = tokenizer(EARLY, return_offsets_mapping=True)["offset_mapping"]
    start, end = offsets[nonzero[0][0]]
    assert start <= error.char_index < end, (
        f"被判罚的 token 必须覆盖错处字符 {error.char_index}，实测覆盖 [{start}, {end})"
    )
    for index in range(7):
        assert _nonzero(advice[index]) == []


# ══════════════════════════════════════════════════════════════════════════════
# 6. 组级口径的三个构件**已经不存在**（⛔ 不许悄悄回来）
# ══════════════════════════════════════════════════════════════════════════════


def test_the_group_level_p4_artifacts_are_gone() -> None:
    """★ 组级 P4 的三件套（整组 ``min`` 的判据 / 参数 / 跨卡载荷）必须真的不存在。

    dp>1 的会合因此**少一份载荷**（旧：逐条 ``rank`` 的 ``min`` 归约；现：无）。
    """
    import inspect

    from graspo.flow.backend.native.trainer.rollout import RolloutMixin
    from graspo.ripple.annotation import advantages

    for name in (
        "structure_error_ranks",
        "first_structure_error_chars",
        "_structure_first_value",
        "_NO_STRUCTURE_ERROR",
    ):
        assert not hasattr(advantages, name), f"{name} 是组级 P4 的构件，必须删"

    signature = inspect.signature(advantages.compute_group_advantages).parameters
    assert "group_first_structure_error_rank" not in signature, "整组最靠前 rank 的参数必须删"

    source = inspect.getsource(RolloutMixin)
    assert "group_first_structure_error_rank" not in source
    assert "结构错误 rank（P4 的最靠前）" not in source, "那份跨卡 min 会合载荷必须删"
