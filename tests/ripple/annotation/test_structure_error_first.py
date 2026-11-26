"""P4 判据：一组 rollout 里**存在结构错误** ⇒ 只惩罚最靠前那一个错处，其余全扔。

负责人裁定（唯一判据）：

    「如果一组 rollout 里面，存在一个结构错误，那么只有这一个错误结构的正确版本 token
    进入训练，其它全扔。因为如果连结构都不稳定，别的我觉得也没必要学了。」
    「就是最靠前的那一个训练，其它所有 token 都不训练了。」
    「一组里多条 rollout 各有不同的结构错误，还是先取最前一个，因为这个肯定没错，只是效率
    可能比较低，浪费 rollout，我们先正确再效率。」
    「『正确版本 token』给多少 adv——沿用现在的 S=+1.0。」
    ⚠ 最后这句已由 2026-11-26 11:09（43e1100f）改判：「(b) 错处给 −1.0」。
    「这个规则和 P3 并存，对。其实 mask 掉也是扔了，只不过可以理解成这个 mask 是把别的
    token 都 mask 了，对吧？」

实现口径（``advantages.first_structure_error_chars``）：

- 判据的输入是标注器的 ``StructureError``（**结构**=写错；工具名/参数值=值，不算）；
- 跨 rollout 的"最靠前"用 ``rank``（= 错处之前已写对的 GT 结构字符数，与 P3 的 ``k`` 同
  一坐标系），⛔ 不是模型文本里的字符下标（那个坐标系不同 rollout 之间不可比）；
- 命中的那一条：错处那**一个**字符取 ``−1.0``（惩罚模型在这里写出的错字符；GT 的正确字符
  从未出现在序列里，给正分等于强化错字符），其余全部 0；
- 「GT 在错处有没有对照写法」**不是**门：有多余参数名 / 闭合后多余内容 / 空值 /
  参数名到末尾这四类也算结构错误，同样触发（见第 5 节）；
- 本组没有任何结构错误时走既有口径（P3 + 值 ±1 + E −1）。

⛔ 期望值不调用被测实现去算：这里全部用字面构造（组 = 手写 completion 列表）+
模板常量算出的字符下标。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from graspo.ripple.annotation.advantages import (
    compute_group_advantages,
    structure_error_ranks,
)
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

#: ``<tool_call>``(11) + ``\n``(1) + ``<function=``(10)：工具名前的最后一个结构字符 + 1。
NAME_START = len("<tool_call>") + 1 + len("<function=")

GOOD = ROBOT.format("逆时针旋转", "16.9")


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


def _advantages(completions: list[str], **kwargs) -> list[list[float]]:
    return compute_group_advantages(
        completions=completions,
        annotations=[_annotate(text) for text in completions],
        targets=TARGETS,
        tokenizer=FakeTokenizer(),
        format_type="tool_call",
        **kwargs,
    )


def _nonzero(adv: list[float]) -> list[tuple[int, float]]:
    return [(index, value) for index, value in enumerate(adv) if value != 0.0]


#: 缺 ``>`` 的 rollout：``<parameter=angle_deg>`` 少了 ``>`` ⇒ E 于「应出现 > 处」
MISSING_GT = GOOD.replace("<parameter=angle_deg>", "<parameter=angle_deg", 1)


# ══════════════════════════════════════════════════════════════════════════════
# 1. 核心行为：一组 8 条、1 条有结构错误 ⇒ 只有那一个错处的正确写法进梯度
# ══════════════════════════════════════════════════════════════════════════════


def test_group_with_one_structural_error_trains_only_the_correct_writing() -> None:
    """8 条里 1 条缺 ``>``：非零 advantage **只有** GT 在错处的正确写法那一个字符。

    其余全部 0——包括同组 7 条**全长全对**的 rollout（它们的结构、值本来都是 +1.0），
    也包括出错那条里错处之外的正确内容（错处之前的前缀、错处之后的参数块）。
    取值是 **−1.0**（惩罚错处），不是 +1.0。
    """
    completions = [GOOD] * 7 + [MISSING_GT]
    error = _annotate(MISSING_GT).structure_error
    assert error is not None and error.correct_char == ">", "构造前提：错处是缺 > "
    error_pos = MISSING_GT.index(">", MISSING_GT.index("<parameter=angle_deg"))  # 下一个 >
    assert error.char_index < error_pos, "构造前提：错处在错位置后第一个字符（换行）"

    advice = _advantages(completions)

    # FakeTokenizer 下字符下标 == token 下标 ⇒ 期望就是"错处那一个字符"
    assert _nonzero(advice[7]) == [(error.char_index, -1.0)], (
        f"只惩罚错处（−1.0），实测非零 {_nonzero(advice[7])}"
    )
    for index in range(7):
        assert _nonzero(advice[index]) == [], (
            f"同组全对的 rollout #{index} 也必须全部置 0，实测非零 {_nonzero(advice[index])}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# 2. 最靠前优先：两条不同位置的结构错误 ⇒ 只训练靠前那个
# ══════════════════════════════════════════════════════════════════════════════


def test_earliest_structural_error_wins_across_rollouts() -> None:
    """两条在不同 GT 结构位置写错 ⇒ 只训**更靠前**那个（按 ``rank``，不按文本下标）。

    构造上故意让两个坐标系**互相打架**：``early`` 的错处在 GT 结构流上更靠前（rank 56），
    但它的值段很长 ⇒ 错处在**本文本里的下标**更靠后（178 > 123）。因此这条用例能区分
    "按 GT 结构流序号比"与"按模型文本字符下标比"两种实现——后者会训错那一条。
    """
    early = ROBOT.format("逆" * 100, "16.9").replace("</parameter>", "</parametr>", 1)
    head, _, tail = GOOD.rpartition("</parameter>")
    late = head + "</parametr>" + tail  # 拼错**最后**一个 </parameter>
    early_error = _annotate(early).structure_error
    late_error = _annotate(late).structure_error
    assert early_error is not None and late_error is not None, "构造前提：两条都有结构错误"
    assert early_error.rank < late_error.rank, (
        f"构造前提：早者的 rank 更小（{early_error.rank} < {late_error.rank}）"
    )
    assert early_error.char_index > late_error.char_index, (
        f"构造前提：早者的文本下标**更靠后**（{early_error.char_index} > "
        f"{late_error.char_index}）——正是「不能按文本下标比」的证据"
    )

    advice = _advantages([late, early])  # 顺序故意颠倒：判据是 rank，不是列表位置

    assert _nonzero(advice[1]) == [(early_error.char_index, -1.0)], (
        f"只惩罚靠前的那个错处，实测非零 {_nonzero(advice[1])}"
    )
    assert _nonzero(advice[0]) == [], f"靠后的错处不训练，实测非零 {_nonzero(advice[0])}"


# ══════════════════════════════════════════════════════════════════════════════
# 3. 不触发：只有值域错误（工具名写错）⇒ 按现有逻辑走
# ══════════════════════════════════════════════════════════════════════════════


def test_value_error_does_not_trigger_structure_first() -> None:
    """组里只有**工具名写错**（选错=值）⇒ P4 不触发，值 token ±1 照常。

    两种"名字写错"的形态都要覆盖（两者都**不是**结构错误，都不得触发 P4）：
    a) 名字与 GT 不同（走 `VALUE` 段 −1.0）；
    b) 名字是 GT 的**前缀**（模型在"名字该继续"处写了 ``>`` ⇒ 标注器标 E，但那也是**值**：
       GT 在那里的正确写法是一个名字字符）。
    """
    wrong_names = [
        "lift_arm",
        "rotate_arm",
        "move_arm",
        "stop_arm",
        "grab_arm",
        "open_arm",
        "close_arm",
    ]
    truncated_name = "robot_atomic"  # GT 名 "robot_atomic_control" 的前缀 ⇒ E 于名字内
    completions = (
        [GOOD]
        + [GOOD.replace("robot_atomic_control", name) for name in wrong_names]
        + [GOOD.replace("robot_atomic_control", truncated_name)]
    )
    errors = [_annotate(text).structure_error for text in completions]
    assert errors == [None] * len(completions), "构造前提：工具名写错不是结构错误"

    advice = _advantages(completions)
    name_end = NAME_START + len("robot_atomic_control")

    # 写错的那 7 条：名字段的错处是值域 −1.0（不是"只留一个点"的 0，也不是 +1.0）。
    # ⚠ 名字与 GT 的**公共前缀**字符在既有口径里仍是结构 S（P1），所以只断言"名字段里有 −1.0"。
    for index in range(1, len(wrong_names) + 1):
        name_span = advice[index][NAME_START : NAME_START + len(wrong_names[index - 1])]
        assert -1.0 in name_span, (
            f"工具名写错 ⇒ 名字段必须有值域 −1.0，实测 {name_span}（{wrong_names[index - 1]!r}）"
        )
        assert len(_nonzero(advice[index])) > 1, "P4 未触发 ⇒ 不该出现『只留一个点』"

    # 名字写成 GT 前缀：E 落在「名字该继续」的 `>` 处，仍是 −1.0 而不是 +1.0
    cut = NAME_START + len(truncated_name)
    assert advice[-1][cut] == -1.0, (
        f"残缺工具名的 E 仍是 −1.0（值域，不触发 P4），实测 {advice[-1][cut]}"
    )
    assert len(_nonzero(advice[-1])) > 1, "P4 未触发 ⇒ 不该出现『只留一个点』"

    # 全对的那条：名字段 +1.0（值对），结构位置按 P3 与既有规则（>1 个非零 token）
    assert advice[0][NAME_START] == 1.0
    assert all(advice[0][position] == 1.0 for position in range(NAME_START, name_end)), (
        "写对的工具名整段 +1.0（值域），不得被壳层规则吃掉"
    )
    assert len(_nonzero(advice[0])) > 1, "P4 未触发 ⇒ 不是『只留一个点』"


# ══════════════════════════════════════════════════════════════════════════════
# 4. 与 P3 共存：结构全对 ⇒ P3 照常（不被新规则干扰）
# ══════════════════════════════════════════════════════════════════════════════


def test_group_without_structural_error_keeps_p3_and_value_rules() -> None:
    """8 条结构全对 ⇒ P3 把组内全对的结构位置 mask 掉，值 token 仍是 ±1。"""
    completions = [GOOD] * 8
    assert all(_annotate(text).structure_error is None for text in completions)

    advice = _advantages(completions)
    row = advice[0]

    structure_positions = [
        index for index, tag in enumerate(_annotate(GOOD).tags) if tag is CharTag.STRUCTURE
    ]
    assert structure_positions, "构造前提：有结构字符"
    structure_values = [row[position] for position in structure_positions]
    assert structure_values == [0.0] * len(structure_positions), "结构全对 ⇒ P3 照常把结构位置置 0"
    value_positions = [
        index for index, tag in enumerate(_annotate(GOOD).tags) if tag is CharTag.VALUE
    ]
    assert [row[position] for position in value_positions] == [1.0] * len(value_positions), (
        "值写对 ⇒ +1.0（P4 不参与）"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 5. 四类「GT 在错处没有对照写法」的结构错误**同样触发** P4
# ══════════════════════════════════════════════════════════════════════════════

#: 四类 ``correct_char == ""`` 的结构错误。
#: 2026-11-26 11:09 · 43e1100f「§6-2 按照标注来处理」⇒ 错处给 −1.0 之后只需要"错在哪"，
#: 不再需要 GT 的正确写法，所以这四类也触发。
NO_CORRECT_WRITING = {
    # 多余参数名：GT 里没有 ``angle_degree`` ⇒ E 于参数名首字符
    "extra_parameter_name": GOOD.replace("<parameter=angle_deg>", "<parameter=angle_degree>", 1),
    # 闭合后多余内容：正确做法是什么都别写 ⇒ E 于 ``</tool_call>`` 之后第一个字符
    "content_after_close": GOOD + "\n多余内容",
    # 空值：``<parameter=angle_deg>`` 后没有值 ⇒ E 于空白段最后一个字符
    "empty_value": GOOD.replace(
        "<parameter=angle_deg>\n16.9\n</parameter>", "<parameter=angle_deg>\n</parameter>", 1
    ),
    # 参数名到文本末尾：``>`` 在文本里没有落点 ⇒ E 兜底于标签首字符
    "parameter_name_at_eof": GOOD[: GOOD.index("<parameter=angle_deg>")] + "<parameter=angle_deg",
}


@pytest.mark.parametrize("kind", list(NO_CORRECT_WRITING), ids=list(NO_CORRECT_WRITING))
def test_structural_error_without_correct_writing_still_triggers(kind: str) -> None:
    """四类「没有 GT 对照写法」的结构错误 ⇒ 各自触发 P4，整组**恰好一个** −1.0。

    为什么每类都要钉、且要钉"恰好一个"：
    a) 这四类的 ``correct_char == ""``，曾被 ``correct_char != ""`` 那道门挡在 P4 之外
       （组走既有口径 ⇒ 多个非零）——裁定拆门之后必须各自触发；
    b) 触发后**不能是零梯度**：若某类的错处字符落不上任何 token，整组就没有信号了，
       比"多训"更糟（"浪费 rollout"退化成"浪费整组信号"）；
    c) 也不能退化成"标了 E 就触发"：值域错误（工具名/参数值）仍是既有口径，见第 3 节。

    红点：把 ``StructureError`` 的 ``correct_char`` 门加回去（或
    ``advantages.structure_error_ranks`` 里同一个判据）⇒ 本条立刻红。
    """
    completion = NO_CORRECT_WRITING[kind]
    error = _annotate(completion).structure_error
    assert error is not None, f"{kind}：构造前提是本条有结构错误"
    assert error.correct_char == "", f"{kind}：构造前提是 GT 在错处没有对照写法"
    assert 0 <= error.char_index < len(completion), f"{kind}：错处字符必须真实存在"

    advice = _advantages([completion, GOOD])

    assert _nonzero(advice[0]) == [(error.char_index, -1.0)], (
        f"{kind}：触发后整组只允许错处一个 −1.0（既不许零梯度，也不许多训），"
        f"实测非零 {_nonzero(advice[0])}"
    )
    assert _nonzero(advice[1]) == [], f"{kind}：同组结构全对的那条也必须全 0"


# ══════════════════════════════════════════════════════════════════════════════
# 6. 分卡（dp>1）契约：整组 rank 由设施层传入，本卡没有那条 ⇒ 本卡全 0
# ══════════════════════════════════════════════════════════════════════════════


def test_group_rank_override_masks_local_slice_without_the_earliest_error() -> None:
    """显式传入的整组 rank 更靠前、但那个错处不在本卡切片 ⇒ 本卡全部置 0。

    这正是 ``dp>1`` 的语义：**别的卡**上的错处赢了，本卡（只有 ``G//m`` 条）不得再训练
    自己那边的靠后错处（否则 dp=1 与 dp≥2 读数不可比）。
    """
    late = GOOD.replace("</parameter>", "</parametr>", 2)
    late_rank = _annotate(late).structure_error.rank
    completions = [late, GOOD]
    ranks = structure_error_ranks([_annotate(text) for text in completions])
    assert late_rank == min(rank for rank in ranks if rank >= 0), "构造前提：本卡最靠前的是 late"

    # 整组（含别的卡）最靠前的 rank 比本卡的 late 更小 ⇒ 本卡一条都不训练
    advice = _advantages(completions, group_first_structure_error_rank=late_rank - 1)
    assert [_nonzero(row) for row in advice] == [[], []], (
        f"整组最靠前的错处不在本卡 ⇒ 本卡全 0，实测 {[_nonzero(row) for row in advice]}"
    )

    # 对照：传入本卡自己的 rank ⇒ late 的错处照常 −1.0（说明 override 不是"一律清空"）
    same = _advantages(completions, group_first_structure_error_rank=late_rank)
    assert _nonzero(same[0]) == [(_annotate(late).structure_error.char_index, -1.0)]


# ══════════════════════════════════════════════════════════════════════════════
# 7. 真实 tokenizer：错处字符落在一个多字符 token 里时，信号不许凭空消失
# ══════════════════════════════════════════════════════════════════════════════

#: 拼错闭合标签：错处字符（首个不匹配的 ``r``）在真实 BPE 下落在 ``"etr"`` 这一个 token 里。
TYPO = GOOD.replace("</parameter>", "</parametr>", 1)


def test_real_tokenizer_keeps_the_signal_when_the_char_is_inside_a_token() -> None:
    """真实 BPE 下「错处字符」常与邻居合在一个 token 里 ⇒ 按**重叠**取 token（不许整条全 0）。

    这条用例的构造前提是"错处字符不是独立 token"（``"etr"`` 覆盖 3 个字符）：若把取 token
    的条件写成"token 必须完全落在错处字符区间内"，那唯一一个 −1.0 就会凭空消失、整组全 0
    ——"浪费 rollout"会退化成"整组没有信号"。
    """
    if not TOKENIZER.is_dir():
        pytest.skip("本机缺少 tokenizer（.local 下），跳过真实 tokenizer 用例")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER))
    completions = [GOOD] * 7 + [TYPO]
    annotations = [_annotate(text) for text in completions]
    advice = compute_group_advantages(
        completions=completions,
        annotations=annotations,
        targets=TARGETS,
        tokenizer=tokenizer,
        format_type="tool_call",
    )
    error = annotations[7].structure_error
    assert error is not None and error.correct_char == "e", "构造前提：`</parametr>` 的错处是 e"
    nonzero = _nonzero(advice[7])
    assert len(nonzero) == 1 and nonzero[0][1] == -1.0, (
        f"真实 tokenizer 下必须恰好一个 token 拿到 −1.0（不得整条全 0），实测 {nonzero}"
    )
    offsets = tokenizer(TYPO, return_offsets_mapping=True)["offset_mapping"]
    start, end = offsets[nonzero[0][0]]
    assert start <= error.char_index < end, (
        f"被判罚的 token 必须覆盖错处字符 {error.char_index}，实测覆盖 [{start}, {end})"
    )
    for index in range(7):
        assert _nonzero(advice[index]) == [], "同组其它 rollout 全 0"


# ══════════════════════════════════════════════════════════════════════════════
# 8. 符号钉：P4 唯一进梯度的那个位置是 −1.0（惩罚错处），不是 +1.0（奖励错处）
# ══════════════════════════════════════════════════════════════════════════════


def test_the_single_supervised_position_is_penalized_not_rewarded() -> None:
    """P4 组里**唯一**进梯度的那个 token 必须是 ``−1.0``。

    为什么单独钉符号（2026-11-26 11:09 · 43e1100f 裁定「(b) 错处给 −1.0」）：token 级
    advantage 只能作用于**模型已经生成的 token**，而错处上模型写的是**错字符**（GT 的正确
    字符在序列里根本不存在）⇒ ``+1.0`` 奖励的正是那个错字；又因 loss 的分母是「参与训练的
    token 数」，P4 组的分母恰好 = 1 ⇒ 符号反了就是 100% 的反向训练。

    把 ``first_structure_error_chars`` 里的 ``-1.0`` 改回 ``+1.0`` ⇒ 本条立刻红。
    """
    row = _advantages([GOOD] * 7 + [MISSING_GT])[7]
    error = _annotate(MISSING_GT).structure_error
    assert error is not None
    error_pos = error.char_index
    assert MISSING_GT[error_pos] != error.correct_char, (
        f"构造前提：错处上模型写的是错字符（{MISSING_GT[error_pos]!r}），"
        f"GT 应为 {error.correct_char!r}"
    )
    assert row[error_pos] == -1.0, f"错处必须是 −1.0（惩罚错字符），实测 {row[error_pos]}"
    assert _nonzero(row) == [(error_pos, -1.0)], (
        f"整个 P4 组只有这一个非零（−1.0），实测 {_nonzero(row)}"
    )
