"""末尾 EOS 的 E **不得侵入已写对的值 span**（2026-11-24 修）。

修前的 bug（既有的，不是本轮引入）：``apply_tail_eos`` 把**末尾非空白字符**标 E。模型
「值写完了、但结构没闭合」时，末尾字符正是值的最后一个字符 ⇒ ``value_spans`` 依 tags
提 span 就少一个字符（``逆时针旋转`` → ``逆时针旋``）⇒ 与 GT 比较不等 ⇒ **整个值字段的
token 从 +1.0 翻成 −1.0**。模型把值写对了，只因没写 ``</parameter>`` 就挨整字段的罚。

修法（本文件钉住的两条不变式）：

1. **值归属不受末尾 E 影响**：值 span / 字段分一律从标注器原始 tags（``AnnotationResult.tags``）
   算，末字符仍属于它原本的字段 ⇒ 值写对就还是 +1.0。
2. **未闭合照罚**：那个 E 仍在 tags 里（走 ``E→−1.0``），惩罚落在承载它的**那一个** token
   ——它是"这里该结束却没结束"的唯一可用载体（真正该出现的闭合符在序列里根本不存在）。

两个方向都必须能变红：方向 1 在"又把 tail 后的 tags 喂给 ``value_spans``"时红；
方向 2 在"值截断也当对（前缀容错）"或"干脆不罚未闭合"时红。
"""

from __future__ import annotations

from graspo.ripple.annotation.advantages import (
    compute_group_advantages,
    field_score,
    group_field_stats,
    value_spans,
)
from graspo.ripple.annotation.labeler import AnnotationInput, annotate

TOOL = "rotate_arm"
GOOD_ACTION = "逆时针旋转"

TARGETS = [{"output": {"tool_calls": [{"name": TOOL, "arguments": {"action_type": GOOD_ACTION}}]}}]

#: 「值写完了、结构没闭合」：模板写到最后一个参数值就断了，没有 ``</parameter>`` /
#: ``</function>`` / ``</tool_call>``（= 题面里那条 rollout 的形态）。
UNCLOSED_FULL_VALUE = f"<tool_call>\n<function={TOOL}>\n<parameter=action_type>\n{GOOD_ACTION}"

#: 「值本身没写完」：连值的最后一个字符都没有（``逆时针旋转`` → ``逆时针旋``）。
UNCLOSED_TRUNCATED_VALUE = UNCLOSED_FULL_VALUE[:-1]


class FakeTokenizer:
    """每字符一个 token，offset ``(i, i+1)``（字符下标 == token 下标，断言可直接对齐）。"""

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


def _annotate(text: str):
    return annotate(AnnotationInput(text, TARGETS, None, "tool_call"))


def _value_positions(completion: str) -> list[int]:
    """``action_type`` 字段值所在的字符下标（= 值 token 的 token 下标）。

    ★ 用**标注器原始 tags** 提 span —— 与被测实现同一个口径：末尾 E 不改变值归属。
    """
    result = _annotate(completion)
    positions: list[int] = []
    for start, end, field in value_spans(completion, result.tags, result.fields):
        if field == "action_type":
            positions.extend(range(start, end))
    return positions


def _advantages(completions: list[str]) -> list[list[float]]:
    return compute_group_advantages(
        completions=completions,
        annotations=[_annotate(text) for text in completions],
        targets=TARGETS,
        tokenizer=FakeTokenizer(),
        format_type="tool_call",
        numeric_tolerance=0.2,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 方向 1：值写对 + 结构没闭合 ⇒ 值 token 保持 +1.0，只有承载末尾 E 的那一个 token −1.0
# ══════════════════════════════════════════════════════════════════════════════


def test_completed_value_keeps_plus_one_when_structure_unclosed():
    """★ 修前红：值 span 被末尾 E 吃掉一个字符 ⇒ 5 个值 token 全 −1.0。

    修后：值写对 ⇒ 除了承载末尾 E 的那一个 token（−1.0），其余值 token **不被罚**
    （转正后「组内都写对」的字段被门控成 0.0，所以这里断言 0.0 而不是 +1.0）。
    """
    completion = UNCLOSED_FULL_VALUE
    positions = _value_positions(completion)
    assert len(positions) == len(GOOD_ACTION), "构造前提：整个值都在 tags 里是 V"

    advantages = _advantages([completion] * 8)
    for row in advantages:
        for token in positions[:-1]:
            # 值字段整组都写对 ⇒ 逐位置门控 ⇒ **0**（不训，⛔ 不是被罚成 −1.0）
            assert row[token] == 0.0, f"值写对却被罚：token {token} = {row[token]}"
        # 末尾 E 落在这一个 token 上：未闭合的惩罚**仍在**，且只有这一处
        assert row[positions[-1]] == -1.0


def test_unclosed_penalty_is_exactly_one_token_at_the_tail():
    """★ 惩罚的落点：全行只有一个 −1.0，且正好是承载末尾 E 的那个 token。

    钉住"不削弱未闭合该罚"：修法的目标是把罚从**整字段**收回到**该闭合的那一处**，
    不是把罚取消（取消 ⇒ 这条红）。
    """
    completion = UNCLOSED_FULL_VALUE
    tail = len(completion) - 1
    advantages = _advantages([completion] * 8)
    for row in advantages:
        negatives = [i for i, value in enumerate(row) if value < 0.0]
        assert negatives == [tail], f"只应惩罚末尾一个 token，实测 {negatives}"


# ══════════════════════════════════════════════════════════════════════════════
# 方向 2：值本身没写完 ⇒ 仍然整字段 −1.0（修法不得顺带把"截断的值"当成对）
# ══════════════════════════════════════════════════════════════════════════════


def test_truncated_value_is_still_fully_penalised():
    """★ 值没写完（``逆时针旋``）⇒ 该值的**每个** token 都 −1.0。

    与方向 1 的差别只在"值 span 与 GT 是否相等"这一个既有判据上：
    值完整 ⇒ 只罚末尾一处；值不完整 ⇒ 整字段照旧挨罚（前缀不算对）。
    """
    completion = UNCLOSED_TRUNCATED_VALUE
    positions = _value_positions(completion)
    assert len(positions) == len(GOOD_ACTION) - 1, "构造前提：少写了值的最后一个字符"
    assert field_score(GOOD_ACTION[:-1], GOOD_ACTION, 0.2) == 0.0, "前提：前缀判为不等"

    advantages = _advantages([completion] * 8)
    for row in advantages:
        for token in positions:
            assert row[token] == -1.0, f"值没写完却不算错：token {token} = {row[token]}"


# ══════════════════════════════════════════════════════════════════════════════
# 同一口径的第二处消费者：`group_field_stats`（μ_f）也必须从值 span 算，不吃末尾 E
# ══════════════════════════════════════════════════════════════════════════════


def test_group_field_stats_counts_completed_value_as_one():
    """★ μ_f 的口径与 advantage 必须同一个：值写对 ⇒ raw 1.0（修前是 0.0）。"""
    completion = UNCLOSED_FULL_VALUE
    stats = group_field_stats(
        completions=[completion] * 8,
        annotations=[_annotate(completion) for _ in range(8)],
        targets=TARGETS,
        tokenizer=FakeTokenizer(),
        format_type="tool_call",
        numeric_tolerance=0.2,
    )
    raw_sum, count = stats["action_type"]
    assert count == 8
    assert raw_sum == 8.0
