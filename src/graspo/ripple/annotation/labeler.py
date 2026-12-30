"""标注主入口：completion + targets → 逐字符标注（list[CharTag] + field 数组）。

职责：只做分类与对齐判定，不做打分。
"""

from dataclasses import dataclass
from typing import Any

from graspo.ripple.annotation.char_tag import CharTag


@dataclass(frozen=True)
class AnnotationInput:
    """标注输入。format_type 由上层 Sample.expects_tool_calls 传入，不猜测。"""

    completion_text: str
    targets: list[dict[str, Any]]
    tokenizer: Any
    format_type: str  # "tool_call" | "json"
    check_json_markdown: bool = True
    check_think: bool = False


@dataclass(frozen=True)
class StructureError:
    """一条 completion 上的**首个结构错误**（P4 判据的输入，见 ``advantages`` 模块的 P4 段）。

    为什么必须把它记下来：标注器只把错处标成 ``E``，而**错在哪、GT 在那里本来该写什么**
    从来没有出过标注层——它只在逐字符比对时**临时**存在（``match_expected`` 的 ``expected``
    参数、``<function=`` / ``>`` 常量……）。P4 要"只惩罚最靠前的那一个结构错处"，所以必须
    在标注时就把它带出来；⛔ 不许下游从文本反推（反推 = 第二套对齐口径 = 双真相源）。

    ⚠ 自 2026-11-26 起 P4 给错处的 advantage 是 ``−1.0``（惩罚模型写出的那个错字符），
    所以 ``correct_char`` **不是**训练目标——它只是"GT 在该位置本来写什么"的记录。
    ★ 它**也不参与判定**：P4 的触发条件是"本条有 ``StructureError``"（
    2026-11-26 11:09 · 43e1100f「按照标注来处理」），与 ``correct_char`` 是否为空无关
    ——惩罚只需要"错在哪"，不需要 GT 的正确写法。多余参数名 / 闭合后多余内容 / 空值 /
    参数名到文本末尾这四类 ``correct_char == ""`` 的错误同样触发 P4。

    ⛔ 本记录**只描述结构（写错）**。工具名写错的 E（名字比 GT 短，模型在"名字该继续"处
    写了 ``>``）不产生本记录——工具名是**值**（选错），见 ``tool_call_labeler`` 的划分段。

    Attributes:
        rank: 该错误在 **GT 结构流**里的序号 = 错误字符**之前**已写对的结构字符数（S 计数）。
            这是**跨 rollout 唯一可比**的坐标：结构字符按 GT 顺序逐个比对，第 ``rank`` 个
            S 字符就是 GT 结构流上的第 ``rank`` 个结构字符。工具名/参数值是 V 不是 S
            ⇒ 名字长短、值长短都不会改变 rank。
            ⚠ 与 P3 的 ``k`` **同一坐标系、同一近似**：参数是无序集合匹配，参数乱序时同一
            rank 在不同 rollout 上可能对应不同的 GT 单元（见
            :func:`~graspo.ripple.annotation.advantages.all_correct_structure_slots`）。
        char_index: 该错误字符在**本条 completion 文本**里的下标。⛔ 本条自己的坐标系，
            不可跨 rollout 比较（工具名/值长短不同会让同一 GT 位置落在不同字符下标上）。
        correct_char: GT 在该位置应有的那**一个**字符；``""`` = GT 在此处没有对照写法
            （多余参数名 / 闭合标签之后的多余内容 / 空值 / 文本提前结束）。
            ⛔ 纯记录，不参与任何判定（见类 docstring）。
    """

    rank: int
    char_index: int
    correct_char: str = ""


@dataclass(frozen=True)
class AnnotationResult:
    """标注输出：逐字符标注 + 并行 field 数组（长度均 == len(completion_text)）。

    ``structure_error`` 只承载 P4 需要的**首个结构错误**（位置 + GT 在那里的字符）；
    ⛔ 不重复 ``tags`` 已经表达的 E/D 语义。``None`` = 本条没有结构错误，或该格式不适用
    P4（json，见 :func:`annotate`）。

    ``structure_slots`` 只承载 P3 的 ``k`` 需要的**逐字符 GT 结构槽位身份**（「这个字符是
    GT 结构流里的第几个结构字符」，见 ``tool_call_labeler._structure_slot_bases``）：
    只给**写对**的结构字符记，其余（值/空白/错处的 E/没走到的地方）一律 ``None``；
    整体为 ``None`` = 本条没有槽位身份可比（json 格式，或 P3 的 A/B 开关都关时**不生成**）。
    ⛔ 它不改任何标签语义，只给下游一个「位置代理之外」的对齐坐标。
    """

    tags: list[CharTag]
    fields: list[str | None]
    structure_error: StructureError | None = None
    structure_slots: list[int | None] | None = None


def annotate(inp: AnnotationInput) -> AnnotationResult:
    """对 completion 做逐字符标注。

    ⚠ ``format_type="json"`` 时 ``structure_error`` 恒为 ``None``：**P4 不适用于 JSON，
    不是尚未实现**。三条事实：

    1. JSON 的 advantage **同样是 token 级**，与 tool_call 共用同一套
       ``S=+1.0 / V=±1.0 / E=−1.0`` 规则（``advantages.compute_group_advantages`` 对两种
       格式同一套代码）；序列级 reward 只用于**组决策**（perfect-skip / best-of-n / retry），
       ⛔ 不参与 advantage。
    2. 但 P4 的 ``rank``（= 错处之前已写对的 GT 结构字符数）需要一条**期望结构流**才立得住：
       tool_call 有固定模板 + GT 参数名，逐字符比对就能给出"第几个结构字符"。JSON 标注器
       是**状态机**（``{ } [ ] : ,`` 判结构、key/值按上下文判），不做逐字符模板比对——
       GT 的 JSON 序列化也不唯一（key 顺序、空白、数字形态都不固定），拼不出期望串
       ⇒ ``rank`` 坐标系不存在，"最靠前"无从比较。
    3. 当前训练数据里也没有 JSON 组：``subsets-v2`` 的 125 个数据 jsonl / 12403 行里
       **0 条** content-only（= 没有 ``tool_calls``；判据见
       ``graspo/core/schema.py`` 的 ``Sample.expects_tool_calls``；同目录另有一份
       ``subsets-v2.overwrite-log.jsonl`` 变更日志，不是样本）⇒ 每条样本都走 tool_call
       标注，这条分支的 ``None`` 在现有数据上无人消费。
    """
    if inp.format_type == "tool_call":
        from graspo.ripple.annotation.tool_call_labeler import annotate_tool_call

        tags, fields, structure_error, structure_slots = annotate_tool_call(
            text=inp.completion_text,
            targets=inp.targets,
            check_think=inp.check_think,
        )
        return AnnotationResult(
            tags=tags,
            fields=fields,
            structure_error=structure_error,
            structure_slots=structure_slots,
        )
    if inp.format_type == "json":
        from graspo.ripple.annotation.json_labeler import annotate_json

        tags, fields = annotate_json(
            text=inp.completion_text,
            targets=inp.targets,
            check_json_markdown=inp.check_json_markdown,
        )
        return AnnotationResult(tags=tags, fields=fields)
    raise ValueError(f"unknown format_type: {inp.format_type!r}")
