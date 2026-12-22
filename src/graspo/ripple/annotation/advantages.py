"""标注 → per-token advantage:每个 token 只看自己对不对 + 末尾 EOS 惩罚。

链路(方案 token-reward-advantage-design-v0.20.md §3):

1. 字符级标注 ``AnnotationResult``(annotate 输出,S/V/T/W/E/D)
2. 末尾 EOS 惩罚:结构不完整(截断/缺闭合/纯乱码 = "没写完")且非 max_len 硬截断
   → 末尾非空白字符标 E(-1.0),语义"在这里结束是错的"
3. token 级映射 ``char_to_token_labels``(offset_mapping,特殊 token 跳过)
4. 字段级 raw:V span 与 GT 比较(``leaf_compare_score`` / 数组存在性匹配),
   同一字段的所有 V token 共享字段分
5. adv:``S→+1.0 / V→±1.0 / T·W·D→0 / E→−1.0``
   （★ 例外：组内**每条都写对**的位置 → ``0``，见下方 P5：逐位置门控是唯一口径）

纯函数、零设施依赖;tokenizer 只用于 offset_mapping。

## ★★ P2（2026-11-18）：删掉 μ_f，值 token 改为 ±1 —— 直接后果

负责人的设计原则（唯一判据）：

    「按 token 算梯度，每个 token 有自己的梯度更新方向。第一个错误的 token 会有负梯度，
    后面的 token 就扔掉。如果这个 token 和前面的所有 token 都正确，那么这些都有正梯度。」

旧式 ``adv(V) = raw − μ_f``（``μ_f`` = 该字段的**组内均值**）是 GRPO 的组内比较，违背这条
原则，实测后果（800 条真实 rollout）：

- 全对组 ``μ_f = 1`` ⇒ 正确 token 的优势 ``1 − 1 = 0``（正确也拿不到正梯度）；
- 全错组 ``μ_f = 0`` ⇒ 错误 token 的优势 ``0 − 0 = 0``（错误也拿不到负梯度）；
- 100 个 rollout group 里 32 组的 8 条**全错**、0 组全对 ⇒ 值 token 一律 0 优势，
  只剩结构 ``+1.0`` 那一路信号。

现在值 token **只看它自己对不对**（``raw == 1.0`` ⇒ ``+1.0``，否则 ``−1.0``），
与同组其它 completion 无关（逐条闭合）。因此 ``μ_f`` / ``group_field_stats`` /
``field_means`` 这一套组内均值机制**不再参与 advantage**：函数本体保留（native 分卡
路径仍在 gather 它），但 ``compute_group_advantages`` 不再读它，
``field_mean_override`` 参数仅为调用方签名兼容而保留（传任何值都不影响输出）。

⛔ 不引入任何组内归一化（减均值 / z-score / baseline）——已被负责人明确否决。
⛔ ``S=+1.0 / E=−1.0 / T·W·D=0`` 三类取值不变（结构位置有唯一的
   例外：组内全对 ⇒ 0，见下一节）。

## ★★ P5（2026-12-21 裁定，2026-12-22 转正）：逐位置门控 —— **组不再是判定单位**

★ **唯一口径**：没有开关、没有"默认关 ⇒ 旧行为"的分支（``GRASPO_P5_TOKEN_GATING`` 已删除）。

**出处**（★ 别记成别的日子）：负责人 2026-12-21 17:04 ``f548e197`` 与 17:12 ``4d257b51``
的原话，且当时是**问句**（「你觉得应该怎么修改？」）—— **落地口径是 commander 据此定下的**：

    「如果这一组里面这个结构 token 全对，那就不训了。」
    「理论上一组 8 个 rollout 可能产生不了几个能训练的 token，但这个不应该影响优化方向。」
    「把分组方法整套扔掉，必要了，全面聚焦 token 标注训练。」

★ **2026-12-22 转正**：下面这套是**唯一**口径（``GRASPO_P5_TOKEN_GATING`` 开关已删除，
没有"默认关 ⇒ 旧行为"的分支）。它改三件事：

1. **逐位置门控（结构 + 值）**：组内每个位置看**读到它**的 rollout（被 ``drop_from`` 砍掉的
   那条**不算读到**）——全都写对 ⇒ 该位置所有 rollout 的正确 token 一律 ``0``（不训）；
   有分歧 ⇒ 门控不插手（⛔ 不做组内中心化 / z-score / baseline，见 P2 那条红线）。
   - **结构位置** = **GT 结构槽位身份**（:func:`all_correct_structure_slots`）。
     ⚠ 结构域里「有分歧 ⇒ 写对 +1 / 写错 −1」这条**几乎走不到**：失配处只写 ``ERROR``、
     **不记槽位**（``tool_call_labeler`` 的逐字符比对）⇒ 能进"读到但写错"的只有**末尾 EOS
     的那个 E**
     （那一个位置不门控、写对的那几条照旧 +1.0）。所以**结构域的实际效果 = 除末尾 EOS 之外
     全部置 0**（离线 800 条：结构正向 Σadv 5168 → 0，有分歧的结构位置 0/8028）。
   - **值位置** = **字段**（:func:`all_correct_value_fields`：组内发过该字段的 rollout 都满分
     ⇒ 0；有分歧 ⇒ 照旧 ±1）。
2. **删组判据**：:func:`graspo.ripple.group_decision.classify_group` 不再返回
   ``perfect_skip`` / ``invalid`` / ``retry``；**唯一**的跳过理由 =
   该组没有任何非零 advantage 的 token（:func:`graspo.ripple.group_decision.has_trainable_tokens`，
   native ``_finalize_sample`` 与 msswift ``_compute_graspo_token_advantages`` 两处判定）。
   ⚠ 只说 **graspo 的 RETRY 谓词**退出：msswift 的上游重采样（``dynamic_sample``，schema
   默认 ``True``、``max_resample_times=3``、谓词看 ``std == 0``）**仍在**，两臂对称
   （P5 臂实测 0 次、基线臂每臂 5–20 次）；P5 下 graspo 的 ``retry_resampled_groups`` 因此恒 0。
3. ⛔ 保留「第一个错误之后全部 0」（``drop_from`` 一字未动）。**P4 已改逐 rollout**
   （2026-12-22 主席裁定，见本文件 P4 段）⇒ 结构错**不再**有任何组级覆盖，也不再有
   "P4 优先于门控"这回事：那条 rollout 的错处之前照常按门控/值规则取值（本批 800 条
   真实数据里 ``structure_error`` 触发 **0** 条）。

⚠ 门控需要**整组**（dp>1 也能跑，但要走会合）：设施层用既有会合通道把两份整组载荷送来 ——
**结构** = 槽位 id 集合的整组并集（:func:`structure_gate_payload` →
``gather_structure_gate`` → ``group_structure_slots``），**值** = 逐字段
``(读到条数, 满分条数)`` 的整组整数和（:func:`value_gate_payload` →
``gather_value_field_counts`` → ``group_value_field_counts``）。判据仍在
:func:`structure_gate_slots` / :func:`all_correct_value_fields_from_counts` 两处**同一算式**
（设施层只做并/加）⇒ dp=1 与 dp≥2 读数逐位可比。
⛔ **载荷缺席就显式 ``ValueError``**（调用方用 ``holds_group_shard=True`` 声明"我只持切片"）
⇒ **不**退化成「按本片判全对」（那是过度 mask，dp=1 与 dp≥2 读数不可比）。
⚠ msswift 侧是**整组分片**（``msswift.group_sharding`` 的 V1：每进程本地批恰为完整组）
⇒ 整组本来就在一个进程里，不需要跨进程载荷。
⚠ ``json`` 格式**有意**不门控结构（它没有 GT 槽位可比 ⇒ 结构位置维持 ``+1.0``，值门控照常）；
⛔ 但 ``tool_call`` 拿不到槽位身份时**显式 ``ValueError``**（fail-closed：那才是「结构那笔
+5168 全额回来、值域却被门控、组判据已删」的最坏形态）。
已知近似（**少门控**方向，不会误训）：工具名写错时与 GT 相同的那半截名字标 ``S`` 但**没有
槽位身份** ⇒ 永不判「全对」⇒ 若整组都写了同一个错名的相同前缀，那 c×8 个 token 仍拿 +1.0
（本批暴露 0）。

### P5-W（2026-12-21 试过 ⇒ 2026-12-22 判负、已删）

曾有一个对照开关 ``GRASPO_P5_ERROR_WEIGHT=w``（写错的 token 幅度 ``−1.0 → −w``，
主席「我们还要突出它做的不够好的那些 token」）。**实验结论：没赢** —— 同树同 seed 42：
``w=2`` **5%** vs ``w=1`` **33%**（−28pp）；三 seed 均值 13.67% vs 同 seed ``w=1`` 的 32.67%；
``w=2`` 三臂里两条长程退化、一条干净 ⇒ 按 §18.1 **连同开关一起删除**（``p5_switches.py``
整个模块消失）。**现在没有"写错 token 加权"这件事**：写错的 token 恒 ``−1.0``。

## ★★ P4（2026-12-22 改判）：**逐 rollout** —— 一条 rollout 的结构错只影响它自己

主席原话：「**P4 要逐 rollout，新的裁定替换旧的裁定**」——2026-11-24 的组级口径（「一组
rollout 里存在一个结构错误 ⇒ 只训练最靠前那一个错处，其它全扔」）**作废**；12-21 的
「聚焦第一问」按**逐 rollout** 落地：

    「后面的 token 如果要用，那也是建立在前面错了的基础上……比如一道数学大题有三问，
    第一问答错了，第二问基于第一问的结果继续算，结果蒙对了，那这应该给奖励吗？
    ……是否应该聚焦第一问呢？」（2026-12-21 17:04 · f548e197）
    「把分组方法整套扔掉，我觉得是必要的了，全面聚焦 token 标注训练。」（17:12 · 4d257b51）

**现在的口径**（本函数不再为"结构错"做任何组级覆盖，⛔ 已删掉 ``first_structure_error_chars``
与它的跨卡 ``min`` 会合）：

- 一条 rollout 有结构错误 ⇒ **只惩罚它自己**：该条**第一个错处** ``−1.0``、**其后全 0**
  —— 这两件事本来就由**标注器**给出（失配处标 ``E`` + ``drop_from``），加上 per-token 规则
  （``E → −1.0``）即可，**不需要算法层再判一次**；
- 该条错处**之前**的位置按逐位置门控 / 值 ±1 **照常**；
- ⛔ **不再**出现「组里一条 rollout 结构错 ⇒ 另外 7 条的值信号被一起清零」（那也是组内比较，
  与 11-18「不中心化 / 不组内比较」那条红线同族）。

★ 符号仍是 **−1.0**（2026-11-26 11:09 · 43e1100f：「(b) 错处给 −1.0」）：token 级 advantage
只能作用于**模型已经生成的 token**，而错处上模型生成的是**错字符**，GT 的正确字符在序列里
根本不存在 ⇒ 给 ``+1.0`` 等于奖励那个错字符本身。

**不产生 ``StructureError`` 的两类**（见 :func:`apply_tail_eos` 与 ``tool_call_labeler``
的划分段）：值域错误（工具名写错 / 参数值写错 = "选错"，不是"写错"）与末尾 EOS / 截断。

⚠ ``StructureError`` 这个记录**保留**在标注结果里（它是标注口径自己的账），但**没有消费者**
会因此改变 advantage：组级覆盖已删。
"""

import json
from collections.abc import Iterable
from typing import Any

from graspo.ripple.annotation.char_tag import CharTag
from graspo.ripple.annotation.labeler import AnnotationResult
from graspo.ripple.annotation.tokenize import char_to_token_labels
from graspo.ripple.annotation.tool_call_labeler import TOOL_NAME_FIELD
from graspo.ripple.reward.compare import leaf_compare_score

#: :func:`_json_decoded_value` 的"解不出来"哨兵（区分"解不出"与"解出 None"）。
_NOT_JSON = object()

_OPEN_TAG = "<tool_call>"
_CLOSE_TAG = "</tool_call>"
_FENCE = "```json"


def structure_incomplete(completion: str, format_type: str) -> bool:
    """结构是否不完整(截断/缺闭合/无结构)。

    - tool_call:未出现闭合标签(含纯乱码——没有结构就算"没写完")
    - json:去围栏后无法解析(有结构但未闭合)
    已有 E 定位的 completion 由调用方先行排除(不在此判定)。
    """
    if format_type == "tool_call":
        return _CLOSE_TAG not in completion
    import json

    body = completion
    if _FENCE in body:
        body = body.split(_FENCE, 1)[1]
        if "```" in body:
            body = body.split("```", 1)[0]
    try:
        json.loads(body)
        return False
    except (TypeError, ValueError, json.JSONDecodeError):
        return True


def apply_tail_eos(
    completion: str,
    tags: list[CharTag],
    format_type: str,
    *,
    truncated_by_max: bool = False,
) -> list[CharTag]:
    """末尾 EOS 惩罚:结构不完整 + 非 max_len 截断 → 末尾非空白字符标 E。

    返回新的 tags 列表(不改传入列表)。已有 E 定位或 completion 为空时不处理。

    ★ **末尾 EOS / 截断不进 P4**（裁定：保持排除）。理由四条：
    1. 它**已有独立的 −1.0**（就是本函数标的这个末字符，走 ``_token_advantage`` 的
       ``E→−1.0``）⇒ 方向已经给了；并进 P4 只会把整组其余 token 清零，**不多给一个方向**。
    2. 它惩罚的是"没写完"，落点是**写对的**末字符（"该结束了却没结束"的代理目标），
       与 P4 的"错在哪"不是一件事。
    3. 被 ``max_new_tokens`` 硬截断是**外力切断**，不是模型的选择 ⇒ 不罚（本函数的
       ``truncated_by_max`` 分支先返回）。
    4. 标注层没有 ``StructureError``：这个 E 是**事后**打在 tags 上的，既没有"GT 在那里的
       正确写法"，也没有跨 rollout 可比的 ``rank`` ⇒ 落不进 P4 的坐标系。

    ★ **本函数的 E 只改 token 级标签，不改「这个字符是不是值」**（2026-11-24 修）。
    语义：这个 E 说的是"**这里该结束了却没结束**"，与该字符**值写得对不对**是两件事。
    因此**值 span / 字段分一律从标注器原始 tags（``AnnotationResult.tags``）算**，
    ⛔ 不读本函数的输出（:func:`value_spans` 的 docstring 也写着这条约束）。
    改前把本函数的输出喂给 :func:`value_spans`，末字符是值字符时 span 会被吃掉一个字符：
    值写对（``逆时针旋转`` → ``逆时针旋``）⇒ 字段比较不等 ⇒ **整个值字段的 token 从
    +1.0 翻成 −1.0**（实测 163/800 条构造未闭合 rollout，227 个值 token）。修正后同一个
    值的其它 token 保持 +1.0，只有承载这个 E 的那**一个** token 拿 −1.0。
    """
    result = list(tags)
    if truncated_by_max:
        return result
    if not completion or not completion.strip():
        return result
    if CharTag.ERROR in result:
        return result
    if not structure_incomplete(completion, format_type):
        return result
    tail = len(completion.rstrip()) - 1
    result[tail] = CharTag.ERROR
    return result


def value_spans(
    completion: str, tags: list[CharTag], fields: list[str | None]
) -> list[tuple[int, int, str]]:
    """从字符级标注提取连续 V 段:(start, end, field)。

    同一 field 的连续 V 字符合并为一个 span(一个值可能跨多个 token);
    不同 field 的相邻 V 段不合并(中间隔结构字符)。

    ★ **``tags`` 必须是标注器的原始输出（``AnnotationResult.tags``），⛔ 不是
    :func:`apply_tail_eos` 之后的那份**。理由：末尾 EOS 的 E 表达的是"这里该结束却没结束"，
    它**不改变**被它盖住的那个字符的值归属。用 tail 后的 tags 会把值 span 的末字符吃掉
    （``逆时针旋转`` → span ``逆时针旋``）⇒ 值写对也被判成写错 ⇒ 整个值字段的 token
    从 +1.0 翻成 −1.0（2026-11-24 修，见 :func:`apply_tail_eos` 的 docstring）。
    """
    spans: list[tuple[int, int, str]] = []
    n = len(completion)
    i = 0
    while i < n:
        if tags[i] == CharTag.VALUE:
            j = i
            f = fields[i]
            while j < n and tags[j] == CharTag.VALUE and fields[j] == f:
                j += 1
            spans.append((i, j, f or ""))
            i = j
        else:
            i += 1
    return spans


def _parse_value(text: str) -> object:
    """V span 文本 → 值。

    JSON 字符串值(带引号)保持字符串——全数字字符串(如 IMSI)不能被 float 误转;
    无引号文本尝试转 float(XML 数值 / JSON 数字)。
    """
    t = text.strip()
    if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
        return t[1:-1]
    try:
        return float(t)
    except ValueError:
        return t


def _json_decoded_value(value_text: str) -> object:
    """把值文本按 **JSON 语义**再解一次（``true``/``false``/``null``/带转义的字符串）。

    失败返回 ``_NOT_JSON``（模块级哨兵，区分"解不出来"和"解出 None"）。

    为什么需要这个第二解释（P2 暴露的旧缺陷）：标注是**字符级**的，值文本原样来自模型输出，
    于是 ``"hello\\nworld"``（字面反斜杠+n）与 ``true`` 这类字面量按"字符串精确比较"永远
    比不上 GT（``hello<换行>world`` / ``True``）。旧式 ``raw − μ_f`` 把这些误判吸收成
    ``0 − 0 = 0``（无信号，从没被发现）；P2 的 ±1 会把它们变成对**正确输出**的惩罚，
    所以必须在打分里先把 JSON 语义解释补上。
    """
    try:
        return json.loads(value_text.strip())
    except (TypeError, ValueError):
        return _NOT_JSON


def field_score(value_text: str, gt_val: object, numeric_tolerance: float) -> float:
    """字段级打分:整个 value span 与 GT 值比较。

    GT 为 list(JSON 数组)时:值文本与任一元素比较,命中即 1.0(存在性匹配)。
    标量:``leaf_compare_score``(数字容差 / 字符串精确)。

    值文本按**两种解释**取较高分：原样解析(:func:`_parse_value`)与 JSON 语义
    (:func:`_json_decoded_value`)。第二种是 P2 的必要前提——否则 ``true`` / ``"a\\nb"``
    这类合法输出会被判成"值错"而吃 −1（见 :func:`_json_decoded_value` 的说明）。
    """
    candidates = [_parse_value(value_text)]
    decoded = _json_decoded_value(value_text)
    if decoded is not _NOT_JSON:
        candidates.append(decoded)
    if isinstance(gt_val, list):
        for elem in gt_val:
            for v in candidates:
                if isinstance(elem, (int, float)) and not isinstance(elem, bool):
                    if (
                        isinstance(v, float)
                        and leaf_compare_score(v, elem, numeric_tolerance=numeric_tolerance) >= 1.0
                    ):
                        return 1.0
                elif v == elem:
                    return 1.0
        return 0.0
    return max(
        float(leaf_compare_score(v, gt_val, numeric_tolerance=numeric_tolerance))
        for v in candidates
    )


def value_advantage(raw: float) -> float:
    """字段分 ``raw`` → 值 token 的 per-token advantage：满分 ``+1.0`` / 非满分 ``−1.0``。

    **为什么需要这条映射**（P2）：``raw`` **不是**二值。字符串字段走精确比较（0/1），
    但数字字段走 :func:`leaf_compare_score`：容差死区内（相对误差 ≤ ``numeric_tolerance``）
    **恰为 1.0**，死区外按 ``1/(1+超出量)`` **连续衰减**（例：16.9 vs 40，容差 0.2 ⇒ ≈0.462）。
    若直接把连续值当 advantage，错误值的梯度会随"错多少"缩放，且永远到不了满幅 −1——
    这与负责人「值只分对/错，各 token 各有方向」的判据不符，也与结构 ±1 的量级不可比。

    因此定死一条规则（写进测试 ``test_numeric_within_tolerance_is_plus_one_beyond_is_minus_one``）：

    - ``raw >= 1.0``（含容差死区内的满分）⇒ ``+1.0``：这个值算"对"
    - ``raw < 1.0``（哪怕 0.99）⇒ ``−1.0``：这个值算"错"

    选「非满分即错」而不是「按 raw 分档」的依据：GRASPO 的 per-token 信号是**方向**信号，
    不是连续打分器；容差死区已经把"数值小误差"划进"对"，死区之外就是明确写错。
    容差本身仍由 ``numeric_tolerance`` 单一控制，本函数不引入第二个阈值。
    """
    return 1.0 if raw >= 1.0 else -1.0


def gt_value_for_field(targets: list[dict[str, Any]], field: str) -> object | None:
    """按 field 名从 targets 取 GT 值(field 形如 ``fn.param`` / json key / ``TOOL_NAME_FIELD``)。

    ``field == TOOL_NAME_FIELD`` 时取**工具名**本身（P1）：``<function=NAME>`` 的 NAME 被标注成
    一个可评分字段，GT 就是 ``targets[0].output.tool_calls[0].name``（不在 ``arguments`` 里）。
    """
    if field == TOOL_NAME_FIELD:
        for target in targets:
            out = target.get("output") or {}
            for tc in out.get("tool_calls") or []:
                if isinstance(tc.get("name"), str):
                    return tc["name"]
        return None
    for target in targets:
        out = target.get("output") or {}
        if "tool_calls" in out:
            for tc in out["tool_calls"]:
                args = tc.get("arguments") or {}
                if field in args:
                    return args[field]
        if "content" in out:
            if field in out["content"]:
                return out["content"][field]
    return None


def group_field_stats(
    *,
    completions: list[str],
    annotations: list[AnnotationResult],
    targets: list[dict[str, Any]],
    tokenizer: Any,
    format_type: str,
    numeric_tolerance: float = 0.2,
    truncated_by_max: list[bool] | None = None,
) -> dict[str, tuple[float, int]]:
    """组内 per-field ``(Σraw, n)`` —— ``μ_f`` 的**唯一**计算入口（★ §1.4 单一真相源）。

    为什么必须单独成函数（而不是让 flow 层自己算一遍）：``μ_f`` 的定义域与 raw 打分
    都是**算法层**语义（V-span 提取、``field_score``、
    ``leaf_compare_score`` 的容差）。flow 层重写一遍 = **复制算法代码** ⇒ 双真相源，
    一旦算法口径变，切片路径会静默用旧口径（`report.md` §4-③ / X-11）。
    ★ 末尾 EOS **不在其中**：值 span 从标注器原始 tags 取，末尾 E 不改变值归属
    （见 :func:`value_spans`）⇒ 本函数与 :func:`compute_group_advantages` 的值口径一致。

    **跨卡合并的口径**（`report.md` §4-③ / X-02 / X-11）：
    ``μ_f`` 是"组内所有发出该字段的 completion 的 raw 的均值"，即：
    ``μ_f = Σraw / n``（``n`` = **发出该字段的 span 计数**）。
    两个量都必须跨卡合并，且 ``n`` 用**整数严格相等**判据（相对容差会吞掉
    "漏一条 completion"这类真错）。

    **加序**：本函数返回**未求和**的 ``(Σraw, n)``，跨卡按**槽位序**相加
    ⇒ 与单卡整组的加序**相同**（仍非逐位，浮点累加本身有误差）。

    Returns:
        ``{field: (Σraw, n)}``；``n > 0`` 的字段才进入 ``μ_f`` 的定义域。

    Raises:
        ValueError: ``format_type`` 非法 / ``completions`` 与 ``annotations`` 不对齐。
    """
    if format_type not in ("tool_call", "json"):
        raise ValueError(f"format_type must be 'tool_call' or 'json', got {format_type!r}")
    if not completions or len(completions) != len(annotations):
        raise ValueError("completions must be a non-empty list aligned with annotations")
    truncated = truncated_by_max or [False] * len(completions)
    if len(truncated) != len(completions):
        raise ValueError("truncated_by_max must be aligned with completions")
    # ⚠ ``truncated`` 只做对齐校验：它只影响 ``apply_tail_eos``（末尾 E），而值 span
    #   不吃末尾 E ⇒ 本函数不再需要它（保留参数只为调用方签名不变）。

    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    # ★ 值 span 用**标注器原始 tags**（``ann.tags``），不用 ``apply_tail_eos`` 的输出：
    #   末尾 EOS 的 E 只说明"这里该结束却没结束"，不改变该字符的值归属（见 value_spans）。
    for text, ann in zip(completions, annotations, strict=True):
        for s, e, f in value_spans(text, ann.tags, ann.fields):
            gt = gt_value_for_field(targets, f)
            raw = field_score(text[s:e], gt, numeric_tolerance) if gt is not None else 0.0
            totals[f] = totals.get(f, 0.0) + raw
            counts[f] = counts.get(f, 0) + 1
    return {f: (totals[f], counts[f]) for f in totals}


def merge_field_stats(
    per_rank_stats: list[dict[str, tuple[float, int]]],
) -> dict[str, tuple[float, int]]:
    """按**给定顺序**（= 槽位序）逐卡相加 ``(Σraw, n)``（★ 加序确定）。

    :param per_rank_stats: 各卡的 :func:`group_field_stats` 结果，**按 rank 序**。

    Returns:
        ``{field: (Σraw, n)}`` —— 与单卡整组**同一个多重集**的 ``(Σ, n)``。
    """
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for stats in per_rank_stats:
        for field, (raw_sum, n) in stats.items():
            totals[field] = totals.get(field, 0.0) + float(raw_sum)
            counts[field] = counts.get(field, 0) + int(n)
    return {f: (totals[f], counts[f]) for f in totals}


def group_value_spans(
    *,
    completions: list[str],
    annotations: list[AnnotationResult],
    targets: list[dict[str, Any]],
    numeric_tolerance: float = 0.2,
) -> list[list[tuple[int, int, str, float | None]]]:
    """组内各条的 V span 与其**字段分**：``[completion_idx][(start, end, field, raw)]``。

    ★ ``raw is None`` 表示**该字段没有 GT 可比**（例：JSON 数组元素在标注里没有字段名，
    ``gt_value_for_field`` 取不到）。这类 token 必须**没有信号（0）**，不能算"值错"——
    旧式 ``raw − μ_f`` 下它们恰好是 ``0 − 0 = 0``（无信号）；P2 的 ±1 若把 None 当 0.0
    就会凭空给一批"无法判对错"的 token 打 −1（实测踩到：J01/J02… 等 JSON 数组元素用例）。

    ★ 值 span 用**标注器原始 tags**（``ann.tags``），不用 :func:`apply_tail_eos` 的输出：
    末尾 EOS 的 E 只说明"这里该结束却没结束"，不改变该字符的值归属（见 :func:`value_spans`）。

    本函数是「值 span → 字段分」的**唯一**出处：:func:`compute_group_advantages` 的 per-token
    规则与 P5 的**值门控**（:func:`all_correct_value_fields`）共用它，⛔ 不各算一遍。
    """
    group_spans: list[list[tuple[int, int, str, float | None]]] = []
    for text, ann in zip(completions, annotations, strict=True):
        spans: list[tuple[int, int, str, float | None]] = []
        for s, e, f in value_spans(text, ann.tags, ann.fields):
            gt = gt_value_for_field(targets, f)
            raw = field_score(text[s:e], gt, numeric_tolerance) if gt is not None else None
            spans.append((s, e, f, raw))
        group_spans.append(spans)
    return group_spans


def all_correct_value_fields(
    group_spans: list[list[tuple[int, int, str, float | None]]],
) -> frozenset[str]:
    """**P5 值门控**：组内「每一条**发出**该字段的 rollout 都写对了」的字段名集合。

    口径只有一处解释：模块 docstring 的 P5 段。判据与结构位置同构
    （见 :func:`all_correct_structure_slots`），只是「位置」换成「字段」：

    - 「读到这个位置」= 本条发出过该字段的 V span 且有 GT 可比（``raw is not None``）；
      被 ``drop_from`` 砍掉的 rollout 没有 V span ⇒ **不算读到**。
    - 读到它的 rollout 全都满分（``raw >= 1.0``，判据就是 :func:`value_advantage` 的
      「满分即对」）⇒ 这个字段出局（该字段所有值 token 置 0）。
    - 有一条写错 ⇒ 不走门控，按原规则给 ±1。

    Args:
        group_spans: :func:`group_value_spans` 的输出（组内各条的 span + 字段分）。

    Returns:
        被门控（置 0）的字段名集合；``raw is None`` 的字段永不进这个集合（无法判对错）。
    """
    return all_correct_value_fields_from_counts(value_gate_counts(group_spans))


def value_gate_counts(
    group_spans: list[list[tuple[int, int, str, float | None]]],
) -> dict[str, tuple[int, int]]:
    """★ P5 值门控的**唯一计数口径**：``{字段名: (读到条数, 满分条数)}``。

    - 「读到」= 该条发出过这个字段的 V span 且有 GT 可比（``raw is not None``）；
      被 ``drop_from`` 砍掉的 rollout 没有 V span ⇒ **不算读到**。
    - 「满分」= ``raw >= 1.0``（判据就是 :func:`value_advantage` 的「满分即对」）。

    两个**整数**（不是布尔）：跨卡会合要按整组**求和**（与 ``gather_field_stats`` 的
    ``(Σraw, n)`` 同一个理由）——布尔在 ``all_gather`` 上合并不出「整组都写对」。
    """
    counts: dict[str, list[int]] = {}
    for spans in group_spans:
        for _s, _e, field, raw in spans:
            if raw is None:
                continue
            cell = counts.setdefault(field, [0, 0])
            cell[0] += 1
            if raw >= 1.0:
                cell[1] += 1
    return {field: (cell[0], cell[1]) for field, cell in counts.items()}


def all_correct_value_fields_from_counts(
    counts: dict[str, tuple[int, int]],
) -> frozenset[str]:
    """★ P5 值门控的**唯一判据**：``发出的都满分`` ⟺ 满分条数 == 读到条数（且读到 > 0）。

    单卡切片（dp=1，整组就在手里）与整组计数（dp>1，跨卡求和后）走**同一个**判据 ——
    ⛔ 不允许有两份口径（否则 dp=1 与 dp≥2 的「全对」判定会分叉）。
    """
    return frozenset(
        field for field, (reached, perfect) in counts.items() if reached > 0 and perfect == reached
    )


def value_gate_payload(
    *,
    completions: list[str],
    annotations: list[AnnotationResult],
    targets: list[dict[str, Any]],
    numeric_tolerance: float = 0.2,
) -> dict[str, tuple[int, int]]:
    """本卡切片逐字段的 ``(读到条数, 满分条数)`` —— ★ P5 值门控的**跨卡会合输入**。

    ``native`` 在 ``dp>1`` 时每张卡只持本卡的 ``G//m`` 条（``flow/backend/native/trainer/
    rollout.py``）⇒ 整组的「发出的都满分」拿不到：本函数产出计数，设施层
    ``gather_value_field_counts`` 按整组**整数求和**后回传
    ``compute_group_advantages(group_value_field_counts=...)``。

    ⛔ 本函数只**报数**，⛔ 不判「哪个字段被门控」：判据在
    :func:`all_correct_value_fields_from_counts` 一处，两条路径共用它。
    走 :func:`group_value_spans`（值 span → 字段分的唯一出处）+ :func:`value_gate_counts`
    ⇒ 与 dp=1 路径**同一口径**（含 ``numeric_tolerance``）。
    """
    return value_gate_counts(
        group_value_spans(
            completions=completions,
            annotations=annotations,
            targets=targets,
            numeric_tolerance=numeric_tolerance,
        )
    )


def field_means(stats: dict[str, tuple[float, int]]) -> dict[str, float]:
    """``(Σraw, n)`` → ``μ_f``（``n == 0`` 的字段**不进定义域**，与单卡
    ``mu.get(field, 0.0)`` 的行为一致）。"""
    return {f: raw_sum / n for f, (raw_sum, n) in stats.items() if n > 0}


def identity_structure_slots(
    annotations: list[AnnotationResult], tags_list: list[list[CharTag]]
) -> list[list[int | None]] | None:
    """整组的槽位身份数组；**任何一条缺槽位身份** ⇒ ``None``（调用方回退前缀口径）。

    缺槽位身份的两种情形：``json`` 格式（标注器不产出，见 ``labeler.annotate``）、
    以及长度与 ``tags_list`` 不齐（防呆）。⚠ ``tool_call`` 的槽位身份**恒**产出
    （2026-12-22 转正后没有"开关关着就不记"的路径）。
    """
    if len(annotations) != len(tags_list):
        raise ValueError("annotations must be aligned with tags_list")
    slots_list: list[list[int | None]] = []
    for annotation, tags in zip(annotations, tags_list, strict=True):
        slots = annotation.structure_slots
        if slots is None or len(slots) != len(tags):
            return None
        slots_list.append(slots)
    return slots_list


def reached_structure_slots(
    tags_list: list[list[CharTag]],
    structure_slots: list[list[int | None]],
) -> list[set[int]]:
    """**P5**：组内各条 rollout **读到**的 GT 结构槽位集合（逐槽位身份）。

    「读到」= 该字符带槽位身份（标注器只给**走到的**结构字符记槽位，见
    ``tool_call_labeler._structure_slot_bases``）且**不是**被 ``drop_from`` 砍掉的字符。
    因此工具名写错的那条 rollout 在名字之后一个位置都不算读到（它的标签是 ``D``）——
    这正是负责人裁定的「被 drop 掉的 rollout 不参与后面位置的门控判定」。

    ⚠ 本函数求的是「谁读到了」；门控要的是**按位置**判「读到的都写对」
    （:func:`all_correct_structure_slots`），不是「每组一个集合」。
    """
    if len(structure_slots) != len(tags_list):
        raise ValueError("structure_slots must be aligned with tags_list")
    reached: list[set[int]] = []
    for tags, slots in zip(tags_list, structure_slots, strict=True):
        if len(slots) != len(tags):
            raise ValueError("structure_slots must be aligned with tags")
        reached.append(
            {
                slot
                for tag, slot in zip(tags, slots, strict=True)
                if slot is not None and tag is not CharTag.DROPPED
            }
        )
    return reached


def all_correct_structure_slots(
    tags_list: list[list[CharTag]],
    structure_slots: list[list[int | None]],
) -> set[int]:
    """**P5 结构门控**：组内「读到它的 rollout 都写对了」的 GT 结构槽位集合。

    口径只有一处解释：模块 docstring 的 P5 段。本函数的判据三条：

    - ``reached`` 见 :func:`reached_structure_slots`（带槽位身份且不是被 ``drop_from`` 砍掉的）；
    - 写对 = 该字符的标签不是 ``E``（末尾 EOS 把「本来写对的末字符」改判成 ``E`` ⇒ 不算写对，
      与结构域门控同一口径）；
    - 一个位置「全对」⟺ **没有任何** rollout 读到它却写错 ⇒ ``reached 的并集 − 有人写错的位置``
      （只有人写对的地方不会出现「全对但没人读到」的假门控）。
      ⚠ 结构错会先记 ``StructureError`` ⇒ **P4 接管整组** ⇒ 实际能进「有人写错」的只有末尾 EOS。

    Returns:
        被门控（置 0）的槽位身份集合。没有任何 rollout 读到的位置不在其中（也就没有字符要置 0）。
    """
    reached = reached_structure_slots(tags_list, structure_slots)
    wrong = structure_wrong_slots(tags_list, structure_slots)
    return structure_gate_slots(
        set().union(*reached) if reached else set(),
        set().union(*wrong) if wrong else set(),
    )


def structure_wrong_slots(
    tags_list: list[list[CharTag]],
    structure_slots: list[list[int | None]],
) -> list[set[int]]:
    """**P5**：组内各条 rollout **写错**的槽位集合（逐条）。

    「写错」只有一个判据（此处）：带槽位身份、没被 ``drop_from`` 砍掉、标签是 ``ERROR``。
    ⚠ 结构失配处标注器只写 ``E`` 而**不记槽位**（``tool_call_labeler`` 的逐字符比对）
    ⇒ 实际能进这里的只有末尾 EOS 的那个 ``E``（其余结构错由 P4 接管，见模块 docstring）。
    """
    if len(structure_slots) != len(tags_list):
        raise ValueError("structure_slots must be aligned with tags_list")
    wrong: list[set[int]] = []
    for tags, slots in zip(tags_list, structure_slots, strict=True):
        if len(slots) != len(tags):
            raise ValueError("structure_slots must be aligned with tags")
        wrong.append(
            {
                slot
                for tag, slot in zip(tags, slots, strict=True)
                if slot is not None and tag is not CharTag.DROPPED and tag is CharTag.ERROR
            }
        )
    return wrong


def structure_gate_slots(reached: Iterable[int], wrong: Iterable[int]) -> set[int]:
    """★ P5 结构门控的**唯一算式**：``读到它的 rollout 都写对`` = ``并集(读到) − 并集(写错)``。

    ``reached`` / ``wrong`` 各是**整组**的槽位 id 集合（dp=1 = 本组本地并集；
    dp>1 = 各卡切片并集再跨卡取并）。两条路径共用本算式 ⇒ 不会有两份口径。
    """
    return set(reached) - set(wrong)


def structure_gate_payload(
    *,
    completions: list[str],
    annotations: list[AnnotationResult],
    format_type: str,
    truncated_by_max: list[bool] | None = None,
) -> list[tuple[set[int], set[int]]]:
    """本卡切片逐条的 ``(读到, 写错)`` 结构槽位集合 —— ★ P5 的**跨卡会合输入**。

    ## 为什么要它

    P5 的逐位置门控要**整组**：``读到它的 rollout 都写对`` 是整组各条的并集差。
    ``native`` 在 ``dp>1`` 时每张卡只持本卡的 ``G//m`` 条 ⇒ 逐条槽位集合既不是「一个标量」
    （``gather_rollout_values`` 那个「每 prompt 每 rank 恰一个标量」的通道装不下），
    也不是「每卡等宽的数值张量」
    （槽位 id 是**整数集合**、且各条不齐）⇒ 换一份载荷：本函数产出**整数集合**，设施层
    ``gather_structure_gate``（``flow/backend/native/trainer/rollout_shard.py``）按整组取并集，
    回传 ``compute_group_advantages(group_structure_slots=...)``。

    ⛔ 本函数只**报数**（谁读到了、谁写错了），⛔ 不判「哪个槽位被门控」——
    算式在 :func:`structure_gate_slots` 一处。
    ⛔ 载荷只含**整数槽位 id**：落在 :mod:`graspo.flow.backend.native.trainer.rollout_shard`
    已经具名登记的边界「标量、计数、字段名标识符」之内（⛔ 无 completion 文本、无标注对象）。

    ``truncated_by_max`` 的口径与 ``compute_group_advantages`` **同一个**：
    被 ``max_new_tokens`` 硬截断 ⇒ 不标末尾 E
    ⇒ 那个位置不算「写错」。口径不一致会让会合出的「写错」集合与算法层实际用的错位。

    Returns:
        与 ``completions`` 对齐的 ``[(读到槽位集合, 写错槽位集合)]``。

    Raises:
        ValueError: ``format_type`` 非法 / 两列表不对齐 / ``tool_call`` 却拿不到槽位身份
            （与 ``compute_group_advantages`` 的同一条 fail-closed 判据：⛔ 不静默降级）。
    """
    if format_type not in ("tool_call", "json"):
        raise ValueError(f"format_type must be 'tool_call' or 'json', got {format_type!r}")
    if not completions or len(completions) != len(annotations):
        raise ValueError("completions must be a non-empty list aligned with annotations")
    truncated = truncated_by_max or [False] * len(completions)
    if len(truncated) != len(completions):
        raise ValueError("truncated_by_max must be aligned with completions")
    tags_list = [
        apply_tail_eos(text, ann.tags, format_type, truncated_by_max=tr)
        for text, ann, tr in zip(completions, annotations, truncated, strict=True)
    ]
    slots = identity_structure_slots(annotations, tags_list)
    if slots is None:
        if format_type == "tool_call":
            raise ValueError(
                "structure_gate_payload: tool_call annotations carry no structure_slots "
                "(every rollout annotation must have a slot array aligned with its tags). "
                "Refusing to send an empty gate: the whole group would then look "
                "'all correct' at every structure position. json format is intentionally "
                "exempt (it has no slot identity by design)."
            )
        # ``json``：有意不门控结构（没有 GT 槽位可比）⇒ 空集（中性元，不门控任何位置）。
        return [(set(), set()) for _ in annotations]
    reached = reached_structure_slots(tags_list, slots)
    wrong = structure_wrong_slots(tags_list, slots)
    return [(set(reads), set(errors)) for reads, errors in zip(reached, wrong, strict=True)]


def gated_structure_chars(
    tags_list: list[list[CharTag]],
    structure_slots: list[list[int | None]],
    *,
    gate: tuple[Iterable[int], Iterable[int]] | None = None,
) -> list[set[int]]:
    """P5：把「组内全对的槽位」落回**每条 rollout 自己的字符下标**（adv 置 0 的落点）。

    判据只有 :func:`all_correct_structure_slots` 一处；这里再按标签收一次（只取 ``S``）——
    写错的位置（``E``）与没走到的字符（``D``）本就不在那一集里，这一道只是把「谁被置 0」
    与标签语义钉在一起。

    ``gate``：整组的 ``(读到, 写错)`` 槽位集合（★ dp>1 的跨卡会合结果）。给出时**不再**从
    ``tags_list`` 现算整组判据（那是本卡切片的判据），一律走同一个算式
    :func:`structure_gate_slots`；``None`` ⇒ 本列表就是整组（dp=1 路径，逐位不变）。
    """
    gated = (
        all_correct_structure_slots(tags_list, structure_slots)
        if gate is None
        else structure_gate_slots(*gate)
    )
    chars: list[set[int]] = []
    for tags, slots in zip(tags_list, structure_slots, strict=True):
        chars.append(
            {
                index
                for index, (tag, slot) in enumerate(zip(tags, slots, strict=True))
                if tag is CharTag.STRUCTURE and slot in gated
            }
        )
    return chars


def _token_advantage(
    tag: CharTag,
    start: int,
    end: int,
    spans: list[tuple[int, int, str, float | None]],
) -> float:
    """既有 per-token 规则的**唯一**出处：``S→+1.0 / V→±1.0 / E→−1.0 / T·W·D→0``。

    ⛔ 「这个位置组内都写对 ⇒ 出局」不在这里判：那是调用方（:func:`compute_group_advantages`
    第 3 段）按逐位置门控覆盖成 ``0``；本函数只回答"就这条自己看，这个 token 值多少"。
    """
    if tag is CharTag.STRUCTURE:
        return 1.0
    if tag is CharTag.VALUE:
        raw = next((r for s, e, _, r in spans if start >= s and end <= e), None)
        if raw is None:
            # 两种「没有字段分」的情形，都必须**没有信号**（⛔ 不臆造 ±1，
            # 那会把"无法判对错"变成对模型的惩罚）：
            #   a) 该字段没有 GT 可比（``gt_value_for_field`` 取不到）；
            #   b) token 与 V span 不对齐（跨 span 边界 / 纯空白 token）。
            return 0.0
        return value_advantage(raw)
    if tag is CharTag.ERROR:
        return -1.0
    return 0.0


def compute_group_advantages(
    *,
    completions: list[str],
    annotations: list[AnnotationResult],
    targets: list[dict[str, Any]],
    tokenizer: Any,
    format_type: str,
    numeric_tolerance: float = 0.2,
    truncated_by_max: list[bool] | None = None,
    field_mean_override: dict[str, float] | None = None,
    holds_group_shard: bool = False,
    group_structure_slots: tuple[Iterable[int], Iterable[int]] | None = None,
    group_value_field_counts: dict[str, tuple[int, int]] | None = None,
) -> list[list[float]]:
    """为一个 rollout group 计算 per-token advantage(ragged)。

    Args:
        completions: 组内生成区域文本(与 annotations 一一对应)。
        annotations: 每条 completion 的字符级标注(annotate 输出)。
        targets: 归一化目标(GT,结构 ``{output: {tool_calls | content}}``)。
        tokenizer: 支持 ``return_offsets_mapping`` 的 HF tokenizer。
        format_type: ``"tool_call"`` 或 ``"json"``(组内一致,由
            ``Sample.expects_tool_calls`` 决定,不在本层猜测)。
        numeric_tolerance: 数字相对误差死区(leaf_compare_score)。
        truncated_by_max: 每条 completion 是否被 max_new_tokens 硬截断
            (被外力切断 → 不标末尾 EOS;缺省全部按未截断处理)。
        field_mean_override: ⚠ **自 P2 起不再参与计算**（传任何值输出都一样）。保留该参数
            只为不破坏 native 分卡调用方的签名（``flow/backend/native/trainer/rollout.py``
            仍在 gather 整组 ``(Σraw, n)`` 并传入）。值 token 已改为逐条闭合的 ±1，
            ``μ_f`` 没有可以作用的位置。
        holds_group_shard: ★ **显式的「本次调用只持整组的一个分片（dp>1）」标志**
            （``native`` 传 ``sharded``）。为真 ⇒ 下面两份整组载荷**必须到齐**，否则显式
            ``ValueError``；为假 ⇒ 本函数手里就是整组（dp=1 / msswift 整组分片），
            载荷可为 ``None``（本地现算）。
            ⚠ 这是**证据**，不是门控输入：⛔ 不要靠"某个参数恰好非 None"来推断分片
            （旧实现借 P3 的 ``k`` 当标志，已随 P3 一起删除）。
        group_structure_slots: ★ P5 的整组结构门控载荷 ``(读到, 写错)`` 槽位集合
            （出处 :func:`structure_gate_payload` → 设施层
            ``gather_structure_gate`` 的整组并集）。``None`` ⇒ 用本列表现算整组判据
            （dp=1 路径 = 整组，逐位不变）；★ **``dp>1`` 时必须传整组的值**，否则本函数只
            看到 ``G//m`` 条、会把「本卡都写对、别的卡写错了」的位置也判成全对
            （**不**允许这种退化：见下面那条显式 ``ValueError``）。
        group_value_field_counts: ★ P5 的整组值门控载荷 ``{字段名: (读到条数, 满分条数)}``
            （出处 :func:`value_gate_payload` → 设施层 ``gather_value_field_counts`` 的整组
            **整数求和**）。``None`` ⇒ 用本列表 ``group_value_spans`` 现算（dp=1 路径 = 整组，
            逐位不变）；★ **``dp>1`` 时必须传整组的值**，理由同上。

    Returns:
        ragged per-token advantage,与每条 completion 的生成 token 数对齐:
        ``S→+1.0 / V→±1.0（值对 +1、值错 −1）/ T·W·D→0 / E→−1.0``；
        **组内全对的结构位置 → 0**（逐位置门控，见 :func:`all_correct_structure_slots`）。
        ★ **P4 逐 rollout**（2026-12-22 主席裁定，替换 11-24 的组级口径）：一条 rollout 有
        结构错误 **只影响它自己** —— 该条第一个错处 ``−1.0``、其后全 ``0``（标注器的 ``E``
        + ``drop_from``，本函数不另做覆盖）；错处**之前**的位置按下面这套口径照常
        （逐位置门控 / 值 ±1）。⛔ 不再因别的 rollout 有结构错就清掉本条的信号。
        ★★ **逐位置门控**（唯一口径，2026-12-22 转正）：口径与边界只写在模块 docstring 的
        P5 段（判据落点：:func:`all_correct_structure_slots` / :func:`all_correct_value_fields`）。
    """
    if format_type not in ("tool_call", "json"):
        raise ValueError(f"format_type must be 'tool_call' or 'json', got {format_type!r}")
    if not completions or len(completions) != len(annotations):
        raise ValueError("completions must be a non-empty list aligned with annotations")
    truncated = truncated_by_max or [False] * len(completions)
    if len(truncated) != len(completions):
        raise ValueError("truncated_by_max must be aligned with completions")
    # ⚠ P2：`field_mean_override` **有意不读**（见 docstring）——保留签名只为 native 分卡
    #   调用方不崩。它唯一的用途曾是注入组内均值 μ_f，而 μ_f 已不参与 advantage。
    _ = field_mean_override
    # ★ P5 需要**整组**：逐位置判定要看组内每条读到了哪里，而分卡（dp>1）只持 G//m 条。
    #   两份整组载荷（结构槽位集合 / 值字段计数）由设施层用既有会合通道送来
    #   （``flow/backend/native/trainer/rollout_shard.py`` 的 ``gather_structure_gate`` /
    #   ``gather_value_field_counts``）。``holds_group_shard=True`` 是调用方**显式声明**
    #   「本次调用只持整组的一个分片（dp>1）」（⛔ 不再借某个参数恰好非 None 来推断）。
    #   ★★ **载荷缺席 ⇒ 显式失败**：⛔ 不退化成「按本卡切片判全对」（那条路会过度 mask /
    #   误判全对，dp=1 与 dp≥2 读数不可比）。
    if holds_group_shard:
        missing = []
        if group_value_field_counts is None:
            missing.append("group_value_field_counts")
        if format_type == "tool_call" and group_structure_slots is None:
            missing.append("group_structure_slots")
        if missing:
            raise ValueError(
                "逐位置门控需要整组，但 holds_group_shard=True —— 本次调用只持整组的一个"
                f"分片（dp>1）而整组载荷缺席：{', '.join(missing)}。"
                "Refusing to fall back to shard-local gating: a position that every local "
                "rollout got right would be gated even if another rank got it wrong "
                "(over-mask), making dp=1 and dp>=2 readings incomparable. "
                "Fill the payload from ripple's structure_gate_payload + "
                "rollout_shard's gather_structure_gate (and value_gate_payload + "
                "gather_value_field_counts)."
            )

    # ---- 1. 末尾 EOS 后处理 + token 级标注 ----
    tags_list = [
        apply_tail_eos(text, ann.tags, format_type, truncated_by_max=tr)
        for text, ann, tr in zip(completions, annotations, truncated, strict=True)
    ]
    token_labels = [
        char_to_token_labels(text, tags, ann.fields, tokenizer)
        for text, tags, ann in zip(completions, tags_list, annotations, strict=True)
    ]

    # ---- 1b. 门控判据的落点（结构域）----
    # ⛔ **没有**组级的「一条 rollout 结构错 ⇒ 整组不训」：那是 11-24 的 P4 口径，
    #   2026-12-22 主席裁定改成**逐 rollout**（一条 rollout 的结构错只影响它自己，见模块
    #   docstring 的 P4 段）。逐 rollout 那半句已经由标注器给出（``E`` + ``drop_from``）。
    identity_slots = identity_structure_slots(annotations, tags_list)
    # ★ fail-closed（与上面那条分片守卫同构）：``tool_call`` 格式却拿不到槽位身份 ⇒
    #   **显式失败**。静默降级后的形态是最坏的一种：结构那笔恒定偏置全额回来、值域却被门控
    #   —— 跑完一整天才会发现"这不是逐位置门控"。
    #   ``json`` 是**有意**不门控结构的（没有 GT 槽位可比 ⇒ 维持 ``+1.0``），不在此列。
    if format_type == "tool_call" and identity_slots is None:
        raise ValueError(
            "逐位置门控需要 per-slot 结构身份，但这两条 tool_call 标注没有 structure_slots "
            "（每条 rollout 的标注都必须带与 tags 对齐的槽位数组）。⛔ 不静默降级："
            "结构位置会退回恒定 +w 偏置（那正是门控要删掉的那笔），而值域仍被门控。"
            "json 格式有意豁免（它本来就没有槽位身份）。"
        )
    # ★★ 逐位置门控（2026-12-21 口径，2026-12-22 转正为**唯一**口径）：组内全对的位置
    #   （按 GT 槽位身份）⇒ 置 0。走到这里 ``identity_slots is None`` 只可能是 json
    #   （tool_call 已在上面显式失败）⇒ 结构位置永不判「全对」⇒ 维持 +w。
    #   ★ dp>1 ⇒ 整组载荷 ``group_structure_slots`` 给出整组的 `(读到, 写错)`，
    #     判据仍是 :func:`structure_gate_slots` 那一处算式（本层不写第二遍）。
    if identity_slots is None:
        group_correct_chars = [set() for _ in tags_list]
    elif group_structure_slots is not None:
        group_correct_chars = gated_structure_chars(
            tags_list, identity_slots, gate=group_structure_slots
        )
    else:
        group_correct_chars = gated_structure_chars(tags_list, identity_slots)

    # ---- 2. 字段级 raw:每条 completion 的 V span → 字段分 ----
    # ★ 「值 span → 字段分」的唯一出处（值 span 用**标注器原始 tags**，
    #   见 :func:`group_value_spans`）：
    #   ``raw is None`` = 该字段没有 GT 可比 ⇒ 必须没有信号（⛔ 不能当"值错"打 −1）。
    group_spans = group_value_spans(
        completions=completions,
        annotations=annotations,
        targets=targets,
        numeric_tolerance=numeric_tolerance,
    )
    # ---- 2b. 值域门控：组内都写对的字段 ⇒ 该字段所有值 token 置 0 ----
    # ★ dp>1 ⇒ 整组载荷 ``group_value_field_counts``（跨卡整数求和后的计数）；
    #   判据仍走 :func:`all_correct_value_fields_from_counts` 那一处。
    gated_fields = (
        all_correct_value_fields_from_counts(group_value_field_counts)
        if group_value_field_counts is not None
        else all_correct_value_fields(group_spans)
    )

    # ---- 3. per-token adv（★ 值 token 逐条闭合；组级判据见 1b）----
    # P2（2026-11-18）：值 token 的旧式 ``raw − μ_f`` 已删除。``μ_f`` 是组内均值，属 GRPO 的
    # 组内比较：全对组 μ=1 ⇒ 正确 token 优势 0；全错组 μ=0 ⇒ 错误 token 优势 0（真实数据里
    # 32 组全错、0 组全对 ⇒ 值 token 一律没信号）。现在每个值 token 只看它自己对不对
    # ⇒ ``raw == 1.0`` 为 +1.0、否则 −1.0（:func:`value_advantage`）。
    advantages: list[list[float]] = []
    # 组级判据未触发时用等长的 ``None`` 占位（保持 zip 严格对齐、逐条不需要分支）。
    no_prefix: list[set[int] | None] = [None] * len(completions)
    for text, labels, spans, prefix_chars in zip(
        completions,
        token_labels,
        group_spans,
        group_correct_chars or no_prefix,
        strict=True,
    ):
        enc = tokenizer(text, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")  # type: ignore[attr-defined]
        if offsets is None:  # pragma: no cover - 防御
            raise ValueError("tokenizer must return offset_mapping (return_offsets_mapping=True)")
        adv: list[float] = []
        for label in labels:
            start, end = offsets[label.token_index]
            # ★ 唯一的 adv 赋值点：先取 per-token 规则（S/V/E/T/W/D），再由**逐位置门控**
            #   决定这个 token 是否出局 ⇒ 没有第二套循环。
            value = _token_advantage(label.tag, start, end, spans)
            if prefix_chars is not None and label.tag is CharTag.STRUCTURE:
                # 组内全对的结构位置置 0（不进梯度）。只有 token 覆盖的字符**全部**落在
                # 「全对」集合内才算；跨出集合的 token 后半段不在范围内，按原规则给 +1.0
                # （少 mask 一个 token 是保守方向，绝不反过来多 mask）。
                if all(char in prefix_chars for char in range(start, end)):
                    value = 0.0
            elif label.tag is CharTag.VALUE and label.field in gated_fields:
                # ★★ P5 值门控（2026-12-21）：组内发过该字段的 rollout 都写对 ⇒ 不训。
                #   ⛔ 不做组内中心化（有分歧的字段幅度仍是 ±1），这里只管"全对的不训"。
                value = 0.0
            adv.append(value)
        advantages.append(adv)
    return advantages


def compute_ripple_advantages(
    ragged_advantages: list[list[float]],
    old_log_probs: Any,
    prompt_len: int,
) -> Any:
    """GRASPO-Ripple: align ragged per-token advantages to the log-prob tensor.

    Advantages come from the annotation-driven pipeline
    (:func:`graspo.ripple.annotation.advantages.compute_group_advantages`):
    ``S→+w / V→±1.0 / T·W·D→0 / E→−1.0``（组内全对的结构位置为 0）,无组内归一化
    (v0.20.0;值 token 为逐条闭合的 ±1,不含任何组内均值;组内全对的位置置 0)。

    The ragged advantages are aligned to the ``old_log_probs`` tensor shape:
    prompt positions → 0, generated region → ragged advantages, trailing
    padding → 0.

    Args:
        ragged_advantages: Per-completion advantage lists (generated region).
        old_log_probs: shape (B, seq_len-1) log-prob tensor.
        prompt_len: Prompt token count (used for alignment).

    Returns:
        shape (B, seq_len-1) per-token advantage tensor.
    """
    import torch

    batch_size = old_log_probs.shape[0]
    seq_len_m1 = old_log_probs.shape[1]

    if len(ragged_advantages) != batch_size:
        raise RuntimeError(
            f"ragged_advantages batch size {len(ragged_advantages)} != "
            f"old_log_probs batch size {batch_size}"
        )

    # Align to old_log_probs shape: prompt positions → 0, generated region →
    # ragged advantages, trailing padding → 0.
    advantages = torch.zeros(
        batch_size,
        seq_len_m1,
        dtype=old_log_probs.dtype,
        device=old_log_probs.device,
    )
    gen_start = prompt_len - 1  # first generated token index in old_log_probs
    for i in range(batch_size):
        adv = ragged_advantages[i]
        for t in range(len(adv)):
            pos = gen_start + t
            if pos < seq_len_m1:
                advantages[i, pos] = adv[t]

    return advantages
