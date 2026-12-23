"""把「文本 token 下标」对齐到「批的 ``completion_mask`` 列」—— **按 token id 对齐**。

⚠ 与同目录的 ``alignment.py`` **不是一回事**：那个是契约 I2 的「奖励 ↔ 样本**按键**对齐」
（禁止按行号回退）；本模块是「文本 token **下标** ↔ 批**列号**」的对应关系。

## 为什么需要它（2026-12-23 真机，N2c）

graspo 的 ``a_t`` 是按**文本**算的（``char_to_token_labels``：把 ``completion_text``
重新分词），而 loss 是按**批**的 ``completion_mask`` 列算的。两者**不是同一套下标**：

- ``completion_text`` = ``decode(非思考前缀 ids + response ids)``（``trainer._decode_completion``）
  ⇒ 文本第 0..3 个 token 是 Qwen3 的 ``non_thinking_prefix``
  （``' think\\n\\n充分考虑\\n\\n'``，4 个 token）；
- 批的 ``completion_mask`` = ``labels[:, -L:] != -100``，而 ms-swift 注入前缀时
  ``loss_mask = 0`` ⇒ ``labels = -100``（``swift/template/base.py:1179-1182``）
  ⇒ **前缀那 4 列不在 mask 里**，批列 0 = 正文第 0 个 token。

于是「文本第 i 个 token」与「mask 第 i 个 True 列」**不是同一个位置**：±1 与答案位置整体
晚 4 个正文 token。800 条真 rollout 上实测（``.local/.../tokenization_drift.py``）：非零 a_t
共 2161 个、**100% 落错**（54% 落到结构 token、46% 落到截断 token、原位 0），而结构 token
``π_y ≈ 1`` ⇒ ``∇log π ≈ 0`` ⇒ 有效信号 ≈ 0。这是「801 步推不动参数」的根因。

## 为什么选「按 token id 对齐」而不是「把前缀从文本侧切掉」

- **按 token id 对齐（本模块）**：拿两串 id 做单调匹配（``difflib.SequenceMatcher`` 的匹配块），
  对上谁就是谁。换模型（前缀长度不同）、换模板（前缀压根没有）、甚至重新分词真的出现分歧
  （一处多切/少切一个 token），都自动跟上；不需要知道"前缀在哪、有多长"。
- **切掉前缀**：得先知道哪些 token 是前缀 —— 要么读 ``loss_scale``（样本 message 的 content
  是 ``{'token_ids':…, 'loss_scale':…}`` 时才有；换成别的模板 / 别的上游版本就可能没有），
  要么按字符串比前缀（把模板文案写死在 graspo 里）。**代价**：只修得了"前缀"这一个来源，
  重新分词分歧、模板差异仍然会跑偏，而且把模板文案抄进仓库 = 第二个真相源。

## 边界

本模块只算**下标对应关系**，不判口径、不算 ``a_t``、不改任何数值。对不上的 token 不进映射
（那一段就不写 ±1），调用方据此决定"零"而不是"猜一个位"。

⚠ **它证不了「落点修好了没有」**：``{4+j → j}`` 这种映射本身就是「文本比批多 4 个 token」的
形状签名，修前修后都会是它。落点对不对，只能看真实 batch 上的读数
（``per_prompt_answer_token_match_rate`` / ``answer_pi_y_mean`` / ``answer_position_norm_mean``
/ ``per_prompt_grad_norm_mean``）。
"""

from __future__ import annotations

from collections.abc import Sequence
from difflib import SequenceMatcher

from graspo.flow.adapter.contract import AlignmentError

__all__ = ["align_text_tokens_to_columns"]


def align_text_tokens_to_columns(
    text_token_ids: Sequence[int],
    batch_token_ids: Sequence[int],
    columns: Sequence[int],
) -> dict[int, int]:
    """``{文本 token 下标: 批列号}`` —— 两串 id 相同的那些 token 才算对上（单调）。

    Args:
        text_token_ids: 文本的 token id（**下标 = label 下标**，见
            :func:`graspo.ripple.per_prompt_norm.completion_token_ids`）。
        batch_token_ids: 批里 ``completion_mask`` 的 True 列上、按列序读出来的 token id。
        columns: 那些 True 列的列号（与 ``batch_token_ids`` 同序）。

    Returns:
        只含真正对上的 token。``len(...) < len(text_token_ids)`` 是正常的（文本里的前缀、
        批里多出来的 suffix 都对不上，它们本来就不该拿到 ±1）。
    """
    if len(batch_token_ids) != len(columns):
        raise AlignmentError(
            f"batch_token_ids({len(batch_token_ids)}) 与 columns({len(columns)}) 必须同长"
        )
    # autojunk=False：id 里 '\n' 这类高频元素很多，默认的 autojunk 会把它们当噪声丢进 junk，
    # 匹配块就散了（实测会把对齐直接搞崩）。
    matcher = SequenceMatcher(None, list(text_token_ids), list(batch_token_ids), autojunk=False)
    mapping: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            mapping[block.a + offset] = int(columns[block.b + offset])
    return mapping
