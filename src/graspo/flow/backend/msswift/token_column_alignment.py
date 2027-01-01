"""把「文本 token 下标」对齐到「批的 ``completion_mask`` 列」—— **按 token id 对齐**。"""

from collections.abc import Sequence
from difflib import SequenceMatcher

from graspo.flow.adapter.contract import AlignmentError

__all__ = ["align_text_tokens_to_columns"]


def align_text_tokens_to_columns(
    text_token_ids: Sequence[int],
    batch_token_ids: Sequence[int],
    columns: Sequence[int],
) -> dict[int, int]:
    """
    ``{文本 token 下标: 批列号}`` —— 两串 id 相同的那些 token 才算对上（单调）。
    Args:
    text_token_ids: 文本的 token id（**下标 = label 下标**，见
    :func:）。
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
