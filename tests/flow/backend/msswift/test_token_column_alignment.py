"""``token_column_alignment``：文本 token 下标 → 批的 ``completion_mask`` 列（按 token id）。

2026-12-23（WP-X）：真机上「文本第 i 个 token」与「mask 第 i 个 True 列」不是同一个位置
（文本含非思考前缀 4 个 token，而前缀 loss_mask=0 ⇒ 不进 mask）⇒ ±1 整体晚 4 个正文 token。
本文件钉住对齐本身：**只按 token id 对，⛔ 不写死位移量**。
"""

from __future__ import annotations

from graspo.flow.adapter.contract import AlignmentError
from graspo.flow.backend.msswift.token_column_alignment import align_text_tokens_to_columns


def test_identical_sequences_map_one_to_one() -> None:
    """文本与批逐位相同 ⇒ 恒等映射。"""
    ids = [11, 22, 33, 44]
    mapping = align_text_tokens_to_columns(ids, ids, [0, 1, 2, 3])
    assert mapping == {0: 0, 1: 1, 2: 2, 3: 3}


def test_a_leading_prefix_shifts_every_index_but_the_mapping_still_lands_right() -> None:
    """★ 线上那条：文本多 4 个前导 token（不进 mask）⇒ 文本下标 4+k 对上批列 k。

    这就是 N2c 的现场（非思考前缀）。修前实现直接拿文本下标当列号 ⇒ 整体晚 4。"""
    prefix = [7, 7, 7, 7]
    body = [11, 22, 33, 44, 55]
    mapping = align_text_tokens_to_columns(prefix + body, body, [0, 1, 2, 3, 4])
    assert mapping == {4: 0, 5: 1, 6: 2, 7: 3, 8: 4}
    assert 0 not in mapping, "前缀 token 不该有落点"


def test_batch_only_tokens_are_ignored() -> None:
    """批比文本多出一截（suffix）⇒ 文本侧照常对上，批多出来的列不占映射。"""
    text = [11, 22, 33]
    batch = [11, 22, 33, 99, 98]
    mapping = align_text_tokens_to_columns(text, batch, [2, 3, 4, 5, 6])
    assert mapping == {0: 2, 1: 3, 2: 4}


def test_a_token_present_only_in_the_text_gets_no_column() -> None:
    """文本里有、批里没有的 token（重新分词真的分歧了）⇒ 不给落点，⛔ 不猜位。"""
    text = [11, 22, 777, 33]
    batch = [11, 22, 33]
    mapping = align_text_tokens_to_columns(text, batch, [0, 1, 2])
    assert mapping == {0: 0, 1: 1, 3: 2}
    assert 2 not in mapping


def test_columns_are_taken_as_given_not_recomputed() -> None:
    """对齐只负责「下标 ↔ 列」，列号用调用方给的（mask 的 True 列不必从 0 起）。"""
    ids = [11, 22]
    mapping = align_text_tokens_to_columns(ids, ids, [5, 9])
    assert mapping == {0: 5, 1: 9}


def test_mismatched_lengths_are_a_loud_error() -> None:
    """批 id 与列数不同长 ⇒ 直接失败（调用方拼错了，不该静默；失败用契约的 AlignmentError）。"""
    try:
        align_text_tokens_to_columns([1, 2], [1, 2], [0])
    except AlignmentError as error:
        assert "columns" in str(error)
    else:  # pragma: no cover - 走到了就说明没报错
        raise AssertionError("长度不同长必须显式失败")
