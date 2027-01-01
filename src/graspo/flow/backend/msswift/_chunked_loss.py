"""长序列的 LM loss 显存：**按行分块**算交叉熵（ms-swift 边界补丁；数值与上游等价）。

## 为什么需要

CPT 档（``pretrain.loss_scale: all``）**每个位置都有标签** ⇒ ``--use_logits_to_keep``
对本档是空操作（裁不动），而 transformers 的 ``ForCausalLMLoss``
（``transformers/loss/loss_utils.py:59``，transformers 5.12.1 起）先 ``logits.float()``
再整块算 CE：两张同尺寸的 float32 张量**同时驻留**

    ``logits.float()``           pdb × L × vocab × 4B   （9B 档实测 31.1 GiB）
    ``log_softmax`` 的输出        同尺寸再一份（反向要用）  （31.1 GiB）

⇒ 光这两张就 62 GiB，再加 bf16 logits 15.5 GiB。33 上 M031（9B CPT LoRA 1 卡、pdb=8）
实测在 ``loss_utils.py:59`` 处 78.96 GiB 已用、还差 27.63 GiB。

## 做法

把 ``LOSS_MAPPING['ForCausalLM']`` 在**作用域内**换成 ``chunked_for_causal_lm_loss``。
选它当落点的理由（不是"顺手"）：模型 ``forward`` 里那行 ``self.loss_function(...)``
就是查这张表 —— ``transformers/modeling_utils.py:4630-4643`` 的 property 每次调用现查
``LOSS_MAPPING[loss_type]``，所以换表项**不需要**知道模型类、不需要碰模型加载边界。

分块之外还有一步**必须**做的：每块用 ``torch.utils.checkpoint`` 包住 ⇒ 反向**复算**
块内 log_softmax。不 checkpoint 的话，每块的反向都要用自己那份 float32 log_softmax，
所有块的加起来仍是 31.1 GiB —— 分块白做。

省不掉的是 bf16 logits（15.5 GiB）与它的梯度（15.5 GiB）：那是 lm_head 的输出与反传，
不在本补丁范围。

## 数值

与上游 ``ForCausalLMLoss`` 等价，逐行照抄其语义：
标签位移（``pad(..., 1, value=ignore_index)`` + 右移一位）、``ignore_index``、
``reduction``（有 ``num_items_in_batch`` 就按它归一、否则按有效 token 数均值）。
唯一的差别是**归约顺序**（上游一次整块求和，这里是若干块和再相加）⇒ 标量在 float32
末位量级（实测相对差 < 1e-6）；每行自己的损失不受分块影响。见
``tests/flow/backend/msswift/test_chunked_loss.py``（对着装了 transformers 的真实
``ForCausalLMLoss`` 对拍）。

## 不改什么

不改 ms-swift / transformers 源码，不改训练口径（batch / seq / LoRA / lr / epoch /
判据都不在这里），不改 loss 公式；上下文退出即还原成上游函数。
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterator
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "CHUNK_BYTES_BUDGET",
    "chunked_causal_lm_loss",
    "chunked_for_causal_lm_loss",
    "rows_per_chunk",
]

#: 一块 float32 张量的字节预算（默认 128 MiB ⇒ vocab=248320 时 135 行一块，全批 33600 行
#: 只要 ~250 个块）。块的行数 = 预算 / (vocab × 4B)，所以临时显存只跟词表大小有关、
#: 与序列长度解耦。取值权衡：块越大 ⇒ autograd 节点越少（每块一个 checkpoint 节点），
#: 块越小 ⇒ 临时显存越省；两侧都不敏感，取 128 MiB 是因为它比 OOM 现场的 27.63 GiB 小两个量级。
CHUNK_BYTES_BUDGET = 128 << 20

#: 本表项就是"因果语言模型"的 loss（``ForConditionalGeneration`` 等同值是别名）。
_LOSS_MAPPING_KEY = "ForCausalLM"


def rows_per_chunk(vocab_size: int, budget_bytes: int = CHUNK_BYTES_BUDGET) -> int:
    """一块算多少行（1 行 = 1 个位置的 logits = ``vocab_size`` 个 float32）。

    Args:
        vocab_size: 词表大小（logits 的最后一维）。
        budget_bytes: 一块 float32 张量的字节预算。
    Raises:
        ValueError: 预算小到连一行都放不下（那是配置错误，不静默取 1 骗人）。
    """
    per_row = max(1, int(vocab_size)) * 4
    rows = int(budget_bytes) // per_row
    if rows < 1:
        raise ValueError(
            f"budget_bytes={budget_bytes} cannot hold one row of vocab={vocab_size} "
            f"({per_row} bytes per row)"
        )
    return rows


def _block_cross_entropy_sum(rows: Any, targets: Any, ignore_index: int) -> Any:
    """块内 float32 升位 + 交叉熵求和。**全模块只有这一处 ``.float()``，且只在块上。**"""
    import torch

    return torch.nn.functional.cross_entropy(
        rows.float(), targets, ignore_index=ignore_index, reduction="sum"
    )


def _block_cross_entropy_sum_recomputed(rows: Any, targets: Any, ignore_index: int) -> Any:
    """同 ``_block_cross_entropy_sum``，但反向复算（不保留块的 float32 log_softmax）。

    无梯度（eval / ``no_grad``）时不上 checkpoint：那只会白付一次复算。
    """
    import torch

    if not torch.is_grad_enabled() or not rows.requires_grad:
        return _block_cross_entropy_sum(rows, targets, ignore_index)
    return torch.utils.checkpoint.checkpoint(
        _block_cross_entropy_sum, rows, targets, ignore_index, use_reentrant=False
    )


def chunked_for_causal_lm_loss(
    logits: Any,
    labels: Any,
    vocab_size: int,
    num_items_in_batch: Any = None,
    ignore_index: int = -100,
    shift_labels: Any = None,
    chunk_rows: int | None = None,
    **kwargs: Any,
) -> Any:
    """``transformers.loss.loss_utils.ForCausalLMLoss`` 的分块等价实现。

    签名与上游一致（模型 ``forward`` 用关键字调用），多出的 ``chunk_rows`` 只为测试把
    块大小钉死；其余 ``**kwargs`` 上游也是吞掉不用（见其 ``fixed_cross_entropy``）。

    Args:
        logits: ``[..., vocab_size]`` 的 logits（现场是 bf16 的 lm_head 输出）。
        labels: ``[..., L]`` 的标签。
        vocab_size: 词表大小。
        num_items_in_batch: 不给 ⇒ 按有效 token 数取均值；给了 ⇒ 按它归一（上游同口径）。
        ignore_index: 不计损的标签值。
        shift_labels: 上游允许外部直接给位移后的标签；给了就不再位移。
        chunk_rows: 一块的行数；``None`` ⇒ 按 ``CHUNK_BYTES_BUDGET`` 现算。
    Returns:
        标量 loss（float32）。
    """
    import torch

    if shift_labels is None:
        # 与上游逐行同构：末位补 ignore_index 再右移一位 ⇒ 位置 t 预测标签 t+1。
        padded = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = padded[..., 1:].contiguous()

    if not logits.is_contiguous():
        # 上游先 `.float()`（顺手拷成连续张量）再 `.view`，所以它能吃非连续 logits；
        # 这里直接对 bf16 logits 取 view，非连续会抛。`logits_to_keep` 切过的就是非连续，
        # 那种情况唯一的替代是整份拷（wb 量级）⇒ 宁可明确报错，也不静默吃一份显存。
        # CPT 档走不到这里：`loss_scale: all` ⇒ `logits_to_keep = L+1` ⇒ 全切片、连续。
        raise ValueError(
            "chunked loss expects contiguous logits (got strides "
            f"{logits.stride()}); a non-contiguous view would need a full-size copy"
        )

    rows = logits.view(-1, vocab_size)
    targets = shift_labels.view(-1).to(rows.device)
    step = rows_per_chunk(vocab_size) if chunk_rows is None else max(1, int(chunk_rows))

    total = rows.new_zeros((), dtype=torch.float32)
    for start in range(0, rows.shape[0], step):
        stop = start + step
        total = total + _block_cross_entropy_sum_recomputed(
            rows[start:stop], targets[start:stop], ignore_index
        )

    if num_items_in_batch is None:
        return total / (targets != ignore_index).sum()
    if torch.is_tensor(num_items_in_batch):
        num_items_in_batch = num_items_in_batch.to(total.device)
    return total / num_items_in_batch


@contextlib.contextmanager
def chunked_causal_lm_loss() -> Iterator[None]:
    """在作用域内把模型的因果 LM loss 换成 :func:`chunked_for_causal_lm_loss`。

    ``LOSS_MAPPING`` 里的 ``ForCausalLM`` 与别名（``ForConditionalGeneration`` 等，
    值就是同一个 ``ForCausalLMLoss`` 对象）一起换；只换**值为上游函数**的那几项，
    不碰表里别的 loss。退出即还原（含异常路径）。

    Raises:
        RuntimeError: 上游符号不在（transformers 换了名字/版本）⇒ 明确报错，
            不静默放行（放行就等于"以为省了显存其实没省"，第一步照旧 OOM）。
    """
    from transformers.loss import loss_utils

    mapping: dict[str, Callable[..., Any]] = loss_utils.LOSS_MAPPING
    upstream = getattr(loss_utils, "ForCausalLMLoss", None)
    if upstream is None or mapping.get(_LOSS_MAPPING_KEY) is not upstream:
        raise RuntimeError(
            "chunked loss: transformers.loss.loss_utils.LOSS_MAPPING['ForCausalLM'] is "
            f"{mapping.get(_LOSS_MAPPING_KEY)!r}, expected the upstream ForCausalLMLoss "
            f"({upstream!r}); refusing to continue because the loss would stay unchunked "
            "and the first forward would OOM again."
        )

    replaced = {key for key, value in mapping.items() if value is upstream}
    for key in replaced:
        mapping[key] = chunked_for_causal_lm_loss
    try:
        yield
    finally:
        for key in replaced:
            mapping[key] = upstream
