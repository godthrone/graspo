"""没有可训练位置的 micro-batch：**形状契约修复**（集成层；不改算法语义）。"""

from typing import Any

__all__ = ["repair_empty_completion_window"]


def repair_empty_completion_window(grpo_batch: Any, seq_len: int) -> dict[str, int] | None:
    """把"无可训练位置"的 micro-batch 的形状契约修回自洽（**只改形状**）。

    Args:
        grpo_batch: ms-swift 的 ``GRPOBatch``（或任何带 ``logits_to_keep`` /
            ``completion_mask`` 的对象）。就地修改这两个字段。
        seq_len: 本次前向的序列长度 ``S``（``model_inputs['input_ids'].shape[-1]``）。

    Returns:
        ``None`` = 没动（正常批、或判据不成立、或没有可收窄的余地）；
        否则返回一个小字典，说明改了哪两个量（便于调用点记录，便于现场取证）。
    """
    if grpo_batch is None or not isinstance(seq_len, int) or seq_len < 2:
        # seq_len < 2 时没有可收窄的余地：不在这里制造更小的形状，交给守卫 fail-closed。
        return None
    logits_to_keep = getattr(grpo_batch, "logits_to_keep", None)
    completion_mask = getattr(grpo_batch, "completion_mask", None)
    if not isinstance(logits_to_keep, int) or completion_mask is None:
        return None
    if logits_to_keep < seq_len:
        return None  # 契约本来就自洽 —— 正常批恒走这条（零赋值路径）
    if bool(completion_mask.numel()) and bool(completion_mask.any()):
        return None  # 有可训练位置却 L>=S ⇒ 不掩盖，交给守卫
    new_keep = seq_len - 1
    grpo_batch.completion_mask = completion_mask[:, -new_keep:]
    grpo_batch.logits_to_keep = new_keep
    return {
        "seq_len": seq_len,
        "logits_to_keep_before": logits_to_keep,
        "logits_to_keep_after": new_keep,
    }
