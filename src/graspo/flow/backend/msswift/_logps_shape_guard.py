"""GRPO per-token logps 的**形状守卫**（fail-closed：只报错，不改数值）。"""

from __future__ import annotations

from typing import Any

from graspo.flow.backend.msswift.error import LogpsShapeGuardError

__all__ = [
    "MS_SWIFT_LOGPS_SLICE_SITE",
    "MS_SWIFT_LOGITS_TO_KEEP_SITE",
    "LogpsShapeGuardError",
    "logps_slice_shapes",
    "check_logps_shapes",
]

#: 抛出点（single source of truth；错误信息逐字引用，不在别处再写一份）。
MS_SWIFT_LOGPS_SLICE_SITE = "swift/rlhf_trainers/grpo_trainer.py:1570,1573 -> :1582/:1592"
#: ``logits_to_keep`` 的计算口径。
MS_SWIFT_LOGITS_TO_KEEP_SITE = "swift/rlhf_trainers/utils.py:2170"


def logps_slice_shapes(seq_len: int, logits_to_keep: int) -> tuple[int, int]:
    """按 ms-swift 的两处切片，算出 ``(logits 行数, input_ids_for_logps 列数)``。

    纯函数（无 torch 依赖），便于单测直接覆盖边界。
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if logits_to_keep < 0:
        raise ValueError(f"logits_to_keep must be >= 0, got {logits_to_keep}")
    rows = logits_to_keep if seq_len >= logits_to_keep + 1 else seq_len - 1
    cols = min(seq_len, logits_to_keep)
    return rows, cols


def check_logps_shapes(
    *,
    input_ids: Any,
    logits_to_keep: int,
    padding_free: bool,
    is_multimodal: bool | None,
    dynamic_num_samples: bool | None,
    model: Any = None,
    site: str = MS_SWIFT_LOGPS_SLICE_SITE,
) -> None:
    """
    形状自洽的前置断言；不自洽 。
    Args:
    input_ids: 本次前向的 ``input_ids``（padding_free 下是 rmpad 张量，最后一维同为
    本次前向的序列长度 ``S``）。
    logits_to_keep: 整批算出的 ``L``（``grpo_batch.logits_to_keep``）。
    padding_free / is_multimodal / dynamic_num_samples: 判定走哪条分支所需的三个量，
    只进错误信息，不参与判据。
    model: 可选；给了就顺带核词表维（索引不得超过目标维）。
    site: 抛出点的 file:line（单一真相源常量，测试可覆写）。
    """
    seq_len = int(input_ids.shape[-1])
    keep = int(logits_to_keep)
    rows, cols = logps_slice_shapes(seq_len, keep)
    context: dict[str, Any] = {
        "input_ids.shape": tuple(int(x) for x in input_ids.shape),
        "S(input_ids.shape[-1])": seq_len,
        "logits_to_keep(L)": keep,
        "predicted_logits_slice_rows": rows,
        "predicted_input_ids_for_logps_cols": cols,
        "padding_free": bool(padding_free),
        "is_multimodal": is_multimodal,
        "dynamic_num_samples": dynamic_num_samples,
        "logits_to_keep_site": MS_SWIFT_LOGITS_TO_KEEP_SITE,
        "slice_site": site,
    }
    if rows != cols:
        msg = (
            f"[graspo/logps-shape-guard] 形状不自洽：本次前向 S={seq_len} ≤ "
            f"logits_to_keep L={keep} ⇒ logits 切片 {rows} 行 / "
            f"input_ids_for_logps {cols} 列，差 {cols - rows}；下一步 "
            "selective_log_softmax 的 gather 必然抛 "
            "'Size does not match at dimension 0 ... apart from dimension 1'。\n"
            f"六个量：S={seq_len} L={keep} logits_rows={rows} index_cols={cols} "
            f"padding_free={bool(padding_free)} is_multimodal={is_multimodal} "
            f"dynamic_num_samples={dynamic_num_samples}"
            f"（另 input_ids.shape={context['input_ids.shape']}）。\n"
            f"口径与抛出点：L 由 {MS_SWIFT_LOGITS_TO_KEEP_SITE} 从**整批** labels 算出；"
            f"两处切片与 gather 在 {site}。"
        )
        raise LogpsShapeGuardError(msg, context=context)

    # 索引不得超过目标维（gather 的最后一维契约）。只在能确定词表大小时判。
    vocab_size = _model_vocab_size(model)
    if vocab_size is not None and int(input_ids.numel()) > 0:
        max_id = int(input_ids.max())
        context["max_input_id"] = max_id
        context["model_vocab_size"] = vocab_size
        if max_id >= vocab_size:
            raise LogpsShapeGuardError(
                f"[graspo/logps-shape-guard] 索引越词表维：input_ids.max()={max_id} ≥ "
                f"model vocab_size={vocab_size}（gather 的最后一维契约）。\n"
                f"口径与抛出点：{site}；logits_to_keep 口径 {MS_SWIFT_LOGITS_TO_KEEP_SITE}。",
                context=context,
            )


def _model_vocab_size(model: Any) -> int | None:
    if model is None:
        return None
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", None)
    candidates = (getattr(text_config, "vocab_size", None), getattr(config, "vocab_size", None))
    for candidate in candidates:
        if isinstance(candidate, int) and candidate > 0:
            return candidate
    return None
