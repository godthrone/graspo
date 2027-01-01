"""按目录内容判定 checkpoint 形态 + 命中证据（**注册表驱动，纯文件系统**）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graspo.export import registry
from graspo.export.errors import ExportError
from graspo.export.schema import CheckpointClassification, CheckpointForm, UnsupportedForm


def _matcher(disposition: Any):
    if isinstance(disposition, UnsupportedForm):
        return disposition.detector
    return getattr(disposition, "_matches", None)


def classify_checkpoint(path: str | Path) -> CheckpointClassification:
    """
    识别 ``path`` 的形态。
    判据来自**已登记处置**的检测器（导出器 ``_matches`` / ``UnsupportedForm.detector``）：
    - **零命中** ⇒ fail-closed，错误消息列出目录 entries 与已登记形态（V1）；
    - **多命中** ⇒ fail-closed，列出全部命中形态与各自证据（⛔ 不按顺序猜，修掉 N2）；
    - **恰一命中** ⇒ 返回。
    """
    root = Path(path)
    if not root.is_dir():
        raise ExportError(f"checkpoint directory not found: {root}")

    hits: list[tuple[CheckpointForm, tuple[str, ...]]] = []
    for form, disposition in registry.iter_dispositions():
        matcher = _matcher(disposition)
        if matcher is None:
            continue
        matched, evidence = matcher(root)
        if matched:
            hits.append((form, tuple(str(item) for item in evidence)))

    if not hits:
        entries = sorted(item.name for item in root.iterdir())[:10]
        registered = ", ".join(registry.registered_form_names()) or "(none)"
        raise ExportError(
            f"cannot classify checkpoint at {root}: no registered form matched "
            f"(entries: {entries}); registered forms: {registered}"
        )

    if len(hits) > 1:
        detail = "; ".join(f"{form.value}: {' | '.join(evidence)}" for form, evidence in hits)
        raise ExportError(
            f"checkpoint at {root} matches multiple forms ({len(hits)}): {detail} — "
            "refusing to guess which one (declare the intended form explicitly)"
        )

    form, evidence = hits[0]
    return CheckpointClassification(form=form, path=str(root), evidence=evidence)


__all__ = ["classify_checkpoint"]
