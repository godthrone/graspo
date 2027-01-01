"""F2：标准 PEFT/LoRA adapter 目录 → ``merged-hf``（**P3 实现；本包先给声明式处置**）。"""

from __future__ import annotations

from pathlib import Path

from graspo.export.schema import CheckpointForm, UnsupportedForm

_ADAPTER_CONFIG = "adapter_config.json"


def match_peft_adapter(root: Path) -> tuple[bool, tuple[str, ...]]:
    """检测器：目录根有（标准 HF PEFT/LoRA adapter 的标志）。"""
    config = root / _ADAPTER_CONFIG
    if not config.is_file():
        return False, ()
    return True, (f"found {_ADAPTER_CONFIG}",)


PEFT_ADAPTER_UNSUPPORTED = UnsupportedForm(
    form=CheckpointForm.PEFT_ADAPTER,
    reason=(
        "PEFT adapter → merged-hf 的合并实现（含多模态 loader 类别判定与命名空间守卫）"
        "按设计属 P3 交付；在此之前 fail-closed，⛔ 不产出未经合并校验的产物"
    ),
    detector=match_peft_adapter,
)


__all__ = ["PEFT_ADAPTER_UNSUPPORTED", "match_peft_adapter"]
