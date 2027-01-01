"""msswift 后端：把 graspo ripple 算法注入 ms-swift 的训练循环。"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - 仅供类型检查
    from graspo.flow.backend.msswift.cpt_trainer import (
        MsSwiftCptTrainer,
        create_msswift_cpt_trainer,
    )
    from graspo.flow.backend.msswift.opd_trainer import (
        MsSwiftOpdTrainer,
        create_msswift_opd_trainer,
    )
    from graspo.flow.backend.msswift.sft_trainer import MsSwiftSftTrainer, create_msswift_sft_trainer
    from graspo.flow.backend.msswift.backend import MsSwiftBackend, create_msswift_backend
    from graspo.flow.backend.msswift.trainer import MsSwiftRlTrainer, create_msswift_trainer

__all__ = [
    "MsSwiftBackend",
    "MsSwiftCptTrainer",
    "MsSwiftOpdTrainer",
    "MsSwiftRlTrainer",
    "MsSwiftSftTrainer",
    "create_msswift_backend",
    "create_msswift_cpt_trainer",
    "create_msswift_opd_trainer",
    "create_msswift_sft_trainer",
    "create_msswift_trainer",
]

_EXPORTS = {
    "MsSwiftBackend": "graspo.flow.backend.msswift.backend",
    "create_msswift_backend": "graspo.flow.backend.msswift.backend",
    "MsSwiftRlTrainer": "graspo.flow.backend.msswift.trainer",
    "create_msswift_trainer": "graspo.flow.backend.msswift.trainer",
    "MsSwiftSftTrainer": "graspo.flow.backend.msswift.sft_trainer",
    "create_msswift_sft_trainer": "graspo.flow.backend.msswift.sft_trainer",
    "MsSwiftCptTrainer": "graspo.flow.backend.msswift.cpt_trainer",
    "create_msswift_cpt_trainer": "graspo.flow.backend.msswift.cpt_trainer",
    "MsSwiftOpdTrainer": "graspo.flow.backend.msswift.opd_trainer",
    "create_msswift_opd_trainer": "graspo.flow.backend.msswift.opd_trainer",
}


def __getattr__(name: str) -> Any:
    """惰性导出公开 API（PEP 562）：只有真正取用时才导入对应的重模块。"""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module_name), name)
