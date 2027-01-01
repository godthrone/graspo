"""msswift 后端的「从 checkpoint 续训」启动前守卫（**fail-closed，绝不静默重跑**）。"""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: 「可续训 checkpoint」的判据文件（**单一真相源**，本模块与测试都引用它）。
#: transformers 的 ``Trainer`` 靠它恢复 ``global_step`` / epoch / 优化器步数：
#: 没有它就只能从第 1 步重跑。
TRAINER_STATE_FILE = "trainer_state.json"


def validate_resume_checkpoint(config: Any) -> str | None:
    """
    续训请求的**启动前** fail-closed 校验；未请求续训时什么都不做。
    Args:
    config: ``GraspoConfig`` 实例（只读 ``training`` / ``lora`` 两段）。
    Returns:
    校验通过的 checkpoint 目录字符串（``None`` = 配置里没有续训请求）。
    Raises:
    ValueError: 与 ``lora.adapter_path``（native 同一条规则）或
    ``training.overwrite_output_dir: true`` 同时给。
    FileNotFoundError: 路径不存在。
    NotADirectoryError: 路径存在但不是目录。
    RuntimeError: 目录里没有（不可续训）。
    Note:
    每一条报错都**点名该改哪个键**并显式声明"不会退回从头训练"——静默降级正是
    这条 bug 的原始形态（边界校验即防呆 /透明退路）。
    """
    checkpoint = config.training.resume_from_checkpoint
    if not checkpoint:
        return None
    path = Path(checkpoint)

    # ── 配置层非法组合（无需 IO，先判：报错最便宜、信息最直接）──────────────
    if config.lora.adapter_path:
        # 与 native 侧逐字同一条规则::validate_native_runtime_config）。
        raise ValueError(
            "training.resume_from_checkpoint and lora.adapter_path cannot both be set "
            f"(msswift backend): resume_from_checkpoint={path} "
            f"lora.adapter_path={config.lora.adapter_path}. Resuming restores the full "
            "trainer state (weights + optimizer + LR scheduler + RNG), while "
            "lora.adapter_path is only a LoRA warm-start — pick one."
        )
    if config.training.overwrite_output_dir:
        raise ValueError(
            "training.resume_from_checkpoint cannot be combined with "
            "training.overwrite_output_dir: true (msswift backend): "
            f"resume_from_checkpoint={path}. overwrite_output_dir means 'wipe the output "
            "directory first', which destroys the very directory being resumed from "
            "(or its parent). Set training.overwrite_output_dir: false when resuming."
        )

    # ── 文件系统层（不成立的路径一律启动前报错，⛔ 不退回从头训练）────────────
    if not path.exists():
        raise FileNotFoundError(
            "training.resume_from_checkpoint does not exist (msswift backend): "
            f"{path}. Refusing to start — silently ignoring it would train from step 1 "
            "again (that is exactly the bug this check exists for)."
        )
    if not path.is_dir():
        raise NotADirectoryError(
            "training.resume_from_checkpoint is not a directory (msswift backend): "
            f"{path}. A resumable checkpoint is a directory produced by a previous run "
            "(checkpoint-<step>)."
        )
    if not (path / TRAINER_STATE_FILE).is_file():
        raise RuntimeError(
            "msswift checkpoint is missing "
            f"{TRAINER_STATE_FILE} (msswift backend): {path}. Refusing to start — "
            "transformers restores global_step / optimizer steps from that file, so "
            "without it the run would silently restart from step 1. Point "
            "training.resume_from_checkpoint at a real checkpoint-<step> directory "
            "(saved with save_only_model: false)."
        )
    return str(path)
