"""msswift 后端的 **CPT（继续预训练）** 训练器入口与工厂。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: ms-swift 未安装时，统一的可操作提示（单一真相源，禁止在别处再写一份）。
MS_SWIFT_CPT_PREREQUISITE = (
    "backend='msswift' CPT (continued pre-training) requires the ms-swift package "
    "(pip install graspo[msswift]). CPT has no native implementation "
    "(CPT · native is unsupported; docs/capability-matrix.data.json has no such tier)."
)


def ms_cpt_available() -> bool:
    """ms-swift 的预训练入口是否可用（判据 = ms-swift 是否可导入）。

    与 ``sft_trainer.ms_sft_available`` 同口径：这是**诊断用**查询，不是工厂的闸门
    ——工厂照常返回可调用对象，真正的失败发生在执行时（失败信息精确可操作），
    而不是在注册表解析阶段抛异常导致调用方看不到分派结果。
    """
    try:
        import swift  # noqa: F401
    except ImportError:
        return False
    return True


def _require_ms_swift() -> Any:
    """
    解析 ms-swift 的预训练入口。
    Raises:
    RuntimeError: ms-swift 未安装 —— 附可操作指引（不是静默降级）。
    """
    try:
        from swift.pipelines import pretrain_main
    except ImportError as exc:
        raise RuntimeError(MS_SWIFT_CPT_PREREQUISITE) from exc
    return pretrain_main


class MsSwiftCptTrainer:
    """
    msswift 后端的 CPT 训练器入口（延迟解析 ms-swift，避免分派期重量级导入）。
    **接口契约**（与 native SFT / msswift SFT+RL+OPD 一致，依赖）::
    trainer = factory(config, selection)   # 本类实例，构造不导入 torch/ms-swift
    trainer.train(smoke=bool)              # 执行；未接入时给出精确可操作错误
    """

    def __init__(self, config: Any, selection: Any = None) -> None:
        self.config = config
        self.selection = selection

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return (
            f"<MsSwiftCptTrainer config.train_method={getattr(self.config, 'train_method', '?')!r}>"
        )

    def train(self, *, smoke: bool = False) -> None:
        """运行 ms-swift 预训练（Python API，进程内）。

        Args:
            smoke: 冒烟边界（跑 1 个 optimizer step 即停），与其它通道语义一致。

        Raises:
            RuntimeError: ms-swift 未安装 —— 消息给出安装方式与"CPT 无 native 替代"。
        """
        pretrain_main = _require_ms_swift()

        from graspo.flow.backend.msswift._chunked_loss import chunked_causal_lm_loss
        from graspo.flow.backend.msswift._config_mapping import (
            graspo_to_ms_swift_argv,
            native_only_field_notes,
            native_only_fields,
            validate_combinations,
        )
        from graspo.flow.backend.msswift._rope_compat import rope_parameters_compatible
        from graspo.flow.backend.msswift.dataset import prepare_ms_swift_dataset
        from graspo.flow.backend.msswift.resume import validate_resume_checkpoint

        validate_combinations(self.config)
        # 续训 fail-closed 守卫（路径／组合不成立 ⇒ 启动前报错，⛔ 不退回从头训练）。
        validate_resume_checkpoint(self.config)
        notes = native_only_field_notes()
        for field in native_only_fields(self.config):
            logger.warning(
                "graspo: %s is not mapped by the msswift backend — %s", field, notes[field]
            )

        output_dir = Path(str(self.config.training.output_dir))
        work_dir = output_dir / "msswift"
        dataset_path = prepare_ms_swift_dataset(self.config, stage="cpt", work_dir=work_dir)

        extra_argv: list[str] = []
        if smoke:
            # 冒烟要拿到 optimizer step 与 checkpoint 两样产物证据，因此显式规定
            # "只跑 1 步、每步保存一次"——这是运行边界参数，不改训练语义。
            extra_argv = [
                "--max_steps",
                "1",
                "--save_strategy",
                "steps",
                "--save_steps",
                "1",
                "--save_total_limit",
                "1",
                "--logging_steps",
                "1",
            ]
        # ★ 探针接线（2026-09-23 补齐）：SFT / GRPO / OPD 三条通道**早已**在此处
        #   `extra_argv += probe_active_extra_argv()`，**唯独 CPT 通道漏了**——实测后果：
        #   在 CPT 档（如 T001）开探针时，`--callbacks` 与 `--logging_steps 1` **都不会注入**
        #   ⇒ 探针不注册（无 `rank_metrics` 旁路）、逐步日志密度仍是默认每 5 步
        #   （冒烟裸读数：23 行、步标记 `1,5,10,15,…`、`stdout` 里
        #   `logging_steps=5`）⇒ A7 仍取不到"覆盖每一步"的证据。
        #   这里与**同一接线点、同一守卫**
        #   （单一真相源：判据只有 `first_step_probe` 一处）。
        from graspo.flow.backend.msswift.first_step_probe import probe_active_extra_argv

        probe_argv = probe_active_extra_argv()
        # 只在没有同名参数时追加，避免与冒烟参数冲突（边界校验）。
        if "--callbacks" not in extra_argv:
            extra_argv += probe_argv
        argv = graspo_to_ms_swift_argv(
            self.config,
            stage="cpt",
            dataset_path=dataset_path,
            output_dir=str(output_dir),
            extra_argv=extra_argv,
        )
        logger.info("graspo msswift CPT argv: %s", " ".join(argv))
        # RoPE 键名适配（E2b 实测缺陷 1）与 SFT 通道同一处理：在 ms-swift 的模型加载
        # 边界上作用域内完成，不改 ms-swift 源码。未配置 rope_scaling 时不装补丁。
        #
        # ★ 长序列 loss：CPT 档 `loss_scale: all` ⇒ 每个位置都有标签 ⇒
        #   `use_logits_to_keep` 是空操作（裁不动），而 `ForCausalLMLoss` 要同时驻留
        #   两张 `pdb × L × vocab × 4B` 的 float32（9B 档 31.1 GiB × 2）⇒ 第一步就 OOM
        #   （33 上 M031：78.96 GiB 已用、还差 27.63 GiB）。分块 CE 在作用域内换
        #   `LOSS_MAPPING` 表项，数值与上游等价——为什么是它、为什么等价，见
        #   `_chunked_loss` 模块 docstring。
        with (
            rope_parameters_compatible(self.config.msswift.rope_scaling),
            chunked_causal_lm_loss(),
        ):
            pretrain_main(argv)


def create_msswift_cpt_trainer(config: Any, selection: Any = None) -> MsSwiftCptTrainer:
    """``graspo.cpt_backends`` 注册表中 ``msswift`` 项的工厂。

    Returns:
        ``MsSwiftCptTrainer``；构造不触发 ms-swift / torch 导入。
    """
    return MsSwiftCptTrainer(config, selection)
