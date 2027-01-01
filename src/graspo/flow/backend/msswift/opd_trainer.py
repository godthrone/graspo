"""msswift 后端的 **OPD（on-policy 蒸馏）** 训练器入口与工厂。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: ms-swift 未安装时，统一的可操作提示（单一真相源，禁止在别处再写一份）。
MS_SWIFT_OPD_PREREQUISITE = (
    "backend='msswift' OPD (on-policy distillation, GKD) requires the ms-swift package "
    "(pip install graspo[msswift]). OPD has no native implementation "
    "(OPD · native is unsupported; docs/capability-matrix.data.json has no such tier)."
)


def ms_opd_available() -> bool:
    """ms-swift 的 RLHF/GKD 入口是否可用（判据 = ms-swift 是否可导入）。

    与 ``sft_trainer.ms_sft_available`` 同口径：**诊断用**查询，不是工厂的闸门。
    """
    try:
        import swift  # noqa: F401
    except ImportError:
        return False
    return True


def _require_ms_swift() -> Any:
    """
    解析 ms-swift 的 RLHF 入口。
    Raises:
    RuntimeError: ms-swift 未安装 —— 附可操作指引（不是静默降级）。
    """
    try:
        from swift.pipelines import rlhf_main
    except ImportError as exc:
        raise RuntimeError(MS_SWIFT_OPD_PREREQUISITE) from exc
    return rlhf_main


class MsSwiftOpdTrainer:
    """
    msswift 后端的 OPD(GKD) 训练器入口（延迟解析 ms-swift，避免分派期重量级导入）。
    **接口契约**（与其它四条通道一致，依赖）::
    trainer = factory(config, selection)   # 本类实例，构造不导入 torch/ms-swift
    trainer.train(smoke=bool)              # 执行；未接入时给出精确可操作错误
    """

    def __init__(self, config: Any, selection: Any = None) -> None:
        self.config = config
        self.selection = selection

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return (
            f"<MsSwiftOpdTrainer config.train_method={getattr(self.config, 'train_method', '?')!r}>"
        )

    def train(self, *, smoke: bool = False) -> None:
        """运行 ms-swift GKD 训练（Python API，进程内）。

        Args:
            smoke: 冒烟边界（跑 1 个 optimizer step 即停），与其它通道语义一致。

        Raises:
            RuntimeError: ms-swift 未安装 —— 消息给出安装方式与"OPD 无 native 替代"。
        """
        rlhf_main = _require_ms_swift()

        from graspo.flow.backend.msswift._config_mapping import (
            graspo_to_ms_swift_argv,
            native_only_field_notes,
            native_only_fields,
            validate_combinations,
        )
        from graspo.flow.backend.msswift._rollout_no_grad import rollout_no_grad
        from graspo.flow.backend.msswift._rollout_seed import rollout_seeding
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
        dataset_path = prepare_ms_swift_dataset(self.config, stage="opd", work_dir=work_dir)

        extra_argv: list[str] = []
        if smoke:
            # 与 RL 通道同一约定：冒烟 = 1 个优化轮次 + 每步保存，拿到两样产物证据。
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
        # 每 rank 首步探针（只读旁路；默认关 ⇒ 不注册回调、不追加任何参数）。
        # 与 SFT / GRPO 通道**同一个接线点**（`first_step_probe.probe_active_extra_argv`，
        # ）：探针实现与字段复用，本通道不另造一份（对扩展开放）。
        from graspo.flow.backend.msswift.first_step_probe import probe_active_extra_argv

        extra_argv += probe_active_extra_argv()
        argv = graspo_to_ms_swift_argv(
            self.config,
            stage="opd",
            dataset_path=dataset_path,
            output_dir=str(output_dir),
            extra_argv=extra_argv,
        )
        logger.info("graspo msswift OPD(GKD) argv: %s", " ".join(argv))
        # **不注册 graspo 奖励、不传 `--reward_funcs`**：GKD 的监督信号来自教师
        # 现场 logits（Path A），奖励函数在这条路径上没有消费者。传一个没人消费的
        # 奖励等于制造"看起来生效、实际被忽略"的假配置。
        #
        # **rollout 播种**（可复现性措施，不改变算法语义）：本通道 on-policy 的学生
        # 现场采样在 ``use_vllm=false`` 下走 ``TransformersEngine``，它从**全局
        # torch RNG** 取随机数且不接 ``RequestConfig.seed``；ms-swift 只在 trainer
        # ``__init__`` 播一次种，rollout 前不重播 ⇒ 同 config
        # 同 seed 的两跑首步监督信号可以不同（T046 的 A4 就是被这个打掉的）。
        # 这里在**每次 rollout 生成之前**把全局 RNG 钉到一个**由
        # ``(training.seed, rank, 调用序号)`` 唯一确定**的派生值——只钉随机性起点，
        # 不动温度/top_p/top_k/lmbda/采样分布，也不强制 greedy。
        # 注意**不是**钉到 ``training.seed`` 的字面值：那会让各 rank 播同一个值、
        # 相邻两次调用复用同一条流（真机事故，文件头）。
        # ``rollout_seeding`` 是**唯一的播种接线入口**：本通道不再自己拼
        # "装包装 + 退出校验"的组合逻辑，GRPO 通道（``trainer.run_graspo_rlhf``）
        # 用的是同一个入口 —— 播种口径只有一份实现。
        # ``rollout_no_grad``：同一条 rollout 边界上的**上下文修正**（不是语义修正）。
        # 真因（D46 探针 2026-10-29，真实 OPD 全链路逐字读数）：训练 forward 里 conv3d
        # 的 ``weight.is_inference=True``（``input.is_inference=False``）—— 视觉塔
        # **参数对象**在 rollout 的 ``inference_mode`` 里被 FSDP2 的 all-gather 物化成
        # inference 张量并被缓存，反向保存 weight 时抛 ``Inference tensors cannot be
        # saved for backward``（全参档 M039/M040 起跑即崩、LoRA 档不崩）。
        # 只把该执行体的上下文从 ``inference_mode`` 换成 ``no_grad``：不改张量、
        # 不改 requires_grad、不碰生成参数/温度/种子。
        with (
            rope_parameters_compatible(self.config.msswift.rope_scaling),
            rollout_seeding(self.config),
            rollout_no_grad(self.config),
        ):
            rlhf_main(argv)


def create_msswift_opd_trainer(config: Any, selection: Any = None) -> MsSwiftOpdTrainer:
    """``graspo.opd_backends`` 注册表中 ``msswift`` 项的工厂。

    Returns:
        ``MsSwiftOpdTrainer``；构造不触发 ms-swift / torch 导入。
    """
    return MsSwiftOpdTrainer(config, selection)
