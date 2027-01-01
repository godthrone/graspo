"""ms-swift 扩展点注册入口（``--external_plugins`` / 进程内显式调用共用）。"""


def register() -> None:
    """把 graspo 的 GRPO 训练器注册进 ms-swift 的 ``TrainerFactory``（幂等）。

    Raises:
        RuntimeError: ms-swift 未安装。
    """
    try:
        from swift.trainers import TrainerFactory
    except ImportError as exc:
        raise RuntimeError(
            "ms-swift is required to register the graspo GRPO trainer "
            "(pip install graspo[msswift]); native backend is unaffected."
        ) from exc

    # 点分路径（ms-swift 的 get_cls 用 rsplit('.', 1) 切分模块与类名）
    TrainerFactory.TRAINER_MAPPING["grpo"] = "graspo.flow.backend.msswift.trainer.GraspoMsSwiftGRPOTrainer"


if __name__ == "__main__":  # pragma: no cover - 供 --external_plugins 直接加载
    register()
