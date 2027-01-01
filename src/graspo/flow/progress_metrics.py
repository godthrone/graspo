"""训练进度指标的键名与模式语义（**纯逻辑**：无 torch、无 graspo 依赖）。"""

#: 指标的**定义**标识（不是数值），供消费者判断 ``nonzero_grad_count`` 的语义。
LORA_NORM_METRIC = "lora_parameter_l2_norm"
TRAINABLE_NORM_METRIC = "trainable_parameter_l2_norm"
NONZERO_LORA_GRAD_METRIC = "nonzero_lora_grads"
GRAD_POPULATED_METRIC = "grad_populated_trainable_params"


def training_norm_event(tuner_type: str, *, before: float, after: float) -> dict[str, object]:
    """
    step 前后的权重 L2 范数指标（模式感知，单一真相源）。
    Args:
    tuner_type: ``"lora"`` 或 ``"full"``（``GraspoConfig.effective_tuner_type``）。
    before: step **前**的权重范数（由 model.training_progress_norm 给出）。
    after: step **后**的同一范数。
    Returns:
    事件片段。lora 模式键名与数值语义**逐字不变**；full 模式额外给出
    ``trainable_norm_*`` 与 ``norm_metric``，并把 ``lora_norm_*`` 置 ``None``。
    """
    if tuner_type == "full":
        return {
            "tuner_type": "full",
            "norm_metric": TRAINABLE_NORM_METRIC,
            # 全参下没有 lora 参数：不是"数值为 0"，而是"该指标不适用"（None 语义）。
            "lora_norm_before": None,
            "lora_norm_after": None,
            "lora_norm_delta": None,
            "trainable_norm_before": before,
            "trainable_norm_after": after,
            "trainable_norm_delta": after - before,
        }
    return {
        "tuner_type": "lora",
        "norm_metric": LORA_NORM_METRIC,
        "lora_norm_before": before,
        "lora_norm_after": after,
        "lora_norm_delta": after - before,
    }


def grad_count_event(tuner_type: str, *, count: int) -> dict[str, object]:
    """
    梯度计数指标（模式感知）。
    ``nonzero_grad_count`` 的键名保持不变（消费者无需改），但其**定义**随模式不同：
    用 ``grad_count_metric`` 显式声明，避免跨档比较时把两种语义当成同一个量
    （单一真相源 /显式即防呆）。
    """
    return {
        "nonzero_grad_count": int(count),
        "grad_count_metric": (
            GRAD_POPULATED_METRIC if tuner_type == "full" else NONZERO_LORA_GRAD_METRIC
        ),
    }
