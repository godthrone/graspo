"""配置模型定义：GraspoConfig 及所有子配置段的 pydantic 模型，加载即校验。"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: 训练参数化模式：``lora`` = 只训 LoRA 适配器；``full`` = 全参（全量）微调。
#: 与 ms-swift 的 ``--tuner_type`` **同轴**（上游合法取值为
#: ``lora|full|lora_llm``，graspo 只支持前两个）。native 与 msswift 两个后端
#: 共用这一个开关——同一语义只有一个字段（宪法 §1.4 单一真相源）。
TunerType = Literal["lora", "full"]

#: 训练方法（算法）枚举 —— **全项目唯一真相源**（宪法 §1.4）。
#: 与能力矩阵 `docs/capability-matrix.data.json` 的「算法」列一一对应：
#: ``graspo`` = GRASPO(RL)、``sft`` = 监督微调、``cpt`` = 继续预训练、
#: ``opd`` = on-policy 蒸馏。新增算法 = 此字面量加一个取值（§1.2 对扩展开放），
#: 具体实现由 ``core/discovery.py`` 的注册表路由解析。
TrainMethod = Literal["graspo", "sft", "cpt", "opd"]

#: ``train_method`` → **支持它的后端**（单一真相源，宪法 §1.4）。
#: 依据 `docs/capability-matrix.data.json`：CPT / OPD 档**只有 ms-swift**（native 侧 `⛔ 不支持`）
#: ⇒ 这里 fail-closed，而不是把它们静默路由到 SFT/RL 训练器（那等于拿着
#: 另一种算法去训练，属宪法 §3.4 的"坏退路"）。
TRAIN_METHOD_BACKENDS: dict[str, tuple[str, ...]] = {
    "graspo": ("native", "msswift"),
    "sft": ("native", "msswift"),
    "cpt": ("msswift",),
    "opd": ("msswift",),
}

#: 上表的**值**并集 = 本项目已知的后端名（用于区分"已知后端但该方法不支持"与
#: "后端名根本不存在"——后者只由 `flow/backend_selection.select_backend` 判，§1.4）。
KNOWN_BACKENDS: frozenset[str] = frozenset(
    name for backends in TRAIN_METHOD_BACKENDS.values() for name in backends
)

#: 会走 **rollout（自回归生成）** 的 ``train_method``（单一真相源，宪法 §1.4）。
#: 事实依据：``TRAIN_METHOD_BACKENDS`` 里 native 侧只有 ``graspo`` 与 ``sft``，
#: 其中 ``sft`` 没有 rollout（监督微调不采样）；``cpt`` / ``opd`` 在 native 侧
#: 本就被拒绝。所以"native 上有 rollout" ⟺ ``train_method == "graspo"``。
#: 消费点：``flow/runtime.validate_native_runtime_config`` 的
#: "未验证的 native PP rollout" 闸门（缺陷 P6）。
ROLLOUT_TRAIN_METHODS: frozenset[str] = frozenset({"graspo"})

#: PP rollout 的 **prefill** 是否只在**末位**上做 ``norm + lm_head``（b1，缺陷 P6）。
#:
#: **这是同一件事的单一真相源**：PP 生成路径按它决定"要物化几个位置的 logits"，
#: 而启动期的显存预算闸门（``flow/runtime._validate_pp_rollout_logits_budget``）
#: 按它估算字节数。两者共用同一个常量，因此**不可能漂移**：把本常量关回 ``False``
#: 的那一刻，估算自动回到 ``data.max_prompt_length`` 量级 ⇒ T035 形状会被启动期拒绝，
#: 而不是跑 15 分钟后 OOM。
#:
#: 为什么是 True（实测根因，2026-09-22）：末 stage 曾对**整条序列**算 logits
#: ⇒ `(64, 2052) × vocab 248320` = 60–93 GiB，80GB 卡物理不可能；而调用方
#: （``generation.py``）本来就只取末位 ⇒ 全序列 logits 是**纯浪费**。
#: 为什么语义不变：``norm``（按最后一维做统计）与 ``lm_head``（逐 token 线性）
#: 都是**逐位置独立**的算子 ⇒ "先取行再算"与"先算再取行"在同样的输入值上
#: **逐位相同**（见 ``tests/flow/backend/native/models/test_lm_head_last_only.py``）。
PP_ROLLOUT_PREFILL_LAST_ONLY: bool = True


def validate_train_method_combination(
    *,
    train_method: str,
    backend: str,
    distill_teacher_model_path: str | None,
    distill_teacher_model_server: str | None = None,
) -> None:
    """``train_method`` × ``backend`` × 教师配置的**非法组合**在配置加载时即拒绝。

    纯逻辑函数（零 IO、零重依赖），因此可在无 torch 的机器上独立单测
    （宪法 §1.3 层次边界）——与 :func:`validate_tuner_type_combination` 同一手法。

    **只拒绝"确定非法"的组合**，不为好看的完整性发明约束（§6.1 简单优先）：

    - ``train_method`` 不在 :data:`TRAIN_METHOD_BACKENDS` 里 ⇒ 拒绝（防呆：拼错的算法名
      不得静默退化成默认算法）。
    - ``backend`` 是**本项目已知的后端之一**、但不在该方法的后端集合里 ⇒ 拒绝。
      非已知后端名（如 ``"thirdparty"``）**不在这里判**——那是
      ``flow/backend_selection.select_backend`` 的职责，避免两处各判一次（§1.4）。
    - ``train_method == "opd"`` 必须有**具体**的教师**来源**：用户 2026-09-18 拍板
      "教师 = ``Qwen3.8-27B``，学生 = ``Qwen3.5-9B``"，不再留"教师待定"。
      来源形态有两种、**二选一**（互斥由 :class:`DistillConfig` 的模型校验器 fail-closed）：

      1. ``distill.teacher_model_path`` —— 训练进程内的本地冻结教师（``--teacher_model``）；
      2. ``distill.teacher_model_server`` —— 外部教师服务地址（``--teacher_model_server``），
         2026-09-30 主席裁定走"路线 B（教师外挂 ``swift deploy`` 服务）"后新增。
         **约束语义未放宽**：仍然必须有具体来源，只是形态扩展为"路径**或**服务 URL"。

    Args:
        train_method: ``GraspoConfig.train_method`` 的原始值。
        backend: ``GraspoConfig.backend`` 的原始值。
        distill_teacher_model_path: ``distill.teacher_model_path``（``None`` = 未提供）。
        distill_teacher_model_server: ``distill.teacher_model_server``（``None`` = 未提供）。

    Raises:
        ValueError: 命中上述任一非法组合。
    """
    supported = TRAIN_METHOD_BACKENDS.get(train_method)
    if supported is None:
        raise ValueError(
            f"train_method must be one of {sorted(TRAIN_METHOD_BACKENDS)}, got {train_method!r}"
        )
    if backend in KNOWN_BACKENDS and backend not in supported:
        # `KNOWN_BACKENDS` = `TRAIN_METHOD_BACKENDS` 的**值**并集（见上面的定义）。
        raise ValueError(
            f"train_method={train_method!r} is not supported on backend={backend!r}; "
            f"supported backends for it: {', '.join(supported)}. "
            "CPT and OPD are ms-swift-only capabilities "
            "(they are unsupported on the native backend)."
        )
    if train_method == "opd":
        # 教师**来源**必须具体；形态二选一（路径 or 服务 URL）。空/纯空白串按序列化边界的
        # "未提供"处理（§2.2 TOML 例外）——与 `DistillConfig` 的互斥校验同一口径（§1.4）。
        teacher_source = (distill_teacher_model_path or "").strip() or (
            distill_teacher_model_server or ""
        ).strip()
        if not teacher_source:
            raise ValueError(
                "train_method='opd' requires a concrete teacher: set "
                "`distill.teacher_model_path` (local frozen teacher; the user-pinned teacher is "
                "Qwen3.8-27B, student is Qwen3.5-9B) or `distill.teacher_model_server` "
                "(external teacher service). An empty value is rejected rather than treated as "
                "'teacher to be decided'."
            )


def resolve_tuner_type(tuner_type: TunerType | None) -> TunerType:
    """把"未指定"归一为默认值：``None`` ⇒ ``"lora"``。

    v0.24 之前的全部配置都没有这个字段，语义等价于 LoRA，因此 None 必须落到
    ``lora``（向后兼容）。**不使用** ``""`` / ``"none"`` 等哨兵值表达"未指定"
    （宪法 §2.2 None 语义），检查一律用 ``is None``。
    """
    if tuner_type is None:
        return "lora"
    return tuner_type


def validate_tuner_type_combination(
    *,
    tuner_type: TunerType | None,
    backend: str,
    lora_adapter_path: str | None,
    native_tp_size: int,
    native_dp_size: int,
) -> None:
    """全参模式的已知非法组合，**启动前** fail-closed 拒绝（宪法 §2.3 边界校验即防呆）。

    只做纯逻辑判断，不 import torch / 不读文件——因此可在无 torch 的机器上单测
    （由 :meth:`GraspoConfig._validate_tuner_type_combination` 调用）。

    两条规则：

    1. ``full`` 与 ``lora.adapter_path`` 互斥。``adapter_path`` 是"往冻结基座上挂
       已训好的 LoRA"，全参模式的语义里没有可挂载的适配器；两者同时出现必然是配置
       写错，必须当场报错而不是静默忽略其中一个。
    2. ``native`` 后端的 ``full`` 目前**只支持 PP 分片**（``tp_size>1`` 或
       ``dp_size>1`` 一律拒绝）。原因是既有梯度同步实现（``flow/backend/native/lora/lora_linear.py``
       的 ``_sync_dp_lora_grads`` / ``_sync_nonsharded_lora_grads``）**只覆盖 LoRA
       参数**：全参下 DP 副本的基座梯度不会 all-reduce（静默训错），TP 各 rank 的
       分片基座梯度同步语义也未经适配。让它们在"没同步"的状态下跑起来比拒绝更危险
       ——宁可 fail-closed。全参的 TP 通道走 ms-swift + DeepSpeed AutoTP
       （``msswift.deepspeed_autotp_size``），不经 native 的 ``tp_size``。
    """
    if resolve_tuner_type(tuner_type) != "full":
        return
    if lora_adapter_path is not None:
        raise ValueError(
            "tuner_type=full cannot be combined with lora.adapter_path: "
            "adapter_path loads a pre-trained LoRA adapter onto a frozen base model, "
            "which is the opposite of full-parameter fine-tuning. "
            "Drop lora.adapter_path (or set tuner_type=lora)."
        )
    if backend == "native" and (int(native_tp_size) > 1 or int(native_dp_size) > 1):
        raise ValueError(
            "native backend tuner_type=full currently supports pipeline parallelism only: "
            f"tp_size={int(native_tp_size)}, dp_size={int(native_dp_size)} are not supported "
            "because the native gradient-sync helpers only cover LoRA parameters "
            "(full-parameter DP/TP gradients would be silently unsynchronized). "
            "Use pp_size>1 for native full-parameter training, or use the msswift backend "
            "with msswift.deepspeed_autotp_size (DeepSpeed AutoTP) for tensor parallelism."
        )


def _native_backend_default(key: str) -> Any:
    """取 native 后端的默认值（★ X4：``core/`` 不得硬编码 ``flow/`` 的路径）。

    权威值只住一处 —— ``flow/backend/native/config.py``；core 通过注册表机制
    ``core.discovery`` 取值（生产 = entry_points，开发 = flow 侧注册的回退表）。
    这样 ``core`` 既不 import ``flow``、也不认识任何 ``graspo.flow.*`` 路径。

    Raises:
        RuntimeError: 注册表不可用（flow 侧未加载且无可加载的回退）。
    """
    from graspo.core.discovery import _discover  # noqa: PLC0415

    loaders = _discover("graspo.native_defaults")
    if not loaders:
        raise RuntimeError(
            "native backend defaults are not registered: import graspo.flow "
            "(or ensure the graspo.native_defaults entry point is installed)"
        )
    for loader in loaders.values():
        provider = loader()
        # entry_point 指向的是 `native_defaults` 函数本身 ⇒ loader() 返回的是函数。
        if callable(provider):
            provider = provider()
        return provider[key]
    raise RuntimeError("graspo.native_defaults provider returned nothing")


def validate_native_offload_combination(
    *,
    offload_optimizer_state: bool,
    backend: str,
    native_adapter: str,
) -> None:
    """native 优化器态 offload 的已知非法组合，**启动前** fail-closed 拒绝（§2.3）。

    只做纯逻辑判断，不 import torch / 不读文件——因此可在无 torch 的机器上单测
    （由 :meth:`GraspoConfig._validate_native_offload_combination` 调用）。

    **只看显式开启**：``offload_optimizer_state`` 为假时直接返回 ⇒ 既有配置
    （全部不含该键）行为逐位不变。

    两条规则，都是"假配置"而不是"难用"：

    1. 与 ``backend != "native"`` 互斥。开关在 ``native.*`` 命名空间下，
       只有 native 后端消费它；跑 msswift 时打开它不会有任何作用。按 §7.2
       "声明了却无人消费的字段是假配置"，宁可当场报错，也不要让用户以为
       省了显存、实际跑到一半才 OOM。
    2. 与 ``native.adapter`` 指向非 qwen35_36 适配器互斥。offload 的接线落在
       qwen35_36 的 mixin 上；该前缀是**native 后端的事实**，权威值住
       ``flow/backend/native/config.py``，经注册表注入（X4：core 不硬编码 flow 路径）。
    """
    if not offload_optimizer_state:
        return
    if backend != "native":
        raise ValueError(
            "native.offload_optimizer_state=true cannot be combined with "
            f"backend={backend!r}: the native optimizer-state offload is only wired "
            "into the native backend, so enabling it while running msswift would "
            "silently do nothing (a declared-but-unconsumed field is a fake config, "
            "§7.2). Set native.offload_optimizer_state=false, or use "
            "msswift.deepspeed=zero2_offload (the msswift-side equivalent)."
        )
    offload_adapter_module = str(_native_backend_default("offload_adapter_module"))
    if not str(native_adapter).startswith(offload_adapter_module):
        raise ValueError(
            "native.offload_optimizer_state=true cannot be combined with "
            f"native.adapter={native_adapter!r}: the offload is only wired into the "
            f"{offload_adapter_module} adapters "
            "(Qwen3.5/3.6 mixin _build_optimizer). Enabling it for another model "
            "family would silently keep the optimizer state on the GPU."
        )


#: 会消费「题目构成比例」旋钮（``data.sample_repeat_counts``）的
#: ``(backend, train_method)`` 组合 —— **单一真相源**（宪法 §1.4）。
#: 两个后端各有一个消费点，且都只服务 RL（``graspo``）：
#:
#: - ``native``：``flow/backend/native/trainer/trainer.py`` 的题表构建；
#: - ``msswift``：``flow/backend/msswift/dataset.py`` 的 RLHF 数据集行（题目行复制）。
#:
#: 为什么 msswift 也必须算进来（2026-12-22 追加）：在跑的 12-17/12-21 那批 801 步臂
#: （``samples/configs/matrix68/M016.yaml``、33 上 ``p5-s42.yaml``）都是
#: ``backend: msswift`` —— 只在 native 生效的旋钮对它们零作用。
#: SFT / CPT / OPD 的训练表本期不接 ⇒ 那几种组合下配置会被静默忽略，加载期就拒绝。
SAMPLE_REPEAT_COUNTS_CONSUMERS: frozenset[tuple[str, str]] = frozenset(
    {("native", "graspo"), ("msswift", "graspo")}
)

#: 「每题梯度单位范数」（``training.per_prompt_unit_norm``）的**唯一**消费点：
#: ``msswift`` 的 RL（``flow/backend/msswift/trainer.py`` 的 ``_compute_loss_and_metrics``）。
#:
#: 为什么只有这一个（2026-12-23）：这个标量要取**当前策略在答案位置的整词表 π**，而
#: π 只有 msswift 的 loss 里那一次模型前向能拿到（native 路径不在这条链上）。
#: 别的组合放过去，开关会被**静默忽略**（开着却一字不改，是最坏的那种失效）⇒ 加载期拒绝。
PER_PROMPT_UNIT_NORM_CONSUMERS: frozenset[tuple[str, str]] = frozenset({("msswift", "graspo")})


def validate_per_prompt_unit_norm_combination(
    *,
    enabled: bool,
    backend: str,
    train_method: str,
) -> None:
    """旋钮 × 后端 × 方法的已知非法组合，**加载时** fail-closed 拒绝（§2.3）。

    纯逻辑（零 IO、零重依赖），由
    :meth:`GraspoConfig._validate_per_prompt_unit_norm_combination` 调用，因此可在无 torch
    的机器上单测。**只看显式配置**：默认 ``False`` 直接返回 ⇒ 既有配置行为逐位不变。
    """
    if not enabled:
        return
    if (backend, train_method) in PER_PROMPT_UNIT_NORM_CONSUMERS:
        return
    consumers = " / ".join(f"{b} + {m}" for b, m in sorted(PER_PROMPT_UNIT_NORM_CONSUMERS))
    raise ValueError(
        "training.per_prompt_unit_norm is only consumed by the "
        f"{consumers} trainer, but this config asks for backend={backend!r} with "
        f"train_method={train_method!r} ⇒ the knob would silently do nothing. "
        "Use backend: msswift with train_method: graspo, or drop the field "
        "(the default false leaves every loss exactly as before)."
    )


def validate_sample_repeat_counts(value: Any) -> dict[str, int]:
    """``data.sample_repeat_counts`` 的取值契约：**题目 id → 非负整数**。

    纯逻辑（零 IO、零重依赖），因此可在无 torch 的机器上单测。

    为什么不像其它整数字段那样交给 pydantic 的宽松转换（§7.2 防呆）：
    ``2.5`` 会被静默取整成 ``2``、``"2"`` 会被静默接受、``true`` 会被当成 ``1`` ——
    而"这道题进 2 次还是 3 次"正是这个字段的**全部语义**，静默凑数等于悄悄改配比。
    所以这里只认**货真价实的非负整数**，其余一律拒绝并说清收到了什么。

    ``0`` 是语义值（该题**不进题表**），不是"未提供" ⇒ 原样保留。
    ``None`` = 未提供（YAML 里写了键但留空 ⇒ ``null``）⇒ 空映射，与不写同义。
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(
            "data.sample_repeat_counts: expected a mapping of sample id -> non-negative "
            f"integer, got {type(value).__name__} ({value!r})"
        )
    counts: dict[str, int] = {}
    for sample_id, count in value.items():
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(
                "data.sample_repeat_counts: keys must be non-empty sample id strings "
                f"(the training JSONL record's 'id' field), got {sample_id!r}"
            )
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError(
                f"data.sample_repeat_counts[{sample_id!r}]: expected a non-negative "
                f"integer, got {type(count).__name__} ({count!r})"
            )
        if count < 0:
            raise ValueError(
                f"data.sample_repeat_counts[{sample_id!r}]: expected a non-negative "
                f"integer (0 = keep the sample out of the epoch table), got {count}"
            )
        counts[sample_id] = count
    return counts


def validate_sample_repeat_counts_combination(
    *,
    repeat_counts: dict[str, int],
    backend: str,
    train_method: str,
) -> None:
    """旋钮 × 后端 × 方法的已知非法组合，**加载时** fail-closed 拒绝（§2.3）。

    纯逻辑（零 IO、零重依赖），由 :meth:`GraspoConfig._validate_sample_repeat_counts_combination`
    调用，因此可在无 torch 的机器上单测。

    **只看显式配置**：空映射（= 缺省）直接返回 ⇒ 既有配置行为逐位不变。

    规则只有一条：旋钮今天只有一个消费点（:data:`SAMPLE_REPEAT_COUNTS_CONSUMERS`）。
    别的组合放过去，配置会被静默忽略 —— 用户以为调了配比，其实题表一字未改
    （声明了却无人消费的字段是假配置，§7.2）。
    """
    if not repeat_counts:
        return
    if (backend, train_method) in SAMPLE_REPEAT_COUNTS_CONSUMERS:
        return
    consumers = " / ".join(f"{b} + {m}" for b, m in sorted(SAMPLE_REPEAT_COUNTS_CONSUMERS))
    raise ValueError(
        "data.sample_repeat_counts is only consumed by the "
        f"{consumers} trainer, but this config asks for backend={backend!r} with "
        f"train_method={train_method!r} ⇒ the knob would silently do nothing. "
        "Use train_method: graspo (both backends consume it), or drop the field "
        "(an empty mapping means every sample enters the epoch table once)."
    )


class RewardConfig(BaseModel):
    """奖励评分配置，所有字段在加载时校验，拒绝未知字段。"""

    model_config = ConfigDict(extra="forbid")

    kind: str = "graspo"
    check_think: bool = False
    check_json_markdown: bool = True
    check_list_order: bool = False
    marker_reward_weight: float = 10.0
    content_reward_weight: float = 100.0
    anti_useless_str_reward_weight: float = 1.0
    anti_useless_str_half_reward_len: int = 100
    numeric_tolerance: float = 0.2

    @model_validator(mode="after")
    def _validate_reward_kind(self) -> RewardConfig:
        """经注册表机制（``core.discovery``）校验 kind 是否已注册。

        ★ 边界（宪法 §1.3/§1.4）：这里**不得**直接 ``from graspo.ripple... import``
        ——那会形成 ``core → ripple`` 反向依赖。注册表是唯一的实现发现机制，
        生产走 entry_points、开发走 fallback 表；新增 reward = 注册表加一行。
        """
        from graspo.core.discovery import _discover  # noqa: PLC0415

        registry = _discover("graspo.rewards")
        if self.kind not in registry:
            raise ValueError(f"Unknown reward kind {self.kind!r}; available: {sorted(registry)}")
        return self


class LoRAConfig(BaseModel):
    """LoRA 微调配置。

    **目标写法（两个后端统一）**：``target_modules`` 是**一条真实 HF 模块名正则**
    （``graspo.core.lora.LORA_TARGET_MODULES_REGEX`` 是仓内默认那条），native 与
    ms-swift 都按这同一条表达式确定更新哪些权重（ms-swift 走官方
    ``--target_regex``）。**不认识的形式在加载期即拒绝**（fail-closed）：
    旧的 ``[language_all_linear, vision_common]`` 这类 preset 名列表、以及不含任何
    正则元字符的裸名字（旧 preset 名 / 漏写锚点的单模块名）都会报错——⛔ 不留别名、
    不做隐式兼容（校验收在 :func:`_validate_lora_target_modules`）。
    """

    model_config = ConfigDict(extra="forbid")

    r: int = 16
    alpha: int = 32
    dropout: float = 0.1
    adapter_path: str | None = None
    #: ⚠ **遗留字段**（不再选择 LoRA 目标）：本轮起目标只由 ``target_modules`` 决定；
    #: 该键保留**仅为让既有（已冻结、本轮不动）的配置文件继续可加载**
    #: （``samples/configs/matrix54{,-v2}/*.yaml`` 写的是 ``target_preset: vision_common``；
    #: 删键会让它们 ``extra="forbid"`` 直接加载失败，而那些文件本轮不许改）。
    #: 消费侧不再读它——不写 ``target_modules`` 就 fail-closed 报错，⛔ 不回退到它。
    target_preset: str = "language_safe"
    target_modules: str | None = None
    bias: str = "none"
    task_type: str = "CAUSAL_LM"

    @field_validator("target_modules", mode="before")
    @classmethod
    def _validate_lora_target_modules(cls, value: Any) -> Any:
        """加载即校验目标写法（§2.1 契约即防呆）：只接受一条"形如正则"的 HF 模块名串。

        判据与消费侧**同源**（``core/lora.py::compile_lora_target_regex``，§1.4）——
        这里不另写一套"配置层觉得像、解析层不认"的规则。
        """
        if value is None:
            return None
        from graspo.core.lora import (
            compile_lora_target_regex,  # noqa: PLC0415 避免 core 包内循环导入
        )

        compile_lora_target_regex(value)  # 非法 ⇒ ValueError（pydantic 转成校验错误）
        return value


class ModelConfig(BaseModel):
    """模型加载配置。"""

    model_config = ConfigDict(extra="forbid")

    model_path: str = ""
    trust_remote_code: bool = True
    torch_dtype: str = "bfloat16"
    attn_implementation: str | None = None
    gradient_checkpointing: bool = True
    chat_template_kwargs: dict[str, Any] = {}


class LRSchedulerConfig(BaseModel):
    """学习率调度器配置。默认 ``type="constant"`` 保持 LR 不变，向后兼容。

    ``decay_steps`` 是纯调度参数：warmup 结束后的衰减跨度（optimizer-step
    粒度），调度在此步数内从 ``learning_rate`` 衰减到
    ``learning_rate × min_lr_ratio``，之后保持最低 LR 不变。训练长度只由
    ``training.max_epochs`` 控制（§7.4 参数单职责——max_steps 已于 v0.23.0
    移除：它曾同时承担提前终止与调度跨度两个角色，单位不一致互相矛盾）。
    """

    model_config = ConfigDict(extra="forbid")

    type: str = "constant"  # "constant" | "cosine" | "linear"
    warmup_steps: int = 0  # 线性 warmup 步数（仅 cosine / linear）
    min_lr_ratio: float = 0.0  # 最终 LR = learning_rate × min_lr_ratio
    decay_steps: int = 0  # warmup 后的衰减跨度（optimizer-step）；type != constant 时必填


class TrainingConfig(BaseModel):
    """训练超参数配置。"""

    model_config = ConfigDict(extra="forbid")

    output_dir: str = ""
    run_name: str = ""
    # 预授权退路（§3.3）：是否允许覆盖已有输出目录。默认 False（安全默认），
    # 用户必须在配置中显式设置为 true 才能覆盖已有训练产出。
    overwrite_output_dir: bool = False
    seed: int = 42
    # 训练长度唯一控制参数（v0.23.0 起：max_steps 已移除，见 LRSchedulerConfig）
    max_epochs: int = 100
    rollout_group_size: int = 8
    # 每次 rollout queue 的 prompt 数（默认 8）。与 micro_batch_size 解耦：
    # 队列决定采样吞吐与 replay 阈值（G × queue），micro_batch_size
    # 决定训练 forward 每批序列数（显存峰值）。OOM 时单独调小后者即可，
    # 不需要牺牲吞吐。
    rollout_queue_batch_size: int = 8
    # 梯度累积：攒几个 micro_batch 后做一次 optimizer step。
    # 有效 batch/GPU = micro_batch_size × gradient_accumulation_micro_batches
    # 全局有效 batch = 有效 batch/GPU × dp_size
    gradient_accumulation_micro_batches: int = 4
    # optimize_iterations_per_step removed — always 1 iteration per step.
    # GRPO with repeated iterations on stale old_log_probs causes catastrophic
    # forgetting of shared tokens (e.g. tool-call formatting).
    rollout_max_retries: int = 5
    learning_rate: float = 5e-6
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    policy_ratio_clip_eps: float = 0.2

    # ★ 每题梯度单位范数（2026-12-23，**默认关 = 与现状逐位一致**）：
    #   开 ⇒ 每题一个标量 ``w_p = 1/|G_RL,p|`` 乘在该题那一组的 loss 行上；``a_t`` 逐 token
    #   不变、逐行 1/n 的分母不变。唯一消费点是 msswift 的 RL
    #   （``PER_PROMPT_UNIT_NORM_CONSUMERS``，别的组合加载期即拒绝）。
    #   口径、代价与"为什么只有它抬得动聚合 cos"见 ``ripple/per_prompt_norm.py``。
    per_prompt_unit_norm: bool = False

    # ★ P6：F-3 诊断插桩开关（默认 True = 与现状逐字一致；关掉只少一行 stdout）
    f3_diag_enabled: bool = True
    max_new_tokens: int = 2048
    temperature: float = 1.0
    top_p: float = 1.0
    # §2.2 空值语义例外（已注明理由）：`-1` 不是"缺省/无效"哨兵，而是本领域
    # 沿用已久的**取值语义**——"每 N 个优化步存一次 ckpt"，`<= 0` 表示不做阶段性
    # 保存（消费点统一写作 `save_steps > 0` 判据，见 flow/backend/native/trainer/optimize.py 与
    # flow/backend/msswift/_config_mapping.py）。该语义是**已公开的用户侧配置契约**：
    # `samples/configs/` 下 20+ 份样例与 tests/e2e 的 54 档生成器都以
    # `save_steps: -1` 表达"关闭阶段性保存"，`config_example.yaml` 亦如此注释。
    # 换成 `None` 会同时改契约与那些样例，属另一个范围更大的变更，故此处按
    # §2.2 的例外条款保留取值并说明理由。
    save_steps: int = -1
    save_checkpoint_every_epoch: bool = True
    save_checkpoint_time_period_minutes: int = 0
    #: ⚠ 名字是历史遗留：它现在只决定组**读数**是 ``trainable_max_correct`` 还是
    #: ``trainable_not_correct``（2026-12-22 转正后组判据退出，它**不**跳过任何组——
    #: 跳不跳由 token 判据 ``has_trainable_tokens`` 定）。
    perfect_skip_reward_threshold: float = 1.0
    #: ⚠ 自 2026-12-22 起**无效果**（保留字段只为配置向后兼容）：它原来让"最好 completion 有
    #: 结构/解析错误"的组被判 retry/invalid，那条组判决已删。
    reject_unparseable_groups: bool = True
    resume_from_checkpoint: str | None = None
    lr_scheduler: LRSchedulerConfig = LRSchedulerConfig()
    # ★ 主席 2026-10-15 裁定：**不按卡数缩放 lr**——「按卡数缩放学习率」这个机制已
    #   **整体删除**（⛔ 不是"保留开关设成 none"、⛔ 不留 deprecation 别名）：
    #   「直接让这个机制消失」。`learning_rate` 就是最终生效值，与 dp_size / tp_size /
    #   pp_size / 卡数无关；取值由「一个方法一个值」的策略层决定
    #   （`tools/matrix/extract_spec.py:LR_POLICY`）。

    @model_validator(mode="after")
    def _validate_output_dir(self) -> TrainingConfig:
        """默认输出目录推导：outputs/<run_name>，run_name 自动生成。"""
        output_dir = str(self.output_dir or "").strip()
        run_name = str(self.run_name or "").strip()
        if not output_dir:
            if not run_name:
                run_name = _generate_run_name()
            self.output_dir = str(Path("outputs") / run_name)
            self.run_name = run_name
        elif not run_name:
            self.run_name = str(Path(output_dir).name)
        return self

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_max_steps(cls, data: Any) -> Any:
        """防呆：max_steps 已于 v0.23.0 移除，给出明确迁移提示而非模糊报错。

        训练长度只由 max_epochs 控制；学习率衰减跨度用 lr_scheduler.decay_steps。
        """
        if isinstance(data, dict) and "max_steps" in data:
            raise ValueError(
                "training.max_steps has been removed (v0.23.0): training length is "
                "controlled by training.max_epochs only; configure the LR decay span "
                "via lr_scheduler.decay_steps (in optimizer steps, warmup-exclusive)"
            )
        return data

    @model_validator(mode="after")
    def _validate_save_checkpoint_time_period(self) -> TrainingConfig:
        if self.save_checkpoint_time_period_minutes < 0:
            raise ValueError(
                f"training.save_checkpoint_time_period_minutes must be >= 0, "
                f"got {self.save_checkpoint_time_period_minutes}"
            )
        return self

    @model_validator(mode="after")
    def _validate_scheduler_decay_steps(self) -> TrainingConfig:
        if self.lr_scheduler.type != "constant" and self.lr_scheduler.decay_steps <= 0:
            raise ValueError(
                f"lr_scheduler.decay_steps must be > 0 when "
                f"lr_scheduler.type={self.lr_scheduler.type!r}, "
                f"got {self.lr_scheduler.decay_steps}"
            )
        return self

    @property
    def replay_buffer_optimize_threshold(self) -> int:
        return int(self.rollout_queue_batch_size) * int(self.rollout_group_size)


class GpuMonitorConfig(BaseModel):
    """``graspo record-gpu-memory`` 的产物参数（§10.1 配置驱动命令）。

    **为什么单独成段**：该命令是**运维监控**工具，产物是显存/利用率采样
    （JSONL + 摘要 JSON），与训练产物无关，塞进 ``training``/``native`` 会让
    "训练配置"这个边界说不清（§1.1）。它也不属于后端设计——不影响
    ``native``/``msswift``/``flow``/``Ripple`` 任何代码路径。

    **为什么这些字段必须在 config 里**（§10.1 推论 1/2 + 判断标准）：
    ``output_dir`` 决定产物**位置**、``tag`` 写进每行记录与摘要的**内容**、
    ``interval_sec`` 与 ``recent_limit`` 决定采样**条数**与摘要里保留多久历史
    ——同一 config 若因 CLI 参数不同而落盘不同，config 与产物的对应关系就断了。
    因此本段**没有**对应的 CLI 选项（CLI 参数与 config 字段零交集，§1.4）。

    **不在这里的字段**：``--gpus``（运行环境参数：只影响在哪张卡采样）、
    ``--duration-sec``（运行边界参数：冒烟/试跑，不产生完整产物）——二者按
    §10.1 三原则留在 CLI。``--idle-only`` / ``--assert-idle`` 只 print 不落盘，
    同样不受 config 约束。
    """

    model_config = ConfigDict(extra="forbid")

    output_dir: str | None = None
    """采样产物的落盘目录（`gpu_memory.jsonl` / `gpu_processes.jsonl` /
    `gpu_memory_summary.json`）。``None`` = 未提供；此时命令 fail-closed 拒绝落盘。"""

    tag: str | None = None
    """写入每行记录与摘要的标签（如档号 `T016`）。``None`` = 未提供（等价空标签）。"""

    interval_sec: float = 1.0
    """采样间隔（秒）。决定产物里的样本条数。"""

    recent_limit: int = 120
    """摘要里保留的最近样本条数。"""

    pid_filter: str | None = None
    """进程名/PID 子串过滤（逗号分隔）；``None`` = 记录全部可见卡进程。"""

    @field_validator("output_dir", "tag", "pid_filter", mode="before")
    @classmethod
    def _empty_string_is_none(cls, value: Any) -> Any:
        """序列化边界：``""`` 是 ``None`` 的表示，加载时立即归一（§2.2 例外）。

        TOML/YAML 没有 null 字面量，基础配置里用 ``""`` 表示"未提供"；必须在
        **加载边界**归一为 ``None``，业务代码里不再出现"空串当空值"的歧义。
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_positive_numbers(self) -> GpuMonitorConfig:
        if self.interval_sec <= 0:
            raise ValueError(f"gpu_monitor.interval_sec must be > 0, got {self.interval_sec}")
        if self.recent_limit < 0:
            raise ValueError(f"gpu_monitor.recent_limit must be >= 0, got {self.recent_limit}")
        return self


class DataConfig(BaseModel):
    """训练数据配置。"""

    model_config = ConfigDict(extra="forbid")

    train_path: str = ""
    max_prompt_length: int = 2048
    #: 「题目构成比例」旋钮（2026-12-22 主席裁定：「做正确的题目，做有效的题目，
    #: 聚焦于不会的题目，不遗忘学会的题目。这些比例调整好了……」）：
    #: **题目 id → 该题每 epoch 进题表的次数**。key = 训练数据 JSONL 记录的 ``id`` 字段。
    #:
    #: 为什么需要它：今天的题是按 1:1 均匀进梯度的（``train()`` 只按 seed+epoch 洗牌，
    #: 不抽样、不加权）；而"会做的题"被全对门控成 0（拿不到正信号 ⇒ 有遗忘风险）、
    #: "不会的题"只有 −1 没有 +1。调这个字段只改**谁进几张卷**，不碰 advantage、
    #: 逐位置门控、loss 分母、组级谓词 —— 那些是有裁决的口径，一处都不动。
    #:
    #: 语义：缺省/空映射 ⇒ 全部 1 次（与不配置**逐位一致**）；``0`` ⇒ 该题不进题表。
    #: 两个消费点（都只在 RL 上）：``flow/backend/native/trainer/trainer.py`` 的题表构建，
    #: 与 ``flow/backend/msswift/dataset.py`` 的 RLHF 数据集行
    #: （组合约束见 :func:`validate_sample_repeat_counts_combination`）。
    sample_repeat_counts: dict[str, int] = Field(default_factory=dict)

    @field_validator("sample_repeat_counts", mode="before")
    @classmethod
    def _validate_sample_repeat_counts(cls, value: Any) -> dict[str, int]:
        """加载即校验取值契约（委托纯函数，见 :func:`validate_sample_repeat_counts`）。"""
        return validate_sample_repeat_counts(value)


class PretrainConfig(BaseModel):
    """CPT（继续预训练）的**算法级**配置 —— **后端中立**（宪法 §1.4 单一真相源）。

    **为什么独立成段而不是塞进 ``msswift`` 段**：CPT 的语义（"在纯文本上做
    next-token 续训、每个 token 都计损、不套对话模板"）是**算法层的**，不是某个
    后端的私有参数。把它放在中立段，后端映射层只从这一处取值——两个后端不会
    各写一份配置（哪怕本期只有 ms-swift 实现了 CPT，见
    :data:`TRAIN_METHOD_BACKENDS`）。

    字段一律 ``X | None = None``（宪法 §2.2）：``None`` = 未提供 ⇒ 用 **CPT 语义
    默认值**（下面逐字段写明），显式值与 ``None`` 语义不同，检查一律用 ``is None``。
    """

    model_config = ConfigDict(extra="forbid")

    #: 损失覆盖范围。CPT 语义 = "每个 token 都算损失" ⇒ ``None`` ⇒ ``"all"``。
    #: （ms-swift 侧等价于 `swift pt` 的 ``--loss_scale all``。）
    loss_scale: str | None = None
    #: 是否套用对话模板。CPT 语义 = "在纯文本上续训" ⇒ ``None`` ⇒ ``False``。
    #: （ms-swift 侧等价于 `swift pt` 的 ``--use_chat_template false``。）
    use_chat_template: bool | None = None


class DistillConfig(BaseModel):
    """OPD（on-policy 蒸馏）的**教师 / 学生**配置 —— **后端中立**（宪法 §1.4）。

    教师是**具体、可配置的来源**，不是"待定"：用户 2026-09-18 拍板
    教师 = ``Qwen3.8-27B``、学生 = ``Qwen3.5-9B``；``train_method: opd`` 时
    :func:`validate_train_method_combination` 强制**至少给出一个教师来源**。

    **教师来源二选一（互斥）** —— 两种形态在语义上是同一个"教师"的两种接入方式，
    因此放在同一个模型里、由 :meth:`_validate_teacher_source_exclusivity` fail-closed：

    1. :attr:`teacher_model_path` —— 训练进程内的**本地冻结教师**（``--teacher_model``）；
    2. :attr:`teacher_model_server` —— **外部教师服务**地址（``--teacher_model_server``），
       2026-09-30 主席裁定走"路线 B（教师外挂 ``swift deploy`` 服务）"后新增。
       两者同时给会被 ms-swift 显式拒绝（``swift/arguments/rlhf_args.py:415-416``，
       Megatron 侧同义）⇒ 在配置边界就拒绝，不流到后端才炸（§2.3）。

    **学生**就是既有的 ``model.model_path``（GraspoConfig 顶层已有字段）——
    不为它再发明第二个字段（同一语义只有一个字段，§1.4）。
    教师 logprob 由教师模型**现场前向**算出（教师是同一训练进程里的独立冻结模型，
    或外部教师服务的 API 返回值），因此**没有**"教师 logprob 数据列"这种契约，
    见本包 report §④ 的缺口登记。

    字段名与 ms-swift ``TeacherModelArguments`` / GKD 超参名**逐字对应**：这样
    "配置字段 → 后端参数"的映射不需要猜名字（宪法 §2.2 显式即防呆）。
    """

    model_config = ConfigDict(extra="forbid")

    #: 教师模型路径（`--teacher_model`）。``None`` = 未走本地教师（须给服务地址，见上）。
    teacher_model_path: str | None = None
    #: 外部教师服务地址（`--teacher_model_server`）：单 URL（如 ``http://127.0.0.1:16889``）
    #: 或 ms-swift 的多教师 JSON 列表（``[{"url": …, "tags": […]}]``）。
    #: ``None`` = 未启用外部教师服务（教师走 :attr:`teacher_model_path`）。
    teacher_model_server: str | None = None
    #: 教师 LoRA 适配器路径列表（`--teacher_adapters`）。``None`` = 未提供（不透传）。
    teacher_adapters: list[str] | None = None
    #: 教师模型的 DeepSpeed 配置（`--teacher_deepspeed`）。``None`` = 继承学生侧。
    teacher_deepspeed: str | None = None
    #: 教师前向之外把教师权重换出到 CPU（`--offload_teacher_model`）。
    #: ``None`` = 未提供（交后端默认值 = 不换出），与显式 ``false`` 语义不同。
    offload_teacher_model: bool | None = None
    #: GKD 的 top-k logits 粒度（`--gkd_logits_topk`）。``None`` = 全词表。
    #: ⚠ 走 :attr:`teacher_model_server`（外部服务）时**上游强制要求非 None**
    #: （API 只回 top-k logprobs；`swift/arguments/rlhf_args.py:762-765`）。
    gkd_logits_topk: int | None = None
    #: GKD 的 lambda（`--lmbda`）。``None`` = 交后端默认值。
    lmbda: float | None = None
    #: GKD 与 SFT loss 的混合权重（`--sft_alpha`）。``None`` = 交后端默认值。
    sft_alpha: float | None = None
    #: 教师-学生散度插值系数（`--beta`：0=前向 KL，1=反向 KL，0.5=JSD）。
    #: ``None`` = 交后端默认值（ms-swift GKD 默认 0.5），不在这里发明取值。
    beta: float | None = None

    @model_validator(mode="after")
    def _validate_teacher_source_exclusivity(self) -> DistillConfig:
        """教师**来源二选一**：本地冻结模型（路径）或外部教师服务（URL）——**不许同设**。

        ms-swift 4.5.3 对两者同时设置**显式报错**
        （``swift/arguments/rlhf_args.py:415-416``；Megatron 侧同义于
        ``swift/megatron/arguments/megatron_args.py:351-352``）⇒ 在配置边界就
        fail-closed，不让非法组合流到后端才炸（宪法 §2.3 边界校验即防呆）。

        空/纯空白串按序列化边界的"未提供"处理（§2.2 TOML 例外），与
        :func:`validate_train_method_combination` 判定"来源是否存在"的口径一致（§1.4）。
        """
        teacher_path = (self.teacher_model_path or "").strip()
        teacher_server = (self.teacher_model_server or "").strip()
        if teacher_path and teacher_server:
            raise ValueError(
                "distill.teacher_model_path and distill.teacher_model_server are mutually "
                "exclusive: ms-swift rejects setting both `--teacher_model` and "
                "`--teacher_model_server`. Set exactly one teacher source — a local frozen "
                "model path, or the URL of an external teacher service."
            )
        return self

    @model_validator(mode="after")
    def _validate_external_teacher_requires_topk(self) -> DistillConfig:
        """外部教师服务路径**必须**配 ``gkd_logits_topk``——上游硬约束（§2.3 早失败防呆）。

        ms-swift 的教师 API **只回 top-k logprobs** ⇒ ``teacher_model_server`` 非 None
        而 ``gkd_logits_topk`` 为 None 时上游**无条件 raise**
        （``swift/arguments/rlhf_args.py:762-765``；Megatron 侧同义于
        ``swift/megatron/arguments/megatron_args.py:240-241``）。这是**确定性非法**组合，
        不是"运行期才知道"⇒ 在配置边界就拒绝（早失败优于晚失败），不流到后端才炸。

        空/纯空白串按序列化边界的"未提供"处理（§2.2 TOML 例外），与上面的互斥校验
        同一口径（§1.4）。
        """
        if (self.teacher_model_server or "").strip() and self.gkd_logits_topk is None:
            raise ValueError(
                "distill.teacher_model_server requires distill.gkd_logits_topk: the external "
                "teacher API only returns top-k logprobs, so ms-swift rejects a teacher service "
                "without `--gkd_logits_topk`. Set e.g. `distill.gkd_logits_topk: 64` "
                "(server side needs `--max_logprobs` >= topk + 1)."
            )
        return self


class GraspoFlowConfig(BaseModel):
    """GraspoFlow 分布式训练配置 — TP+DP+PP+SP+Checkpoint 五位一体。

    world_size = dp_size × tp_size × pp_size，由框架自动校验。
    各维度正交：调整任何一个不影响其他维度的语义。
    """

    model_config = ConfigDict(extra="forbid")

    tp_size: int = 1
    dp_size: int = 1
    pp_size: int = 1
    # 是否在 DP rank 间复制 LoRA 权重（默认 true）。true=各 rank 独立副本，
    # 梯度 AVG all-reduce；false=权重分片，需额外通信。LoRA 参数量小，推荐 true。
    dp_replicate_lora: bool = True
    # 模型适配器路径。默认值 **不在此处硬编码** —— 权威值住
    # `flow/backend/native/config.py`，经注册表注入（X4 边界：core 不认识 flow 路径）。
    adapter: str = Field(default_factory=lambda: str(_native_backend_default("adapter")))
    placement_strategy: str = "auto"
    # 手动指定每层的 stage 分布 [start, end) 区间，设置后覆盖 placement_strategy
    layer_ranges: list[list[int]] | None = None
    sequence_parallel: bool = False
    pp_micro_batch_size: int = 1
    # 每条数据管线一次 forward 的样本数。TP/PP 不改变数据分布，
    # 一条管线跨越 tp_size × pp_size 个 GPU，只算 1 个 micro batch。
    # DP 下每条管线独立处理自己的数据分片。
    micro_batch_size: int = 1
    # ★ β1b（P4）：批次级整组再分配允许搬动的组数上限。
    #   0（默认）= 不搬 ⇒ 不新增任何跨 rank 通信、行为与"仅均衡分片"一致；
    #   >0 时由 `flow/backend/native/assignment.plan_group_rebalance` 出计划
    #   （★ 搬组的跨 rank 执行属**待跑次阶段实测**，见 phase-4-report.md）。
    group_balance_max_move_groups: int = 0
    use_kv_cache_for_rollout: bool = True
    empty_cache_after_rollout_split: bool = False
    empty_cache_before_train: bool = False
    # ── 优化器态 CPU offload（WP-X2；**默认关闭**，开启前需显式预授权）────────
    # 背景（实测，不是算式）：native 全参 1 卡档 `T016`（9B·SFT·全参）在
    # `optimizer.step()` 处 ①真 OOM —— PyTorch 已分配 78.23 GiB / 卡容量
    # 79.25 GiB。显存墙在**优化器态**：参数(bf16) 17.6 + 梯度(bf16) 17.6 =
    # 35.1 GiB（正是实测的 `after_backward=35.14GB`），`step()` 再建两份
    # AdamW 一阶/二阶矩（`zeros_like(param)` ⇒ bf16，4 B/参数 ≈35.1 GiB）。
    # ⇒ 省显存只能在优化器态上做，不是在激活上做。
    #
    # 语义：取 true 时，native 侧把 AdamW 的一阶/二阶矩**常驻 CPU**，每步把
    # 梯度 D2H、更新完的参数 H2D（与 ms-swift 侧 `zero2_offload` 同口径）。
    # 这是宪法 §3.3 的**预授权退路**：数值轨迹可能因 CPU 侧运算的舍入差异而
    # 轻微变化，且**必然变慢**——"变慢"不构成失败，但必须由用户在部署前显式
    # 声明接受，故默认关闭。默认值下行为与基线逐位一致。
    #
    # 消费点只有一处：`flow/backend/native/models/qwen35_36/training_sft.py` 的
    # `_Qwen35SFTTrainingMethods._build_optimizer`（单一真相源，§1.4）。
    # 非法组合由 `validate_native_offload_combination` 在加载时 fail-closed 拒绝。
    offload_optimizer_state: bool = False
    # ── 非有限梯度：跳过并继续（§3.3 预授权退路；**默认关闭**）──────────────
    # 语义（§3.4）：非有限梯度**本来**必须让 run 硬失败——那是防线，不是退路。
    # 只有当运维者在**配置里**显式声明"我知道后续步权重可能是冻结的、我仍接受"
    # 时，才允许"跳过并继续"。默认 False ⇒ 行为与基线逐位一致（硬失败 + 非零退出）。
    #
    # 为什么在 config 而不在环境变量（§7.1/§10.1）：它决定"本 run 是否继续产出
    # checkpoint"——是**产物相关**的预授权开关，且按 §3.3 必须是"部署前决策"。
    # 配置会被备份进输出目录（§8.5），自带留痕；环境变量随启动命令消失、无法复现。
    # 消费点唯一：`flow/backend/native/models/qwen35_36/training_sft.py` 的
    # `_nonfinite_skip_preauthorized()`（单一真相源，§1.4）。旧环境变量
    # `GRASPO_ALLOW_NONFINITE_GRAD_SKIP` 已按 §18.1 删除，不存在第二个来源。
    allow_nonfinite_grad_skip: bool = False
    # ── PP 数值探针的"明细步"梯度范数阈值（缺陷 B 的诊断缺口；**默认 0.0 = 关闭**）──
    # 语义：本 rank 可训参数梯度的 L2 范数 ≥ 该阈值 ⇒ **那一步**也按"诊断步"处理：
    #   ``pp_numeric_probe`` 行（含 ``grad_max_abs`` / argmax 张量名 / 非有限名单 /
    #   逐层直方图 / PP 交换张量读数）除首步与失败步外**再多发一行**。
    # 为什么需要（实测，不是算式）：PP>1 的 SFT 发散在**第 2 步**就爆（M005
    #   ``3.72→59.25→1.21e6``；M006 ``0.57→6.64e5→2.44e6``），而明细此前只在首步
    #   与失败步开 ⇒ 爆点那一步没有张量级明细。
    # ★ **默认 0.0 = 关闭该条件**（只剩首步/失败步，逐字旧行为，且连范数都不算）。
    #   为什么不默认开：打开后**每步多一次阻塞 D2H**（见下方成本登记）——而 2026-12-31
    #   整场缺陷 B 正是被"取样点里的阻塞 D2H 隐式排空流"掩盖了 4 个臂才被抓住
    #   （``grad_probe.py`` 的 ``.cpu()``）。**观测不得扰动被测对象** ⇒ 默认不自带
    #   每步同步点；这个 knob 的价值在"需要时显式打开"，不在"一直开"。
    # 打开时该取多少（逐 rank ``grad_norm_mean`` 实测）：健康 0.2–4.3（M005 rank3
    #   ``0.24–2.38``、M007 ``1.0–4.3``、M048 ``0.2–1.3``）；发散 run 里**爆点之前**的
    #   中间读数最大 ``306``（M006 rank2，其相邻步即 ``6.64e5`` / ``2.44e6``）；爆点
    #   O(1e5)–O(1e7) ⇒ ``1000.0`` 高于全部非爆点读数（最大 306）约 3 倍、低于爆点约
    #   100 倍（既不天天触发，又能覆盖 1e6 量级）——**这是建议值，不是默认值**。
    # ⛔ 只多打日志：不改任何判据 / 阈值语义 / loss / 梯度 / optimizer 行为；
    #   范数是本地只读归约，**无集合通信**（不扰动被测对象，裁定 5(B)）。
    # ⚠ **成本登记（打开后必须知道）**：判定本身要读回一个标量 ——
    #   `_trainable_grad_norm()` 末尾 `float(total.sqrt().cpu())` = **每步一次阻塞 D2H**
    #   （发生在 `wait_all(send_works)` 之后、`_sync_grads_and_step` 之前，不在取样窗口内）。
    #   它正与缺陷 B 的"同步点掩体"同类 ⇒ **默认关**；要取证时显式设阈值打开，
    #   并知道读数里多了一个每步同步点（触发步另有 `grad_max_abs` 的逐张量回读）。
    # 消费点唯一：`flow/backend/native/models/qwen35_36/training_sft.py` 的 PP 路径
    # （``grad_norm_marks_detail_step``，§1.4 单一真相源）。
    pp_numeric_probe_detail_grad_norm_threshold: float = 0.0
    raw_log_enabled: bool = True
    readable_log_enabled: bool = True
    synchronize_cuda_timing: bool = False
    pp_max_inflight_microbatches: int = 2
    # ── PP rollout 会合点有界等待（缺陷 P6 的 a1；**默认 600s = NCCL 默认量级**）──
    # 语义：**PP rollout / 生成路径**上 send/recv 与 pp_group token 广播的等待上限（秒）。
    # **0 = 关闭有界等待**（退化为修复前的无界等待，逐字旧行为）。
    #
    # ★ 作用域（2026-09-22 指挥官裁定 3；改名前叫 `pp_p2p_timeout_sec`）：
    #   **只给 rollout / 生成路径**，**不得**用于 1F1B 训练热路径。原因：
    #   torch 的 `Work.wait(timeout)` 在**设了 timeout 时会阻塞 CPU 线程**
    #   （官方文档原文 "if timeout is set, it will block the CPU thread until the
    #   NCCL work is completed or timed out"；不设 timeout 时只是"让当前流挂完成事件"）
    #   ⇒ 放到 1F1B 的 `wait_all(send_works)` 上就是**每步末尾多一次 CPU 同步、
    #   损失跨 step 重叠**：用一个健康路径上永不触发的超时换热路径性能，属 §18 留债。
    #   训练路径的**有界性另有来源**：它的等待对象是"已入队的 NCCL work"，
    #   由 **NCCL 自己的 600s watchdog** 计时；而 P6 的无界形态恰恰是 NCCL 看不见的
    #   "流/事件依赖 + 尚未入队的会合"，只出现在 rollout 的紧会合序列里。
    #   由 `tests/flow/backend/native/parallel/test_pp_bounded_wait_scope.py` 的接线守卫钉住。
    # 唯一转换点：`flow/backend/native/parallel/pipeline_comm.pp_rendezvous_timeout`（§1.4）。
    pp_rollout_p2p_timeout_sec: int = 600
    # ── PP rollout 无进展看门狗（缺陷 P6 的 a4）────────────────────────────
    # 语义：PP rollout 期间连续多少秒**没有任何会合点进展** ⇒ 判定停滞：
    # 转储全线程栈后 fail-closed（非零退出，见 rendezvous_watchdog 的退出码）。
    # 为什么必须有它（而不是只靠 pp_rollout_p2p_timeout_sec）：若卡点在 CUDA 流/事件依赖
    # 或"下一次会合尚未入队"的 host 侧等待上，通信层根本没有在飞 work 可超时 ⇒
    # 只能由通信层之外的看门狗提供有界性。
    # 为什么是 300s：远大于任何真实会合间隔（实测 prefill 约 15s），又远小于
    # runner 的 7200s 档位超时，保证"无界挂死白耗卡"不再发生。
    pp_rollout_no_progress_sec: int = 300
    # ── PP rollout 末 stage logits 的显存预算闸门（缺陷 P6 的 b3）──────────
    # 语义（GiB）：启动期按**形状**预估"末 stage 在 rollout prefill 要物化的 logits
    # 字节数"，超预算 ⇒ **启动即拒**（`flow/runtime._validate_pp_rollout_logits_budget`）。
    # **0 = auto**：取"最小可见 GPU 总显存 × 50%"（查不到 GPU 时显式 WARNING 后跳过）。
    # 为什么需要（实测事故，2026-09-22 r3）：末 stage 曾对**整条序列**做 `norm+lm_head`
    # ⇒ `(batch=64, seq=2052) × vocab=248320` 的 logits 要 **60–93 GiB**，80GB 卡上
    # 物理不可能；表现是 OOM 直接死（被 WORLD barrier 掩盖成 600s 超时）或卡在
    # 分配器/驱动路径 ⇒ 对端无界挂死。b1 修掉后本闸门是**回归围栏**：
    # 若哪天有人把 `PP_ROLLOUT_PREFILL_LAST_ONLY` 关回去（或调用方又要全序列 logits），
    # T035 形状在启动期就会被拒，而不是跑 15 分钟后才炸。
    pp_rollout_logits_budget_gib: float = 0.0
    # ── 未端到端验证的 native PP rollout：显式预授权（**默认关闭**，缺陷 P6 c1）─
    # 事实：能力矩阵 54 档里 `native + pp_size>1 + 有 rollout` **只有 T035/T036**，
    # 且**从未有一档通过**；`generation_pp.py` 是未接线死代码、真 NCCL 的 PP
    # rollout 覆盖为 0 ⇒ 该组合是"未验证组合"，不是"已验证但有 bug 的组合"。
    # 语义：默认 false ⇒ 启动期 fail-closed 拒绝该组合（`flow/runtime.
    # validate_native_runtime_config`），错误信息直接指向 P6 的证据与开关名。
    # 为什么不用 SKIP/静默跳过（§3.4 坏退路）：那会让档位"看起来通过"，把
    # 能力缺口藏起来；正确做法是**显式拒绝 + 显式预授权**。
    # 为什么与 tuner_type 无关：缺陷在 PP rollout 的通信/会合路径
    # （`pipeline_forward` + `PipelineComm` + `_pipeline_generate_batch`）上，
    # 与 lora/full 无关；矩阵只跑了 full，不代表 lora 就安全（§2.3 宁紧勿松）。
    allow_unverified_pp_rollout: bool = False
    # PP 调度策略（默认 1F1B）。旧 GPipe（全 forward 后全 backward，bubble 最高、
    # 不重叠 forward/backward）已按宪法 §18.1 删除。1F1B 依赖双向进程组
    # （pp_group_fwd/pp_group_bwd）+ 显式 tag + 背压，早期单 peer-pair FIFO
    # 的双向消息错配死锁已用此机制消除。
    pp_scheduler: Literal["one_f_one_b", "1f1b"] = "one_f_one_b"

    @model_validator(mode="after")
    def _validate_dp(self) -> GraspoFlowConfig:
        if self.dp_size < 1:
            raise ValueError(f"dp_size must be >= 1, got {self.dp_size}")
        return self


class MsSwiftMegatronConfig(BaseModel):
    """Megatron-SWIFT 路径的分片参数（`ms-swift-implementation-plan.md` §8.2 MG1-MG11）。

    字段名与 ms-swift ``MegatronArguments`` 的参数名**逐字一致**（去掉前导 ``--``），
    因此"配置字段 → ms-swift 参数"的映射不需要猜测（宪法 §2.2 显式即防呆）。

    验收深度（D8 A 档）：Megatron 路径**只做配置透传 + 启动冒烟**，不做长训验证。
    本段只在用户显式提供时透传；未提供（``None``/缺省）的参数不进 ms-swift argv，
    由 ms-swift 自己的默认值决定——不透传不代表"关闭"，语义上不等价于 0/False。
    """

    model_config = ConfigDict(extra="forbid")

    # MG1 数据并行 DP（DP 度由 总 GPU /（TP×PP×CP）自动推导）
    global_batch_size: int | None = None
    data_sharding: bool | None = None
    data_parallel_random_init: bool | None = None
    overlap_grad_reduce: bool | None = None
    # MG2 分布式优化器（Megatron 默认即 ZeRO-1）
    use_distributed_optimizer: bool | None = None
    # MG3 Megatron-FSDP
    use_megatron_fsdp: bool | None = None
    data_parallel_sharding_strategy: (
        Literal["no_shard", "optim", "optim_grads", "optim_grads_params"] | None
    ) = None
    strict_fsdp_dtensor_load: bool | None = None
    # MG4 张量并行 TP
    tensor_model_parallel_size: int | None = None
    tp_comm_overlap: bool | None = None
    # MG5 流水线并行 PP
    pipeline_model_parallel_size: int | None = None
    overlap_p2p_comm: bool | None = None
    align_param_gather: bool | None = None
    pipeline_model_parallel_layout: str | None = None
    decoder_first_pipeline_num_layers: int | None = None
    decoder_last_pipeline_num_layers: int | None = None
    # MG6 序列并行 SP（**仅当 TP > 1 时生效**；布尔开关，与标准路径的
    # `msswift.sequence_parallel_size` 是两套机制，勿混用）
    sequence_parallel: bool | None = None
    # MG7 上下文并行 CP（长上下文）
    context_parallel_size: int | None = None
    cp_comm_type: Literal["p2p", "all_gather", "a2a", "a2a+p2p"] | None = None
    cp_partition_mode: str | None = None
    sequence_packing_scheduler: Literal["dp_balanced", "default_dynamic_cp"] | None = None
    # MG8 / MG9 专家并行 EP / 专家张量并行 ETP（MoE 模型）
    expert_model_parallel_size: int | None = None
    expert_tensor_parallel_size: int | None = None
    # MG10 虚拟流水线 VPP
    virtual_pipeline_model_parallel_size: int | None = None
    microbatch_group_size_per_vp_stage: int | None = None
    # MG11 低精度参数分片（FP8/FP4）
    fp8_param_gather: bool | None = None
    fp4_param_gather: bool | None = None


class MsSwiftConfig(BaseModel):
    """ms-swift 后端配置段（``backend: msswift`` 时生效）。

    **段名与 ``backend`` 取值一致（``msswift``）**——同一后端只有一个名字
    （一名一物，宪法 §2.2），避免 ``ms_swift`` / ``msswift`` 两个别名。

    **单一真相源（§1.4）**：ms-swift 参数只在这一段配置，映射层
    （``flow/backend/msswift/_config_mapping.py``）只从这一段取值；graspo 既有的
    ``model`` / ``data`` / ``lora`` / ``training`` 段继续是训练语义的唯一来源，
    两者不重叠、不互相覆盖。

    字段名与 ms-swift 官方参数名逐字对应（去前导 ``--``），覆盖
    `ms-swift-implementation-plan.md` §8 矩阵的标准路径 7 项（S1-S7）与长文附项；
    Megatron 路径 11 项（MG1-MG11）在同名嵌套段 ``megatron`` 下。

    ``None`` = 未提供（不透传，交 ms-swift 默认值），语义与"显式 0/False"不同
    （宪法 §2.2 None 语义）。
    """

    model_config = ConfigDict(extra="forbid")

    # ── ★ P5：整组分片（G1）/ 按键对齐（G2）/ retry 的 graspo 侧旋钮 ──────────
    # 依据 `option-a-override-plan.md` §4（§7.1 单一配置入口 / §10.1 推论 1：
    # 参与决定产物的参数必须进 config）。
    #: 分片口径：``whole_group``（整组不拆，默认）—— 决定"整组 vs 切组"⇒ 决定算法语义。
    group_sharding: str = "whole_group"
    #: 每进程组数 k（默认 1）⇒ 决定每进程批大小与 `generation_batch_size`。
    groups_per_rank: int = 1
    #: ★ 必须为 **false**：true 时 accelerate 的 `BatchSamplerShard` 会**复制整批**
    #: 补齐尾部 ⇒ 同一组训两次（改变样本集合，违反 G1 的 V1 内容面）。
    even_batches: bool = False
    #: 尾批不足一时是否丢弃（V2：各进程组数必须严格相等）。
    dataloader_drop_last: bool = False
    #: retry 口径：``aligned``（复用上游 resample，但谓词换成 graspo `GroupDecision.RETRY`）。
    retry_mode: str = "aligned"
    #: 是否启用重采样路径（graspo retry 需要它）。
    dynamic_sample: bool = True
    #: 最多重采样轮数；``None`` = 对齐 ``training.rollout_max_retries``。
    max_resample_times: int | None = None

    # ── S1 数据并行 DDP（launcher 层；ms-swift 侧是环境变量，非 CLI 参数）────
    nproc_per_node: int | None = None
    nnodes: int | None = None
    node_rank: int | None = None
    master_addr: str | None = None
    master_port: int | None = None
    # ── S2 device_map 模型并行（层切分）──────────────────────────────────
    device_map: str | None = None
    # ── S3 DeepSpeed ZeRO-0/1/2/3(+offload) ─────────────────────────────
    # 取值 zero0|zero1|zero2|zero3|zero2_offload|zero3_offload，或自定义 ds 配置路径
    deepspeed: str | None = None
    # ── S4 ZeRO++（节点内权重分片 + 跨节点数据分片）──────────────────────
    zero_hpz_partition_size: int | None = None
    # ── S5 DeepSpeed AutoTP（张量并行；仅 zero0/1/2 + 仅全参）────────────
    deepspeed_autotp_size: int | None = None
    # ── S6 FSDP2（与 DeepSpeed 互斥）─────────────────────────────────────
    fsdp: str | None = None
    # ── S7 序列并行 SP（Ulysses + Ring-Attention 共用此参数；默认 1=关闭）──
    sequence_parallel_size: int = 1
    # ── 全参（`tuner_type: full`）的冻结开关（ms-swift `TunerArguments`）────
    # ms-swift 对多模态模型的 full 微调**默认** `freeze_vit=True`、`freeze_aligner=True`
    # （上游 4.5.3：`arguments/tuner_args.py:122-124` + `_init_multimodal_full`；
    # Megatron 通道 `megatron/arguments/megatron_args.py:451` 同为 True），即
    # "只训语言主干"。而 graspo 的「全量（全参）」承诺"训练全部权重"
    # （`docs/capability-matrix.data.json` 里 `tuner_type: full` 的档），native 侧也确实放开了全部参数。
    # ⇒ 为消除**两后端语义分叉**，full 模式下这两个开关默认解析为 `false` 并显式
    # 透传（LoRA 模式完全不透传——逐字保持原行为）。
    # None = 用上述模式默认值；显式 true/false = 用户覆盖（唯一真相源，只有这一处开关）。
    freeze_vit: bool | None = None
    freeze_aligner: bool | None = None
    # ── 多模态图像像素预算（ms-swift `--max_pixels`，单位：像素总数）──────
    # **F-3 实测新增（2026-09-18）**：不设上限时 ms-swift 对每张图按模型默认的
    # `image_max_token_num`（Qwen3.5 为 16384）预算编码——ELAM V5 的 1280×720 双目图
    # 两张即可顶到上限，单条样本编码长度直接超过 `max_length`，ms-swift 抛
    # `MaxLengthError` 后重试耗尽，报出与真因无关的
    # `ValueError: Failed to retrieve the dataset`（`dataset/utils.py:108`）。
    # ⇒ 必须把它做成**配置项**（§1.4 单一真相源），不能靠环境变量 `MAX_PIXELS`。
    # None = 不透传（交 ms-swift 默认值 = 不限制）。
    max_pixels: int | None = None
    # ── 长文附项（与 SP/ZeRO3/FSDP2 组合使用）───────────────────────────
    rope_scaling: str | None = None  # yarn | dynamic
    max_model_len: int | None = None
    packing: bool = False
    padding_free: bool = False
    attn_impl: str | None = None  # flash_attn | flash_attention_2 | ...
    use_liger_kernel: bool = False
    # ── 长文显存的关键开关（E2b §4.2 定位的瓶颈对策）────────────────────
    # ms-swift 在 packing 下对**整条 packed 序列**算 logits；64K × 151k 词表 × bf16
    # ≈ 19.8 GiB 单份，是 128K 在 8×80GB 上 OOM 的主因。打开它只对需要的位置算 logits。
    # 与 `penalty_ignore_labels` / completion-only 训练语义相关，默认 False（不改变默认行为）。
    use_logits_to_keep: bool = False
    # ── Megatron 路径（仅透传 + 启动冒烟，D8 A 档）────────────────────────
    megatron: MsSwiftMegatronConfig = MsSwiftMegatronConfig()
    # ── 每个 rollout batch 上的优化轮次（ms-swift `--num_iterations`）──────
    # graspo 的默认是 **1**（native 侧已删除 optimize_iterations_per_step：
    # 在陈旧的 old_log_probs 上重复迭代会导致共享 token 的灾难性遗忘）。
    # 这里保留可配是为了**验证 PPO ratio 修复**——只有 num_iterations > 1 时，
    # 第二步的策略前向才会相对第一步的基线发生移动，ratio 才可能 ≠ 1。
    num_iterations: int | None = None
    # ── 每设备训练微批大小（ms-swift 侧 `--per_device_train_batch_size`）──
    # 与 native 的 `native.micro_batch_size` 语义相同但**不能共用**：native 的网格由
    # tp/dp/pp 决定，ms-swift 的网格由 DeepSpeed/FSDP/Megatron 决定，两者不是同一个量。
    # None = 不透传（交 ms-swift/HF 默认值）。
    per_device_train_batch_size: int | None = None
    # ── RL 采样通道（G3：vLLM rollout 与 HF forward 的 logprob 差异是
    #    PPO ratio ≠ 1 的真实来源，故 rollout 引擎必须可配、不可隐式）──────
    use_vllm: bool | None = None
    vllm_mode: Literal["colocate", "server"] | None = None

    @model_validator(mode="after")
    def _validate_group_sharding_contract(self) -> MsSwiftConfig:
        """★ P5 G1/G2 的跨字段 fail-closed（§2.3 边界校验即防呆）。

        - ``group_sharding`` 只认 ``whole_group``（切组口径一律拒绝 —— 那正是 6 档降级的机制根）；
        - ``even_batches`` 必须为 ``False``（``True`` 会复制整批 ⇒ 同一组训两次）；
        - ``groups_per_rank`` 必须 ≥ 1；``retry_mode`` 只认 ``aligned``。
        """
        if self.group_sharding != "whole_group":
            raise ValueError(
                f"msswift.group_sharding={self.group_sharding!r} 不支持：只认 'whole_group'"
                "（整组不拆）。切组会在算法层造成不完整组（I1 违反）。"
            )
        if self.even_batches:
            raise ValueError(
                "msswift.even_batches=true 被拒绝：accelerate 的 BatchSamplerShard 会**复制整批**"
                "补齐尾部 ⇒ 同一组训两次（改变样本集合）。请保持 false，用 "
                "msswift.dataloader_drop_last 处理尾批。"
            )
        if self.groups_per_rank < 1:
            raise ValueError(f"msswift.groups_per_rank 必须 ≥ 1，得到 {self.groups_per_rank}")
        if self.retry_mode not in ("aligned",):
            raise ValueError(f"msswift.retry_mode={self.retry_mode!r} 不支持：只认 'aligned'")
        return self


class ExportConfig(BaseModel):
    """模型导出配置。通过 ``graspo export --config <yaml>`` 驱动。"""

    model_config = ConfigDict(extra="forbid")

    checkpoint_path: str = ""
    export_format: str = "peft-adapter"
    export_output: str = ""
    final_formats: list[str] = []
    #: 覆盖预授权（§3.3 预授权退路）：默认 False ⇒ 非空输出目录一律拒绝。
    #: 必须在 config 里声明，CLI 不提供开关（§10.1 推论 2）。
    allow_overwrite: bool = False


class EvalConfig(BaseModel):
    """效果评测链路配置（``graspo eval``）。ELAM V5 + vLLM，温度锁 0。

    **卡计划只能来自这里**：``gpus`` 必须显式给出（如 ``"4,5"``），取值限定在
    ``ALLOWED_INDICES``（默认 = 本机全卡 0–7，先到先得）、**卡数不设上限**（2026-10-17 主席令：「单个作业不限制卡数。」）；未显式给出时评测链路**拒绝启动**
    （fail-closed，见 ``core.gpu_guard``）。不给默认值是有意的——目标 GPU 服务器上 0–3 号卡
    由第三方工作负载先到先得、≥8 不存在，任何"顺手用个默认卡"的设计都可能踩到别人的卡。

    ``temperature`` 字段**不存在**：温度在 ``eval.vllm_client`` 里锁成常量 0，
    连配置都不提供覆盖入口（宪法 §2.2 显式即防呆——不留隐式通道）。

    ``output_dir`` 必须位于 ``.local/`` 下（宪法 §16）：评测产物含宿主路径、
    GPU 编号等环境信息，不得进入已跟踪文件。

    ``output_dir`` 与 ``merged_output_dir`` 必须写成**绝对路径**（fail-closed）：
    相对路径的落点随进程 cwd 漂移，历史上出现过"产物静默丢失"——见
    :meth:`_assert_artifacts_absolute`。
    """

    model_config = ConfigDict(extra="forbid")

    dataset_path: str = ""
    train_dataset_path: str | None = None
    #: 重叠分析只取训练集前 N 条（台账里的"train 前 100/20 条"）。
    #: ``None`` = 全量。**切片长度会被记进产物**（``EvalTrainSubset``）——不同切片
    #: 会给出不同的重叠集，不记下来事后无法解释两次评测的口径差异。
    train_limit: int | None = None
    dataset_split: str = "test"
    base_model_path: str = ""
    checkpoint_path: str | None = None
    role: Literal["base", "after", "sft", "other"] = "after"
    export_format: str | None = None
    merged_output_dir: str | None = None
    output_dir: str = ""
    endpoint: str = "http://127.0.0.1:18889"
    served_model_name: str = "graspo-eval"
    #: 显式卡列表，如 ``"0,1"``。空 = 未指定 = 拒绝启动（fail-closed）。
    gpus: str = ""
    max_workers: int = 8
    seed: int | None = 42
    #: 判据② 用哪个算法的通过线（``sft`` / ``graspo`` / ``cpt`` / ``opd``）。
    #: ``None`` = 由 after 产物的 ``role`` 推断（``sft`` ⇒ SFT 线；其余 ⇒ GRASPO 线）；
    #: CPT / OPD **必须显式写**（``role`` 字面量里没有它们）。
    #: ★ 通过线的**数值不在这里**：唯一真相源 =
    #: ``docs/capability-matrix.data.json`` 的 ``meta.criteria_caliber.threshold.by_method``，
    #: 由 ``eval/thresholds.py`` 现读（⛔ 配置里不存第二份数值副本）。
    judge_method: Literal["graspo", "sft", "cpt", "opd"] | None = None

    @model_validator(mode="after")
    def _validate_eval_contract(self) -> EvalConfig:
        """加载即校验：必填路径 + 卡计划合法性 + 产物目录在 .local/ 下。

        本模型只由**评测入口**（``graspo eval --eval-config``）构造；训练配置里
        的 ``eval:`` 段是可选的，缺省时 ``GraspoConfig.eval`` 为 ``None``，本模型
        根本不会被构造，因此不触发任何校验（宪法 §2.2：None = 未提供）。
        """
        from graspo.core.gpu_guard import GpuGuardError  # noqa: PLC0415

        missing = [
            name
            for name in ("dataset_path", "base_model_path", "output_dir")
            if not getattr(self, name)
        ]
        if missing:
            raise ValueError(f"eval config missing required field(s): {', '.join(missing)}")
        if self.role != "base" and not self.checkpoint_path:
            raise ValueError(
                f"eval.role={self.role!r} requires eval.checkpoint_path; "
                "only role='base' may omit it"
            )
        # 卡计划：必须在加载时就校验，不能等到起容器时才发现写错了 6/7。
        try:
            from graspo.core.gpu_guard import resolve_gpu_plan  # noqa: PLC0415

            resolve_gpu_plan(self.gpus)
        except GpuGuardError as exc:
            raise ValueError(f"eval.gpus invalid: {exc}") from None
        normalized = self.output_dir.replace("\\", "/")
        if not (normalized.startswith(".local/") or "/.local/" in normalized):
            raise ValueError(
                f"eval.output_dir must live under .local/ (got {self.output_dir!r}); "
                "eval artifacts contain host paths and GPU ids and must never be tracked"
            )
        self._assert_artifacts_absolute()
        return self

    def _assert_artifacts_absolute(self) -> None:
        """产物路径必须**绝对** —— 相对路径会让落点随进程 cwd 漂移（fail-closed）。

        为什么必须是防呆而不是文档约定：``run_evaluation`` 落盘用的是
        ``Path(output_dir)``，相对路径按**进程 cwd** 解析。历史实测事故
        （`task-r3-effect` §⑦-3）：容器里 cwd 与挂载点不一致时，产物写进了
        **意料之外的目录**（未挂载时**静默丢失**——数字拿到了，`eval_report.json`
        却不在宿主机上）。评测结果是要留证的产物，落点必须由配置**唯一确定**，
        不能依赖 cwd。

        ``merged_output_dir`` 同理（它是合并权重产物的落点）。

        Raises:
            ValueError: 任一产物路径为空/为相对路径。
        """
        for field_name in ("output_dir", "merged_output_dir"):
            raw = getattr(self, field_name)
            if raw is None or str(raw).strip() == "":
                continue
            candidate = Path(str(raw)).expanduser()
            if not candidate.is_absolute():
                raise ValueError(
                    f"eval.{field_name}={raw!r} is not absolute; artifact paths must be "
                    "absolute so that the output location does not depend on the process "
                    "cwd (a cwd-relative path silently lands somewhere else, or is lost "
                    "entirely when that location is not mounted). Use e.g. "
                    f'"/abs/path/.local/eval/runs/<run>" instead.'
                )

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvalConfig:
        """从独立的评测配置 YAML 加载（``graspo eval --eval-config``）。

        校验失败时输出人类可读的信息（哪个字段、期望什么），不抛原始 traceback。
        顶层未知键由 ``extra="forbid"`` 拒绝——不静默忽略拼错的字段。
        """
        import yaml
        from pydantic import ValidationError

        config_path = Path(path)
        text = config_path.read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise SystemExit(f"{config_path}: top level must be a mapping")
        # 允许两种写法：平铺的 eval 字段，或包在 `eval:` 段下（便于与训练配置共用文件）。
        if "eval" in data and isinstance(data["eval"], dict):
            data = dict(data["eval"])
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            _report_config_errors(exc, config_path, cls)
            raise SystemExit(1)


class DeterminismConfig(BaseModel):
    """确定性钉定开关的 **config 落点**（宪法 §10.1）。

    §10.1 的原则：凡参与决定落盘产物的参数必须在 config 文件中。确定性钉定会
    改变注入的环境变量与进程内 torch 后端开关，从而改变「同 config 两次运行」的
    效果（§6）⇒ 必须可由 config 决定，不能只活在 CLI。

    **兼容期语义（CLI 与 config 并存，config 优先）**：每个字段缺省 ``None`` =
    「未在 config 中声明」⇒ 回落到 ``graspo launch --determinism*`` 的 CLI 取值；
    显式声明（``true`` / ``false``）⇒ **覆盖** CLI（§1.4 单一真相源：声明优先，
    不由两处各持一半）。

    字段与 :class:`graspo.core.determinism.DeterminismSwitch` **逐字段同名同义**
    （字段名对拍见 ``tests/cli/test_determinism_config.py``）。生效值随
    ``graspo launch`` 的启动 JSON 与 worker 的 ``<output_dir>/logs/determinism.jsonl``
    落盘，便于复现对账。

    ``enabled`` 是总开关（``--determinism``）；细项即使为 ``true``，在 ``enabled``
    为假时一律不生效——与 CLI 同语义（§2.2 显式）。``probe_first_step`` 是唯一的
    只读旁路例外，独立于 ``enabled``。
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    torch_deterministic_algorithms: bool | None = None
    warn_only: bool | None = None
    cudnn: bool | None = None
    cublas_workspace_config: bool | None = None
    nccl_algo: bool | None = None
    nccl_proto: bool | None = None
    nccl_deterministic: bool | None = None
    pin_bf16_reduced_precision_reduction: bool | None = None
    pin_fp16_reduced_precision_reduction: bool | None = None
    pin_cudnn_tf32: bool | None = None
    probe_first_step: bool | None = None


class LaunchConfig(BaseModel):
    """分布式启动配置。

    GPU 选择由用户通过 run.sh ``--gpus`` 控制（绝不使用 CUDA_VISIBLE_DEVICES，
    与 --gpus 混用会导致 NCCL 死锁），不在配置中指定。
    ``nproc_per_node`` 默认从 ``dp_size × tp_size × pp_size`` 自动推导。
    """

    model_config = ConfigDict(extra="forbid")

    nproc_per_node: int | None = None
    nnodes: int = 1
    node_rank: int = 0
    master_addr: str = "127.0.0.1"
    master_port: int = 29500
    python: str | None = None
    #: 确定性钉定开关（§10.1）。缺省是**全 None 段** ⇒ 既有配置（不含该键）
    #: 行为逐字不变；显式值覆盖 CLI（见 :class:`DeterminismConfig`）。
    determinism: DeterminismConfig = DeterminismConfig()


class GraspoConfig(BaseModel):
    """GRASPO 训练主配置，单一 YAML 入口，加载即校验。"""

    model_config = ConfigDict(extra="forbid")

    train_method: TrainMethod = "graspo"
    backend: str = "native"
    # ★ 用 default_factory 延迟构造：`GraspoFlowConfig` 的默认值来自 flow 侧注册表，
    #   若在此处直接构造，会在 `import graspo.core.schema` 期间触发 flow 导入（循环）。
    native: GraspoFlowConfig = Field(default_factory=GraspoFlowConfig)
    msswift: MsSwiftConfig = MsSwiftConfig()
    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    lora: LoRAConfig = LoRAConfig()
    export: ExportConfig = ExportConfig()
    eval: EvalConfig | None = None
    launch: LaunchConfig = LaunchConfig()
    # 运维监控命令（`graspo record-gpu-memory`）的产物参数（§10.1）。
    # 缺省是**全空段**，不参与训练；既有配置（不含该键）行为完全不变。
    gpu_monitor: GpuMonitorConfig = GpuMonitorConfig()
    reward: RewardConfig = RewardConfig()
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    # ── CPT / OPD 的**算法级**配置（后端中立，§1.4）────────────────────────
    # 两个段都只有 `train_method` 取到对应值时才被消费；缺省是**全默认空段**，
    # 因此既有配置（不含这两个键）行为完全不变（向后兼容）。
    pretrain: PretrainConfig = PretrainConfig()
    distill: DistillConfig = DistillConfig()
    # ── 训练参数化模式（native / msswift 两个后端的唯一开关）────────────────
    # None = 未指定 ⇒ lora（向后兼容，v0.24 之前的所有配置都没有这个字段）。
    # 取 full = 全参（全量）微调：native 侧放开全部基座参数的 requires_grad，
    # msswift 侧映射为 `--tuner_type full`。
    # 消费点只读 ``effective_tuner_type``（归一后再用），不直接读原始字段，
    # 避免每个调用点各自判 None（宪法 §1.4 单一真相源）。
    tuner_type: TunerType | None = None

    @field_validator("eval", mode="before")
    @classmethod
    def _eval_section_is_optional(cls, value: Any) -> Any:
        """显式 ``eval: null`` 等价于"未提供该段"（与其它段 ``section: null`` 的约定一致）。

        缺省（键不存在）时 pydantic 直接用默认值 ``None``，不会走到这里。
        """
        if value is None:
            return None
        return value

    @property
    def effective_tuner_type(self) -> TunerType:
        """归一后的训练模式：``None`` ⇒ ``"lora"``（见 :func:`resolve_tuner_type`）。"""
        return resolve_tuner_type(self.tuner_type)

    @model_validator(mode="after")
    def _validate_tuner_type_combination(self) -> GraspoConfig:
        """全参模式的已知非法组合在配置加载时就被拒绝（宪法 §2.3）。

        纯逻辑委托给 :func:`validate_tuner_type_combination`，使该校验可在无 torch
        的机器上单测。
        """
        validate_tuner_type_combination(
            tuner_type=self.tuner_type,
            backend=self.backend,
            lora_adapter_path=self.lora.adapter_path,
            native_tp_size=self.native.tp_size,
            native_dp_size=self.native.dp_size,
        )
        return self

    @model_validator(mode="after")
    def _validate_native_offload_combination(self) -> GraspoConfig:
        """native 优化器态 offload 的非法组合在加载时即拒绝（§2.3）。

        纯逻辑委托给 :func:`validate_native_offload_combination`，使该校验可在
        无 torch 的机器上单测。**只加不改**：``native.offload_optimizer_state``
        默认 false，既有配置不含该键 ⇒ 行为逐位不变。
        """
        validate_native_offload_combination(
            offload_optimizer_state=bool(self.native.offload_optimizer_state),
            backend=self.backend,
            native_adapter=self.native.adapter,
        )
        return self

    @model_validator(mode="after")
    def _validate_train_method_combination(self) -> GraspoConfig:
        """``train_method`` × ``backend`` × 教师配置的非法组合在加载时即拒绝（§2.3）。

        纯逻辑委托给 :func:`validate_train_method_combination`，使该校验可在无 torch
        的机器上单测。**只加不改**：既有的 ``graspo`` / ``sft`` 组合全部落在合法集合内，
        行为不变。
        """
        validate_train_method_combination(
            train_method=self.train_method,
            backend=self.backend,
            distill_teacher_model_path=self.distill.teacher_model_path,
            distill_teacher_model_server=self.distill.teacher_model_server,
        )
        return self

    @model_validator(mode="after")
    def _validate_sample_repeat_counts_combination(self) -> GraspoConfig:
        """旋钮 × 后端 × 方法的非法组合在加载时即拒绝（§2.3）。

        纯逻辑委托给 :func:`validate_sample_repeat_counts_combination`，使该校验可在
        无 torch 的机器上单测。**只加不改**：缺省（空映射）⇒ 既有配置行为逐位不变。
        """
        validate_sample_repeat_counts_combination(
            repeat_counts=self.data.sample_repeat_counts,
            backend=self.backend,
            train_method=self.train_method,
        )
        return self

    @model_validator(mode="after")
    def _validate_per_prompt_unit_norm_combination(self) -> GraspoConfig:
        """旋钮 × 后端 × 方法的非法组合在加载时即拒绝（§2.3）。

        纯逻辑委托给 :func:`validate_per_prompt_unit_norm_combination`，使该校验可在无
        torch 的机器上单测。**只加不改**：默认 ``false`` ⇒ 既有配置行为逐位不变。
        """
        validate_per_prompt_unit_norm_combination(
            enabled=bool(self.training.per_prompt_unit_norm),
            backend=self.backend,
            train_method=self.train_method,
        )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> GraspoConfig:
        """从 YAML 文件加载配置，加载时完成全部校验。

        校验失败时输出人类可读的错误信息（哪个字段、期望什么、可用字段有哪些），
        而不是原始 pydantic traceback。
        """
        import yaml
        from pydantic import ValidationError

        path = Path(path)
        text = path.read_text(encoding="utf-8")
        try:
            return cls.from_dict(yaml.safe_load(text))
        except ValidationError as exc:
            _report_config_errors(exc, path, cls)
            raise SystemExit(1)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraspoConfig:
        """从字典构建配置，pydantic ``model_validate`` 一次性校验所有字段。

        **防呆：** 不手动挑键——顶层任何未知键（拼写错误）
        由 ``extra="forbid"`` 直接拒绝，而不是静默忽略后用默认值训练。
        仅做一件显式处理：None 段防御——显式 ``section: null`` 等价于缺省
        （合法），未知键仍被拒绝。
        """
        data = dict(data or {})
        data["native"] = dict(data.get("native") or {})
        # 注意：`eval` **不在**这个列表里。它与其它段语义不同——是一段"可选功能"，
        # 缺省时必须是 None（未提供），不能归一成 {}（空段）。
        # 归一成 {} 会构造一个字段全空的 EvalConfig，触发它的必填校验，
        # 从而让**所有不含 eval: 的既有训练配置加载失败**（实测回归，已修）。
        for section in (
            "msswift",
            "model",
            "data",
            "lora",
            "export",
            "launch",
            "reward",
            "training",
            "pretrain",
            "distill",
        ):
            if data.get(section) is None:
                data[section] = {}
        return cls.model_validate(data)


class Sample(BaseModel):
    """单条训练样本，包含 messages、targets 和可选的 tools（不可变）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    messages: list[dict[str, Any]]
    targets: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] = {}
    media: list[dict[str, Any]] = []

    @property
    def expects_tool_calls(self) -> bool:
        for target in self.targets:
            output = target.get("output") if isinstance(target, dict) else None
            if isinstance(output, dict) and output.get("tool_calls") is not None:
                return True
        return False

    @property
    def prompt_preview(self) -> str:
        parts: list[str] = []
        for message in self.messages:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            parts.append(f"{role}: {_content_preview(content)}")
        return "\n\n".join(part for part in parts if part)

    def to_json(self) -> str:
        return json.dumps(self.model_dump(), ensure_ascii=False)


# ── 辅助函数 ────────────────────────────────────────────────────────────────


def _unwrap_optional_model(annotation: Any) -> Any:
    """从 ``X | None`` 里取回 ``X``（用于错误信息里列字段名）。

    非 Union 时原样返回。取不到 BaseModel 时返回一个字段为空的占位类，
    保证错误报告路径**永远不会自己抛异常**——错误辅助函数崩掉会让用户
    看不到真正的原因（宪法 §13.1：异常必须转成可读信息）。
    """
    for candidate in getattr(annotation, "__args__", ()) or ():
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation

    class _Unknown(BaseModel):
        model_config = ConfigDict(extra="forbid")

    return _Unknown


def _report_config_errors(exc: Any, config_path: Path, config_cls: Any) -> None:
    """将 pydantic ValidationError 转成人类可读的错误信息。

    不输出原始 traceback，而是按字段分组，列出每个问题字段、
    期望的值、可用字段列表。
    """
    import sys

    errors = exc.errors()
    # 构建各段可用字段的映射：顶层 + 每个子段
    # 注意：段可能是 Optional（如 `eval: EvalConfig | None`），需先解包再读 model_fields，
    # 否则 UnionType 上没有 model_fields，报错辅助函数自己会崩。
    config_section_fields: dict[str, list[str]] = {}
    for section in (
        "native",
        "msswift",
        "model",
        "data",
        "lora",
        "export",
        "eval",
        "launch",
        "reward",
        "training",
        "pretrain",
        "distill",
        "gpu_monitor",
    ):
        if section not in config_cls.model_fields:
            config_section_fields[section] = []
            continue
        config_section_fields[section] = sorted(
            _unwrap_optional_model(config_cls.model_fields[section].annotation).model_fields
        )
    config_section_fields[""] = sorted(
        k for k in config_cls.model_fields if k not in config_section_fields
    )

    lines: list[str] = []
    lines.append(f"\n配置校验失败 ({config_path}):\n")
    for error in errors:
        loc = ".".join(str(p) for p in error["loc"])
        msg = error["msg"]
        err_type = error["type"]

        if err_type == "extra_forbidden":
            # 拼写错误或已删除的字段
            lines.append(f"  {loc}: 未知字段，当前版本不支持此配置项")
            # 尝试找到所属段，列出可用字段
            section = str(error["loc"][0]) if error["loc"] else ""
            if section in config_section_fields and config_section_fields[section]:
                fields = ", ".join(config_section_fields[section])
                lines.append(f"    {section} 段可用字段: {fields}")
            elif "" in config_section_fields:
                fields = ", ".join(config_section_fields[""])
                lines.append(f"    顶层可用字段: {fields}")
        elif err_type == "missing":
            lines.append(f"  {loc}: 缺少必填字段")
        elif err_type == "string_type":
            lines.append(f"  {loc}: 期望字符串，实际收到 {error.get('input')}")
        elif err_type == "int_type":
            lines.append(f"  {loc}: 期望整数，实际收到 {error.get('input')}")
        elif err_type == "bool_type":
            lines.append(f"  {loc}: 期望布尔值，实际收到 {error.get('input')}")
        elif err_type == "literal_error":
            lines.append(f"  {loc}: 期望 {error.get('expected')}，实际收到 {error.get('input')}")
        else:
            lines.append(f"  {loc}: {msg}")

    print("\n".join(lines), file=sys.stderr)


_RUN_NAME_CACHE: dict[str, str] = {}
"""模块级缓存，确保同一秒内多次调用（如 torchrun 多 worker）得到相同的 run_name。"""


def _generate_run_name() -> str:
    """生成基于时间戳的唯一运行标识。"""
    if "current" not in _RUN_NAME_CACHE:
        _RUN_NAME_CACHE["current"] = f"graspo_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return _RUN_NAME_CACHE["current"]


def _content_preview(content: Any) -> str:
    """生成消息内容的可读预览。"""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            item_type = str(item.get("type") or "").lower()
            if item_type == "text":
                parts.append(str(item.get("text") or ""))
            elif item_type in {"image", "image_url"}:
                parts.append("<image>")
            elif item_type in {"video", "video_url"}:
                parts.append("<video>")
            else:
                parts.append(f"<{item_type or 'content'}>")
        else:
            parts.append(str(item))
    return "\n".join(part for part in parts if part)
