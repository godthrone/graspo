"""Layer 2 — GraspoFlowRuntime: tensor-parallel runtime boundary.

Delegates all work to a model-specific adapter.  The adapter class path is
configured via ``native.adapter`` in the YAML config (default:
``graspo.flow.backend.native.models.qwen35_36.model_adapter:Qwen35ModelAdapter``).
"""

from __future__ import annotations

import importlib
import logging
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, TypedDict, cast

from pydantic import BaseModel, ConfigDict

from graspo.core.schema import (
    PP_ROLLOUT_PREFILL_LAST_ONLY,
    ROLLOUT_TRAIN_METHODS,
    GraspoConfig,
    Sample,
)
from graspo.flow.backend.native.assignment import rollouts_per_rank
from graspo.ripple.buffer import Experience
from graspo.ripple.parsing.completion import ParsedCompletion


class TrainBatchMetrics(TypedDict, total=False):
    """train_batch / train_batch_sft 返回的指标载荷（RL 与 SFT 共有的核心键）。

    权重范数与梯度计数是**模式感知**的（``flow/progress_metrics.py``）：

    - ``tuner_type == "lora"``：``lora_norm_*`` 有值、``trainable_norm_*`` 缺省/None；
    - ``tuner_type == "full"``：``lora_norm_*`` 为 ``None``（该指标**不适用**——全参下
      不存在 lora 参数，恒 0 会被误读成"权重没变"），改用等价的 ``trainable_norm_*``。
    """

    optimized: bool
    skipped_nonfinite: int
    loss_mean: float | None
    grad_norm_mean: float | None
    nonzero_grad_count: int
    #: ``nonzero_grad_count`` 的**定义**：``nonzero_lora_grads``（lora）
    #: 或 ``grad_populated_trainable_params``（full）。
    grad_count_metric: str
    tuner_type: str
    norm_metric: str
    lora_norm_before: float | None
    lora_norm_after: float | None
    lora_norm_delta: float | None
    trainable_norm_before: float | None
    trainable_norm_after: float | None
    trainable_norm_delta: float | None
    train_batch_total_sec: float
    micro_batch_forward_sec: float
    backward_sec: float
    optimizer_step_sec: float
    micro_batch_count: int
    current_lr: float | None
    optimizer_steps: int
    sft_batch_count: int


from graspo.core.discovery import _discover  # noqa: E402

_AVAILABLE_ADAPTERS = tuple(_discover("graspo.adapters").keys())

FORBIDDEN_RUNTIME_MODULES = (
    "megatron",
    "nemo_rl",
    "vllm",
    "ray",
    "deepspeed",
    "accelerate",
    "transformer_engine",
    "apex",
)


class NativeGeneration(BaseModel):
    """生成结果数据容器（不可变，跨模块边界传递）。"""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    sequences: Any
    attention_mask: Any
    action_mask: Any
    completions: list[str]
    prompt_len: int = 0
    metadata: dict[str, Any] | None = None


class GraspoFlowRuntimeBase(ABC):
    """GraspoFlow 运行时抽象基类——所有 runtime 实现的契约。

    Trainer 混合类通过此 ABC 调用 runtime，无需任何 ``getattr``/``callable()``
    探测（防呆）。子类必须实现所有抽象方法。
    """

    _adapter: Any | None  # 内部状态：setup 后加载的模型适配器

    @property
    @abstractmethod
    def rank(self) -> int:
        """当前进程的分布式 rank。"""
        ...

    @property
    @abstractmethod
    def tp_rank(self) -> int:
        """当前进程的 tensor-parallel rank。"""
        ...

    @abstractmethod
    def validate(self) -> None: ...

    @abstractmethod
    def setup(self) -> None: ...

    @abstractmethod
    def is_primary(self) -> bool: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def generate_group(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        rollout_group_size: int,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_prompt_length: int | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> NativeGeneration: ...

    @abstractmethod
    def generate_groups(
        self,
        *,
        message_batches: list[list[dict[str, Any]]],
        tool_batches: list[list[dict[str, Any]] | None] | None = None,
        rollout_group_size: int,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_prompt_length: int | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> list[NativeGeneration]: ...

    @abstractmethod
    def generate_sample_groups(
        self,
        *,
        samples: list[Any],
        rollout_group_size: int,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_prompt_length: int | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> list[NativeGeneration]: ...

    @abstractmethod
    def parse_completion(self, completion: str, sample: Sample) -> ParsedCompletion: ...

    @abstractmethod
    def sequence_log_probs(
        self, sequences: Any, attention_mask: Any, metadata: Any | None = None
    ) -> Any: ...

    @abstractmethod
    def train_batch(
        self,
        experiences: list[Experience],
        *,
        policy_ratio_clip_eps: float,
        max_grad_norm: float,
    ) -> TrainBatchMetrics: ...

    @abstractmethod
    def train_batch_sft(
        self,
        sft_batches: list[Any],  # SFTTokenized
        *,
        max_grad_norm: float,
    ) -> TrainBatchMetrics: ...

    @abstractmethod
    def save_checkpoint(
        self, path: str | Path, *, trainer_state: dict[str, Any] | None = None
    ) -> None: ...

    @abstractmethod
    def load_checkpoint(self, path: str | Path) -> dict[str, Any] | None: ...

    def _require_adapter(self) -> Any:
        """返回已加载的模型适配器（子类可覆盖以提供具体实现）。"""
        raise NotImplementedError

    @property
    def parallel_degree(self) -> Any | None:
        """本进程的并行度（dp/tp/pp 的规模与秩）；未 setup 时为 ``None``。

        ★ 并行度的**单一真相源**在 ``flow/backend/parallel_degree.py::ParallelDegree``。
        这里是**后端对外**的读取口：训练循环据此分片，不再直接读模型适配器上的
        ``dp_size`` / ``dp_rank``（那是"adapter 一名三义"的第 2 义，已消歧）。
        """
        adapter = getattr(self, "_adapter", None)
        return getattr(adapter, "parallel", None) if adapter is not None else None


class GraspoFlowRuntime(GraspoFlowRuntimeBase):
    """Strict self-owned tensor-parallel runtime boundary.

    The production path uses PyTorch distributed directly and intentionally does
    not import Megatron, NeMo-RL, vLLM, Ray, DeepSpeed, DDP, FSDP, Accelerate,
    TransformerEngine, or Apex.
    """

    def __init__(self, config: GraspoConfig) -> None:
        self.config = config
        self.native_config = config.native
        self._adapter: Any | None = None

    @classmethod
    def from_config(cls, config: GraspoConfig) -> GraspoFlowRuntime:
        return cls(config)

    @property
    def rank(self) -> int:
        adapter = self._adapter
        if adapter is not None:
            return int(getattr(adapter, "rank", 0))
        return 0

    @property
    def tp_rank(self) -> int:
        adapter = self._adapter
        if adapter is not None:
            return int(getattr(adapter, "tp_rank", 0))
        return 0

    def validate(self) -> None:
        validate_native_runtime_config(self.config, self.native_config)
        assert_forbidden_runtime_modules_not_imported()

    def setup(self) -> None:
        self.validate()
        adapter_path = self.native_config.adapter
        module_name, sep, class_name = adapter_path.partition(":")
        if not sep:
            raise ValueError(
                "native.adapter 必须使用 'module:Class' 格式；"
                f"可用适配器：{', '.join(_AVAILABLE_ADAPTERS)}"
            )
        try:
            module = importlib.import_module(module_name)
            adapter_cls = getattr(module, class_name)
        except (ModuleNotFoundError, AttributeError) as exc:
            raise ValueError(
                f"无法加载适配器 {adapter_path!r}: {exc}；"
                f"可用适配器：{', '.join(_AVAILABLE_ADAPTERS)}"
            ) from exc
        self._adapter = adapter_cls(self.config)
        self._adapter.setup()

    def generate_group(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        rollout_group_size: int,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_prompt_length: int | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> NativeGeneration:
        return self._require_adapter().generate_group(
            messages=messages,
            tools=tools,
            rollout_group_size=rollout_group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            max_prompt_length=max_prompt_length,
            chat_template_kwargs=chat_template_kwargs,
        )

    def generate_groups(
        self,
        *,
        message_batches: list[list[dict[str, Any]]],
        tool_batches: list[list[dict[str, Any]] | None] | None = None,
        rollout_group_size: int,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_prompt_length: int | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> list[NativeGeneration]:
        return self._require_adapter().generate_groups(
            message_batches=message_batches,
            tool_batches=tool_batches,
            rollout_group_size=rollout_group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            max_prompt_length=max_prompt_length,
            chat_template_kwargs=chat_template_kwargs,
        )

    def generate_sample_groups(
        self,
        *,
        samples: list[Any],
        rollout_group_size: int,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_prompt_length: int | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> list[NativeGeneration]:
        return self._require_adapter().generate_sample_groups(
            samples=samples,
            rollout_group_size=rollout_group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            max_prompt_length=max_prompt_length,
            chat_template_kwargs=chat_template_kwargs,
        )

    def parse_completion(self, completion: str, sample: Sample) -> ParsedCompletion:
        return self._require_adapter().parse_completion(completion, sample)

    def sequence_log_probs(
        self, sequences: Any, attention_mask: Any, metadata: Any | None = None
    ) -> Any:
        return self._require_adapter().sequence_log_probs(
            sequences=sequences,
            attention_mask=attention_mask,
            metadata=metadata,
        )

    def train_batch(
        self,
        experiences: list[Experience],
        *,
        policy_ratio_clip_eps: float,
        max_grad_norm: float,
    ) -> TrainBatchMetrics:
        return cast(
            TrainBatchMetrics,
            self._require_adapter().train_batch(
                experiences=experiences,
                policy_ratio_clip_eps=policy_ratio_clip_eps,
                max_grad_norm=max_grad_norm,
            ),
        )

    def train_batch_sft(
        self,
        sft_batches: list[Any],  # SFTTokenized
        *,
        max_grad_norm: float,
    ) -> TrainBatchMetrics:
        return cast(
            TrainBatchMetrics,
            self._require_adapter().train_batch_sft(
                sft_batches,
                max_grad_norm=max_grad_norm,
            ),
        )

    def save_checkpoint(
        self, path: str | Path, *, trainer_state: dict[str, Any] | None = None
    ) -> None:
        self._require_adapter().save_checkpoint(path, trainer_state=trainer_state)

    def load_checkpoint(self, path: str | Path) -> dict[str, Any] | None:
        return self._require_adapter().load_checkpoint(path)

    def close(self) -> None:
        if self._adapter is not None:
            self._adapter.close()

    def is_primary(self) -> bool:
        adapter = self._adapter
        if adapter is None:
            return True
        return bool(adapter.is_primary())

    def _require_adapter(self) -> Any:
        if self._adapter is None:
            raise RuntimeError("GraspoFlow runtime is not set up")
        return self._adapter


def validate_native_runtime_config(config: GraspoConfig, native_config: Any | None = None) -> None:
    native = native_config or config.native
    if int(native.pp_size) < 1:
        raise ValueError("pp_size must be >= 1")
    if int(native.tp_size) < 1:
        raise ValueError("tp_size must be >= 1")
    if int(native.dp_size) < 1:
        raise ValueError("dp_size must be >= 1")
    # SP: TP>1 时自动启用（激活值沿序列维度分片，零额外通信量）
    # 显式 sequence_parallel: false 可强制禁用（调试用）
    if bool(native.sequence_parallel) and int(native.tp_size) < 2:
        raise ValueError("sequence_parallel requires tp_size >= 2")
    if int(native.pp_micro_batch_size) < 1:
        raise ValueError("native.pp_micro_batch_size must be >= 1")
    if int(native.micro_batch_size) < 1:
        raise ValueError(f"native.micro_batch_size must be >= 1, got {native.micro_batch_size}")
    if config.training.resume_from_checkpoint and config.lora.adapter_path:
        raise ValueError("training.resume_from_checkpoint and lora.adapter_path cannot both be set")
    if int(native.pp_max_inflight_microbatches) < 0:
        raise ValueError("native.pp_max_inflight_microbatches must be >= 0")
    if int(native.pp_rollout_p2p_timeout_sec) < 0:
        raise ValueError(
            "native.pp_rollout_p2p_timeout_sec must be >= 0 (0 disables the bounded PP "
            "rendezvous wait, which restores the pre-P6 unbounded hang)"
        )
    if int(native.pp_rollout_no_progress_sec) <= 0:
        raise ValueError(
            "native.pp_rollout_no_progress_sec must be >= 1 (the PP rollout "
            "no-progress watchdog is what bounds stalls the NCCL watchdog cannot see)"
        )
    if float(native.pp_rollout_logits_budget_gib) < 0:
        raise ValueError("native.pp_rollout_logits_budget_gib must be >= 0 (0 = auto)")
    _validate_native_pp_rollout_gate(config, native)
    _validate_pp_rollout_logits_budget(config, native)
    validate_rollout_sharding_config(config, native)


def validate_rollout_sharding_config(config: GraspoConfig, native: Any | None = None) -> None:
    """★ rollout 分卡（U-C）的**启动期 fail-closed 清单**（§11.2 / A-8）。

    每条失败都**点名该改哪个键**（宪法 §2.3 边界校验即防呆）；⛔ 绝不静默启动一个
    "切片拼不齐 / 有卡恒空 / 步边界不整除 / 本地 drop"的组合。

    | # | 条件 | 违反时 |
    |:--:|---|---|
    | 1 | ``G % m == 0`` | 各卡切片并集 ≠ 整组 G 条 ⇒ 决策输入不再是整组 |
    | 2 | ``G // m >= 1`` | 有 dp rank 一条 rollout 都不生成 ⇒ 日程必然不等 |
    | 3 | ``(Q · (G // m)) % micro_batch_size == 0`` | ``training.py`` 的 micro-batch 循环会**静默丢尾**（X-08） |

    ★ ``ReplayBuffer.limit``（本地 drop 会破坏"逐卡等长"）**不在此处校验**：它不是配置键
    —— ``trainer.py`` 硬编码 ``ReplayBuffer()``（``limit=0``）。该前提由 **trainer 侧**
    的运行期守卫机核（见 ``trainer.py::train`` 的 ``replay_buffer.limit`` 断言），
    本函数只负责**配置面**的 fail-closed。
    ★ 第 5 条（``m == dp_size``）在本函数里**天然恒真**（``native.dp_size`` 就是 ``m``）
    ⇒ 不另设校验（写了也只是同义反复）。★ ``G % m != 0`` 与 ``G // m < 1`` 由
    :func:`~graspo.flow.backend.native.assignment.rollouts_per_rank` 统一抛出
    （单一真相源，§1.4 —— ⛔ 配置层不再复制这条算式）。

    ★ **dp_size <= 1 ⇒ 全部短路**（单卡与 ``dp==1`` 的 PP 档行为逐位不变）。
    """
    native = native or config.native
    dp_size = int(getattr(native, "dp_size", 1) or 1)
    if dp_size <= 1:
        return
    group_size = int(config.training.rollout_group_size)
    queue_size = int(config.training.rollout_queue_batch_size)
    micro_batch_size = int(getattr(native, "micro_batch_size", 1) or 1)

    # ① + ②：量子合法性 —— 由配置层的**单一真相源**抛出（消息已点名两个键）。
    quantum = int(rollouts_per_rank(group_size, dp_size))

    # ③ 步边界整批量：`training.py` 的循环 `range(0, len(indices)-batch_size+1, batch_size)`
    #    会**丢尾**；`micro_batch_size == 1`（当前全部 RL 配方）时无影响，>1 时丢尾比例
    #    随 m 放大 ⇒ 显式失败。
    lane = queue_size * quantum
    if micro_batch_size > 0 and lane % micro_batch_size != 0:
        raise ValueError(
            f"rollout 分卡：每队列每卡条数 rollout_queue_batch_size × (rollout_group_size // "
            f"native.dp_size) = {queue_size} × {quantum} = {lane} 必须能被 "
            f"native.micro_batch_size ({micro_batch_size}) 整除，否则 native 的训练微批循环"
            "会静默丢弃尾巴（比例随 dp_size 放大）。请改 native.micro_batch_size、"
            "training.rollout_queue_batch_size、training.rollout_group_size 或 native.dp_size"
        )


def _validate_native_pp_rollout_gate(config: GraspoConfig, native: Any) -> None:
    """未验证组合 ``native + pp_size>1 + rollout`` 的**启动期**显式闸门（P6 c1）。

    为什么放在这里而不是配置加载（pydantic）：闸门要求的是"**启动期**拒绝"，
    且它只在 native 运行链路上有意义（``GraspoConfig`` 的加载期契约被既有 46 档
    与多个测试依赖，不动它 = 不改既有契约面，§2.3 收紧而非放宽）。

    为什么默认拒绝而不是"先跑着看"：该组合**从未有一档端到端通过**
    （矩阵 54 档里只有 T035/T036 命中，T036 从未跑、T035 两次实测分别被
    600s 超时掩盖与无界挂死）；默认放行等于把"能力缺口"伪装成"偶发 bug"。

    为什么不用环境变量/SKIP：那正是 §3.4 说的坏退路（让档位看起来通过）。
    这里是**显式配置预授权**：开关名、默认值、消费点各只有一处（§1.4）。
    """
    if not (native_pp_size := int(native.pp_size)) > 1:
        return
    if str(config.train_method) not in ROLLOUT_TRAIN_METHODS:
        return
    if bool(native.allow_unverified_pp_rollout):
        return
    raise RuntimeError(
        "native PP rollout is not end-to-end verified and is refused by default: "
        f"train_method={config.train_method!r} + native + pp_size={native_pp_size} "
        "runs a rollout through pipeline-parallel generation, which has never passed "
        "an end-to-end run (all 54 matrix tiers: only T035/T036 hit this combination, "
        "neither passed; the only current coverage is a CPU-mock unit test). "
        "Observed failure mode (defect P6, 2026-09-22): the run hangs after the first "
        "prefill, with no NCCL watchdog timeout (invisible to NCCL), i.e. an unbounded "
        "hang. To proceed you must opt in explicitly: set "
        "native.allow_unverified_pp_rollout=true (and expect a bounded failure thanks "
        "to native.pp_rollout_p2p_timeout_sec / native.pp_rollout_no_progress_sec), or run "
        f"pp_size=1, or use the msswift backend."
    )


#: ``model.torch_dtype`` → 每元素字节数。只覆盖本仓配置会出现的取值；
#: **未知取值 ⇒ 显式 WARNING 后跳过闸门**（宁可少一道围栏，不可猜错字节数）。
_DTYPE_BYTES: dict[str, int] = {
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "fp16": 2,
    "half": 2,
    "float32": 4,
    "fp32": 4,
    "float": 4,
    "float64": 8,
    "fp64": 8,
    "double": 8,
}

_logger = logging.getLogger(__name__)


def estimate_pp_rollout_logits_bytes(
    *, batch: int, positions: int, vocab_size: int, dtype_bytes: int
) -> int:
    """末 stage 在 rollout prefill 要物化的 logits 字节数（b3，**纯计算**、可单测）。

    ``positions`` 由 ``core.schema.PP_ROLLOUT_PREFILL_LAST_ONLY`` 决定：
    ``True`` ⇒ 1（b1 之后的实际行为），``False`` ⇒ ``data.max_prompt_length``
    （整条序列）。**同一个常量同时驱动行为与估算** ⇒ 不可能漂移。
    """
    for name, value in (
        ("batch", batch),
        ("positions", positions),
        ("vocab_size", vocab_size),
        ("dtype_bytes", dtype_bytes),
    ):
        if int(value) < 1:
            raise ValueError(
                f"estimate_pp_rollout_logits_bytes: {name} must be >= 1, got {value!r}"
            )
    return int(batch) * int(positions) * int(vocab_size) * int(dtype_bytes)


def read_model_vocab_size(model_path: str | Path) -> int | None:
    """从模型目录的 ``config.json`` 读词表大小；读不到返回 ``None``（不猜）。"""
    path = Path(model_path) / "config.json"
    try:
        import json

        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    candidates = [payload.get("vocab_size")]
    text_config = payload.get("text_config")
    if isinstance(text_config, dict):
        candidates.append(text_config.get("vocab_size"))
    for candidate in candidates:
        if isinstance(candidate, int) and candidate > 0:
            return int(candidate)
    return None


def resolve_pp_rollout_logits_budget_bytes(native: Any) -> int | None:
    """显式预算（GiB）或 auto（最小可见 GPU 总显存 × 50%）；无法估算 ⇒ ``None`` + WARNING。"""
    configured = float(native.pp_rollout_logits_budget_gib)
    if configured > 0:
        return int(configured * (1024**3))
    try:
        import torch
    except ImportError as exc:  # pragma: no cover — 本机无 torch 的环境
        _logger.warning(
            "PP rollout logits 预算闸门跳过：无 torch（%s）；显式设置 "
            "native.pp_rollout_logits_budget_gib 可恢复该围栏",
            exc,
        )
        return None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用")
        totals = [
            int(torch.cuda.get_device_properties(index).total_memory)
            for index in range(int(torch.cuda.device_count()))
        ]
        if not totals:
            raise RuntimeError("没有可见 GPU")
    except (RuntimeError, ValueError, OSError, AssertionError) as exc:
        _logger.warning(
            "PP rollout logits 预算闸门跳过：无法查询 GPU 显存（%s）；显式设置 "
            "native.pp_rollout_logits_budget_gib 可恢复该围栏",
            exc,
        )
        return None
    # 单张 logits 张量占到半张卡已经远超任何正常 run 的合理瞬态占用。
    return int(min(totals) * 0.5)


def _validate_pp_rollout_logits_budget(config: GraspoConfig, native: Any) -> None:
    """PP rollout prefill 的末 stage logits 显存预算闸门（b3，§2.3 启动期 fail-closed）。

    形状口径（与代码行为共用常量，§1.4）：

    * ``batch = training.rollout_queue_batch_size × training.rollout_group_size``
      —— 与 ``ReplayBuffer`` 口径同一个乘积（trainer 每批 rollout 的样本数 × G）；
    * ``positions = 1``（``PP_ROLLOUT_PREFILL_LAST_ONLY``）否则 ``data.max_prompt_length``；
    * ``vocab`` 取自 ``{model.model_path}/config.json``（Qwen3.5-VL 嵌在 ``text_config`` 下）。

    **为什么要有它**（实测事故）：末 stage 曾对整条序列做 ``norm+lm_head`` ⇒
    T035 形状 `(64, 8192) × 248320 × 2B ≈ 232 GiB`（即便按实测 prompt 2382 也有 ~75 GiB），
    80GB 卡物理不可能 ⇒ OOM 死（被 WORLD barrier 掩盖成 600s）或卡在分配器路径
    ⇒ 对端无界挂死。b1 修好后它是**回归围栏**：把这条估算关回去就当场被拒。
    """
    if int(native.pp_size) <= 1:
        return
    if str(config.train_method) not in ROLLOUT_TRAIN_METHODS:
        return
    vocab_size = read_model_vocab_size(config.model.model_path)
    dtype_bytes = _DTYPE_BYTES.get(str(config.model.torch_dtype).strip().lower())
    if vocab_size is None or dtype_bytes is None:
        _logger.warning(
            "PP rollout logits 预算闸门跳过：无法从 %s/config.json 读 vocab_size（或 "
            "torch_dtype=%r 未知）；这是**显式**跳过，不是静默放行",
            config.model.model_path,
            config.model.torch_dtype,
        )
        return
    batch = int(config.training.rollout_queue_batch_size) * int(config.training.rollout_group_size)
    positions = 1 if PP_ROLLOUT_PREFILL_LAST_ONLY else int(config.data.max_prompt_length)
    estimate = estimate_pp_rollout_logits_bytes(
        batch=batch, positions=positions, vocab_size=vocab_size, dtype_bytes=dtype_bytes
    )
    budget = resolve_pp_rollout_logits_budget_bytes(native)
    if budget is None:
        return
    if estimate > budget:
        raise RuntimeError(
            "native PP rollout prefill would materialize "
            f"~{estimate / 1024**3:.1f} GiB of last-stage logits "
            f"(batch={batch} × positions={positions} × vocab={vocab_size} × "
            f"{dtype_bytes}B), above the budget {budget / 1024**3:.1f} GiB "
            f"(native.pp_rollout_logits_budget_gib="
            f"{float(native.pp_rollout_logits_budget_gib):g}, 0=auto). "
            "position count comes from core.schema.PP_ROLLOUT_PREFILL_LAST_ONLY="
            f"{PP_ROLLOUT_PREFILL_LAST_ONLY}. Reduce training.rollout_queue_batch_size / "
            "training.rollout_group_size / data.max_prompt_length, or raise the budget "
            "explicitly if this estimate is wrong for your setup."
        )


def assert_forbidden_runtime_modules_not_imported() -> None:
    imported = [name for name in FORBIDDEN_RUNTIME_MODULES if name in sys.modules]
    if imported:
        raise RuntimeError(
            "native runtime must not import forbidden frameworks: " + ", ".join(imported)
        )
