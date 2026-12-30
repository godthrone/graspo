"""MsSwift RL(GRPO) 后端：在 ms-swift ``GRPOTrainer`` 上注入 graspo ``ripple`` 算法核。

**职责边界（宪法 §1.1 一事一责）**

- **本模块**：msswift 后端的 **RL(GRPO) 训练器**——把 graspo 的算法核（``ripple``）
  接进 ms-swift 的 GRPO 训练循环，并提供 ``graspo.backends`` 注册表需要的训练器门面。
- **不负责**：参数映射（``_config_mapping.py``）、数据集转换（``dataset.py``）、
  奖励适配（``reward.py``）、SFT（``sft_trainer.py``）。

**接入路线（决策 D6：Python API 作库，非 CLI 透传）**

``import swift`` 作库，通过 ms-swift 的公开扩展点 ``TrainerFactory.TRAINER_MAPPING``
把 ``graspo`` 的 GRPO 训练器挂到 ``rlhf_type='grpo'`` 上，再用
``swift.pipelines.rlhf_main`` 的等价入口 ``SwiftRLHF`` 跑训练。整条链路在本进程内完成：
**没有子进程、没有 shell、不把 graspo YAML 喂给 ms-swift CLI**（ms-swift 不认识它）。

**实测 API 事实（T1 复验，ms-swift 4.5.3，2026-09-16）**

- ``swift.llm`` 子模块**不存在**（4.3.2 与 4.5.3 均实测缺失）→ 决策 D6 写作时的
  ``from swift.llm import ...`` 已失效。实际入口是 ``swift.pipelines``（``sft_main`` /
  ``rlhf_main``）、``swift.rlhf_trainers.GRPOTrainer``、``swift.trainers.TrainerFactory``。
- ``RLHFArguments.rlhf_type`` 是 ``Literal[...]``，**不接受** ``graspo_grpo`` 这类自定义名
  → 因此 Graspo 训练器挂在 ``'grpo'`` 键上，且只在本次运行的上下文内生效、退出即还原
  （见 :func:`registered_trainer_class`）。

**四个重写方法（D6 / M1）**

| 方法 | 注入内容 |
|---|---|
| ``_score_completions`` | 父类 ms-swift 奖励打分之后，追加 graspo
**字符级结构标注**（S/V/T/W/E/D） |
| ``_compute_advantages`` | 父类标量 advantage 之后，按 rollout group 计算 graspo
**token 级 advantage** |
| ``_postprocess_batch`` | 用 graspo per-token advantage **覆盖** ``grpo_batch.advantages`` |
| ``_compute_loss_and_metrics`` | 用 ``GraspoAlgorithmCore.compute_loss`` 替换内置 loss，
**修复 ratio 恒 1** |

**ratio 恒 1 是什么 bug（必须说清楚，否则"修好了"无从验证）**

修复前（E1 遗留代码 ``trainer.py:114``）传给 loss 的两个张量是**同一个对象**
（``log_probs=grpo_batch.old_per_token_logps`` 且 ``old_log_probs=同一个``），
于是 ``ratio = exp(logp − logp) ≡ 1.0``，PPO-clip 的两个分支完全相同、
裁剪永不触发、策略梯度退化为"advantage 加权和"。

修复后：``log_probs`` 取**当前策略前向**（``_get_per_token_logps_and_entropies(model, …)``），
``old_log_probs`` 取 ms-swift 在 rollout/前一批算出的基线。两者不再恒等，
ratio 随之 ≠ 1，并以 ``graspo/ratio_*`` 指标落进 ms-swift 的日志。
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections import Counter, OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

from graspo.flow.backend.msswift._config_mapping import graspo_to_ms_swift_argv, launcher_env
from graspo.flow.backend.msswift._empty_completion_window import repair_empty_completion_window
from graspo.flow.backend.msswift._logps_shape_guard import check_logps_shapes
from graspo.flow.backend.msswift.dataset import prepare_ms_swift_dataset
from graspo.flow.backend.msswift.reward import (
    GRASPO_REWARD_NAME,
    GRASPO_TARGETS_COLUMN,
    register_graspo_reward,
)
from graspo.flow.adapter.contract import (
    AlignmentError,
    IncompleteGroupError,
    RolloutGroup,
    assert_complete_group,
)
from graspo.flow.backend.msswift.alignment import keyed_rows_from_table
from graspo.flow.backend.msswift.token_column_alignment import align_text_tokens_to_columns
from graspo.ripple.per_prompt_norm import completion_token_ids
from graspo.flow.backend.msswift.per_prompt_norm import (
    DIAGNOSTIC_KEYS,
    attach_row_answer_positions,
    prompt_unit_norm_row_weights,
    row_answer_positions,
)
from graspo.flow.backend.msswift.retry import plan_resample
from graspo.ripple.annotation.char_tag import CharTag
from graspo.ripple.group_decision import has_trainable_tokens

logger = logging.getLogger(__name__)

#: ★ P0：本 step advantage 掌控状态的三态取值（指标里逐态各占一条序列，一眼可分）。
#: ``injected_nonzero``：graspo 注入，且有可训练组（优势里有真实信号）；
#: ``injected_zero``：graspo 注入，但**整批组都被判不该训** ⇒ 显式全 0（不训练）；
#: ``fallback``：本批**没有任何组可判**（缺标注 / 缺 tokenizer）⇒ 优势清零 + loss 显式置 0。
#: ⛔ 三种情形都不允许父类的标量 z-score advantage 进入 loss（那正是 P0 的 bug 面）。
ADVANTAGE_STATE_INJECTED_NONZERO = "injected_nonzero"
ADVANTAGE_STATE_INJECTED_ZERO = "injected_zero"
ADVANTAGE_STATE_FALLBACK = "fallback"

#: ms-swift 缺失时的统一提示（单一真相源，不在别处再写一份）。
MS_SWIFT_RL_PREREQUISITE = (
    "backend='msswift' RL(GRPO) requires the ms-swift package "
    "(pip install graspo[msswift] / pip install ms-swift). "
    "Native RL is fully available: set backend: native in the YAML."
)

try:  # pragma: no cover - 分支取决于运行环境是否装了 ms-swift
    from swift.rlhf_trainers import GRPOTrainer as _MsSwiftGRPOTrainerBase
except ImportError:  # ms-swift 未安装：模块仍可导入，实例化时才给出精确错误
    _MsSwiftGRPOTrainerBase = object  # type: ignore[assignment,misc]


def _require_ms_swift() -> None:
    """ms-swift 未安装时抛出精确可操作的 ``RuntimeError``（不静默降级）。"""
    if _MsSwiftGRPOTrainerBase is object:
        raise RuntimeError(MS_SWIFT_RL_PREREQUISITE)


class GraspoMsSwiftGRPOTrainer(_MsSwiftGRPOTrainerBase):  # type: ignore[misc,valid-type]
    """ms-swift ``GRPOTrainer`` 子类：保留 ms-swift 的训练循环与基础设施，只替换算法。

    Args:
        graspo_config: ``GraspoConfig`` 实例，由 :class:`GraspoMsSwiftRlhfPipeline`
            通过 ``_get_trainer_kwargs`` 显式注入（不用全局变量、不用环境变量——
            宪法 §2.2 显式即防呆）。
        *args / **kwargs: 原样交给 ``GRPOTrainer``（model / ref_model / args / template /
            train_dataset / reward_funcs / …）。
    """

    def __init__(self, *args: Any, graspo_config: Any = None, **kwargs: Any) -> None:
        """按注入的 graspo 配置装配 ``GRPOTrainer`` 包装（§2.2 显式即防呆）。

        Args:
            *args: 原样交给 ``GRPOTrainer``。
            graspo_config: ``GraspoConfig`` 实例（必填，由 pipeline 注入）。
            **kwargs: 原样交给 ``GRPOTrainer``（model / ref_model / args / template /
                train_dataset / reward_funcs / …）。
        """
        _require_ms_swift()
        if graspo_config is None:
            raise ValueError(
                "graspo_config is required for GraspoMsSwiftGRPOTrainer — construct it via "
                "GraspoMsSwiftRlhfPipeline (which injects the graspo config), not directly."
            )
        self._graspo_config = graspo_config
        # 算法核与 native 同源（ripple.algorithm_core），此处只做装配，不重复实现（§1.1/§1.3）。
        from graspo.ripple.algorithm_core import GraspoAlgorithmCore

        self._graspo = GraspoAlgorithmCore(
            reward_config=graspo_config.reward,
            policy_ratio_clip_eps=graspo_config.training.policy_ratio_clip_eps,
        )
        # per-sample 派生状态：键用 request_id（随样本跨 SP gather 一起走，见 _sample_key）。
        self._graspo_annotations: dict[str, Any] = {}
        # completion 文本必须在 `_score_completions` 阶段就抓下来：
        # `_prepare_batch_inputs` 会把 assistant 消息的 content **原地替换成 token ids**
        # （`rlhf_trainers/utils.py:encode_sample` → `replace_assistant_response_with_ids`），
        # 而 `_compute_advantages` / `_postprocess_batch` 都在那之后运行——晚一步就只能
        # 拿到 token id 列表（实测踩过：拿 `str([1,2,3])` 去做字符级标注 → 全 0 优势）。
        self._graspo_completion_text: dict[str, str] = {}
        self._graspo_token_advantages: dict[str, list[float]] = {}
        #: ★ 每题梯度单位范数用：``{样本键: 组实例键}``（题级身份，见 :func:`_graspo_group_key`）。
        #: ⛔ 分桶**不许**用样本键 ``_sample_key``：它优先 ``request_id``（逐条 completion 的
        #: uuid4）⇒ 同一题的 8 行会变成 8 个桶，「每题一个标量」退化成「每条一个标量」
        #: （2026-12-23 真机实测：``per_prompt_norm_groups=8`` 而 ``groups_seen=1``，
        #: ``|G_RL|`` 掉到 2.9e-07、loss −1.006e+06）。复位点在
        #: ``_compute_graspo_token_advantages``（每批一次），填充点同处。
        self._graspo_sample_group_keys: dict[str, str] = {}
        #: ★ P0：本 batch 被 ``classify_group`` 判为**不该训**（perfect_skip / retry / invalid）
        #: 的样本键。这些样本没有训练信号，但优势必须由 graspo **显式写成 0**——改前这里
        #: 什么都不记，整批被判跳过时 ``_overwrite_advantages`` 直接早退、父类的标量 z-score
        #: advantage 接管（实测 2000 次 loss 调用里 48 次如此，且是全 run 梯度最大的一批：
        #: |loss| 最高 2.474，正常路径 0.777）。
        self._graspo_skipped_keys: set[str] = set()
        #: ★ P5/retry：每条样本的真实重试次数（旧实现硬编码 0）。
        #: 键是**组实例身份**（见 :func:`_graspo_group_key`），每批在
        #: ``_score_completions`` 里复位 ⇒ 它记的是"本批这个组被重采样了几次"。
        self._graspo_retry_counts: dict[str, int] = {}
        #: ★ 缺陷 B（2026-11-24）：本批被 retry 谓词标成「要重采样」的组实例。
        #: 重采样结束后仍存活 ⇒ 预算耗尽（判 INVALID 并记账），见
        #: ``_graspo_settle_retry_outcome``。
        self._graspo_retry_pending_groups: set[str] = set()
        #: 本批**被丢弃的旧组数**（重采样真的发生了 ⇒ 指标里可见）。
        self._graspo_retry_resampled_groups: int = 0
        #: 本批**重采样预算耗尽**的组数（⇒ 下游 ``classify_group`` 判 INVALID 并记账）。
        self._graspo_retry_exhausted_groups: int = 0
        self._graspo_injection_failures: int = 0
        # 组决策台账（G3 有效性缺口）：本 rollout batch 内每个 group 的 classify_group 结果。
        # 复位点在 `_compute_graspo_token_advantages`（每个 batch 一次），
        # 消费点是 `_overwrite_advantages`（跳过训练）与 `_record_ratio_metrics`（指标）。
        self._graspo_group_decisions: list[Any] = []
        #: ★ P5：本批**按 token 判据跳过**的组数（没有任何非零 advantage 的 token）。
        #: 转正后 ``decision.should_train`` 恒真（组判据退出）⇒ 跳过只能由 token 判据给出，
        #: 这一条才是"该跳的组跳了没"的读数（复位点同 `_graspo_group_decisions`）。
        self._graspo_no_trainable_token_groups: int = 0
        #: 本 step 是否真的把 graspo token 级 advantage 注进了 loss。false 时
        #: ``graspo/advantage_abs_mean`` 读的是 **ms-swift 的标量 advantage**（回退路径），
        #: 不是 graspo 的值——这个区分必须显式（E3 实测：两者会被混读）。
        self._graspo_advantages_injected: bool = False
        #: ★ P0：本 step 的优势掌控状态，三态取 ``ADVANTAGE_STATE_*``（指标里逐态可见）。
        #: 只有 ``fallback`` 意味着"没有任何组可判"（缺标注/缺 tokenizer）——
        #: 那一步的 loss 会被显式置 0（见 ``_compute_loss_and_metrics``），不回退到父类。
        self._graspo_advantage_state: str = ADVANTAGE_STATE_FALLBACK
        super().__init__(*args, **kwargs)

    # ── 重写 1：评分 ──────────────────────────────────────────────────────

    def _score_completions(self, samples: list[Any]) -> list[Any]:
        """父类奖励打分 + graspo 字符级结构标注（S/V/T/W/E/D）。

        ★ 缺陷 B：``super()`` 内部会跑**动态重采样**（``_dynamic_sampling`` ⇒
        ``compute_std``），而 graspo 的 retry 谓词就在那里读标注 ⇒ 评分**之前**必须先把
        标注补齐（否则本批第一轮的组无法判定，retry 又退回"静默 skip"）。重采样换进来的
        新 completion 由 :meth:`_graspo_retry_resample_flags` 在现场补标注。
        """
        self._ensure_annotations(samples)
        self._graspo_retry_counts = {}
        self._graspo_retry_pending_groups = set()
        self._graspo_retry_resampled_groups = 0
        self._graspo_retry_exhausted_groups = 0
        samples = super()._score_completions(samples)
        self._ensure_annotations(samples)
        return samples

    # ── 重写 2：优势计算 ──────────────────────────────────────────────────

    def _compute_advantages(
        self,
        samples: list[Any],
        rewards_per_func: Any,
        batch_encoded_inputs: list[dict[str, Any]],
    ) -> Any:
        """父类标量 advantage + graspo 按 rollout group 的 token 级 advantage。

        顺序有意为之：``super()`` 先跑（它可以改写 ``samples``——DAPO 动态采样会
        重采样），graspo 再基于**它返回的**样本列表算 token 级 advantage，
        与 ``_postprocess_batch`` 拿到的是同一份列表。
        """
        scalar_advantages = super()._compute_advantages(
            samples, rewards_per_func, batch_encoded_inputs
        )
        self._compute_graspo_token_advantages(samples, rewards_per_func)
        return scalar_advantages

    # ── 重写 3：后处理 ────────────────────────────────────────────────────

    def _postprocess_batch(
        self,
        samples: list[Any],
        batch_encoded_inputs: list[dict[str, Any]],
    ) -> None:
        """父类后处理之后，用 graspo per-token advantage 覆盖 ``grpo_batch.advantages``。"""
        super()._postprocess_batch(samples, batch_encoded_inputs)
        self._overwrite_advantages(samples, batch_encoded_inputs)

    # ── 重写 4：损失与指标 ────────────────────────────────────────────────

    def _compute_loss_and_metrics(
        self,
        model: Any,
        model_inputs: dict[str, Any],
        grpo_batch: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """用 ``GraspoAlgorithmCore.compute_loss`` 替换 ms-swift 内置 GRPO loss。

        **与父类的区别**：``log_probs`` 取**当前策略前向**（而非旧策略的副本），
        因此 ``ratio = exp(logp_cur − logp_old)`` 不再恒等于 1。

        ★ P0：graspo 没有掌控本步优势时（``_graspo_advantages_injected=False``），
        loss 被**显式置 0**——不许"没有 graspo 优势"变成"按父类标量优势训练"。
        """
        per_token_logps, _entropies = self._get_per_token_logps_and_entropies(
            model, model_inputs, grpo_batch, compute_entropy=False
        )
        completion_mask = grpo_batch.completion_mask
        old_per_token_logps = grpo_batch.old_per_token_logps
        if old_per_token_logps is None:
            # 透明退路（§3.2）：没有旧策略基线时 ratio ≡ 1 是数学必然，不是被掩盖的 bug。
            # 必须让用户知道 PPO 裁剪此刻未生效。
            logger.warning(
                "graspo: grpo_batch.old_per_token_logps is None — falling back to the current "
                "forward as the PPO baseline, so the importance ratio is identically 1.0 for this "
                "step and clipping cannot trigger. Enable a rollout logprob source (e.g. vLLM "
                "rollout) to get a real ratio."
            )
            old_per_token_logps = per_token_logps.detach()

        advantages = grpo_batch.advantages
        if advantages is None:
            raise RuntimeError(
                "grpo_batch.advantages is None — graspo loss needs per-token advantages; "
                "this indicates _postprocess_batch did not run (ms-swift API drift?)."
            )

        # ★ 每题梯度单位范数（``training.per_prompt_unit_norm``，默认关）：这一步的
        #   逐行权重 = 1/|G_RL,题|。取 π 必须**单独跑一次前向**（上游只把 per-token logps
        #   交回来）——原因与边界逐条写在 ``msswift/per_prompt_norm.py`` 的模块 docstring 里。
        row_weights = None
        if _per_prompt_unit_norm_enabled(self) and getattr(
            self, "_graspo_advantages_injected", False
        ):
            row_weights, norm_stats = prompt_unit_norm_row_weights(
                model,
                model_inputs,
                grpo_batch,
                temperature=float(self._graspo_config.training.temperature),
                padding_free=bool(getattr(getattr(self, "template", None), "padding_free", False)),
                tokenizer=self._resolve_tokenizer(),
            )
            self._record_per_prompt_norm_metrics(norm_stats)

        loss = self._graspo.compute_loss(
            per_token_logps,
            old_per_token_logps,
            advantages,
            completion_mask,
            row_weights=row_weights,
        )
        # ★ P0：没有任何组可判时**显式跳过这一步**（loss = 0），而不是静默地按父类
        #   标量 advantage 训练。`loss * 0.0` 保留计算图 ⇒ 反传得到零梯度，
        #   训练循环（梯度累积 / 除 steps）不会因"没有可反传的 loss"而崩。
        if not getattr(self, "_graspo_advantages_injected", False):
            loss = loss * 0.0
        self._record_ratio_metrics(
            per_token_logps, old_per_token_logps, completion_mask, advantages, loss
        )

        mode = "train" if self.model.training else "eval"
        token_count = completion_mask.sum().clamp(min=1.0)
        return loss, {
            "mode": mode,
            "entropy": {},
            "completion_mask": completion_mask,
            "completion_token_count": token_count,
        }

    # ── 集成层修复：没有可训练位置的 micro-batch（只修形状契约，不改数值语义）──

    def _get_per_token_logps_and_entropies(
        self,
        model: Any,
        model_inputs: dict[str, Any],
        grpo_batch: Any,
        compute_entropy: bool = False,
        origin_data: Any = None,
    ) -> Any:
        """父类实现 + 入口处修"无有效 token 批"的形状契约（**不改数值语义**）。

        为什么在 graspo 侧做（宪法 §1.2：不改上游，只在扩展点适配）：上游
        ``grpo_trainer.py:1570/1573`` 的两处切片在 ``S ≤ L`` 时行数/列数差 1；而
        ``logits_to_keep`` 的上游口径（``utils.py:2170``）对"全 ``-100`` 的行"会退化成
        ``S``。本覆写在上游那两处切片**之前**把"一个可训练位置都没有"的批的窗口收窄
        （把该批本就不存在的 completion 区变成"任意宽度都等价"的形状）。

        **为什么这不是算法判断**：判据是"该批 completion_mask 是否全 False"（一个形状/
        内容层面的可训练位置计数），不是"这条样本算不算有效答案"（那由组级
        ``classify_group`` 决定，本轮一行不改）。奖励、标注、优势、loss 公式全部不动。

        **正常批逐字节不变**：判据不成立时本方法**零赋值**，走同一条 ``super()`` 调用。

        判据与安全论证见 :mod:`graspo.flow.backend.msswift._empty_completion_window`。
        形状守卫（``_get_logps_via_local_forward``）保留为兜底断言，两者判的不是同一件事。
        """
        input_ids = model_inputs.get("input_ids") if isinstance(model_inputs, dict) else None
        if hasattr(input_ids, "shape") and len(input_ids.shape) >= 1:
            repaired = repair_empty_completion_window(grpo_batch, int(input_ids.shape[-1]))
            if repaired is not None:
                logger.info(
                    "graspo: this micro-batch has no trainable position (empty/malformed "
                    "response) — narrowing the completion window so the upstream logps slicing "
                    "stays shape-consistent: %s",
                    repaired,
                )
        return super()._get_per_token_logps_and_entropies(
            model,
            model_inputs,
            grpo_batch,
            compute_entropy=compute_entropy,
            origin_data=origin_data,
        )

    # ── 守卫：per-token logps 的形状自洽（fail-closed，只报错不改数值）──────

    def _get_logps_via_local_forward(
        self,
        model: Any,
        model_inputs: dict[str, Any],
        logits_to_keep: int,
        input_ids: Any,
        compute_entropy: bool = False,
    ) -> Any:
        """父类实现 + 进入两处切片前做形状守卫（**不改数值**）。

        为什么在 graspo 侧做（宪法 §1.2：不改上游，只在扩展点适配）：

        ms-swift 4.5.3 ``swift/rlhf_trainers/grpo_trainer.py:1570/1573`` 的两处切片，在
        "本次前向序列长度 ``S ≤ logits_to_keep``" 时行数/列数**恰好差 1**，随后在
        ``trl.trainer.utils.selective_log_softmax`` 的 gather 处抛一个不含张量语义的
        ``RuntimeError: Size does not match at dimension 0 ...``（T037 实测签名：
        ``expected index [2382, 1] to be no larger than self [2381, 248320]``）。
        守卫把同一个失败提前成带六个量与 file:line 的 :class:`LogpsShapeGuardError`。

        判据的推导见 :mod:`graspo.flow.backend.msswift._logps_shape_guard`。
        """
        check_logps_shapes(
            input_ids=input_ids,
            logits_to_keep=int(logits_to_keep),
            padding_free=bool(getattr(self.template, "padding_free", False)),
            is_multimodal=bool(getattr(self, "is_multimodal", False)),
            dynamic_num_samples=bool(getattr(self, "dynamic_num_samples", False)),
            model=model,
        )
        return super()._get_logps_via_local_forward(
            model, model_inputs, logits_to_keep, input_ids, compute_entropy=compute_entropy
        )

    # ── 重写 5：retry（★ 缺陷 B：RETRY 必须真的重采样，而不是静默 skip）──────────

    def compute_std(self, samples: list[Any], rewards_per_func: Any) -> Any:
        """★ 把上游 DAPO 的「组内 reward std == 0」谓词换成 graspo 的 ``GroupDecision.RETRY``。

        ## 修的是什么（2026-11-24 裁定）

        负责人原话：

            「这啥情况？retry 应该是重新 rollout 一组，之前的组不要了才对，改了。」

        改前：``classify_group`` 判出 ``RETRY`` 只意味着"本批不训"——``_graspo_retry_counts``
        从初始化到结束**从未被写入**（旧代码里它是只读的），于是 ``retry_count`` 恒 0 ⇒
        既不可能升级成 ``INVALID``，也**从不重新 rollout**。零方差组（模型一致做错）因此被
        **静默扔掉**，实测占比 25% → 40% → 100%，崩坏后没有任何机制能把它拉回来。

        改后：重采样**复用上游现成的 DAPO 重采样机制**（``_dynamic_sampling``，全卡对称、
        替换而非追加），只把它的谓词换掉——上游把 ``std == 0`` 的组视作"没区分度、换一批"，
        graspo 把 ``RETRY`` 的组视作同一件事。返回 ``0`` 就是"这组要换掉"。

        ⛔ 不改判据/阈值（``classify_group`` 一字未动）：本方法只决定**把判定结果交给谁**。
        ⛔ 不改 ``action_mask`` / advantage 取值。

        **多卡**：``compute_std`` 的入参表是**全局** ``[N_global]``（上游 ``rewards`` 是
        gather 后的表，见其 ``repeat_interleave`` 与 ``request_ids`` 分支），而本进程只有
        自己的切片 ⇒ 逐样本标志必须按**同一行序**（rank-major + 本地 rollout 序）拼成全局。
        """
        import torch

        std = super().compute_std(samples, rewards_per_func)
        flags = self._graspo_retry_resample_flags(samples, rewards_per_func)
        if flags is None:
            return std
        if _process_group_world_size() > 1:
            # 与奖励表**同一个行序**（rank-major + 本地 rollout 序）——同一 helper，
            # 不另发明一种拼法（I2）。
            blocks = _all_gather_sample_blocks(
                [
                    (_sample_key(sample), bool(flag))
                    for sample, flag in zip(samples, flags, strict=True)
                ]
            )
            flags = [flag for block in blocks for _key, flag in block]
        if len(flags) != int(std.numel()):
            # 长度对不上 = 行序假设被破坏。不猜、不放宽：保持上游行为（不重采样），
            # 并把这件事**说出来**（静默降级正是本缺陷的成因）。
            logger.warning(
                "graspo: retry 谓词的行序与 std 表不一致（%d 个标志 vs %d 行）——本批 retry "
                "退回上游原始谓词，**不重采样**；请查行序契约（I2）",
                len(flags),
                int(std.numel()),
            )
            return std
        keep = torch.tensor(
            [0.0 if flag else 1.0 for flag in flags],
            dtype=std.dtype,
            device=std.device,
        )
        return std * keep

    def _dynamic_sampling(self, samples: list[Any], rewards_per_func: Any) -> Any:
        """上游重采样之后再落账：谁真的被换掉了、谁的预算耗尽了。

        上游的循环一轮轮地把 ``std == 0``（= graspo ``RETRY``）的组丢掉、换新一批进来，
        最多 ``max_resample_times`` 轮；**换不到**时它会退回原始批（原样返回零方差组）。
        于是"预算耗尽"这件事在上游是**静默**的（只有一条 warning），本方法把它变成可对账
        的数字 + 让下游判 ``INVALID``（见 :meth:`_graspo_settle_retry_outcome`）。
        """
        result = super()._dynamic_sampling(samples, rewards_per_func)
        fresh = result[0] if isinstance(result, (tuple, list)) and result else samples
        self._graspo_settle_retry_outcome(fresh)
        return result

    def _graspo_retry_resample_flags(
        self, samples: list[Any], rewards_per_func: Any
    ) -> list[bool] | None:
        """逐样本标志：``True`` ⇒ 它所属的组要交给上游重采样（旧组丢弃、换新一组）。

        ``None`` ⇒ 本批无法判定（缺 tokenizer / 缺标注 / 没有一组可判），调用方保持上游行为。

        **预算与计数都在这里落**（这是 ``_graspo_retry_counts`` 唯一的写点）：
        ``replace`` 的组计数 +1 并进 ``_graspo_retry_pending_groups``；``exhausted`` 的组
        把计数顶到上限（⇒ 下游 ``classify_group`` 的 ``retry_count < rollout_max_retries``
        不再成立 ⇒ 判 ``INVALID`` 并记账，⛔ 不再静默 skip）。
        """
        if not getattr(self, "_graspo_config", None):
            return None
        groups = _rollout_groups(samples, int(getattr(self, "num_generations", 1) or 1))
        rewards = _group_rewards(samples, rewards_per_func, getattr(self, "reward_weights", None))
        records = self._graspo_classify_groups(groups, rewards)
        if all(record is None for record in records):
            return None
        keys = [_graspo_group_key(group) for group in groups]
        counts = [int(self._graspo_retry_counts.get(key, 0)) for key in keys]
        max_attempts = int(self._graspo_config.training.rollout_max_retries) + 1
        plan = plan_resample(
            [None if record is None else record.decision for record in records],
            counts,
            max_attempts=max_attempts,
        )
        replace = set(plan.replace)
        for index in plan.replace:
            self._graspo_retry_counts[keys[index]] = counts[index] + 1
            self._graspo_retry_pending_groups.add(keys[index])
        for index in plan.exhausted:
            self._graspo_retry_counts[keys[index]] = max_attempts - 1
            self._graspo_retry_pending_groups.add(keys[index])
        flags: list[bool] = []
        for index, group in enumerate(groups):
            flags.extend([index in replace] * len(group))
        return flags

    def _graspo_settle_retry_outcome(self, final_samples: list[Any]) -> None:
        """重采样结束后落账：被丢弃的旧组数 / 预算耗尽仍存活的组。

        「预算耗尽」= 本批已把它标成要重采样，但上游换完一轮后它**还在**（上游
        ``max_resample_times`` 用完 ⇒ 退回原始批）。这类组把计数顶到上限，于是下游
        ``classify_group`` 判 ``INVALID``（转正后只剩空 rewards 这一种）⇒ 进
        ``_graspo_skipped_keys`` 台账并记 warning。
        ⛔ 这是"不许静默 skip"的落点：无论换没换到，都会留下数字。
        """
        pending = set(self._graspo_retry_pending_groups)
        if not pending:
            return
        survivors = {
            _graspo_group_key(group)
            for group in _rollout_groups(
                final_samples, int(getattr(self, "num_generations", 1) or 1)
            )
        }
        exhausted = sorted(pending & survivors)
        resampled = len(pending - survivors)
        self._graspo_retry_resampled_groups += resampled
        self._graspo_retry_exhausted_groups += len(exhausted)
        max_attempts = int(self._graspo_config.training.rollout_max_retries) + 1
        for key in exhausted:
            self._graspo_retry_counts[key] = max_attempts - 1
        if exhausted:
            logger.warning(
                "graspo: retry — %d 个组已重新 rollout（旧组丢弃），%d 个组**重采样预算耗尽**"
                "（上游 max_resample_times=%s 轮内没换到有区分度的组）⇒ 判 INVALID 并记账",
                resampled,
                len(exhausted),
                getattr(self, "max_resample_times", None),
            )
        elif resampled:
            logger.info(
                "graspo: retry — %d 个零方差/不可解析组已重新 rollout（旧组丢弃）", resampled
            )

    def _graspo_classify_groups(
        self, groups: list[list[Any]], rewards: dict[str, float]
    ) -> list[_GroupDecisionRecord | None]:
        """逐组 ``classify_group``（★ 单一真相源：retry 谓词与优势注入共用同一份判定）。

        Args:
            groups: 本进程的 rollout 组（``_rollout_groups`` 的输出）。
            rewards: ``{sample_key: reward}``（``_group_rewards`` 的输出）。

        Returns:
            与 ``groups`` 对齐的列表；``None`` = 该组**不适格**（缺标注 / 缺 targets /
            格式混杂，已记警告）⇒ 调用方按"无法判定"处理（既不重采样也不训）。
        """
        self._ensure_annotations([sample for group in groups for sample in group])
        records: list[_GroupDecisionRecord | None] = []
        for group in groups:
            keys = [_sample_key(sample) for sample in group]
            if not all(key in self._graspo_annotations for key in keys):
                self._warn_injection(f"incomplete graspo annotations for group {keys}")
                records.append(None)
                continue
            if any(_sample_targets(sample) is None for sample in group):
                self._warn_injection(f"missing {GRASPO_TARGETS_COLUMN!r} in group {keys}")
                records.append(None)
                continue
            format_types = {_format_type(sample) for sample in group}
            if len(format_types) > 1:
                self._warn_injection(
                    f"mixed format_type within group {keys}: {sorted(format_types)}"
                )
                records.append(None)
                continue
            annotations = [self._graspo_annotations[key] for key in keys]
            group_rewards = [float(rewards.get(key, 0.0)) for key in keys]
            content_scores = [
                1.0 if _is_structurally_annotated(ann) else 0.0 for ann in annotations
            ]
            best = max(range(len(keys)), key=lambda index: group_rewards[index])
            # ★ P5/retry：重试次数按**组实例**取（键见 `_graspo_group_key`）——重采样阶段
            #   写入的真实计数在这里被消费；旧实现这里永远读到 0（缺陷 B）。
            retry_count = int(self._graspo_retry_counts.get(_graspo_group_key(group), 0))
            decision = self._graspo.classify_group(
                group_rewards,
                content_scores,
                retry_count=retry_count,
                rollout_max_retries=self._graspo_config.training.rollout_max_retries,
                perfect_skip_reward_threshold=(
                    self._graspo_config.training.perfect_skip_reward_threshold
                ),
                best_completion_has_parse_error=content_scores[best] == 0.0,
                reject_unparseable_groups=self._graspo_config.training.reject_unparseable_groups,
            )
            logger.debug(
                "graspo: classify_group — rewards=%s content_scores=%s best=%d "
                "best_has_parse_error=%s retry_count=%d -> decision=%s should_train=%s",
                [round(float(value), 6) for value in group_rewards],
                content_scores,
                best,
                content_scores[best] == 0.0,
                retry_count,
                decision.decision.value,
                decision.should_train,
            )
            records.append(
                _GroupDecisionRecord(
                    keys=keys,
                    rewards=group_rewards,
                    content_scores=content_scores,
                    decision=decision,
                )
            )
        return records

    # ── 内部：标注 / 优势 / 覆盖 / 指标 ───────────────────────────────────

    def _ensure_annotations(self, samples: list[Any]) -> None:
        """补标注：**只为还没有标注的样本**做字符级结构标注（已标注的不重算）。

        按 ``request_id`` 判"有没有"：上游给每条 completion 一个 uuid4（逐次生成唯一），
        且重采样换进的是**新样本**（新键）⇒ 「键在 ⟺ 这份 completion 标注过」。
        """
        missing = [
            sample for sample in samples if _sample_key(sample) not in self._graspo_annotations
        ]
        if missing:
            self._annotate_with_graspo(missing)

    def _annotate_with_graspo(self, samples: list[Any]) -> None:
        """对每条 completion 做字符级结构标注（缺 targets 时透明降级并记警告）。"""
        tokenizer = self._resolve_tokenizer()
        if tokenizer is None:
            self._warn_injection("no tokenizer is available on the trainer")
            return
        for sample in samples:
            targets = _sample_targets(sample)
            if targets is None:
                self._warn_injection(
                    f"sample {_sample_key(sample)!r} has no {GRASPO_TARGETS_COLUMN!r} column"
                )
                continue
            key = _sample_key(sample)
            completion_text = self._completion_text(sample)
            self._graspo_completion_text[key] = completion_text
            try:
                self._graspo_annotations[key] = self._graspo.annotate_completion(
                    completion_text,
                    targets,
                    tokenizer,
                    _format_type(sample),
                    check_json_markdown=self._graspo_config.reward.check_json_markdown,
                    check_think=self._graspo_config.reward.check_think,
                )
            except Exception as exc:  # noqa: BLE001 - 降级必须带可读原因（§13.1）
                self._warn_injection(f"annotation failed for {key!r}: {exc!r}")

    def _compute_graspo_token_advantages(
        self, samples: list[Any], rewards_per_func: Any = None
    ) -> None:
        """按 rollout group 计算 token 级 advantage，并注入 **native 同源**的组决策。

        **为什么必须注入 ``classify_group``**（G3 有效性缺口，2026-09-16）

        native 侧在 rollout 之后先用 ``classify_group`` 给每个 group 一个读数
        （``trainable_max_correct`` / ``trainable_not_correct``／空组 ``invalid``）；
        2026-12-22 转正前它还判 ``PERFECT_SKIP`` / ``RETRY``，那时只有 ``should_train`` 的组
        才进 replay buffer（``flow/backend/native/trainer/rollout.py:262``）。
        msswift 路径原先只做"标注 → token 级 advantage"，**没有这层决策**：于是
        整组不可解析（8B 模型输出散文、无 JSON 围栏 → 标注全是 TEXT → 每个 token 的
        advantage 都是 0）时，链路会**静默产出全 0 advantage**——loss 0、梯度 0，
        而指标看起来一切正常。E2a 如实记录了这一点（``graspo/advantage_abs_mean: 0``）。

        修复后：不可训练的组被判定出来并**整组清零 + 计数**，可训练的组产出非零
        token 级 advantage。判据与 native 逐一对应：

        ==========================================  ==========================================
        native（``flow/backend/native/trainer/rollout.py``）        msswift（本方法）
        ==========================================  ==========================================
        ``rewards``（打分函数的 group 内得分）        同一张量表按 ``reward_weights`` 加权求和
        ``content_scores``（各条 completion 的内容分） ``0.0`` if 有结构标注 else ``1.0``
        ``best_completion_has_parse_error``          最高分那条的标注里**没有** S/V/E 标签
        ``rollout_max_retries``（配置）              ``training.rollout_max_retries``
        ``perfect_skip_reward_threshold``（配置）    ``training.perfect_skip_reward_threshold``
        ``reject_unparseable_groups``（配置）        ``training.reject_unparseable_groups``
        ``should_train`` → 进 buffer                ``should_train`` → 注入 advantage
        ==========================================  ==========================================

        Args:
            samples: ms-swift 的 ``GRPOSample`` 列表（本进程可见的切片）。
            rewards_per_func: ``[N_global, num_reward_funcs]`` 的全局奖励表；``None`` 时
                各条奖励按 0.0 参与分类（跳过决策仍生效，但 INVALID/RETRY 的判据会退化）。

        ★★ **P5**（2026-12-21 口径，2026-12-22 转正为**唯一**口径）：``decision.should_train``
        恒真（``classify_group`` 不再产出 perfect_skip / retry / invalid）⇒ 下面那道
        ``if not decision.should_train`` 不再拦组；唯一的跳过理由换成「这组没有任何非零
        advantage 的 token」（``has_trainable_tokens``），跳过数记进
        ``_graspo_no_trainable_token_groups``（指标 ``graspo/no_trainable_token_groups``）。
        ⚠ 只有 **graspo 的 RETRY 谓词**退出：上游 ``dynamic_sample``（``std == 0`` 谓词，
        schema 默认 ``True``、``max_resample_times=3``）仍在，两臂对称。
        ★ **dp>1 可用**：msswift 按整组分片（``msswift.group_sharding`` 的 V1）⇒ 整组在本
        进程 ⇒ 逐位置门控不需要跨进程载荷（native 侧切的是组内槽位，那才要会合）。
        """
        tokenizer = self._resolve_tokenizer()
        self._graspo_token_advantages = {}
        self._graspo_sample_group_keys = {}
        self._graspo_skipped_keys = set()
        # ★★ P5 在 msswift 的 dp>1 下**不需要**跨进程载荷：msswift 是**整组分片**
        #   （``graspo.flow.backend.msswift.group_sharding`` 的 V1：每进程本地批恰为
        #   ``k`` 个完整组，由 ``steps_per_generation_for`` 构造性保证；``_rollout_groups``
        #   也在本地切组并机核每组件数）⇒ 整组就在本进程，逐位置门控直接可用。
        #   ⛔ 不按「world size > 1」拦（那是 native 的切法：切的是**组内的 rollout 槽位**）。
        # ⛔ 这里**不再**复位 `_graspo_retry_counts`：它由 `_score_completions`（每批一次）
        #    复位，重采样阶段（`compute_std`/`_dynamic_sampling`，在评分阶段就跑完）写入的
        #    真实计数必须活到这里，否则 `classify_group` 又看到恒 0 的 retry_count
        #    ⇒ 预算耗尽的组重新退回 `RETRY`（= 静默 skip，正是缺陷 B）。
        self._graspo_group_decisions = []
        # ★ P5 的跳过计数同处复位（每批一次）：`should_train` 在 P5 下恒真 ⇒
        #   这个计数器是转正后**唯一**的"该跳的组跳了没"的读数。
        self._graspo_no_trainable_token_groups = 0
        if tokenizer is None or not self._graspo_annotations:
            return
        rewards = _group_rewards(samples, rewards_per_func, getattr(self, "reward_weights", None))
        num_generations = int(getattr(self, "num_generations", 1) or 1)
        groups = _rollout_groups(samples, num_generations)
        # ★ 每题梯度单位范数：把**题级（组实例）身份**记在每行旁边。⛔ 不用 `_sample_key`：
        #   那是逐条 completion 的 request_id，一道题的 8 行会各不相同（见 __init__ 的字段注释）。
        #   开关关 ⇒ 连这个字典都不建（"关着一件事都不多做"这条要字面成立）。
        if _per_prompt_unit_norm_enabled(self):
            self._graspo_sample_group_keys = {
                _sample_key(sample): _graspo_group_key(group)
                for group in groups
                for sample in group
            }
        records = self._graspo_classify_groups(groups, rewards)
        # 逐批摘要走 DEBUG（不是 WARNING）：它是排查用的上下文，不是用户需要被告知的事件。
        # 用户需要知道的只有"这个组没产出训练信号"（下面的 WARNING）。
        logger.debug(
            "graspo: advantage pass — num_generations=%d, local samples=%d, groups=%s, "
            "prompt_ids=%s, rewards_resolved=%d",
            num_generations,
            len(samples),
            [len(group) for group in groups],
            [getattr(sample, "prompt_id", None) for sample in samples],
            len(rewards),
        )
        # ★ 缺陷 B 的可观测面：retry 的**重采样路径是否在场**（``dynamic_sample`` 关掉时
        #   上游不会跑 ``_dynamic_sampling`` ⇒ 判了 RETRY 也换不到组）。这个事实必须出现在
        #   跳过日志里，否则"判了 retry 但从不重采样"又只能靠读代码发现。
        retry_resample_available = bool(getattr(self, "dynamic_sample", False))
        for group, record in zip(groups, records, strict=True):
            if record is None:
                # 不适格（缺标注 / 缺 targets / 格式混杂）——`_graspo_classify_groups` 已记警告
                continue
            keys = record.keys
            targets = [_sample_targets(sample) for sample in group]
            # ``compute_group_advantages`` 收的是**一个样本的** targets 列表（native 同口径：
            # `flow/backend/native/trainer/rollout.py` 传 `state.sample.targets`），不是"每组一份 targets 列表"。
            # 传入 list-of-list 会让 `gt_value_for_field` 对 list 调 `.get` → AttributeError。
            group_targets = list(targets[0])
            format_types = {_format_type(sample) for sample in group}
            annotations = [self._graspo_annotations[key] for key in keys]
            try:
                ragged = self._graspo.compute_group_advantages(
                    completions=[self._completion_text(sample) for sample in group],
                    annotations=annotations,
                    targets=group_targets,
                    tokenizer=tokenizer,
                    format_type=format_types.pop(),
                    numeric_tolerance=self._graspo_config.reward.numeric_tolerance,
                    truncated_by_max=[bool(sample.is_truncated) for sample in group],
                )
            except Exception as exc:  # noqa: BLE001 - 降级必须带可读原因（§13.1）
                self._warn_injection(
                    f"token advantage computation failed for group {keys}: {exc!r}"
                )
                continue

            group_rewards = record.rewards
            content_scores = record.content_scores
            decision = record.decision
            self._graspo_group_decisions.append((keys, group_rewards, content_scores, decision))
            if not has_trainable_tokens(ragged):
                # ★★ **唯一**的跳过理由：这组一个非零
                #   advantage 的 token 都没有（整组全对 ⇒ 每个位置都被门控掉）。判据出处是
                #   ripple 的 `has_trainable_tokens`（⛔ 不在本层重写）。
                self._graspo_skipped_keys.update(keys)
                self._graspo_no_trainable_token_groups += 1
                logger.warning(
                    "graspo: rollout group skipped — no token has a non-zero advantage "
                    "(P5 token gating gated every position; keys=%s)",
                    keys,
                )
                continue
            if not decision.should_train:
                # ★ 2026-12-22 转正后 ``classify_group`` 只产出 ``trainable_*``（空组才是
                #   invalid）⇒ 这一支实际只剩 fail-closed 意义（真出了意外取值就不进训练）。
                # ★ P0：**必须登记**这些键——`_overwrite_advantages` 据此把它们的优势
                #   **显式写成 0**。改前什么都不记，于是整批被判跳过时注入器早退、
                #   父类的标量 z-score advantage 接管照训（实测 2000 次 loss 调用里 48 次，
                #   且是全 run 梯度最大的一批）。
                self._graspo_skipped_keys.update(keys)
                logger.warning(
                    "graspo: rollout group skipped by classify_group (decision=%s, "
                    "rewards=%s, content_scores=%s, keys=%s, retry_count=%d, "
                    "retry_resample_available=%s) — this group produces NO training signal; "
                    "the native backend would not have enqueued it either.",
                    decision.decision.value,
                    [round(float(value), 4) for value in group_rewards],
                    content_scores,
                    keys,
                    decision.retry_count,
                    retry_resample_available,
                )
                continue
            for key, per_token in zip(keys, ragged):
                self._graspo_token_advantages[key] = list(per_token)

    def _overwrite_advantages(
        self,
        samples: list[Any],
        batch_encoded_inputs: list[dict[str, Any]],
    ) -> None:
        """把 graspo per-token advantage 写进每个 ``grpo_batch``（全有或全无）。

        ★ P0：**只要 graspo 判得出组决策，父类的标量 advantage 就一定不能进 loss。**

        - 有可训练组 ⇒ 写真实 token 级优势；
        - 组被判 ``perfect_skip`` / ``retry`` / ``invalid``（``should_train=False``）⇒ 这些样本的
          优势**显式写 0**（这才叫"不训练"，而不是"改按父类标量优势训练"）；
        - 整批都没有组可判（缺标注 / 缺 tokenizer）⇒ 优势同样清零，状态记 ``fallback``，
          由 :meth:`_compute_loss_and_metrics` 把这一步的 loss **显式置 0**。

        改前的缺陷：整批被判跳过时直接 ``return``，``injected=False``，父类标量 z-score
        advantage 接管——实测 2000 次 loss 调用里 48 次走这条路径，且是全 run 梯度最大的一批。

        全有或全无（§2.3 边界校验）：本 micro-batch 里出现既不"可训练"也不"已判跳过"的样本
        键，就是对齐被破坏，**显式失败**（契约 I2），绝不静默保留父类 advantage。
        """
        import torch

        chunks = self.split_by_mini_batches(samples)
        if len(chunks) != len(batch_encoded_inputs):
            raise RuntimeError(
                f"graspo advantage injection misaligned: {len(chunks)} sample chunks vs "
                f"{len(batch_encoded_inputs)} encoded batches"
            )
        trainable = self._graspo_token_advantages
        skipped = getattr(self, "_graspo_skipped_keys", set())
        controlled = bool(trainable or skipped)
        for chunk, encoded in zip(chunks, batch_encoded_inputs):
            keys = [_sample_key(sample) for sample in chunk]
            if controlled:
                missing = [key for key in keys if key not in trainable and key not in skipped]
                if missing:
                    # ★ P5/G2：缺键 = 对齐被破坏 ⇒ **显式失败**（契约 I2）。
                    #   旧实现只记警告并 `continue`（保留父类 advantage）⇒ 静默错位面。
                    raise AlignmentError(
                        f"graspo advantage 注入按键失配：本 chunk 缺 {missing[:3]}（I2）。"
                        "禁止在缺键时静默保留父类 advantage。"
                    )
            grpo_batch = encoded["grpo_batch"]
            mask = grpo_batch.completion_mask
            dtype = (
                grpo_batch.advantages.dtype if grpo_batch.advantages is not None else torch.float32
            )
            # 起点是**全 0**（不是父类的优势）：被判跳过的样本留在这里就是 0 优势，
            # 无组可判（fallback）时也同样是全 0 —— 父类标量优势一滴都不许漏进来。
            advantages = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
            # ★ 2026-12-23（WP-X）：`a_t` 按**文本**算，loss 按**批**的 completion_mask 列算，
            #   两者不是同一套下标（文本含 non-thinking 前缀 4 个 token，而前缀 loss_mask=0
            #   ⇒ 不进 mask）⇒ ±1 整体晚 4 个正文 token。**按 token id 对齐**再写，⛔ 不写死位移。
            mappings = (
                self._graspo_text_to_columns(chunk, keys, encoded, mask) if controlled else []
            )
            for row, key in enumerate(keys):
                per_token = trainable.get(key) if controlled else None
                if per_token is None:
                    continue  # 该组被判不该训（或无组可判）⇒ 该行保持全 0
                mapping = mappings[row]
                if per_token and not mapping:
                    raise AlignmentError(
                        f"样本 {key!r} 有 {len(per_token)} 个文本 token 的 a_t，但与批的 "
                        "completion_mask 列**一个 token 都对不上**（文本/批不同源）⇒ 落点无法"
                        "确定，⛔ 不猜、不按长度硬塞。"
                    )
                indexes = [index for index in range(len(per_token)) if index in mapping]
                if indexes:
                    advantages[
                        row,
                        torch.tensor(
                            [mapping[index] for index in indexes],
                            dtype=torch.long,
                            device=mask.device,
                        ),
                    ] = torch.tensor(
                        [per_token[index] for index in indexes], dtype=dtype, device=mask.device
                    )
            grpo_batch.advantages = advantages * mask.to(dtype)
            if controlled:
                self._record_alignment_metrics(mappings)
            # ★ 每题梯度单位范数（默认关）：把「行 → 题 + 答案位置列」挂在**同一个**
            #   grpo_batch 上，loss 那边（`_compute_loss_and_metrics`）直接读，不另立行序契约。
            #   ⚠ 只在 `controlled` 时挂：没有组可判时（缺标注/缺 tokenizer）这一步的 loss
            #     本来就被显式置 0，不该在这里多抛一个"缺标注"的错（P0 的退路要保持可用）。
            if _per_prompt_unit_norm_enabled(self) and controlled:
                attach_row_answer_positions(
                    grpo_batch,
                    self._graspo_row_group_keys(keys),
                    self._graspo_answer_positions(chunk, keys, trainable, mappings),
                )
        if not controlled:
            # 没有任何组可判：优势已清零，loss 由 `_compute_loss_and_metrics` 显式置 0。
            self._graspo_advantages_injected = False
            self._graspo_advantage_state = ADVANTAGE_STATE_FALLBACK
            self._warn_injection(
                "no rollout group was classifiable (missing annotations or tokenizer) — this "
                "step's loss is forced to 0 instead of training on ms-swift scalar advantages"
            )
            return
        self._graspo_advantages_injected = True
        self._graspo_advantage_state = (
            ADVANTAGE_STATE_INJECTED_NONZERO if trainable else ADVANTAGE_STATE_INJECTED_ZERO
        )

    def _graspo_row_group_keys(self, keys: list[str]) -> list[str]:
        """本 micro-batch 每行的**题级（组实例）键** —— 即「这几行是哪一道题」。

        ⛔ 不用 ``_sample_key``（逐条 completion 的 ``request_id``）：那样同一题的 8 行会被
        当成 8 道题 ⇒ 每题一个标量退化成每条一个标量（2026-12-23 真机实测）。

        **组不许被切开**：组实例键与它在整批里的行数对不上 ⇒ ``AlignmentError``。
        组跨 micro-batch 时本 micro-batch 只能看到组的一部分，``|G_RL|`` 就会算在残缺的
        行集上（⛔ 不静默出错误权重）。本档 ``pdb=8 / G=8 ⇒ steps_per_generation=1``
        ⇒ 一 micro-batch 恰是一个整组，这条守卫恒不触发。
        """
        mapping = getattr(self, "_graspo_sample_group_keys", {}) or {}
        missing = [key for key in keys if key not in mapping]
        if missing:
            raise AlignmentError(
                f"每题梯度单位范数需要题级组键，但 {missing[:3]} 不在本批的组映射里"
                "（挂载点在 _compute_graspo_token_advantages）。"
            )
        group_keys = [mapping[key] for key in keys]
        sizes = Counter(mapping.values())
        counts = Counter(group_keys)
        partial = {g: (counts[g], sizes[g]) for g in counts if counts[g] != sizes[g]}
        if partial:
            raise AlignmentError(
                f"每题梯度单位范数要求整组落在同一 micro-batch，但这些组被切开了"
                f"（组键: (本批行数, 该组总行数)）：{sorted(partial.items())[:3]}。"
                "⛔ 退化成用残缺点集算 |G_RL| 会给出错的题级权重：请让 pdb 是 G 的整数倍"
                "（steps_per_generation 已由 _config_mapping 构造性保证）。"
            )
        return group_keys

    def _graspo_text_to_columns(
        self,
        chunk: list[Any],
        keys: list[str],
        encoded: dict[str, Any],
        mask: Any,
    ) -> list[dict[int, int]]:
        """本 chunk 每行：**文本 token 下标 → 批的 completion_mask 列**（按 token id 对齐）。

        文本侧 id 走 ``completion_token_ids``（下标与 label 下标同序），批侧 id 是
        ``model_inputs['input_ids']`` 在 ``mask[row]`` 的 True 列上的取值。⛔ 不写死位移量：
        见 ``msswift/token_column_alignment.py``（换模型/换模板不能跑偏）。
        """
        input_ids = (encoded.get("model_inputs") or {}).get("input_ids")
        if input_ids is None:
            raise AlignmentError(
                "graspo 的 a_t 要按 token id 对齐到 completion_mask 列，但本 micro-batch 的 "
                "model_inputs 里没有 input_ids ⇒ 落点无法确定（⛔ 不按长度硬塞、不静默用老映射）。"
            )
        tokenizer = self._resolve_tokenizer()
        if tokenizer is None:
            raise AlignmentError(
                "graspo 的 a_t 要按 token id 对齐到 completion_mask 列，但 trainer 上没有 "
                "tokenizer（⛔ 不静默用老映射）。"
            )
        window = int(mask.shape[-1])
        seq_len = int(input_ids.shape[-1])
        if window > seq_len:
            raise AlignmentError(
                f"completion_mask 宽 {window} > 序列长度 {seq_len}：帧不自洽，⛔ 不猜。"
            )
        start = seq_len - window
        mappings: list[dict[int, int]] = []
        for row, (sample, key) in enumerate(zip(chunk, keys, strict=True)):
            columns = mask[row].nonzero(as_tuple=True)[0].tolist()
            batch_ids = [int(input_ids[row, start + column]) for column in columns]
            text_ids = completion_token_ids(self._completion_text(sample), tokenizer)
            mappings.append(align_text_tokens_to_columns(text_ids, batch_ids, columns))
        return mappings

    def _record_alignment_metrics(self, mappings: list[dict[int, int]]) -> None:
        """落一个**覆盖量**：每行有几个文本 token 对上了批列（**开关关着也记**）。

        ``graspo/advantage_alignment_matched_tokens``：对上的 token 数。少了就说明有 token
        没落点（前缀/suffix 变多、或文本与批真的分叉了）。

        ⚠ **它不是「落点修好了没有」的判据**：映射本身（例如 ``{4+j → j}``）是「文本比批多
        4 个 token」的**形状签名**，修前修后长一样 ⇒ 拿"下标−列"这类量当验收读数会得出
        「修后还读 4 ⇒ 没修对」的错误结论。落点对不对只看真实 batch 上的读数
        （``per_prompt_answer_token_match_rate`` / ``answer_pi_y_mean`` /
        ``answer_position_norm_mean`` / ``per_prompt_grad_norm_mean``）。
        """
        if not mappings:
            return
        mode = "train" if self.model.training else "eval"
        metrics = self._metrics[mode]
        matched = [float(len(mapping)) for mapping in mappings]
        metrics["graspo/advantage_alignment_matched_tokens"].append(
            float(sum(matched) / len(matched)) if matched else 0.0
        )

    def _graspo_answer_positions(
        self,
        chunk: list[Any],
        keys: list[str],
        trainable: dict[str, list[float]],
        mappings: list[dict[int, int]],
    ) -> list[list[Any]]:
        """本 chunk 每行的**答案位置**（文本下标 + 对齐后的批列）——取 π 的定标点。

        「答案位置」的口径与链接在算法层（``ripple.per_prompt_norm.answer_positions``）；
        文本下标 → 批列用**与写 a_t 同一套**对齐映射（``_graspo_text_to_columns``）⛔ 不另立。
        """

        tokenizer = self._resolve_tokenizer()
        if tokenizer is None:
            raise AlignmentError(
                "training.per_prompt_unit_norm 需要 tokenizer 取答案位置，但 trainer 上没有"
                "（⛔ 不静默退化成权重恒 1）。"
            )
        positions_per_row: list[list[Any]] = []
        for row, (sample, key) in enumerate(zip(chunk, keys, strict=True)):
            annotation = self._graspo_annotations.get(key)
            if annotation is None:
                raise AlignmentError(
                    f"training.per_prompt_unit_norm 需要字符级标注取答案位置，但 {key!r} 没有"
                    "（⛔ 不静默退化成权重恒 1）。"
                )
            positions_per_row.append(
                row_answer_positions(
                    completion_text=self._completion_text(sample),
                    annotation=annotation,
                    advantages=trainable.get(key) or [],
                    tokenizer=tokenizer,
                    format_type=_format_type(sample),
                    truncated_by_max=bool(getattr(sample, "is_truncated", False)),
                    text_to_column=mappings[row],
                )
            )
        return positions_per_row

    def _record_per_prompt_norm_metrics(self, stats: dict[str, float]) -> None:
        """落四个读数：没有它们，「开关到底动没动」只能靠读代码（E3 的教训）。

        ⚠ ``graspo/per_prompt_norm_groups`` 与 ``graspo/groups_seen`` 看着重叠，**保留**：
        两者口径不同 —— ``groups_seen`` 是**本批**的组数（``_graspo_group_decisions``），
        这里是**本 micro-batch 的分桶数**。本档（一 micro-batch 一个整组）二者必须相等；
        **不相等就是 2026-12-23 那个 bug 的签名**（分桶键错用逐条 ``request_id`` ⇒ 8 桶 vs
        1 组，同窗还把 ``|G_RL|`` 打到 2.9e-07）。所以它是**回归检测面**，不是冗余读数。
        """
        mode = "train" if self.model.training else "eval"
        metrics = self._metrics[mode]
        metrics["graspo/per_prompt_norm_groups"].append(stats["groups"])
        metrics["graspo/per_prompt_norm_zero_norm_groups"].append(stats["zero_norm_groups"])
        metrics["graspo/per_prompt_grad_norm_mean"].append(stats["grad_norm_mean"])
        metrics["graspo/per_prompt_weight_max_over_min"].append(stats["weight_max_over_min"])
        # ★ 逐位置诊断（2026-12-23 第二次真机排查）：`|G_RL|` 掉到 8.5e-07 时靠这些数判。
        #   读法写在 `msswift/per_prompt_norm.py::prompt_unit_norm_row_weights` 的 docstring。
        #   ★ 键表**遍历设施层导出的那一份**（`DIAGNOSTIC_KEYS`）—— 两处各写一遍就会像
        #   2026-12-23 审查 B1 那样：早退分支只返回 4 个键，这里读 9 个 ⇒ KeyError 崩训练。
        for name in DIAGNOSTIC_KEYS:
            metrics[f"graspo/per_prompt_{name}"].append(stats[name])
        logger.info(
            "graspo per-prompt unit norm: groups=%s zero_norm_groups=%s |G_RL|_mean=%.6f "
            "w_max/w_min=%.6f",
            stats["groups"],
            stats["zero_norm_groups"],
            stats["grad_norm_mean"],
            stats["weight_max_over_min"],
        )

    def _record_ratio_metrics(
        self,
        per_token_logps: Any,
        old_per_token_logps: Any,
        completion_mask: Any,
        advantages: Any,
        loss: Any,
    ) -> None:
        """记录 PPO ratio 的真实取值（ratio ≠ 1 即 G3 的产物证据）。"""
        import torch

        mode = "train" if self.model.training else "eval"
        with torch.no_grad():
            mask = completion_mask.float()
            ratio = (per_token_logps.detach().float() - old_per_token_logps.float()).exp()
            denom = mask.sum().clamp(min=1.0)
            deviation = (ratio - 1.0).abs() * mask
            ratio_mean = float((ratio * mask).sum() / denom)
            dev_mean = float(deviation.sum() / denom)
            dev_max = float(deviation.max())
            is_one = float(dev_max == 0.0)
            advantage_abs_mean = float((advantages.detach().float().abs() * mask).sum() / denom)
        metrics = self._metrics[mode]
        metrics["graspo/ratio_mean"].append(ratio_mean)
        metrics["graspo/ratio_abs_dev_mean"].append(dev_mean)
        metrics["graspo/ratio_abs_dev_max"].append(dev_max)
        metrics["graspo/ratio_is_exactly_one"].append(is_one)
        metrics["graspo/loss"].append(float(loss.detach()))
        metrics["graspo/advantage_abs_mean"].append(advantage_abs_mean)
        metrics["graspo/injection_failures"].append(float(self._graspo_injection_failures))
        # 组决策台账（G3 缺口修复的可观测面）：跳过/训练/不可解析各多少组，
        # 以及被跳过的原因（classify_group 的 decision 取值）。这样"advantage 全 0"
        # 一定能被区分成两种情形：**真的没有可训练组**（skipped>0 且有原因）
        # 还是**链路坏了**（groups_seen>0 但 trainable+skipped 对不上）。
        decisions = [
            entry[3].decision.value for entry in getattr(self, "_graspo_group_decisions", [])
        ]
        trainable_groups = sum(
            1 for entry in getattr(self, "_graspo_group_decisions", []) if entry[3].should_train
        )
        metrics["graspo/groups_seen"].append(float(len(decisions)))
        metrics["graspo/groups_trainable"].append(float(trainable_groups))
        # ★ 2026-12-22 转正后**唯一**的跳过读数是下面这一条（按 token 判据：该组没有任何
        #   非零 advantage 的 token）。旧的 ``graspo/skipped_groups``（decision 层面的跳过数）
        #   已删：组判据退出后它结构性恒 0。
        metrics["graspo/no_trainable_token_groups"].append(
            float(getattr(self, "_graspo_no_trainable_token_groups", 0))
        )
        # 不可解析（没有 S/V/E 标注）的组数：这是"真实 ARD 数据上几乎没有学习信号"
        # 的直接读数，与"链路坏了"区分开。
        metrics["graspo/unparseable_groups"].append(
            float(
                sum(
                    1
                    for entry in getattr(self, "_graspo_group_decisions", [])
                    if all(score == 0.0 for score in entry[2])
                )
            )
        )
        metrics["graspo/token_advantage_abs_mean"].append(
            _ragged_abs_mean(self._graspo_token_advantages)
        )
        # ★ 缺陷 B 的可观测面：retry 必须留下数字，否则"到底有没有重采样"又只能靠读代码。
        #   resampled = 本批被丢弃的旧组数（真的换了一组）；
        #   exhausted = 本批重采样预算耗尽、仍存活 ⇒ 判 INVALID 的组数。
        metrics["graspo/retry_resampled_groups"].append(
            float(getattr(self, "_graspo_retry_resampled_groups", 0))
        )
        metrics["graspo/retry_exhausted_groups"].append(
            float(getattr(self, "_graspo_retry_exhausted_groups", 0))
        )
        # `graspo/advantages_injected` = 1 表示上面那个 advantage_abs_mean 读的是
        # **graspo** 的 token 级 advantage；= 0 表示它是 ms-swift 的标量回退值。
        # 没有这一位，读指标的人会把两条完全不同的链路当成一回事（E3 实测教训）。
        metrics["graspo/advantages_injected"].append(
            1.0 if getattr(self, "_graspo_advantages_injected", False) else 0.0
        )
        # ★ P0：三态各一条序列——「注入且非零」/「注入但全 0（组被判跳过）」/「回退」。
        # 回退次数必须恒为 0（P0 修复前它每条被跳过的组都记一次，而 loss 照训）。
        # 单看 advantages_injected 分不出前两者，所以必须逐态落成独立序列。
        state = getattr(self, "_graspo_advantage_state", ADVANTAGE_STATE_FALLBACK)
        for state_name in (
            ADVANTAGE_STATE_INJECTED_NONZERO,
            ADVANTAGE_STATE_INJECTED_ZERO,
            ADVANTAGE_STATE_FALLBACK,
        ):
            metrics[f"graspo/advantage_state_{state_name}"].append(
                1.0 if state == state_name else 0.0
            )
        logger.info(
            "graspo ppo ratio: mean=%.10f mean|Δ|=%.6e max|Δ|=%.6e ratio_is_exactly_one=%s "
            "loss=%.6e adv|mean|=%.6e groups=%s",
            ratio_mean,
            dev_mean,
            dev_max,
            is_one == 1.0,
            float(loss.detach()),
            advantage_abs_mean,
            {
                "seen": len(decisions),
                "trainable": trainable_groups,
                "decisions": decisions,
                "injected": bool(getattr(self, "_graspo_advantages_injected", False)),
                "advantage_state": state,
            },
        )

    def _completion_text(self, sample: Any) -> str:
        """取 rollout 生成的 completion 文本。

        优先用 ``_score_completions`` 阶段抓下的原文（那时 content 还是 str），
        回退到按 ms-swift 口径解码 token ids。**绝不**把 token id 列表 ``str()`` 掉
        当文本用——那会让字符级标注与 token 对齐彻底错位（实测踩过）。
        """
        cached = self._graspo_completion_text.get(_sample_key(sample))
        if cached is not None:
            return cached
        return _decode_completion(sample, self._resolve_tokenizer())

    def _resolve_tokenizer(self) -> Any:
        """取 ms-swift 侧的分词器。

        不同 ms-swift 版本把分词器放在不同属性上（``processing_class`` / ``tokenizer``），
        这里逐项显式探测——属于"跨版本兼容性处理"，不是探测本项目的业务接口（§2.2）。
        ProcessorMixin 形态（多模态）再向下取一层 ``.tokenizer``。
        """
        for attribute in ("processing_class", "tokenizer"):
            candidate = getattr(self, attribute, None)
            if candidate is None:
                continue
            inner = getattr(candidate, "tokenizer", None)
            resolved = inner if inner is not None else candidate
            if callable(resolved):
                return resolved
        return None

    def _warn_injection(self, reason: str) -> None:
        """透明退路：记录一次可读警告并计数（不吞异常、不静默）。"""
        self._graspo_injection_failures += 1
        logger.warning(
            "graspo: token-level advantage injection skipped (%s); falling back to ms-swift "
            "scalar advantages for this batch. Count=%d",
            reason,
            self._graspo_injection_failures,
        )


# ── ms-swift 扩展点：TrainerFactory 注册（作用域内生效，退出即还原）────────────


@contextlib.contextmanager
def registered_trainer_class(rlhf_type: str, trainer_cls: type) -> Iterator[None]:
    """在 ms-swift 的 ``TrainerFactory`` 上临时把 ``rlhf_type`` 指向 graspo 训练器。

    这是 ms-swift 的**公开扩展点**（它自己的 ``--external_plugins`` 也走这里），
    因此不需要改 ms-swift 源码（宪法 §1.2）。用上下文管理器而不是永久改写：
    退出即还原，避免同一进程内的其它 ms-swift 用法被静默改变（§2.2 显式即防呆）。
    """
    from swift.trainers import TrainerFactory  # 延迟导入：本模块在无 ms-swift 时可导入

    mapping = TrainerFactory.TRAINER_MAPPING
    # ms-swift 的 TRAINER_MAPPING 值是 **点分** 路径
    # （`get_cls` 用 `rsplit('.', 1)` 切模块与类名，见 trainer_factory.py:53-55），
    # 例如 'swift.trainers.Seq2SeqTrainer'。写成 `module:Class` 会被切成
    # module='pkg.mod'、class='last:Class' → AttributeError（实测踩过）。
    dotted = f"{trainer_cls.__module__}.{trainer_cls.__qualname__}"
    previous = mapping.get(rlhf_type)
    mapping[rlhf_type] = dotted
    logger.info("graspo: registered ms-swift trainer for rlhf_type=%r -> %s", rlhf_type, dotted)
    try:
        yield
    finally:
        if previous is None:
            mapping.pop(rlhf_type, None)
        else:
            mapping[rlhf_type] = previous


_PIPELINE_CLASS_CACHE: dict[str, type] = {}


def _graspo_rlhf_pipeline_class() -> type:
    """惰性构造 ``SwiftRLHF`` 子类（ms-swift 未安装时本模块仍可导入）。

    子类做两件事，各有唯一职责：
    1. ``_get_trainer_kwargs``：把 ``graspo_config`` **显式**注入训练器（唯一注入点）；
    2. ``run``：在作用域内把 ``TrainerFactory`` 的 ``rlhf_type`` 换成 graspo 训练器。
    """
    if "cls" not in _PIPELINE_CLASS_CACHE:
        try:
            from swift.pipelines.train.rlhf import SwiftRLHF
        except ImportError as exc:
            raise RuntimeError(MS_SWIFT_RL_PREREQUISITE) from exc

        class GraspoMsSwiftRlhfPipeline(SwiftRLHF):  # type: ignore[misc,valid-type]
            """ms-swift RLHF 流水线 + graspo 算法核（等价于 ``rlhf_main``，只是换了训练器）。"""

            def __init__(self, args: Any = None, *, graspo_config: Any) -> None:
                self._graspo_config = graspo_config
                super().__init__(args)

            def _get_trainer_kwargs(self) -> dict[str, Any]:
                kwargs = super()._get_trainer_kwargs()
                kwargs["graspo_config"] = self._graspo_config
                return kwargs

            def run(self) -> Any:
                rlhf_type = getattr(self.args, "rlhf_type", "grpo")
                with registered_trainer_class(rlhf_type, GraspoMsSwiftGRPOTrainer):
                    return super().run()

        GraspoMsSwiftRlhfPipeline.__qualname__ = "GraspoMsSwiftRlhfPipeline"
        _PIPELINE_CLASS_CACHE["cls"] = GraspoMsSwiftRlhfPipeline
    return _PIPELINE_CLASS_CACHE["cls"]


def run_graspo_rlhf(argv: list[str], *, graspo_config: Any) -> Any:
    """跑一次 graspo-msswift 的 RLHF 训练（Python API，进程内）。

    **必须传 argv 列表而不是参数对象**：ms-swift 的参数类有自己的 ``parse_args``
    （别名、默认值、嵌套字段、类别字面量校验都在里面），直接
    ``RLHFArguments(argv)`` 会走上另一条构造路径并**静默丢掉大部分参数**
    （实测：``model`` 变成 None → ``ValueError: Please set --model``）。
    ``SwiftPipeline._parse_args`` 才是正确入口，传列表给它即可。

    ``graspo_config`` 同时决定 **RoPE 键名适配**是否启用（``rope_scaling`` 非 None 时
    才在模型加载边界装补丁，见 ``_rope_compat.rope_parameters_compatible``）
    以及 **on-policy rollout 播种**是否启用（见下）。

    **rollout 播种（可复现性措施，不改变算法语义）**

    ``train_method=graspo`` 在 ``use_vllm=false`` 下现场采样走 ms-swift 的
    ``TransformersEngine``，它从**全局 torch RNG** 取随机数、不接
    ``RequestConfig.seed``；而 ms-swift 只在 trainer ``__init__`` 播一次种
    （``rlhf_trainers/grpo_trainer.py:143`` 的 ``set_seed(..., device_specific=True)``
    ⇒ 有效种子 = ``seed + rank``），rollout 前不重播 ⇒ 多卡时同 config 同 seed 的
    两跑生成内容可以不同（T033 4 卡真机定案：``mean_length`` 37.5 vs 39.0）。

    这里用 ``_rollout_seed.rollout_seeding`` —— 与 OPD 通道**同一个**入口（§1.4）
    —— 把整次训练包起来，使每次 rollout 生成之前全局 RNG 都从一个**由
    (``training.seed``, 进程 rank, 该进程内第几次推理调用) 唯一确定**的值起步：

    - **确定性** ⇒ 同 config/seed/卡位双跑逐位相同；
    - **rank 区分**（种子里带 ``RANK_STRIDE * rank``）⇒ 复现上游
      ``device_specific=True`` 的意图，跨 rank 不再生成重复补全，**GRPO 组内方差
      不被压掉**（上一版播同一个字面值，把 4 卡的补全压成同一长度、advantage 全零）；
    - **调用序号区分** ⇒ 相邻两次 rollout 不复用同一条随机流。

    只钉随机性起点，不动温度/top_p/top_k/采样分布，也不强制 greedy。

    **rollout 上下文修正（全参多模态的 inference tensor 崩溃）**

    与 OPD 通道**同一个**入口 ``_rollout_no_grad.rollout_no_grad``（§1.4）：把
    rollout 执行体的 ``inference_mode`` 在作用域内换成 ``no_grad``。不接这条的后果是
    全参档在训练 forward 里抛 ``RuntimeError: Inference tensors cannot be saved for
    backward``（M028 两次崩在同一处，栈从本函数进 ``grpo_trainer`` 的
    ``_get_logps_via_local_forward`` → 视觉塔 conv3d）；LoRA 档不装本补丁。
    """
    from graspo.flow.backend.msswift._rollout_no_grad import rollout_no_grad
    from graspo.flow.backend.msswift._rollout_seed import rollout_seeding
    from graspo.flow.backend.msswift._rope_compat import rope_parameters_compatible

    pipeline_cls = _graspo_rlhf_pipeline_class()
    with (
        rope_parameters_compatible(graspo_config.msswift.rope_scaling),
        rollout_seeding(graspo_config),
        rollout_no_grad(graspo_config),
    ):
        return pipeline_cls(argv, graspo_config=graspo_config).main()


# ── 训练器门面（``graspo.backends`` 注册表契约：``factory(config, selection)``）────


class MsSwiftRlTrainer:
    """RL(GRPO) 的 msswift 训练器门面（延迟解析：构造不导入 ms-swift / torch）。

    接口契约与 native 侧一致（``cli/train_worker.py`` 依赖）：``.train(smoke: bool)``。
    """

    def __init__(self, config: Any, selection: Any = None) -> None:
        self.config = config
        self.selection = selection

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return f"<MsSwiftRlTrainer train_method={getattr(self.config, 'train_method', '?')!r}>"

    def train(self, *, smoke: bool = False) -> None:
        """执行 ms-swift 后端的 RL(GRPO) 训练。

        Args:
            smoke: 冒烟边界——只跑 1 个 optimizer step（基础设施参数，不改训练语义）。

        Raises:
            RuntimeError: ms-swift 未安装 / 训练器类解析失败（附可操作指引）。
        """
        _require_ms_swift()

        from graspo.flow.backend.msswift._config_mapping import (
            native_only_field_notes,
            native_only_fields,
            validate_combinations,
        )
        from graspo.flow.backend.msswift.resume import validate_resume_checkpoint

        # 前置校验（E2b 缺陷 3/4 的防御性报错改进，**非能力修复**）。
        validate_combinations(self.config)
        # 续训 fail-closed 守卫（路径／组合不成立 ⇒ 启动前报错，⛔ 不退回从头训练）。
        validate_resume_checkpoint(self.config)
        register_graspo_reward()
        notes = native_only_field_notes()
        for field in native_only_fields(self.config):
            logger.warning(
                "graspo: %s is not mapped by the msswift backend — %s", field, notes[field]
            )

        output_dir = Path(str(self.config.training.output_dir))
        work_dir = output_dir / "msswift"
        dataset_path = prepare_ms_swift_dataset(self.config, stage="rlhf", work_dir=work_dir)

        # 冒烟边界 = **一个 rollout batch 的完整优化轮次**（num_iterations 步）：
        # num_iterations=1 时就是"跑 1 步"；>1 时跑满一轮，这样"策略相对基线发生
        # 移动"才能被观察到（PPO ratio 修复的验证场景）。
        num_iterations = int(self.config.msswift.num_iterations or 1)
        extra_argv = ["--max_steps", str(max(1, num_iterations))] if smoke else []
        if smoke:
            # 冒烟要拿到 checkpoint 落盘证据，因此显式规定"每 1 步保存一次"。
            extra_argv += [
                "--save_strategy",
                "steps",
                "--save_steps",
                "1",
                "--save_total_limit",
                "1",
                "--logging_steps",
                "1",
                "--log_completions",
                "true",
            ]
        # 每 rank 首步探针（只读旁路；默认关 ⇒ 不注册回调、不追加任何参数）。
        # 与 SFT 通道**同一个接线点**（`first_step_probe.probe_active_extra_argv`，§1.4）：
        # 探针实现与字段在 ms-swift 的 `--callbacks` + `callbacks_map` 扩展点上复用，
        # 本通道不另造一份（§1.2 对扩展开放、§14.4 不 fork 第三方）。
        # ★ 为什么 GRPO 需要它：本档的首步 loss 是**跨 rank 均值**
        #   （`swift/trainers/mixin.py` 的 `nested_gather(tr_loss).mean()`），
        #   只有 per-rank 的 `input_ids_sha256` + `local_loss` 旁路才能把
        #   "输入侧不同" 与 "同输入不同结果（数值侧）" 分开（判读规则见探针模块 docstring）。
        from graspo.flow.backend.msswift.first_step_probe import probe_active_extra_argv

        extra_argv += probe_active_extra_argv()
        argv = graspo_to_ms_swift_argv(
            self.config,
            stage="rlhf",
            dataset_path=dataset_path,
            output_dir=str(output_dir),
            extra_argv=extra_argv,
        )
        argv += ["--reward_funcs", GRASPO_REWARD_NAME]

        # S1 数据并行：ms-swift 侧由 launcher 环境变量承载（T1 复验结论）。
        os.environ.update(launcher_env(self.config))

        # argv 是运行产物的完整描述（§10.1）；打日志便于事后复现与排查。
        logger.warning("graspo msswift RL argv: %s", " ".join(argv))
        run_graspo_rlhf(argv, graspo_config=self.config)


def create_msswift_trainer(config: Any, selection: Any = None) -> MsSwiftRlTrainer:
    """``graspo.backends`` 注册表中 ``msswift`` 项的工厂（RL 路径）。

    Returns:
        ``MsSwiftRlTrainer``；构造不触发 ms-swift / torch 导入。
    """
    return MsSwiftRlTrainer(config, selection)


# ── 样本辅助（纯函数，不依赖 self 状态）────────────────────────────────────


def _per_prompt_unit_norm_enabled(trainer: Any) -> bool:
    """每题梯度单位范数开关（单一真相源 = ``training.per_prompt_unit_norm``，默认关）。

    ⛔ 不用环境变量（§7.1 单一真相源）；关着 ⇒ 这条链上**一个**张量、一次前向都不多。
    ★ 写成**模块级函数**（不是 trainer 的方法）：既有 wiring 测试拿 ``SimpleNamespace`` 当
    trainer 替身（只绑它用到的方法），方法形式会让那些替身 `AttributeError` —— 那是测试
    替身的接口，不是本开关的语义。
    """
    training = getattr(getattr(trainer, "_graspo_config", None), "training", None)
    return bool(getattr(training, "per_prompt_unit_norm", False))


def _sample_key(sample: Any) -> str:
    """样本在派生状态字典里的键。

    优先 ``request_id``——它随样本一起被 ``all_gather_object`` 跨 SP 进程组传递，
    因此在序列并行下仍然唯一且稳定；缺失时回退到 ``prompt_id``。
    """
    request_id = getattr(sample, "request_id", "") or ""
    if request_id:
        return str(request_id)
    prompt_id = getattr(sample, "prompt_id", "") or ""
    return f"prompt:{prompt_id}" if prompt_id else f"id:{id(sample)}"


def _graspo_group_key(group: list[Any]) -> str:
    """组的**实例身份**（不是 prompt 身份）。

    ⛔ 不能用 ``prompt_id``：上游在**每批内从 0 重新编号**（``prompt_0`` / ``prompt_1`` …），
    DAPO 重采样把新批拼进来后同一批里会出现两个 ``prompt_0``（旧组 + 替换组）⇒ 用
    ``prompt_id`` 当计数键会把「被丢弃旧组」的重试次数记到「换进来的新组」头上。
    ``request_id`` 是逐条 completion 的 uuid4（``chatcmpl-{uuid4}``）⇒ 用它做组键在批内唯一。
    """
    return _sample_key(group[0])


class _GroupDecisionRecord(NamedTuple):
    """一个组的组决策连同它的判定输入（retry 谓词与优势注入**共用同一份**）。

    字段类型与旧实现写进 ``_graspo_group_decisions`` 的载荷保持一致（**list**）：那份台账
    的读者（指标与既有测试）按下标取 ``entry[3].decision`` / 逐项比较内容分。
    """

    keys: list[str]
    rewards: list[float]
    content_scores: list[float]
    decision: Any


def _is_structurally_annotated(annotation: Any) -> bool:
    """这条 completion 的标注里是否**真的**出现了结构角色（S/V/E）。

    对应 native 的 ``content_scores[i] > 0``：native 的 ``content_score`` 只有当
    JSON 围栏 / tool_call 标签被识别、且至少有一个字段被比对时才非零。纯散文
    （8B 模型在真实 ARD 样例上的典型输出）标注结果全是 ``TEXT`` → 这里返回 ``False``
    → ``classify_group`` 的 ``best_completion_has_parse_error=True`` → 组被
    RETRY/INVALID 拦下，而不再静默产出全 0 advantage。

    判据只取"可训练角色"（``CharTag.trainable``：S/V/E）——``T``(think) / ``W``(waste) /
    ``D``(dropped) 的 advantage 恒为 0，出现它们不代表这条 completion 有可用结构。
    """
    return any(
        tag in (CharTag.STRUCTURE, CharTag.VALUE, CharTag.ERROR)
        for tag in getattr(annotation, "tags", []) or []
    )


def _group_rewards(
    samples: list[Any], rewards_per_func: Any, reward_weights: Any
) -> dict[str, float]:
    """把 ms-swift 的 ``rewards_per_func`` 表还原成"每条样本一个加权标量"。

    ms-swift 的奖励表是 ``[N_global, num_reward_funcs]``（``_compute_rewards_per_func``
    里 gather 过），而 ``_compute_advantages`` 拿到的是**本进程的样本切片**。对应关系
    由**行序本身**给出：行 i ↔ 全局样本序（**rank-major + 每 rank 本地 rollout 序**）的第 i 条
    ——见 :func:`_gather_sample_blocks`；⛔ 不是"按 ``request_id`` 字典序重排"（``request_id``
    是逐样本 uuid4，与行序无关，排序会把 reward 挂到别的样本上）。
    绑定前后各有一道**可证伪**校验（:func:`_assert_key_order_matches_rows` 与
    :func:`_assert_paired_rows_match_source`），键序一旦与行序不同源即 ``AlignmentError``。

    Returns:
        ``{sample_key: reward}``；拿不到表或表行数不匹配时返回 ``{}``（调用方按 0.0 处理，
        并因 ``classify_group`` 的阈值语义退化为"全部需要重采样"——**不会**伪装成可训练）。
    """
    if rewards_per_func is None or not samples:
        return {}
    try:
        import torch

        weights = reward_weights
        if weights is None:
            weights = torch.ones(rewards_per_func.shape[1], dtype=rewards_per_func.dtype)
        else:
            weights = torch.as_tensor(weights, dtype=rewards_per_func.dtype)
        weighted = (rewards_per_func * weights.unsqueeze(0)).nansum(dim=1).tolist()
    except Exception:  # noqa: BLE001 - 奖励表形态异常时不让分类污染训练（§13.1 有痕降级）
        logger.warning(
            "graspo: could not reduce rewards_per_func to per-sample rewards", exc_info=True
        )
        return {}
    # ★ G2/I2 的"**同一作用域**"（T032 多卡缺陷修复）：表是 ``[N_global, …]``，而
    #   ``samples`` 只是**本进程的切片** ⇒ 拿来比对的键序也必须是**全局**键序。
    #   键序本身由 :func:`_gather_sample_blocks` 给出：**rank-major + 每 rank 本地 rollout 序**
    #   （= ``rewards_per_func`` 的行序，见该函数 docstring）。
    blocks = _gather_sample_blocks(samples)
    global_keys = [key for block in blocks for key, _stable in block]
    if len(global_keys) != len(weighted):
        # ★ P5/G2（option-a §2.3）：**删掉 positional fallback**。
        #   旧实现在长度不匹配时按行号配对并打 "falling back to positional pairing" 警告
        #   （实测 T044 40 次 / T045 80 次错位）——那是静默错位，必须显式失败（契约 I2）。
        raise AlignmentError(
            f"组奖励表与样本未按键对齐：rewards_per_func 有 {len(weighted)} 行，"
            f"而全局样本键有 {len(global_keys)} 条（I2）。禁止回退为按行号配对。"
        )
    # ★ 本地键 = **本地样本表的 rollout 序**（``samples`` 的插入序）。
    #   ⛔ 不要用 ``_global_sample_order``（str(request_id) 字典序）：``request_id`` 是逐样本
    #   uuid4（上游 ``rollout_mixin.py`` ``chatcmpl-{uuid4().hex}``），"字典序名次"与"行序"
    #   是**两个独立随机置换**——它正是本缺陷的根：行 i 属于 samples[i]，而键按字典序取
    #   该行 ⇒ 每行的 reward 挂到别人的样本上（组内亦然）。
    local_keys = [_sample_key(sample) for sample in samples]
    if len(set(local_keys)) != len(local_keys):
        duplicates = sorted({key for key in local_keys if local_keys.count(key) > 1})
        raise AlignmentError(f"本地样本键重复：{duplicates[:3]}（I2：键必须一一对应）")
    # ★ 诊断列（world>1 才打；单卡零额外开销、零新增日志）：
    #   缺这一行就无法判定"键序 ↔ 行序"到底怎么错配；有了它 ``table`` 的
    #   (键, 行) 配对真相直接可读，本缺陷可逐键定案（§17.5 事件区之外，仅 DEBUG）。
    world_size = len(blocks)
    if world_size > 1:
        logger.debug(
            "graspo: reward-table scope — rank=%s world=%d local_samples=%d global_keys=%s "
            "weighted=%s",
            os.environ.get("RANK", "?"),
            world_size,
            len(samples),
            global_keys,
            [round(float(value), 6) for value in weighted],
        )
    # ★★ 键序契约的**可证伪**校验（放在"按位置绑定行"之前，绑定之后再复核一次）：
    #   ① 本 rank 的 gather 键块必须**逐位等于**本地 rollout 序（entries 若被排序即红）；
    #   ② 全局键序里本 rank 的 rank-major 切片必须逐位等于本地序（flatten 后被重排即红）。
    _assert_key_order_matches_rows(global_keys, local_keys, blocks)
    table = keyed_rows_from_table(weighted, global_keys, what="组奖励表")
    # ★ 多卡下 ``table``（全局）**天然比**本地切片**多** ⇒ 这里按键**取本地那几行**，
    #   而不是要求两侧键集相等（后者只对单卡成立，会把多卡误判成错位）。
    #   ⛔ 依然 fail-closed：本地键在全局表里找不到行即抛错，⛔ 不回退按行号配对。
    missing = [key for key in local_keys if key not in table]
    if missing:
        raise AlignmentError(
            f"组奖励表里缺少本地样本键：{missing[:3]}（I2：每个本地 completion 都必须能在"
            "全局奖励表里按 request_id 找到对应行）。禁止回退为按行号配对。"
        )
    # ★★ 配对后复核：每个键拿到的 reward 必须**逐位等于**它在本 rank 行块里的源行
    #   （源行 = ``weighted[rank_offset + 本地序号]``，这是"行 ↔ 本地样本"的唯一真值）。
    #   绑定一旦被任何一层（键序/表实现）打散，这里立即红——不是靠"组内多重集不变"兜着。
    _assert_paired_rows_match_source(weighted, table, local_keys, blocks)
    return {key: table[key] for key in local_keys}


def _ragged_abs_mean(advantages: dict[str, list[float]]) -> float:
    """所有可训练组的 per-token advantage 的 |mean|（G3 的"非零信号"读数）。

    ``graspo/advantage_abs_mean`` 读的是**已注入 loss 的** advantage 张量（权威判据）；
    本函数读的是**注入前**的 ragged 值，用来区分"算出来是 0"与"注进去变 0"。
    """
    values = [abs(float(value)) for per_token in advantages.values() for value in per_token]
    return sum(values) / len(values) if values else 0.0


def _global_sample_order(samples: list[Any]) -> list[Any]:
    """按 ``request_id`` 字典序排序的样本列表（⛔ **不是** gather / 行序）。

    ★ 历史包袱：本函数曾被当作"gather 的顺序"，那是错的——``request_id`` 是逐样本
    ``uuid4``（上游 ``rollout_mixin.py`` ``chatcmpl-{uuid4().hex}``），"字典序名次"与
    "rollout 行序"是两个**独立随机置换**。行序的真值是 **rank-major + 每 rank 的本地
    rollout 序**（上游按位置把 ``local_advantages`` 写回同一份 ``samples`` 列表的连续切片；
    ``accelerate.gather`` 走 ``all_gather_into_tensor``）。本函数只保留给"按 id 展示/测试"用，
    ⛔ 任何"键 ↔ 奖励行"的绑定都不得经过它（见 :func:`_gather_sample_blocks`）。
    """
    if not all(getattr(sample, "request_id", "") for sample in samples):
        return list(samples)
    return sorted(samples, key=lambda sample: str(sample.request_id))


def _process_group_world_size() -> int:
    """当前默认进程组的 world_size；未初始化 / 不可用 ⇒ ``1``（单进程语义）。"""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size())
    except Exception:  # noqa: BLE001 - 拿不到就当单进程（与旧行为一致，不新增失败面）
        logger.debug("graspo: could not read distributed world size", exc_info=True)
    return 1


def _process_group_rank() -> int:
    """当前进程在默认进程组里的 rank；未初始化 / 不可用 ⇒ ``0``（单进程语义）。"""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # noqa: BLE001 - 拿不到就当 rank0（与 _process_group_world_size 同口径）
        logger.debug("graspo: could not read distributed rank", exc_info=True)
    return 0


def _all_gather_sample_blocks(entries: list[tuple[str, bool]]) -> list[list[tuple[str, bool]]]:
    """把各 rank 的 ``[(key, has_request_id)]`` 收集成**按 rank 分块**的列表。

    真实 ``all_gather_object`` 的语义是 ``out[i] = rank i 的 payload``，而
    ``rewards_per_func`` 的行表（``accelerate.gather`` → ``all_gather_into_tensor``）
    也是**同一 rank 序拼接** ⇒ ``blocks[0] + blocks[1] + …`` 就是行序。

    只在 world_size > 1 时调用；所有 rank 必须同时进入（``_group_rewards`` 在每个 rank 上
    对称调用，见 ``_compute_advantages``）。
    """
    import torch.distributed as dist

    gathered: list[Any] = [None] * _process_group_world_size()
    dist.all_gather_object(gathered, entries)
    return [list(part or []) for part in gathered]


def _all_gather_sample_entries(entries: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """``_all_gather_sample_blocks`` 的扁平化视图（rank-major，按位置拼接）。"""
    return [item for block in _all_gather_sample_blocks(entries) for item in block]


def _local_sample_entries(samples: list[Any]) -> list[tuple[str, bool]]:
    """本 rank 的键条目，**顺序 = ``samples`` 的插入序（本地 rollout 序）**。

    ⛔ 这里不做任何排序：行 i 属于 ``samples[i]``（上游 ``score_completions`` 对本地
    ``samples`` 列表逐条出局部行），排序即错配。
    """
    return [
        (_sample_key(sample), bool(getattr(sample, "request_id", "") or "")) for sample in samples
    ]


def _gather_sample_blocks(samples: list[Any]) -> list[list[tuple[str, bool]]]:
    """``rewards_per_func`` **行序**的**按 rank 分块**键序（契约 I2 的"同一作用域"）。

    ★ 行序真值（两侧都查过）：上游 ``score_completions(samples)`` 对**本地 samples 列表**
    逐条出行（行 i ↔ ``samples[i]``），再由 ``accelerate.gather``（``all_gather_into_tensor``）
    按 **rank 序**拼接 ⇒ 全局行序 = **rank-major + 每 rank 本地 rollout 序**。本函数返回的
    ``blocks`` 与它**逐位同源**：``[local_entries(rank0), local_entries(rank1), …]``。

    ★ 为什么必须 gather（T032）：``rewards_per_func`` 是 ``[N_global, …]``，而 ``samples``
    只是本进程切片 ⇒ 比对的键序必须是全局的（否则多卡必抛 I2：全局 16 行 vs 本地 8 条）。

    ★ **world ≤ 1 与 world > 1 走同一条构造**（只是不 gather）：`entries` 由
    :func:`_local_sample_entries` 给出本地 rollout 序 ⇒ dp=1 与 dp≥2 一并修好。
    曾经的两处病：``entries`` 走 ``_global_sample_order``（字典序，块内错配）、
    ``world_size <= 1`` 早返回同一份字典序键（dp=1 也错配）。

    ★ 防呆不放宽（⛔ 不静默放行、⛔ 不回退按行号配对）：

    - 跨 rank **重复键** ⇒ ``AlignmentError``（上游"复制而非切分"时表行数与样本数无法一一对应）；
    - 跨 rank 采样**缺 request_id** ⇒ ``AlignmentError``（没有稳定标识就无法确定全局键序）。

    :raises AlignmentError: 跨 rank 键重复，或缺少 ``request_id``。
    """
    entries = _local_sample_entries(samples)
    if _process_group_world_size() <= 1:
        return [entries]

    blocks = _all_gather_sample_blocks(entries)
    flat = [item for block in blocks for item in block]
    unstable = [key for key, stable in flat if not stable]
    if unstable:
        raise AlignmentError(
            f"跨 rank 采样缺少 request_id（如 {unstable[:3]}）——无法确定组奖励表的全局键序（I2）。"
        )
    seen: set[str] = set()
    duplicates: list[str] = []
    for key, _stable in flat:
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    if duplicates:
        raise AlignmentError(
            f"跨 rank 样本键重复：{sorted(set(duplicates))[:3]}（I2：每个 completion 在所有 "
            "rank 上必须恰好出现一次；上游按副本而非切片分发时不得静默放行）。"
        )
    return blocks


def _gather_sample_order(samples: list[Any]) -> list[str]:
    """``rewards_per_func`` **行序**所对应的**全局**键序（rank-major，含本地 rollout 序）。

    等于 :func:`_gather_sample_blocks` 的扁平视图：``blocks[0] + blocks[1] + …`` 的键。
    ⛔ 不排序（理由与红/绿见 ``tests/flow/backend/msswift/test_reward_row_order_rank_major.py``）。
    """
    return [key for block in _gather_sample_blocks(samples) for key, _stable in block]


def _first_mismatch(
    actual: list[str], expected: list[str], *, width: int = 3
) -> list[tuple[int, str, str]]:
    """两侧键序的前 ``width`` 个逐位差异，形如 ``[(index, 实际, 期望), …]``（报错用）。"""
    diffs: list[tuple[int, str, str]] = []
    for index, (left, right) in enumerate(zip(actual, expected, strict=False)):
        if left != right:
            diffs.append((index, left, right))
            if len(diffs) >= width:
                break
    return diffs


def _assert_key_order_matches_rows(
    global_keys: list[str],
    local_keys: list[str],
    blocks: list[list[tuple[str, bool]]],
    *,
    rank: int | None = None,
) -> None:
    """★ 键序契约（**可证伪**）：全局键序 == rank-major 行序，且本 rank 块 == 本地 rollout 序。

    这是"键序来源标志"的断言版本——它不依赖"组内奖励多重集不变"这种弱不变量，直接钉
    逐位次序。会在下列情况**变红**（``AlignmentError``）：

    1. `entries` 由 ``sorted(str(request_id))`` 构造（修复前的路径）⇒ 本 rank 块 ≠ 本地序；
    2. gather 后的扁平键序被任何一层重排 ⇒ 全局 rank-major 切片 ≠ 本地序；
    3. 传入的 ``local_keys`` 不是 ``samples`` 的序（例如又有人改回 ``_global_sample_order``）。

    它**不会**红的情形也说明了它的边界：若"字典序"恰好等于"rollout 序"（测试里单调递增
    的桩数据），它无区分力——所以回归夹具必须让行序 ≠ 字典序（见测试文件）。

    :raises AlignmentError: 键序与行序的 rank-major 契约不一致。
    """
    current = _process_group_rank() if rank is None else int(rank)
    if not 0 <= current < len(blocks):
        raise AlignmentError(
            f"rank {current} 不在 gather 结果里（blocks={len(blocks)}）——进程组 rank 与 "
            "all_gather_object 的分块不一致（I2：键序无法与行序对齐）。"
        )
    own_block = [key for key, _stable in blocks[current]]
    if own_block != list(local_keys):
        raise AlignmentError(
            "键序来源不一致：本 rank 的 gather 键块 != 本地样本 rollout 序（I2）。"
            f"前 3 个不同：{_first_mismatch(own_block, local_keys)}。"
            "键序必须与 rewards_per_func 的行序同源（rank-major + 本地 rollout 序），"
            "⛔ 不得按 str(request_id) 字典序重排（request_id 是逐样本 uuid4）。"
        )
    offset = sum(len(block) for block in blocks[:current])
    own_slice = list(global_keys[offset : offset + len(local_keys)])
    if own_slice != list(local_keys):
        raise AlignmentError(
            "键序与行序的 rank-major 契约不一致：全局键序在本 rank 的行块位置上 != 本地 "
            f"rollout 序（I2）。前 3 个不同：{_first_mismatch(own_slice, local_keys)}。"
        )


def _assert_paired_rows_match_source(
    weighted: list[float],
    table: dict[str, float],
    local_keys: list[str],
    blocks: list[list[tuple[str, bool]]],
    *,
    rank: int | None = None,
) -> None:
    """★★ 配对后复核：每个键拿到的 reward 必须等于它在本 rank 行块里的**源行**。

    源行 = ``weighted[rank_offset + 本地序号]``（行 i ↔ ``samples[i]``，这是上游
    ``score_completions`` 给行、``accelerate.gather`` 拼接后的唯一真值）。本函数把
    ``table[local_keys[i]]`` 与它逐位比对 ⇒ **逐样本归属**（不只是组内多重集）被钉住。

    会在 ``keyed_rows_from_table`` / ``<local_keys>`` 的任何一层打散绑定后变红
    （例如键与行错位、键序被排序、表实现改成排序配对）。夹具若用"组内奖励常数"则
    本函数无区分力——所以回归夹具的组内奖励必须非常数。

    :raises AlignmentError: 键拿到的奖励 != 其源行。
    """
    current = _process_group_rank() if rank is None else int(rank)
    offset = sum(len(block) for block in blocks[:current])
    source_rows = [float(weighted[offset + index]) for index in range(len(local_keys))]
    paired_rows = [float(table[key]) for key in local_keys]
    for index, (paired, source) in enumerate(zip(paired_rows, source_rows, strict=True)):
        if paired != source:
            raise AlignmentError(
                f"配对后校验失败：本地第 {index} 条样本（键 {local_keys[index]!r}）拿到 "
                f"reward={paired}，而其源行（rank 行块偏移 {offset} + 序号 {index}）是 "
                f"{source}（I2：逐样本 reward 归属必须与行序一致）。"
            )


def _sample_targets(sample: Any) -> list[dict[str, Any]] | None:
    """从数据集透传列里取 graspo ``targets``（JSON 字符串 → list）。"""
    import json

    extra = getattr(sample, "extra", None) or {}
    raw = extra.get(GRASPO_TARGETS_COLUMN)
    if raw is None:
        return None
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def _decode_completion(sample: Any, tokenizer: Any) -> str:
    """把已 token 化的 completion 解回文本（镜像 ms-swift ``_log_rollout`` 的做法）。

    ``_prepare_batch_inputs`` 之后，assistant 消息的 content 可能是：
    ``str``（未替换）、``list[int]``（token ids）、或 ``{"token_ids": [...]}``。
    这里按 ms-swift 自己的口径逐种显式处理，不猜。
    """
    for message in reversed(getattr(sample, "messages", []) or []):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, dict):
            content = content.get("token_ids")
        if isinstance(content, list) and tokenizer is not None:
            return tokenizer.decode(content)
        return ""
    return ""


def _format_type(sample: Any) -> str:
    """graspo 标注的格式族：tool_call（有 tool_calls 目标）或 json。

    与 native 侧同判据（``Sample.expects_tool_calls``）：目标里出现 ``tool_calls``
    即为工具调用格式，否则按 fenced JSON 处理。
    """
    targets = _sample_targets(sample) or []
    for target in targets:
        output = target.get("output") if isinstance(target, dict) else None
        if isinstance(output, dict) and output.get("tool_calls") is not None:
            return "tool_call"
    return "json"


def _rollout_groups(samples: list[Any], num_generations: int) -> list[list[Any]]:
    """把样本切成 rollout group。

    判据优先用 ``prompt_id``（同一 prompt 的 ``num_generations`` 条 completion 同组）；
    ``prompt_id`` 缺失时按 ``num_generations`` 顺序切块——ms-swift 的 ``RepeatSampler``
    就是以 mini_repeat_count=num_generations 复制的，两种判据在这里等价。
    """
    # ★ P5/G1（option-a §2.4）：**删掉"本进程切片当整组"的退化分支**。
    #   旧实现 `len(samples) <= num_generations ⇒ return [list(samples)]` 会把
    #   **不完整的切片**当成一个完整的组喂给算法层（实测 `groups_seen ≡ 1` 的机制根）。
    #   现在：不足一组 ⇒ IncompleteGroupError（显式失败，是防线不是退路，§3.4）。
    if num_generations <= 1:
        return [[sample] for sample in samples]
    if len(samples) < num_generations:
        raise IncompleteGroupError(
            f"不完整组：本进程只有 {len(samples)} 条样本，而每组需要 {num_generations} 条（I3）。"
            "禁止把本进程切片当成完整组 —— 请检查整组分片（msswift.group_sharding）。"
        )
    if all(getattr(sample, "prompt_id", "") for sample in samples):
        grouped: OrderedDict[str, list[Any]] = OrderedDict()
        for sample in samples:
            grouped.setdefault(str(sample.prompt_id), []).append(sample)
        # ★ 批内占位键 ≠ 全局组身份：``prompt_id`` 由 ms-swift 在**每批内从 0 重编号**
        #   （``rollout_mixin.py:1242-1258``），而 DAPO 重采样在 ``valid < gbs`` 时会从
        #   seed+1 的另一个迭代器取新 prompt 批并**追加**（``grpo_trainer.py:666-673`` /
        #   ``:2270-2286``）⇒ 拼接后同一批里会出现「两个完整 G 组都叫 prompt_0」。
        #   上游按**位置** ``rewards.view(-1, num_generations)`` 分组（``:704``），自洽；
        #   故同键 >G 条按**连续 G 块**切分（顺序与上游位置分组一致），而不是当成
        #   「1 组 2G 条」误报 I1。残块（如 2G+1）仍由下面的 ``assert_complete_group``
        #   显式失败——切块不放宽校验。
        groups = []
        for bucket in grouped.values():
            if len(bucket) <= num_generations:
                groups.append(bucket)
                continue
            groups.extend(
                bucket[start : start + num_generations]
                for start in range(0, len(bucket), num_generations)
            )
    else:
        groups = [
            list(samples[start : start + num_generations])
            for start in range(0, len(samples), num_generations)
        ]
    for group in groups:  # ★ 逐组机核（I1）：每组的条数必须恰为 G
        assert_complete_group(
            RolloutGroup(
                group_key=str(getattr(group[0], "prompt_id", "") or _sample_key(group[0])),
                completions=tuple(group),
                group_size=num_generations,
            )
        )
    return groups
