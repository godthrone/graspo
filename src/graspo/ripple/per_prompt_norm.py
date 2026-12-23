"""每题梯度单位范数 —— 算法层（ripple），零设施依赖。

**做什么**：给一题（= 一个 rollout group）的**答案位置**上的 ±1 与当前策略在该位置的
整词表分布 π，算出一个标量 ``|G_RL|``；下游拿 ``w = 1/|G_RL|`` 乘在这一题那一组**行**的
loss 上（乘的动作在 :mod:`graspo.ripple.loss` 的 ``row_weights``，本模块只做纯计算）。

**口径**（出处 ``.local/hb-workspace/20261222-lead/wp-per-prompt-norm.md`` §2）

    G_RL = Σ_t a_t (e_{y_t} − π_t)      |G_RL| = ‖G_RL‖₂（**整词表**）

- ``t`` 只取**答案位置**（:func:`answer_positions`）：工具名段与每个值字段各自的**首
  token** —— 就是真正拿到 ±1 的那个 token。⛔ 不是全序列 softmax（降本口径，逐字照
  dir-audit 的位置选择）。
- ``a_t`` 是**现行逐位置门控之后的 ±1**：直接读训练喂进 loss 的那份，本模块不重算、
  不改任何一条（P5 逐位置门控 / P4 逐 rollout / 组级判定都不在这里）。
- ``π_t`` 是当前策略在该位置的**整词表 softmax**；取 π 在设施层
  （``flow/backend/msswift/per_prompt_norm.py``），本模块只吃现成的概率。

**为什么需要这个标量**（dir-audit ``report_norm.md`` §1/§2）：聚合
cos(±1 方向, SFT 方向) 在训练真实的逐行 1/n 权重下只有 **+0.095**（base 批），
能量 **99.1%** 正交；每题单位范数是「不碰红线而唯一能把该比值抬起来」的候选
（0.095 → 0.164 base / 0.471 → 0.732 24 条）。代价是「多半对」被压下去（见报告）。

⚠ **范数空间**：这里的范数取在**整词表**；dir-audit 那张表用的是**候选 token 子空间上
的投影范数**（π 只在候选类别上求和）。两者取的 π 一样（整词表 softmax 的真实概率），
差别只在范数取在哪个空间。可观测差异（题间排序 Spearman）写在工作包报告里。

**不碰 2026-11-18 红线**：只产生**题级标量**，不改任何一条 ``a_t``、不做组内比较
（不减均值、不 z-score、不做 baseline）、**不产生 Σa = 0** ⇒ 不是组内中心化。

**边界（宪法 §1.1/§1.3）**：纯 torch 计算，可在 CPU 上单测；不取 π、不取组、不读配置、
不碰训练循环状态 —— 那三件事都在设施层。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from graspo.ripple.annotation.advantages import apply_tail_eos
from graspo.ripple.annotation.tokenize import TokenLabel, char_to_token_labels

__all__ = [
    "answer_gradient_norm",
    "answer_positions",
    "completion_token_ids",
    "completion_token_labels",
    "prompt_unit_norm_weight",
]


def completion_token_labels(
    completion_text: str,
    annotation: Any,
    tokenizer: Any,
    format_type: str,
    *,
    truncated_by_max: bool = False,
) -> list[TokenLabel]:
    """一条 completion 的 token 级标注（**唯一**组合方式，不在别处再写一遍）。

    ⛔ 这里只**按训练同一条路径调用**两个既有函数（``apply_tail_eos`` →
    ``char_to_token_labels``，见 :func:`graspo.ripple.annotation.advantages.
    compute_group_advantages` 的「1. 末尾 EOS 后处理 + token 级标注」段）：
    标注规则只有一份真相源，本函数不复制任何一条规则。

    Returns:
        与 ``compute_group_advantages`` 内部的 ``token_labels`` **同一个列表**
        （长度 = 该 completion 的生成 token 数，下标即 completion token 序）。
    """
    tags = apply_tail_eos(
        completion_text, annotation.tags, format_type, truncated_by_max=truncated_by_max
    )
    return char_to_token_labels(completion_text, tags, annotation.fields, tokenizer)


def completion_token_ids(completion_text: str, tokenizer: Any) -> list[int]:
    """completion 文本的 token id 列表，**下标与 :func:`completion_token_labels` 的 label
    下标同序**（跳过的特殊 token 不占位，判据与 ``char_to_token_labels`` 逐字相同）。

    **为什么需要它**：2026-12-23 第二次真机排查 —— ``|G_RL|`` 掉到 8.5e-07（离线 ≈5.1）。
    只有两种可能：①「答案位置被取错」（π_y ≈ 1 = 该位置是必然后续 token）；② a_t 太小。
    要区分 ①，得知道**我在张量里选中的那个 token，是不是文本里那个答案 token**
    （``char_to_token_labels`` 是**重新分词**文本，标签序与批里的生成 token 序不保证逐位相同）
    ⇒ 这里给出文本侧的 id，交给设施层与批里的 token 逐个比对（指标
    ``graspo/per_prompt_answer_token_match_rate``）。
    """
    encoding = tokenizer(completion_text, return_offsets_mapping=True)
    ids = encoding.get("input_ids")
    offsets = encoding.get("offset_mapping")
    if offsets is None:  # pragma: no cover - 防御（与 char_to_token_labels 同一条断言）
        raise ValueError("tokenizer must return offset_mapping (return_offsets_mapping=True)")
    return [int(token) for token, (start, end) in zip(ids, offsets, strict=True) if end > start]


def answer_positions(
    labels: Sequence[TokenLabel],
    advantages: Sequence[float],
) -> list[int]:
    """**答案位置**：每个字段取一个 token 下标 —— 该字段真拿到 ±1 的那个**首** token。

    判据与 dir-audit 的 ``first_token_of_span`` 同义（出处
    ``.local/hb-workspace/20261223-dir-audit/direction.py:57-80``）：字段的 ±1 落在
    **整个 token 都在字段 span 内**的位置上（``advantages._token_advantage``），
    所以「该字段第一个 ``a_t != 0`` 的 token」就是那个首 token。

    - 字段 = ``label.field``（工具名段是 ``__tool_name__``，参数值是参数名；工具名按
      「选错 = 值」的口径标成 VALUE，见 ``tool_call_labeler`` 的 B1 段）。
      本函数**不认字段名**：任何出现了的字段都算一个答案字段（M016 就是
      ``__tool_name__`` + ``action_type`` 两个）。
    - 该字段的 ±1 **整个被门控掉 / 被更前面的结构错误扔掉了** ⇒ ``a_t`` 全 0：退回该字段
      的首 token（此时它贡献 0，不是"跳过这题"）—— ⛔ 不臆造权重。
    - 顺序 = 字段首次出现的顺序（稳定，便于断言与逐位复现）。

    Args:
        labels: :func:`completion_token_labels` 的输出。
        advantages: 同一条 completion 的 per-token advantage（现行口径，不重算）。

    Returns:
        升序的 token 下标列表（可能为空：这条 completion 一个字段都没写到）。
    """
    first: dict[str, int] = {}
    scoring: dict[str, int] = {}
    for index, label in enumerate(labels):
        field = label.field
        if field is None:
            continue
        first.setdefault(field, index)
        if index < len(advantages) and advantages[index] != 0.0:
            scoring.setdefault(field, index)
    # dict 保持插入序 ⇒ 字段首次出现序；`scoring` 缺席 = 该字段整段被门控/丢弃。
    return [scoring.get(field, index) for field, index in first.items()]


def answer_gradient_norm(
    advantages: torch.Tensor,
    token_ids: torch.Tensor,
    probabilities: torch.Tensor,
) -> torch.Tensor:
    """``|G_RL| = ‖Σ_t a_t (e_{y_t} − π_t)‖₂``，范数取在**整词表**。

    Args:
        advantages: ``(K,)`` 答案位置上的 ±1（现行口径，⛔ 不改）。
        token_ids: ``(K,)`` 这些位置上**写出来的** token id（``y_t``）。
        probabilities: ``(K, V)`` 这些位置上的**整词表** π（行 = 一个答案位置）。

    Returns:
        0 维张量（float32）。``K == 0`` ⇒ 0（这一题没有答案位置进梯度 ⇒ 下游 w = 1）。

    逐位口径：``sigmoid`` 不是这里的事 —— ``G_RL`` 就是「把 logits 往 ``y_t`` 推的
    那一项对 softmax 的梯度之和」：``∇_z log π(y) = e_y − π``。``e_{y_t}`` 与 ``π_t`` 在
    同一个坐标系（整词表）里相加，所以范数可以直接取。
    """
    if advantages.shape != token_ids.shape:
        raise ValueError(
            f"advantages {tuple(advantages.shape)} 与 token_ids {tuple(token_ids.shape)} 长度不等"
        )
    if probabilities.dim() != 2 or probabilities.shape[0] != advantages.numel():
        raise ValueError(
            f"probabilities 形状 {tuple(probabilities.shape)} "
            f"与 {advantages.numel()} 个答案位置不匹配"
        )
    vocab = int(probabilities.shape[-1])
    ids = token_ids.to(torch.long)
    if ids.numel() and int(ids.max()) >= vocab:
        # fail-fast（与 loss.py 的越界断言同一条防呆）：越界会静默把 e_y 加到别的坐标上。
        raise ValueError(f"token_ids 越界：max={int(ids.max())} ≥ 词表大小 {vocab}")
    adv = advantages.to(torch.float32)
    probs = probabilities.to(torch.float32)
    gradient = -(adv.unsqueeze(-1) * probs).sum(dim=0)  # −Σ_t a_t π_t
    if adv.numel():
        gradient = gradient.index_add(0, ids, adv)  # + Σ_t a_t e_{y_t}
    return gradient.norm()


def prompt_unit_norm_weight(gradient_norm: torch.Tensor) -> torch.Tensor:
    """题级标量权重 ``w = 1 / |G_RL|``（**不做批内归一**）。

    - ``|G_RL| == 0``（这一题的答案位置一条 ±1 都没进来）⇒ ``w = 1.0``：这一题在答案位置
      本来就不产生梯度，硬取倒数会发散；给 1 等于"不重排"，并把这件事留给调用方计数
      （⛔ 不静默丢掉这题）。
    - ⛔ **不做 mean-1 归一**：``msswift.per_device_train_batch_size=8`` 时一个 micro-batch
      恰是**一题**（8 条 = 该题 G=8），归一后 ``w ≡ 1``、机制永不生效（2026-12-23 指挥官
      裁定）。代价是本题权重同时改这一步 loss 的**尺度**（≈0.17–0.44×），剂量会跟着变。
    """
    norm = torch.as_tensor(gradient_norm, dtype=torch.float32)
    return torch.where(norm > 0, 1.0 / norm.clamp_min(torch.finfo(torch.float32).tiny), 1.0)
