"""每题梯度单位范数 —— 设施层（msswift）：**取组**与**取 π**。

算法（``|G_RL|`` 怎么算、w 怎么定）在同名算法层模块
:mod:`graspo.ripple.per_prompt_norm`；本模块只做算法层拿不到的两件事：

1. **取组**：一行的「这是哪一题」+「这题答案位置在完成区第几列」。这两样在
   ``_postprocess_batch`` 里现成（那里有 samples / tokenizer / 标注），把它们挂到
   **同一个 ``grpo_batch`` 对象**上 —— 上游 ``compute_loss`` 收到的
   ``inputs['grpo_batch']`` 就是它（ms-swift 4.5.3 ``grpo_trainer.py:868``）⇒ 不依赖
   任何调用顺序、不另立行序契约。
2. **取 π**：**必须单独算**。上游 ``_get_logps_via_local_forward``（``grpo_trainer.py:
   1554-1598``）在 ``:1568`` 拿 ``model(**model_inputs).logits``，``:1572`` 之后只把
   **per-token logps** 交回 graspo（graspo 侧 ``trainer.py:254-256``），整词表 logits 在
   上游内部消费掉、不返回。所以这里用 ``torch.no_grad()`` 再跑一次
   ``model(**model_inputs).logits``：
   - ``model_inputs`` 是**干净入参白名单**（上游 ``utils.py:2144-2152``「``model(**model_inputs)``
     needs no key filtering」）⇒ 可以直接喂模型；
   - 上游已把它 ``model_inputs['logits_to_keep']`` 就地改成 ``L+1``（``:1564-1565``）⇒
     这次前向只回 ``(B, L+1, V)``（**完成区窗口**，不是整条序列），且上游那份 logits 在
     这之前已经释放 ⇒ **峰值不翻倍**；
   - 我们只在答案位置的 ≤2B 行上取 π（16 × 151936 × 4B ≈ 10 MB）。
   ⚠ 更省的做法是"在上游那一次前向里 hook 输出头、省掉这次前向"，本次**不做**
   （要多一套钩子状态与模块发现，收益只是省一次前向）。

**⛔ 只认 HF 完成区帧**：GRPO 的 collate 硬写 ``use_logits_to_keep=True``
（``grpo_trainer.py:759``）⇒ ``completion_mask`` / ``logps`` 都是 ``[B, L]``（``L =
logits_to_keep``，``utils.py:1933-1936``）。``padding_free`` 一开，帧会变成「打包后的
``[1, total_nnz]`` + ``seq_lengths``」⇒ 行↔列不再是我们这套映射，**显式拒绝**
（不猜、不近似）。

**边界（宪法 §1.1/§1.3）**：本模块不判口径、不算 |G|、不改任何 ``a_t``；口径与算式全部
在算法层。取不到就 fail-closed（``AlignmentError``），⛔ 不静默退化成"权重恒 1"。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from graspo.flow.adapter.contract import AlignmentError
from graspo.ripple.per_prompt_norm import (
    answer_gradient_norm,
    answer_positions,
    completion_token_labels,
    prompt_unit_norm_weight,
)

__all__ = [
    "attach_row_answer_columns",
    "prompt_unit_norm_row_weights",
    "row_answer_columns",
]

#: 挂在 ``grpo_batch`` 上的两个字段名（单一出处：读与写都用这两个常量，⛔ 不各写一遍字符串）。
#: ``ROW_GROUP_KEYS`` 装的是**题级（组实例）键**，⛔ 不是逐条 completion 的 ``request_id``
#: （用后者会把同一题的 8 行拆成 8 个桶，2026-12-23 真机实测过）。
ROW_GROUP_KEYS_ATTR = "graspo_row_group_keys"
ANSWER_COLUMNS_ATTR = "graspo_answer_columns"


def row_answer_columns(
    *,
    completion_text: str,
    annotation: Any,
    advantages: Sequence[float],
    tokenizer: Any,
    format_type: str,
    truncated_by_max: bool,
    columns: Sequence[int],
) -> list[int]:
    """一行的**答案位置列下标**（完成区帧的张量列）。

    为什么要 ``columns``：completion token 序 → 张量列的映射在
    ``trainer._overwrite_advantages`` 里已经定了（``mask[row].nonzero()``，那里也是
    ``a_t`` 的写点）⛔ 这里不另立一套。
    """
    labels = completion_token_labels(
        completion_text,
        annotation,
        tokenizer,
        format_type,
        truncated_by_max=truncated_by_max,
    )
    indices = answer_positions(labels, advantages)
    # ``i < len(columns)``：该行完成区比 token 列表短时（不该发生）不越界取值，宁少不崩。
    return [int(columns[i]) for i in indices if i < len(columns)]


def attach_row_answer_columns(
    grpo_batch: Any,
    group_keys: Sequence[str],
    columns_per_row: Sequence[Sequence[int]],
) -> None:
    """把「行 → 题（``group_keys[row]``，**题级**键）+ 答案位置列」挂到 ``grpo_batch``（就地）。"""
    grpo_batch.__setattr__(ROW_GROUP_KEYS_ATTR, list(group_keys))
    grpo_batch.__setattr__(ANSWER_COLUMNS_ATTR, [list(cols) for cols in columns_per_row])


def prompt_unit_norm_row_weights(
    model: Any,
    model_inputs: dict[str, Any],
    grpo_batch: Any,
    *,
    temperature: float = 1.0,
    padding_free: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """这一 micro-batch 的**逐行**权重：``w_row = 1 / |G_RL,题|``（题级标量）。

    Returns:
        ``(row_weights, stats)``：
        - ``row_weights``：``(B,)`` float32，与 ``grpo_batch.advantages`` 的行对齐；
          没有答案位置的题（或答案位置全被门控掉的题）是 ``1.0``（见算法层的
          ``prompt_unit_norm_weight``）。
        - ``stats``：四个读数（``groups`` / ``zero_norm_groups`` / ``grad_norm_mean`` /
          ``weight_max_over_min``），供训练指标落账 —— 没有它们，"开关到底动没动"只能靠读代码。
    """
    if padding_free:
        raise AlignmentError(
            "training.per_prompt_unit_norm 需要 HF 完成区帧（completion_mask/logps 都是 "
            "[B, L]），但本档 padding_free=True：打包后是 [1, total_nnz] + seq_lengths，"
            "行↔列不再是这套映射。⛔ 不猜、不近似 —— 请关掉 padding_free/packing，"
            "或关掉这个开关。"
        )
    keys = getattr(grpo_batch, ROW_GROUP_KEYS_ATTR, None)
    columns = getattr(grpo_batch, ANSWER_COLUMNS_ATTR, None)
    if keys is None or columns is None:
        raise AlignmentError(
            "training.per_prompt_unit_norm 开着，但本 micro-batch 的 grpo_batch 上没有 "
            f"{ROW_GROUP_KEYS_ATTR}/{ANSWER_COLUMNS_ATTR}（挂载点在 _overwrite_advantages）。"
            "缺映射时**不**退化成权重恒 1：那会让「开关开着」与「开关关着」的读数不可分。"
        )
    input_ids = model_inputs["input_ids"]
    advantages = getattr(grpo_batch, "advantages", None)
    keep = getattr(grpo_batch, "logits_to_keep", None)
    if advantages is None or not isinstance(keep, int):
        raise AlignmentError(
            "training.per_prompt_unit_norm 需要 grpo_batch.advantages 与整型 "
            f"logits_to_keep，得到 advantages={type(advantages).__name__}, "
            f"logits_to_keep={keep!r}。"
        )
    rows = int(input_ids.shape[0])
    seq_len = int(input_ids.shape[-1])
    if len(keys) != rows or len(columns) != rows:
        raise AlignmentError(
            f"行数失配：keys={len(keys)} / columns={len(columns)} vs input_ids 行数 {rows}。"
        )
    if keep > seq_len:
        raise AlignmentError(f"logits_to_keep={keep} > 序列长度 {seq_len}（帧不自洽）。")

    # ── 取 π：答案位置的行 → logits 行 ────────────────────────────────────────
    row_index: list[int] = []
    logit_index: list[int] = []
    token_ids: list[int] = []
    adv_values: list[float] = []
    with torch.no_grad():
        logits = model(**model_inputs).logits
        frame_rows = int(logits.shape[1])
        if frame_rows == keep + 1:
            # 上游传了 logits_to_keep = L+1 ⇒ 行 c 就是完成区第 c 列（logits[:, -(L+1):-1]
            # ↔ input_ids[:, -L:] 的错位已经由那次切片吃掉，见 grpo_trainer.py:1570/1573）。
            offset = 0
        elif frame_rows == seq_len:
            # 模型不吃 logits_to_keep ⇒ 回整条序列的 logits：位置 p 的预测在行 p-1。
            offset = seq_len - keep - 1
        else:
            raise AlignmentError(
                f"logits 行数 {frame_rows} 既不是 logits_to_keep+1={keep + 1} 也不是 "
                f"序列长度 {seq_len}：帧不认识，⛔ 不猜。"
            )
        for row, cols in enumerate(columns):
            for col in cols:
                row_index.append(row)
                logit_index.append(offset + col)
                # 这一列**写出来的** token（= y_t）：完成区第 col 列 ↔ 序列第 seq_len-keep+col 列。
                token_ids.append(int(input_ids[row, seq_len - keep + col]))
                adv_values.append(float(advantages[row, col]))
        if not row_index:
            # 这一批一个答案位置都没有（全被门控/丢弃）⇒ 所有权重恒 1（= 不重排）。
            return (
                torch.ones(rows, dtype=torch.float32, device=input_ids.device),
                {
                    "groups": 0.0,
                    "zero_norm_groups": 0.0,
                    "grad_norm_mean": 0.0,
                    "weight_max_over_min": 1.0,
                },
            )
        row_t = torch.tensor(row_index, dtype=torch.long, device=logits.device)
        logit_t = torch.tensor(logit_index, dtype=torch.long, device=logits.device)
        # π = softmax(logits / temperature)：上游在同一条 logps 路径上先
        # `logits.div_(self.temperature)`（:1571）⇒ 这里同口径（temperature 默认 1.0）。
        probs = torch.softmax(logits[row_t, logit_t].to(torch.float32) / temperature, dim=-1)
        del logits  # 立刻放开 (B, L+1, V)：下面还要跑反传，别把它多留一趟

    adv_t = torch.tensor(adv_values, dtype=torch.float32, device=probs.device)
    tok_t = torch.tensor(token_ids, dtype=torch.long, device=probs.device)

    # ── 逐题定标：w = 1/|G_RL,题| ─────────────────────────────────────────────
    # 桶键 = **题级（组实例）键**（见 ROW_GROUP_KEYS_ATTR 的说明）：同一题的 8 行必须落在
    # 同一个桶里，否则「每题一个标量」会退化成「每条 completion 一个标量」。
    buckets: dict[str, list[int]] = {}
    for index, row in enumerate(row_index):
        buckets.setdefault(keys[row], []).append(index)
    weights: dict[str, float] = {}
    norms: list[float] = []
    zero_norm_groups = 0
    for key, indexes in buckets.items():
        selector = torch.tensor(indexes, dtype=torch.long, device=probs.device)
        norm = answer_gradient_norm(adv_t[selector], tok_t[selector], probs[selector])
        weight = float(prompt_unit_norm_weight(norm))
        norms.append(float(norm))
        weights[key] = weight
        if float(norm) <= 0.0:
            zero_norm_groups += 1

    row_weights = torch.ones(rows, dtype=torch.float32, device=probs.device)
    for row, key in enumerate(keys):
        weight = weights.get(key)
        if weight is not None:
            row_weights[row] = weight
    weight_values = list(weights.values())
    smallest = min(weight_values) if weight_values else 0.0
    stats = {
        "groups": float(len(buckets)),
        "zero_norm_groups": float(zero_norm_groups),
        "grad_norm_mean": float(sum(norms) / len(norms)) if norms else 0.0,
        "weight_max_over_min": (float(max(weight_values) / smallest) if smallest > 0.0 else 1.0),
    }
    return row_weights, stats
