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

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from graspo.flow.adapter.contract import AlignmentError
from graspo.ripple.per_prompt_norm import (
    answer_gradient_norm,
    answer_positions,
    completion_token_ids,
    completion_token_labels,
    prompt_unit_norm_weight,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DIAGNOSTIC_KEYS",
    "NO_ANSWER_POSITION",
    "AnswerPosition",
    "attach_row_answer_positions",
    "prompt_unit_norm_row_weights",
    "row_answer_positions",
]

#: 挂在 ``grpo_batch`` 上的两个字段名（单一出处：读与写都用这两个常量，⛔ 不各写一遍字符串）。
#: ``ROW_GROUP_KEYS`` 装的是**题级（组实例）键**，⛔ 不是逐条 completion 的 ``request_id``
#: （用后者会把同一题的 8 行拆成 8 个桶，2026-12-23 真机实测过）。
ROW_GROUP_KEYS_ATTR = "graspo_row_group_keys"
ANSWER_POSITIONS_ATTR = "graspo_answer_positions"


@dataclass(frozen=True)
class AnswerPosition:
    """一行的**一个**答案位置（取 π 的定标点）。

    - ``label_index``：**文本侧**下标（``completion_token_labels`` 的第几个 token）。
      与 ``column`` 一起把「文本下标 ↔ 批列」两个数分开摆出来 —— 2026-12-23 N2c 就是靠它
      发现两者差 4 个 token（非思考前缀被算进文本、但不进 ``completion_mask``）。
    - ``column``：完成区帧的**张量列** —— 由 ``trainer._overwrite_advantages`` 里**写 ``a_t``
      用的同一套映射**给出（按 token id 对齐到 ``completion_mask`` 的 True 列；⛔ 不是"文本
      下标直接当列号"）。
    - ``advantage``：该位置的 **a_t（标注侧的 ±1）**。⛔ 不从张量里读：张量里的 a_t 是
      按同一套列映射写进去的，两者一致时相同；不一致时（列错位）**标注侧的值才是这一题的
      真 a_t**。2026-12-23 第二次真机排查把它显式带出来，就是为了不让权重跟着错位走。
    - ``expected_token_id``：**文本侧**这个位置应该是什么 token（``char_to_token_labels``
      是重新分词文本，与批里的生成 token 序不保证逐位相同）。设施层拿它与批里
      ``input_ids`` 的实际 token 比对 ⇒ 指标 ``graspo/per_prompt_answer_token_match_rate``
      （< 1 就是「我在张量里选中的位置不是文本里那个答案 token」）。
    """

    # §8.4 / §12.2 数据容器：**只按字段访问**，⛔ 不需要元组语义（下标 / 解包 / 当 dict 键）。
    label_index: int
    column: int
    advantage: float
    expected_token_id: int


def row_answer_positions(
    *,
    completion_text: str,
    annotation: Any,
    advantages: Sequence[float],
    tokenizer: Any,
    format_type: str,
    truncated_by_max: bool,
    text_to_column: Mapping[int, int],
) -> list[AnswerPosition]:
    """一行的**答案位置**（列下标 + a_t + 文本侧期望 token id）。

    为什么要 ``text_to_column``：文本 token 下标 → 批列的映射在
    ``trainer._overwrite_advantages`` 里已经定了（按 token id 对齐，那里也是 ``a_t`` 的写点）
    ⛔ 这里不另立一套 —— 2026-12-23 的 ±1 落点偏移就是"两处各算一次下标"招来的。

    对不上批列的答案位置**跳过**（不猜位、不按长度硬塞）。
    """
    labels = completion_token_labels(
        completion_text,
        annotation,
        tokenizer,
        format_type,
        truncated_by_max=truncated_by_max,
    )
    indices = answer_positions(labels, advantages)
    token_ids = completion_token_ids(completion_text, tokenizer)
    positions: list[AnswerPosition] = []
    for index in indices:
        # 对不上批列的 token（前缀 / 批里没有的 token）没有落点 ⇒ 跳过，宁少不崩。
        column = text_to_column.get(int(index))
        if column is None:
            continue
        positions.append(
            AnswerPosition(
                label_index=int(index),
                column=int(column),
                advantage=float(advantages[index]) if index < len(advantages) else 0.0,
                expected_token_id=(int(token_ids[index]) if index < len(token_ids) else -1),
            )
        )
    return positions


def attach_row_answer_positions(
    grpo_batch: Any,
    group_keys: Sequence[str],
    positions_per_row: Sequence[Sequence[AnswerPosition]],
) -> None:
    """把「行 → 题（``group_keys[row]``，**题级**键）+ 答案位置」挂到 ``grpo_batch``（就地）。"""
    grpo_batch.__setattr__(ROW_GROUP_KEYS_ATTR, list(group_keys))
    grpo_batch.__setattr__(
        ANSWER_POSITIONS_ATTR, [list(positions) for positions in positions_per_row]
    )


#: 一次性诊断（每个进程只打一条 `logger.warning`）。真机 stdout 只显示 warning 及以上
#: （`logger.info` 在跑次里 grep 不到，2026-12-23 实测），所以逐位置诊断必须走这里。
_DIAGNOSIS_LOGGED = False

#: `stats` 里**逐位置诊断**的键（★ 单一真相源：返回方与消费方都遍历它）。
#: 为什么必须收成一处（2026-12-23 审查 B1）：早退分支曾经只返回定标的 4 个键，而消费方
#: 读 9 个新键 ⇒ `KeyError('answer_pi_y_mean')`。空完成窗 / 没写出字段的 micro-batch 会
#: 走那条路 ⇒ 训练直接崩。两处共用同一份键表，这类漏键就不可能再发生。
DIAGNOSTIC_KEYS: tuple[str, ...] = (
    "answer_pi_y_mean",
    "answer_argmax_hit_rate",
    "answer_position_norm_mean",
    "answer_adv_abs_mean",
    "answer_token_match_rate",
    "logits_rows",
    "logits_offset",
    "completion_window",
    "sequence_length",
)

#: 逐位置诊断的**哨兵**：本 micro-batch 一个答案位置都没有（空完成窗 / 没写出字段 / 整组
#: 被门控）⇒ 没测到，给 -1。⛔ 不能用 0.0：那会与「真取了位置、读数恰好是 0」混起来
#: （`answer_position_norm_mean` 可以是 0 附近 —— 那恰恰是"位置取错"的现场特征）。
NO_ANSWER_POSITION = -1.0


def _no_answer_position_stats() -> dict[str, float]:
    """一个答案位置都没有时的读数：定标读数给「不重排」的中性值，逐位置诊断给哨兵。"""
    stats = {
        "groups": 0.0,
        "zero_norm_groups": 0.0,
        "grad_norm_mean": 0.0,
        "weight_max_over_min": 1.0,
    }
    stats.update({key: NO_ANSWER_POSITION for key in DIAGNOSTIC_KEYS})
    return stats


def _describe_position(tokenizer: Any, row_ids: Any, seq_pos: int, width: int = 12) -> str:
    """把选中位置前后各几个 token 解码出来（`⟦…⟧` 里是被选中的那个 token）。"""
    if tokenizer is None:
        return "<no tokenizer>"
    try:
        before = tokenizer.decode(row_ids[max(0, seq_pos - width) : seq_pos])
        piece = tokenizer.decode(row_ids[seq_pos : seq_pos + 1])
        after = tokenizer.decode(row_ids[seq_pos + 1 : seq_pos + 1 + width // 3])
        return f"{before}⟦{piece}⟧{after}"
    except Exception as exc:  # noqa: BLE001 诊断绝不影响训练
        return f"<decode failed: {exc!r}>"


def prompt_unit_norm_row_weights(
    model: Any,
    model_inputs: dict[str, Any],
    grpo_batch: Any,
    *,
    temperature: float = 1.0,
    padding_free: bool = False,
    tokenizer: Any = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """这一 micro-batch 的**逐行**权重：``w_row = 1 / |G_RL,题|``（题级标量）。

    Returns:
        ``(row_weights, stats)``：
        - ``row_weights``：``(B,)`` float32，与 ``grpo_batch.advantages`` 的行对齐；
          没有答案位置的题（或答案位置全被门控掉的题）是 ``1.0``（见算法层的
          ``prompt_unit_norm_weight``）。
        - ``stats``：定标读数（``groups`` / ``zero_norm_groups`` / ``grad_norm_mean`` /
          ``weight_max_over_min``）+ **逐位置诊断**（2026-12-23 第二次真机排查加）：
          ``answer_pi_y_mean`` / ``answer_argmax_hit_rate`` / ``answer_position_norm_mean`` /
          ``answer_adv_abs_mean`` / ``answer_token_match_rate`` / ``logits_rows`` /
          ``logits_offset`` / ``completion_window`` / ``sequence_length``。

    **诊断怎么读**（`|G_RL|` 掉到 8.5e-07 时逐个对）：
    - ``answer_pi_y_mean`` ≈0.4–0.6、``answer_argmax_hit_rate`` ≈0.5、
      ``answer_position_norm_mean`` ≈1.28：位置对（离线 100 题的口径）。
      ``pi_y`` ≈1.0 / ``position_norm`` ≈0：**选中的位置是"必然后续" token，位置取错了**。
    - ``answer_token_match_rate`` < 1：**文本侧 token ≠ 批里那个位置的 token**
      （重新分词错位）；= 1 则位置来源没问题。
    - ``answer_adv_abs_mean``：**不是**「必须 = 1.0」—— 被逐位置门控掉的字段，它的答案位置
      `a_t` **合法为 0**（P5：组内都写对的字段整字段置 0），所以现场读到 0.6–0.7 是正常的
      混合（有的字段进梯度、有的被门控）；**整批系统性 0** 才说明 a_t 取错
      （那时 `|G|` 也会是 0，看 `zero_norm_groups` 就知道）。
    - 哨兵 ``-1``：本 micro-batch 一个答案位置都没有（空完成窗 / 没写出字段 / 整组被门控）
      ⇒ ⛔ 没测到，不是 0。
    """
    if padding_free:
        raise AlignmentError(
            "training.per_prompt_unit_norm 需要 HF 完成区帧（completion_mask/logps 都是 "
            "[B, L]），但本档 padding_free=True：打包后是 [1, total_nnz] + seq_lengths，"
            "行↔列不再是这套映射。⛔ 不猜、不近似 —— 请关掉 padding_free/packing，"
            "或关掉这个开关。"
        )
    keys = getattr(grpo_batch, ROW_GROUP_KEYS_ATTR, None)
    positions = getattr(grpo_batch, ANSWER_POSITIONS_ATTR, None)
    if keys is None or positions is None:
        raise AlignmentError(
            "training.per_prompt_unit_norm 开着，但本 micro-batch 的 grpo_batch 上没有 "
            f"{ROW_GROUP_KEYS_ATTR}/{ANSWER_POSITIONS_ATTR}（挂载点在 _overwrite_advantages）。"
            "缺映射时**不**退化成权重恒 1：那会让「开关开着」与「开关关着」的读数不可分。"
        )
    input_ids = model_inputs["input_ids"]
    keep = getattr(grpo_batch, "logits_to_keep", None)
    if not isinstance(keep, int):
        raise AlignmentError(
            f"training.per_prompt_unit_norm 需要整型 logits_to_keep，得到 logits_to_keep={keep!r}。"
        )
    rows = int(input_ids.shape[0])
    seq_len = int(input_ids.shape[-1])
    if len(keys) != rows or len(positions) != rows:
        raise AlignmentError(
            f"行数失配：keys={len(keys)} / positions={len(positions)} vs input_ids 行数 {rows}。"
        )
    if keep > seq_len:
        raise AlignmentError(f"logits_to_keep={keep} > 序列长度 {seq_len}（帧不自洽）。")

    if not any(len(row_positions) for row_positions in positions):
        # 一个答案位置都没有（空完成窗 / 没写出任何字段 / 整组被门控掉）⇒ **不重排**：
        # 权重恒 1（= 与关着一样），⛔ 连那次 π 前向都不跑。诊断给哨兵 -1（不是 0，见常量）。
        return (
            torch.ones(rows, dtype=torch.float32, device=input_ids.device),
            _no_answer_position_stats(),
        )

    # ── 取 π：答案位置的行 → logits 行 ────────────────────────────────────────
    row_index: list[int] = []
    label_indices: list[int] = []
    logit_index: list[int] = []
    token_ids: list[int] = []
    expected_ids: list[int] = []
    adv_values: list[float] = []
    seq_positions: list[int] = []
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
        for row, row_positions in enumerate(positions):
            for position in row_positions:
                col = position.column
                row_index.append(row)
                label_indices.append(int(position.label_index))
                logit_index.append(offset + col)
                seq_pos = seq_len - keep + col
                seq_positions.append(seq_pos)
                # 这一列**写出来的** token（= y_t）：完成区第 col 列 ↔ 序列第 seq_len-keep+col 列。
                # ⚠ 它必须与 π 取自**同一个位置**（下面 `logits[row_t, logit_t]` 用的同一组列）。
                token_ids.append(int(input_ids[row, seq_pos]))
                expected_ids.append(int(position.expected_token_id))
                # a_t 用**标注侧**的值（见 AnswerPosition）：列错位时它才是这一题的真 a_t。
                adv_values.append(float(position.advantage))
        row_t = torch.tensor(row_index, dtype=torch.long, device=logits.device)
        logit_t = torch.tensor(logit_index, dtype=torch.long, device=logits.device)
        # π = softmax(logits / temperature)：上游在同一条 logps 路径上先
        # `logits.div_(self.temperature)`（:1571）⇒ 这里同口径（temperature 默认 1.0）。
        probs = torch.softmax(logits[row_t, logit_t].to(torch.float32) / temperature, dim=-1)
        del logits  # 立刻放开 (B, L+1, V)：下面还要跑反传，别把它多留一趟

    adv_t = torch.tensor(adv_values, dtype=torch.float32, device=probs.device)
    tok_t = torch.tensor(token_ids, dtype=torch.long, device=probs.device)

    # ── 逐位置诊断（2026-12-23 第二次真机排查）────────────────────────────────
    #   目的只有一个：一眼看出「我在张量里选中的那个位置，是不是文本里的答案首 token」。
    #   ⛔ 只读、`no_grad`、不进任何数学；`|G_RL|` 还是下面 `answer_gradient_norm` 算的那一个。
    with torch.no_grad():
        pi_y = probs.gather(-1, tok_t.reshape(-1, 1)).squeeze(-1)
        argmax_ids = probs.argmax(dim=-1)
        argmax_hit = (argmax_ids == tok_t).to(torch.float32)
        one_hot = torch.nn.functional.one_hot(tok_t.clamp(min=0), int(probs.shape[-1])).to(
            probs.dtype
        )
        position_norm = (one_hot - probs).norm(dim=-1)
        expected_t = torch.tensor(expected_ids, dtype=torch.long, device=probs.device)
        token_match = (tok_t == expected_t).to(torch.float32)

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
        # ── 逐位置诊断（见函数 docstring 的「诊断怎么读」）────────────────────
        "answer_pi_y_mean": float(pi_y.mean()),
        "answer_argmax_hit_rate": float(argmax_hit.mean()),
        "answer_position_norm_mean": float(position_norm.mean()),
        "answer_adv_abs_mean": float(adv_t.abs().mean()),
        "answer_token_match_rate": float(token_match.mean()),
        "logits_rows": float(frame_rows),
        "logits_offset": float(offset),
        "completion_window": float(keep),
        "sequence_length": float(seq_len),
    }
    # 键表自检（fail-loud）：正常路径返回的键**必须**覆盖消费方要读的那份表。
    # ⛔ 不允许"某个分支少返回几个键"——2026-12-23 审查 B1 就是这样崩的训练。
    missing = [key for key in DIAGNOSTIC_KEYS if key not in stats]
    if missing:
        raise AlignmentError(
            f"每题梯度单位范数的读数缺键 {missing}（消费方按 DIAGNOSTIC_KEYS 遍历）⇒ "
            "任一条返回路径都必须给全套键（没测到的用哨兵 "
            f"{NO_ANSWER_POSITION}）。"
        )
    _log_position_diagnosis(
        tokenizer=tokenizer,
        input_ids=input_ids,
        stats=stats,
        seq_positions=seq_positions,
        row_index=row_index,
        label_indices=label_indices,
        token_ids=token_ids,
        expected_ids=expected_ids,
        adv_values=adv_values,
        pi_y=pi_y.tolist(),
        argmax_ids=argmax_ids.tolist(),
        position_norm=position_norm.tolist(),
    )
    return row_weights, stats


def _log_position_diagnosis(
    *,
    tokenizer: Any,
    input_ids: Any,
    stats: dict[str, float],
    seq_positions: Sequence[int],
    row_index: Sequence[int],
    label_indices: Sequence[int],
    token_ids: Sequence[int],
    expected_ids: Sequence[int],
    adv_values: Sequence[float],
    pi_y: Sequence[float],
    argmax_ids: Sequence[int],
    position_norm: Sequence[float],
) -> None:
    """一次性 `logger.warning` 打出逐位置诊断（含解码后的上下文窗口）。

    ⛔ 每个进程只打一条；`try/except` 包住 —— 诊断绝不因为解码失败影响训练。
    """
    global _DIAGNOSIS_LOGGED
    if _DIAGNOSIS_LOGGED:
        return
    _DIAGNOSIS_LOGGED = True
    try:
        window_start = int(stats["sequence_length"] - stats["completion_window"])
        lines = [
            "[per-prompt-norm diag] "
            f"logits_rows={stats['logits_rows']:.0f} offset={stats['logits_offset']:.0f} "
            f"completion_window={stats['completion_window']:.0f} "
            f"window_start={stats['sequence_length'] - stats['completion_window']:.0f} "
            f"sequence_length={stats['sequence_length']:.0f} groups={stats['groups']:.0f} "
            f"|G|={stats['grad_norm_mean']:.3e} "
            f"pi_y={stats['answer_pi_y_mean']:.3f} "
            f"argmax_hit={stats['answer_argmax_hit_rate']:.2f} "
            f"|e_y-pi|={stats['answer_position_norm_mean']:.3e} "
            f"|a_t|={stats['answer_adv_abs_mean']:.3f} "
            f"token_match={stats['answer_token_match_rate']:.2f}"
        ]
        for i in range(min(4, len(seq_positions))):
            row = row_index[i]
            seq_pos = seq_positions[i]
            context = _describe_position(tokenizer, input_ids[row], seq_pos)
            piece = "?"
            argmax_piece = "?"
            if tokenizer is not None:
                # ★ piece / argmax 各自解码：piece 解不出 ⇒ 保持既有占位符 "?"。
                #   与改前（单个 try）的唯一差异就在这一态 —— 此时 argmax 仍会被解出、保留真值。
                try:
                    piece = tokenizer.decode([token_ids[i]])
                except Exception:  # noqa: BLE001 诊断绝不抛：解不出即保持既有占位符 "?"
                    piece = "?"
                try:
                    argmax_piece = tokenizer.decode([argmax_ids[i]])
                except Exception:  # noqa: BLE001 诊断绝不抛：同上
                    argmax_piece = "?"
            lines.append(
                f"  pos{i}: row={row} 文本下标={label_indices[i]} 批列={seq_pos - window_start} "
                f"seq_pos={seq_pos} "
                f"y={token_ids[i]} {piece!r} "
                f"{'==' if token_ids[i] == expected_ids[i] else '!='} 文本侧={expected_ids[i]} "
                f"a_t={adv_values[i]:+.1f} pi_y={pi_y[i]:.3e} "
                f"argmax={argmax_ids[i]} {argmax_piece!r} |e_y-pi|={position_norm[i]:.3e} "
                f"ctx={context!r}"
            )
        logger.warning("\n".join(lines))
    except Exception as exc:  # noqa: BLE001 诊断绝不影响训练
        logger.warning("[per-prompt-norm diag] failed: %r", exc)
