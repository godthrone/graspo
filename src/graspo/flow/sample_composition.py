"""「题目构成比例」旋钮：按题目 id 的重复次数展开题表。

**为什么需要它**（2026-12-22 主席裁定）：今天是 1:1 均匀进梯度 —— 每个 epoch 把 100 道题
各跑一次，只按 ``seed+epoch`` 洗牌，不抽样、不加权。而"会做的题"被全对门控成 0
（拿不到正信号 ⇒ 有遗忘风险）、"不会的题"只有 −1 没有 +1。所以需要一个只调
**"哪些题进题表、各进几次"** 的旋钮 —— 它只改题目构成，不碰 advantage 语义、
逐位置门控、P4 逐 rollout、loss 分母、组级跳过谓词。

设施层（flow）：题目进批的构成是设施，不是算法（``core/schema.py`` 的
``data.sample_repeat_counts`` 是它的唯一配置来源）。

**两个消费点，同一个函数**（``(backend, train_method)`` 的合法组合见 ``core/schema.py``
的 ``SAMPLE_REPEAT_COUNTS_CONSUMERS``）：

- ``native``：``backend/native/trainer/trainer.py`` 的**题表**展开；
- ``msswift``：``backend/msswift/dataset.py`` 的 **RLHF 数据集行**（提示词行多写几份）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from graspo.core.schema import Sample


def _sample_id(sample: Sample) -> str | None:
    """题目的 id —— 训练数据 JSONL 记录的 ``id`` 字段。

    ``sample_from_record`` 把 ``id`` 与其它非 messages/targets/tools 键一起收进
    ``metadata``，所以这里读 ``metadata["id"]``，不新增数据契约。

    ⚠ 已知边界：ARD v3 记录（``targets[0].output.content`` 是 ``str``）经 msswift 的
    适配器后，``id`` 落在 ``metadata["metadata"]["id"]`` ⇒ 这里认不到（配置里点名它
    会被"未知 id"拒绝，**不会**静默失效）。实测在跑的臂（``subsets-v2/M016.jsonl``）
    是 graspo 原生形态，``id`` 在顶层。
    """
    value = sample.metadata.get("id")
    return value if isinstance(value, str) and value else None


def expand_samples_by_repeat_count(
    samples: Sequence[Sample],
    repeat_counts: Mapping[str, int],
) -> list[Sample]:
    """按题目 id 的重复次数展开题表（该 epoch 要跑的全部题目）。

    语义（逐条都有测试钉住，见 ``tests/flow/test_sample_composition.py``）：

    - ``repeat_counts`` 为空 ⇒ **原样返回**（同一个顺序、同一条数、同一批对象）⇒
      默认配置与不配置逐位一致；
    - 次数 ``n`` ⇒ 该题在题表里出现 ``n`` 次，位置＝它在原题表里的位置；
    - 次数 ``0`` ⇒ 该题**不进题表**；
    - 没写进映射的题 ⇒ 1 次；没有 ``id`` 的样本无法被点名 ⇒ 也是 1 次；
    - 映射里有、数据里没有的 id ⇒ 拒绝（拼错的 id 不得静默失效）。

    ⚠ 边界：这里只决定**谁进几张卷**。一个 step 的"题数"语义不变 ——
    ``training.rollout_queue_batch_size`` 数的仍是题表的**行**，重复出来的行照样占位。
    """
    if not repeat_counts:
        return list(samples)
    known_ids = {sample_id for sample in samples if (sample_id := _sample_id(sample))}
    unknown = sorted(set(repeat_counts) - known_ids)
    if unknown:
        raise ValueError(
            "data.sample_repeat_counts names sample id(s) that are not in the training "
            f"data: {unknown}. Keys must be the JSONL record's 'id' field "
            "(a misspelt id would otherwise be silently ignored)."
        )
    table: list[Sample] = []
    for sample in samples:
        sample_id = _sample_id(sample)
        repeat = 1 if sample_id is None else int(repeat_counts.get(sample_id, 1))
        table.extend([sample] * repeat)
    return table
