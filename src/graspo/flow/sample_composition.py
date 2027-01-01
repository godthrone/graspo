"""「题目构成比例」旋钮：按题目 id 的重复次数展开题表。"""

from collections.abc import Mapping, Sequence

from graspo.core.schema import Sample


def _sample_id(sample: Sample) -> str | None:
    """
    题目的 id —— 训练数据 JSONL 记录的 ``id`` 字段。
    ``sample_from_record`` 把 ``id`` 与其它非 messages/targets/tools 键一起收进
    ``metadata``，所以这里读 ``metadata["id"]``，不新增数据契约。
    ⚠ 已知边界：ARD v3 记录（``targets[0].output.content`` 是 ``str``）经 msswift 的
    适配器后，``id`` 落在 ``metadata["metadata"]["id"]`` ⇒ 这里认不到（配置里点名它
    会被"未知 id"拒绝，**不会**静默失效）。实测在跑的臂
    是 graspo 原生形态，``id`` 在顶层。
    """
    value = sample.metadata.get("id")
    return value if isinstance(value, str) and value else None


def expand_samples_by_repeat_count(
    samples: Sequence[Sample],
    repeat_counts: Mapping[str, int],
) -> list[Sample]:
    """
    按题目 id 的重复次数展开题表（该 epoch 要跑的全部题目）。
    语义（逐条都有测试钉住）：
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
