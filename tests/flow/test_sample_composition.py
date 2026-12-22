"""「题目构成比例」旋钮：按题目 id 的重复次数展开题表（设施层纯变换）。

钉住的语义（缺一不可）：

- 缺省／空映射 ⇒ 题表逐项不变（身份、顺序、条数都相同）；
- 次数 n ⇒ 该题在题表里出现 n 次，位置＝它在原题表里的位置；
- 次数 0 ⇒ 该题不进题表；
- 未知 id ⇒ 拒绝（拼错的 id 不得静默失效）；
- 没有 ``id`` 的样本 ⇒ 按缺省的 1 次进题表；
- 一个 step 的「题数」语义不变：``rollout_queue_batch_size`` 数的仍是**题表行**。
"""

import pytest

from graspo.core.schema import Sample
from graspo.flow.sample_composition import expand_samples_by_repeat_count


def _sample(sample_id: str | None) -> Sample:
    metadata = {} if sample_id is None else {"id": sample_id}
    return Sample(
        messages=[{"role": "user", "content": "prompt"}],
        targets=[{"output": {"tool_calls": [{"name": "rotate_arm"}]}}],
        metadata=metadata,
    )


def _ids(samples: list[Sample]) -> list[str | None]:
    return [sample.metadata.get("id") for sample in samples]


def test_empty_repeat_counts_keeps_the_sample_table_identical() -> None:
    """默认逐位一致：空映射 ⇒ 同一个顺序、同一条数、同一批对象。"""
    samples = [_sample("q0"), _sample("q1"), _sample("q2")]
    table = expand_samples_by_repeat_count(samples, {})
    assert table == samples
    assert _ids(table) == ["q0", "q1", "q2"]
    assert all(kept is origin for kept, origin in zip(table, samples, strict=True))
    assert table is not samples


def test_repeat_count_two_yields_two_rows_at_the_original_position() -> None:
    samples = [_sample("q0"), _sample("q1"), _sample("q2")]
    table = expand_samples_by_repeat_count(samples, {"q1": 2})
    assert _ids(table) == ["q0", "q1", "q1", "q2"]


def test_repeat_count_zero_drops_the_sample_from_the_table() -> None:
    samples = [_sample("q0"), _sample("q1")]
    table = expand_samples_by_repeat_count(samples, {"q0": 0})
    assert _ids(table) == ["q1"]


def test_unknown_sample_id_is_rejected() -> None:
    samples = [_sample("q0")]
    with pytest.raises(ValueError) as excinfo:
        expand_samples_by_repeat_count(samples, {"q0_typo": 2})
    message = str(excinfo.value)
    assert "q0_typo" in message
    assert "sample_repeat_counts" in message


def test_samples_without_an_id_enter_the_table_once() -> None:
    samples = [_sample("q0"), _sample(None)]
    table = expand_samples_by_repeat_count(samples, {"q0": 2})
    assert _ids(table) == ["q0", "q0", None]


def test_a_step_still_takes_rollout_queue_batch_size_rows_of_the_table() -> None:
    """step 的题数语义不变：队列切的仍是题表**行**（重复出来的行照样占位）。"""
    samples = [_sample("q0"), _sample("q1"), _sample("q2")]
    table = expand_samples_by_repeat_count(samples, {"q0": 2})
    queue_size = 4
    queues = [table[start : start + queue_size] for start in range(0, len(table), queue_size)]
    assert [_ids(queue) for queue in queues] == [["q0", "q0", "q1", "q2"]]
