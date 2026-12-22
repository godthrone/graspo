"""「题目构成比例」旋钮在 **msswift RLHF 数据集行**上的语义（2026-12-22 追加）。

**为什么要有这一组**：在跑的 12-17/12-21 那批 801 步臂是 ``backend: msswift``
（``samples/configs/matrix68/M016.yaml``、33 上 ``p5-s42.yaml``），旋钮只在 native 生效
时对它们**零作用**。所以 msswift 侧也接同一个函数、同一条语义：
**题目 id → 该题在训练表里出现几次**（RL 表是"提示词行"⇒ 重复 = 多写几份那行）。

钉住的语义：

- 缺省／空映射 ⇒ 写出来的行与"不经旋钮"逐项相同（**且旋钮确实被走过**）；
- 次数 n ⇒ 这道题的行出现 n 次，位置＝它原来的位置；``0`` ⇒ 不进训练表；
- 未知 id ⇒ 拒绝（拼错的 id 不得静默失效）。

**断言的是纯计算**：不加载模型、不启动训练、不 import ms-swift。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import graspo.flow.backend.msswift.dataset as dataset
from graspo.core.schema import GraspoConfig

STUDENT = "/models/Qwen3.5-9B"


def _write_train(path: Path, sample_ids: list[str]) -> str:
    """写一小份 graspo 训练 JSONL（每道题一个可辨识的提示词）。

    ``targets[0].output.content`` 用 **dict**（graspo 原生形态，与 ``subsets-v2/M016.jsonl``
    同形）：``content`` 是 ``str`` 时会被判成 ARD v3 记录、走适配器，而适配器把 ``id``
    收进 ``metadata.metadata`` ⇒ 旋钮认不到（见 ``sample_composition._sample_id``）。
    """
    lines = [
        json.dumps(
            {
                "id": sample_id,
                "messages": [{"role": "user", "content": f"prompt-{sample_id}"}],
                "targets": [{"output": {"content": {"answer": f"answer-{sample_id}"}}}],
            },
            ensure_ascii=False,
        )
        for sample_id in sample_ids
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _cfg(tmp_path: Path, repeat_counts: dict[str, int] | None = None) -> GraspoConfig:
    return GraspoConfig.model_validate(
        {
            "train_method": "graspo",
            "backend": "msswift",
            "model": {"model_path": STUDENT},
            "data": {
                "train_path": _write_train(tmp_path / "train.jsonl", ["q0", "q1", "q2"]),
                "sample_repeat_counts": repeat_counts or {},
            },
            "training": {
                "output_dir": str(tmp_path / "out"),
                "run_name": "unit",
                "overwrite_output_dir": True,
                "max_new_tokens": 256,
            },
        }
    )


def _prompts_of(jsonl_path: str) -> list[str]:
    """写盘的行 → 每行的提示词文本（用来认"哪道题"，行里不带 id 列）。"""
    rows = [
        json.loads(line)
        for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prompts: list[str] = []
    for row in rows:
        blocks = row["messages"][-1]["content"]
        text = (
            blocks
            if isinstance(blocks, str)
            else "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
        )
        prompts.append(text)
    return prompts


def _write_dataset(tmp_path: Path, repeat_counts: dict[str, int] | None = None) -> list[str]:
    config = _cfg(tmp_path, repeat_counts)
    out = dataset.prepare_ms_swift_dataset(config, stage="rlhf", work_dir=tmp_path / "work")
    return _prompts_of(out)


# ── 默认：空映射 ⇒ 与不经旋钮逐项一致，且旋钮确实被走过 ─────────────────────


def test_empty_knob_writes_the_same_rows_as_no_knob(tmp_path: Path) -> None:
    """★ 默认逐位一致：空映射写出来的行 == 直接从同一批样本建行。"""
    config = _cfg(tmp_path, {})
    out = dataset.prepare_ms_swift_dataset(config, stage="rlhf", work_dir=tmp_path / "work")
    written = [
        json.loads(line)
        for line in Path(out).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = dataset.build_grpo_rows(
        dataset.load_graspo_samples(config.data.train_path), config=config
    )
    assert written == expected
    assert _prompts_of(out) == ["prompt-q0", "prompt-q1", "prompt-q2"]


def test_empty_knob_still_goes_through_the_knob(tmp_path: Path, monkeypatch) -> None:
    """★ 断言旋钮被**真的消费**了（改前这条不可能通过：msswift 路径根本不读它）。

    只替换旋钮函数本身（设施入口），不替换行构建器 —— 被测的正是"msswift 训练表过不过旋钮"。
    """
    seen: list[dict[str, int]] = []
    real = dataset.expand_samples_by_repeat_count

    def spy(samples, repeat_counts):
        seen.append(dict(repeat_counts))
        return real(samples, repeat_counts)

    monkeypatch.setattr(dataset, "expand_samples_by_repeat_count", spy)
    prompts = _write_dataset(tmp_path, {})
    assert seen == [{}]
    assert prompts == ["prompt-q0", "prompt-q1", "prompt-q2"]


# ── 权重生效 ────────────────────────────────────────────────────────────────


def test_repeat_count_two_writes_the_question_row_twice(tmp_path: Path) -> None:
    assert _write_dataset(tmp_path, {"q1": 2}) == [
        "prompt-q0",
        "prompt-q1",
        "prompt-q1",
        "prompt-q2",
    ]


def test_repeat_count_zero_keeps_the_question_row_out(tmp_path: Path) -> None:
    assert _write_dataset(tmp_path, {"q0": 0}) == ["prompt-q1", "prompt-q2"]


def test_unknown_sample_id_is_rejected(tmp_path: Path) -> None:
    config = _cfg(tmp_path, {"q0_typo": 2})
    with pytest.raises(ValueError, match="q0_typo"):
        dataset.prepare_ms_swift_dataset(config, stage="rlhf", work_dir=tmp_path / "work")
