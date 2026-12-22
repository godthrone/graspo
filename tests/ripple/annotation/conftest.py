"""``tests/ripple/annotation/`` 的共享夹具：800 条真实 rollout 的逐 token advantage。

为什么放这里而不是各个测试文件里：读一次要跑 100 组 × 8 条的标注 + advantage 计算（本机约
3 s），而「口径没被悄悄改」这条护栏要在多个测试文件里钉一次（门控一套、错误加权一套），
「换成加权口径后重算一遍」也需要同一段代码。夹具只有一份 ⇒ 几处钉的必然是同一批数，不会
因为两个测试各抄一份读法而漂移。

数据来源（全部只读，缺任何一个就 skip，不造假数据）：

- ``.local/hb-workspace/20261118-134125-sft-start-rollout/evidence/samples_r1.json``
  —— 800 条真实 rollout（100 组 × 8 条，``sample_id`` = M016 的 ``id``）。
- ``subsets-v2/M016.jsonl`` —— 100 组的 GT。
- ``.local/p0p1p2-verify/tok`` —— 训练用的同一个 tokenizer。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from graspo.ripple.annotation.advantages import compute_group_advantages
from graspo.ripple.annotation.labeler import AnnotationInput, annotate

ROOT = Path(__file__).resolve().parents[3]
SAMPLES = ROOT / ".local/hb-workspace/20261118-134125-sft-start-rollout/evidence/samples_r1.json"
SUBSET = ROOT / "subsets-v2/M016.jsonl"
TOKENIZER = ROOT / ".local/p0p1p2-verify/tok"

#: ★ **转正后的参考账本**：800 条逐 token advantage 列表的 SHA256（2026-12-22）。
#: 序列化方式 = ``repr(list[list[float]])`` 的 UTF-8 字节（见各测试文件里的 ``_digest``）。
#: 它与 P5 门控开着时的账本**逐位相同**（转正只删开关、不改口径），也与本轮 7 臂实验的
#: 读数同源。★ 这是「口径没被悄悄改」的唯一护栏数：改了任何逐位置门控 / 值规则 / 末尾 EOS，
#: 它就不再相等。
#: （历史值：``81803f7c58ce...`` = 51f7f2fe 干净 HEAD 的旧口径账本，已被 2026-12-22 的
#:  转正替换 —— 旧口径不再是默认，也就不再是护栏。）
REFERENCE_ADV_DIGEST = "0b959427178a0da757c09335fc376203e9ae35719ffeb498604fcfaaa6dee823"


def read_rollout_advantages() -> dict:
    """按**当前环境**（实验开关读的就是环境变量）跑一遍 800 条 rollout 的 advantage。

    ⛔ 本函数不注入任何环境：开关由调用方（``monkeypatch``）负责设，免得「夹具里设了什么」
    变成隐藏前提。

    Returns:
        ``{"rows": 800 条逐 token advantage, "groups": sample_id → 该组的 8 条样本}``
    """
    if not (SAMPLES.is_file() and SUBSET.is_file() and TOKENIZER.is_dir()):
        pytest.skip("本机缺少真实 rollout 数据或 tokenizer（.local 下），跳过数值复现")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER))
    targets_by_id = {
        row["id"]: row["targets"]
        for row in (json.loads(line) for line in SUBSET.open(encoding="utf-8") if line.strip())
    }
    groups: dict[str, list[dict]] = defaultdict(list)
    for sample in json.load(SAMPLES.open(encoding="utf-8"))["samples"]:
        groups[sample["sample_id"]].append(sample)

    rows: list[list[float]] = []
    for sample_id in sorted(groups):
        group = sorted(groups[sample_id], key=lambda sample: sample["index"])
        targets = targets_by_id[sample_id]
        texts = [sample["completion"] for sample in group]
        annotations = [
            annotate(AnnotationInput(text, targets, None, "tool_call")) for text in texts
        ]
        rows.extend(
            compute_group_advantages(
                completions=texts,
                annotations=annotations,
                targets=targets,
                tokenizer=tokenizer,
                format_type="tool_call",
                numeric_tolerance=0.2,
            )
        )
    return {"rows": rows, "groups": groups}


@pytest.fixture(scope="session")
def read_rollout_advantages_fn():
    """把 :func:`read_rollout_advantages` 当夹具发出去，供测试换环境（加权）再算一遍。"""
    return read_rollout_advantages


@pytest.fixture(scope="session")
def real_rollout_readings() -> dict:
    """默认口径（= 调用时环境里没有实验开关）下的 800 条读数，全测试会话只算一次。"""
    return read_rollout_advantages()


@pytest.fixture(scope="session")
def reference_adv_digest() -> str:
    """转正后逐 token advantage 的冻结 SHA256（见 :data:`REFERENCE_ADV_DIGEST`）。"""
    return REFERENCE_ADV_DIGEST
