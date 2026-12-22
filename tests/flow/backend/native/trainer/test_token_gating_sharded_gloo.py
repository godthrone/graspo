"""★ P5（token 级逐位置门控）在 **rollout 分卡（dp>1）** 下必须与 dp=1 逐位一致。

## 缺陷（本文件钉住的形态）

P5 的逐位置门控要**整组**：组内「读到某个 GT 结构槽位的 rollout 都写对」、
「发出某个字段的 rollout 都满分」。``native`` 在 ``dp>1`` 时每张卡只持本卡的 ``G//m`` 条
（``flow/backend/native/trainer/rollout.py`` 的 ``sharded`` 分支）⇒ 若按**本卡切片**判，
「本卡都写对、别的卡写错了」的位置会被判成全对 ⇒ **过度 mask**（dp=1 与 dp≥2 读数不可比）。

修复 = 设施层用既有会合通道把两份整组载荷送来（``gather_structure_gate`` 的整数槽位 id
集合取并、``gather_value_field_counts`` 的逐字段计数求和），判据仍是 ``ripple`` 那一处算式
（``structure_gate_slots`` / ``all_correct_value_fields_from_counts``）。

## 本文件钉什么

1. **真 gloo 双 rank 判别**（``test_sharded_gating_matches_dp1_bit_for_bit``）：
   组 = 卡 0 的 4 条全对 + 卡 1 的 4 条「枚举值写错」。经**生产路径**（两份会合 →
   ``compute_group_advantages``）后，每张卡的结果与**整组在单进程跑**（dp=1）的对应行
   **逐位一致**；且期望值由模板常量独立算出（有分歧的字段照旧 ±1，其余全 0）。
2. **阳性对照**（同一子进程内的 ``control`` 分支）：不给整组载荷 ⇒ 卡 0 退回「按本片判全对」
   ⇒ 有分歧的那个字段也被门控掉 ⇒ 读数变全 0。两个读数不同 ⇒ 断言 1 **能失败**。
3. **dp=1 逐位不变**（``test_whole_group_payload_is_a_no_op``）：整组就在手里时，显式传整组载荷
   与不传**逐位相同**。
4. **流程层辅助与算法层同口径** + **接线**（``test_flow_helpers_share_the_algorithm_layer`` /
   ``test_finalize_wires_the_gathered_payload_into_the_algorithm``）：⛔ 防止"算出来了但没接上"。

⛔ 期望值不用被测实现算：分组只由模板文本构造（"逆时针旋转" 5 个字符 = 5 个值 token）。
"""

from __future__ import annotations

import inspect
import json
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="分卡真进程组测试需要 torch（CPU/gloo 即可）")

if not torch.distributed.is_gloo_available():  # pragma: no cover - 环境相关
    pytest.skip("torch.distributed gloo 不可用", allow_module_level=True)

_REPO = Path(__file__).resolve().parents[5]
_SRC = _REPO / "src"

TARGETS = [
    {
        "output": {
            "tool_calls": [
                {
                    "name": "robot_atomic_control",
                    "arguments": {"action_type": "逆时针旋转", "angle_deg": 16.9},
                }
            ]
        }
    }
]

#: 完全正确的输出（结构 + 工具名 + 两个参数值全对）。
GOOD = (
    "<tool_call>\n<function=robot_atomic_control>\n<parameter=action_type>\n"
    "逆时针旋转\n</parameter>\n<parameter=angle_deg>\n16.9\n</parameter>\n</function>\n"
    "</tool_call>"
)
#: 枚举值写错（**值域** ⇒ 不产生 ``StructureError`` ⇒ P4 不触发、结构标签与 GOOD 相同）。
WRONG_ENUM = GOOD.replace("逆时针旋转", "顺时针旋转")

#: 「有分歧的那个字段」的值在 completion 里的起点（自变量，不用实现算）。
DIVERGENT_FIELD_AT = GOOD.index("逆时针旋转")
#: 该字段值的字符数 = 这条 rollout 上应当**只剩**这么多个非零 token。
DIVERGENT_FIELD_TOKENS = len("逆时针旋转")


class _FakeTokenizer:
    """每字符一个 token，offset ``(i, i+1)``（与既有 advantage 测试同一模式）。"""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) % 1000 for char in text]

    def __call__(self, text: str, return_offsets_mapping: bool = False, **kwargs):
        offsets = [(i, i + 1) for i in range(len(text))]

        class _FakeEncoding:
            def __init__(self, input_ids, offset_mapping):
                self.input_ids = input_ids
                self.offset_mapping = offset_mapping

            def get(self, key, default=None):
                return getattr(self, key, default)

        return _FakeEncoding(self.encode(text), offsets)


_CHILD = textwrap.dedent(
    '''
    """gloo 双子进程子脚本：用**真**会合 + 真算法层，把逐条读数写 JSONL。"""
    import json
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist

    SRC = Path(sys.argv[1])
    OUT = Path(sys.argv[2])
    RANK = int(sys.argv[3])
    WORLD = int(sys.argv[4])
    RENDEZVOUS = sys.argv[5]

    torch.set_num_threads(1)
    sys.path.insert(0, str(SRC))

    from graspo.flow.backend.native.trainer.rollout_shard import (
        gather_structure_gate,
        gather_value_field_counts,
    )
    from graspo.ripple.annotation.advantages import (
        compute_group_advantages,
        structure_gate_payload,
        value_gate_payload,
    )
    from graspo.ripple.annotation.labeler import AnnotationInput, annotate

    GOOD = (
        "<tool_call>\\n<function=robot_atomic_control>\\n<parameter=action_type>\\n"
        "逆时针旋转\\n</parameter>\\n<parameter=angle_deg>\\n16.9\\n</parameter>\\n"
        "</function>\\n</tool_call>"
    )
    WRONG_ENUM = GOOD.replace("逆时针旋转", "顺时针旋转")
    TYPO = GOOD.replace("</parameter>", "</parametr>", 1)   # 结构错（选项值标签拼错）
    TARGETS = [
        {
            "output": {
                "tool_calls": [
                    {
                        "name": "robot_atomic_control",
                        "arguments": {"action_type": "逆时针旋转", "angle_deg": 16.9},
                    }
                ]
            }
        }
    ]

    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(char) % 1000 for char in text]

        def __call__(self, text, return_offsets_mapping=False, **kwargs):
            offsets = [(i, i + 1) for i in range(len(text))]

            class FakeEncoding:
                def __init__(self, input_ids, offset_mapping):
                    self.input_ids = input_ids
                    self.offset_mapping = offset_mapping

                def get(self, key, default=None):
                    return getattr(self, key, default)

            return FakeEncoding(self.encode(text), offsets)

    def annotate_all(texts):
        return [annotate(AnnotationInput(text, TARGETS, None, "tool_call")) for text in texts]

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", RENDEZVOUS)
    dist.init_process_group(backend="gloo", rank=RANK, world_size=WORLD)

    class _Adapter:
        device = torch.device("cpu")
        tp_state = SimpleNamespace(
            dp_size=WORLD, dp_group=dist.group.WORLD, device=torch.device("cpu")
        )

    class _Runtime:
        def _require_adapter(self):
            return _Adapter()

    runtime = _Runtime()
    tokenizer = FakeTokenizer()

    # ── 场景：整组 8 条。①卡 0 = 4 条全对、卡 1 = 4 条枚举值写错；
    #    ②卡 0 = 4 条全对、卡 1 = 3 条全对 + 1 条**结构错**（拼错闭合标签）。
    #    ★ 场景 ②是 2026-12-22「P4 逐 rollout」的判别面：旧口径（组级 P4）下卡 0 会被
    #      「别的卡上有结构错」清成全 0；逐 rollout + 整组载荷下卡 0 的读数与 dp=1 相同。
    SCENARIO = int(sys.argv[6])
    if SCENARIO == 0:
        whole_texts = [GOOD] * 4 + [WRONG_ENUM] * 4
    else:
        whole_texts = [GOOD] * 7 + [TYPO]
    RPR = len(whole_texts) // WORLD
    lo, hi = RANK * RPR, (RANK + 1) * RPR
    local_texts = whole_texts[lo:hi]
    local_anns = annotate_all(local_texts)

    # ── 生产路径：两条会合（P5 的两份整组载荷），按同一 cutoff 对齐 ──────────
    # ★ 本卡切片的两份 P5 载荷（出处：ripple），再按整组取并/求和。
    per_rollout_gate = structure_gate_payload(
        completions=local_texts, annotations=local_anns, format_type="tool_call"
    )
    local_gate = (
        frozenset().union(*(reads for reads, _errors in per_rollout_gate)),
        frozenset().union(*(errors for _reads, errors in per_rollout_gate)),
    )
    whole_gate = gather_structure_gate(runtime, [local_gate], cutoff=1)
    local_counts = value_gate_payload(
        completions=local_texts, annotations=local_anns, targets=TARGETS
    )
    whole_counts = gather_value_field_counts(runtime, [local_counts], cutoff=1)

    def run(texts, annotations, **extra):
        return compute_group_advantages(
            completions=list(texts),
            annotations=list(annotations),
            targets=TARGETS,
            tokenizer=tokenizer,
            format_type="tool_call",
            **extra,
        )

    # ① 生产路径：本卡切片 + **整组**载荷（holds_group_shard=True ⇒ 「只持切片」的证据）
    production = run(
        local_texts,
        local_anns,
        holds_group_shard=True,
        group_structure_slots=whole_gate[0],
        group_value_field_counts=whole_counts[0],
    )
    # ② 阳性对照（= 按本卡切片判全对）：不给载荷、也不声明分片（避免守卫）
    control = run(local_texts, local_anns)
    # ③ dp=1 参照：整组就在手里，本地判据就是整组判据
    whole_anns = annotate_all(whole_texts)
    reference = run(whole_texts, whole_anns)[lo:hi]

    rows = []
    for produced, controlled, expected in zip(production, control, reference, strict=True):
        rows.append(
            {
                "production": [[index, value] for index, value in enumerate(produced)],
                "control": [[index, value] for index, value in enumerate(controlled)],
                "reference": [[index, value] for index, value in enumerate(expected)],
            }
        )

    with OUT.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "rank": RANK,
                    "rpr": RPR,
                    "slots": [lo, hi],
                    "scenario": SCENARIO,
                    "rows": rows,
                }
            )
            + "\\n"
        )
    dist.barrier()
    dist.destroy_process_group()
    '''
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _launch(tmp_path: Path, *, world: int = 2, scenario: int = 0) -> list[dict]:
    child = tmp_path / "gloo_child_token_gating.py"
    child.write_text(_CHILD, encoding="utf-8")
    out = tmp_path / f"token_gating_s{scenario}.jsonl"
    port = str(_free_port())
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SRC)
    env["OMP_NUM_THREADS"] = "1"
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                str(child),
                str(_SRC),
                str(out),
                str(rank),
                str(world),
                port,
                str(scenario),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for rank in range(world)
    ]
    errs: list[str] = []
    for proc in procs:
        _, stderr = proc.communicate(timeout=300)
        errs.append(stderr)
    if any(proc.returncode != 0 for proc in procs):
        detail = "\n".join(
            f"----- rank{index} (rc={proc.returncode}) -----\n{errs[index]}"
            for index, proc in enumerate(procs)
        )
        raise AssertionError(detail)
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def _as_values(pairs: list[list[float]]) -> list[float]:
    """``[[下标, 值], …]`` → 定长列表（下标连续，缺的位置补 0.0）。"""
    width = max(index for index, _value in pairs) + 1
    values = [0.0] * width
    for index, value in pairs:
        values[index] = value
    return values


# ══════════════════════════════════════════════════════════════════════════════
# 1. 真 gloo 双 rank：分卡 + 整组载荷 == dp=1 的对应行（逐位）
# ══════════════════════════════════════════════════════════════════════════════


def test_sharded_gating_matches_dp1_bit_for_bit(tmp_path: Path) -> None:
    """★ 验收标准：``dp=2`` 下逐位置门控的结果与 ``dp=1`` 整组跑**逐位一致**。"""
    by_rank = {row["rank"]: row for row in _launch(tmp_path)}
    assert set(by_rank) == {0, 1}

    for rank in (0, 1):
        row = by_rank[rank]
        assert row["rpr"] == 4, "构造前提：每卡 4 条（G=8, m=2）"
        for index, (production, reference) in enumerate(zip(row["rows"], row["rows"], strict=True)):
            assert production["production"] == production["reference"], (
                f"rank{rank} 第 {index} 条：生产路径（分卡 + 整组载荷）必须与 dp=1 逐位一致"
            )


def test_only_the_divergent_field_keeps_its_tokens(tmp_path: Path) -> None:
    """★ 期望值独立算出（不依赖实现）：只有**有分歧**的那个字段的值 token 还活着。"""
    by_rank = {row["rank"]: row for row in _launch(tmp_path)}
    expected_indices = [DIVERGENT_FIELD_AT + offset for offset in range(DIVERGENT_FIELD_TOKENS)]

    for rank, sign in ((0, 1.0), (1, -1.0)):
        for production in by_rank[rank]["rows"]:
            values = _as_values(production["production"])
            alive = [index for index, value in enumerate(values) if value != 0.0]
            assert alive == expected_indices, (
                f"rank{rank}：只剩 action_type 那 {DIVERGENT_FIELD_TOKENS} 个值 token，实测 {alive}"
            )
            assert {values[index] for index in expected_indices} == {sign}, (
                f"rank{rank}：有分歧的字段照旧 ±1（写对 +1 / 写错 −1），实测 "
                f"{[values[index] for index in expected_indices]}"
            )


def test_shard_local_gating_would_over_mask_positive_control(tmp_path: Path) -> None:
    """★ 阳性对照（**能失败**）：不给整组载荷 ⇒ 卡 0 退回按本片判全对 ⇒ 有分歧的字段也被门控掉。

    卡 0 眼里 4 条全对 ⇒ ``action_type`` 也「组内全对」⇒ 整条全 0（**过度 mask**）。
    这正是必须会合的理由；也证明上一条断言不是恒真式。
    """
    by_rank = {row["rank"]: row for row in _launch(tmp_path)}
    expected_indices = [DIVERGENT_FIELD_AT + offset for offset in range(DIVERGENT_FIELD_TOKENS)]

    for production in by_rank[0]["rows"]:
        assert all(value == 0.0 for value in _as_values(production["control"])), (
            "按本卡切片判全对 ⇒ 卡 0 的 action_type 也被门控掉（全 0）"
        )
        assert production["control"] != production["production"], (
            "修复前后的读数必须不同，否则本文件的判别断言是哑的"
        )
        assert [
            index
            for index, value in enumerate(_as_values(production["production"]))
            if value != 0.0
        ] == expected_indices

    # 卡 1 本片就有分歧 ⇒ 它自己的读数不该因会合而改变（证明增量只在需要它的那侧）
    for production in by_rank[1]["rows"]:
        assert production["control"] == production["production"]


def test_a_structure_error_on_another_rank_does_not_clear_this_rank(tmp_path: Path) -> None:
    """★ P4 逐 rollout（2026-12-22 裁定）在 `dp>1` 下的判别面。

    组 = 卡 0 的 4 条全对 + 卡 1 的 3 条全对 + 1 条**结构错**（拼错闭合标签）。
    - 旧口径（组级 P4）：整组只剩「最靠前那一个错处」，卡 0 那 4 条被清成全 0；
    - 现口径（逐 rollout + 整组门控载荷）：卡 0 与 `dp=1` 整组跑的同几行**逐位一致**。
    两条读数不同 ⇒ 本条**能失败**；同时它也钉住「dp>1 的跨卡会合少了一份 P4 载荷」之后
    结果没变（那份 `min rank` 归约已删）。
    """
    by_rank = {row["rank"]: row for row in _launch(tmp_path, scenario=1)}
    assert set(by_rank) == {0, 1}
    assert all(row["scenario"] == 1 for row in by_rank.values())

    for rank in (0, 1):
        for index, row in enumerate(by_rank[rank]["rows"]):
            assert row["production"] == row["reference"], (
                f"rank{rank} 第 {index} 条：含结构错的组也必须与 dp=1 逐位一致"
            )

    # 卡 0 那 4 条全对：整组都写对的结构/值/工具名 ⇒ 全 0（但**不是**被 P4 清掉的）
    for row in by_rank[0]["rows"]:
        assert all(value == 0.0 for _index, value in row["production"])
    # 卡 1 的错处那条：只有一个 −1.0（错处字符），其余全 0；同组全对的 3 条全 0
    nonzero_rows = [
        [value for _index, value in row["production"] if value != 0.0] for row in by_rank[1]["rows"]
    ]
    assert [values for values in nonzero_rows] == [[], [], [], [-1.0]], nonzero_rows


# ══════════════════════════════════════════════════════════════════════════════
# 2. dp=1 逐位不变：整组就在手里时，显式传整组载荷 == 不传
# ══════════════════════════════════════════════════════════════════════════════


def test_whole_group_payload_is_a_no_op() -> None:
    """★ 整组 8 条（= dp=1 的输入）下，显式传两份整组载荷与不传**逐位相同**。"""
    from graspo.ripple.annotation.advantages import (
        compute_group_advantages,
        structure_gate_payload,
        value_gate_payload,
    )
    from graspo.ripple.annotation.labeler import AnnotationInput, annotate

    texts = [GOOD] * 4 + [WRONG_ENUM] * 4
    annotations = [annotate(AnnotationInput(text, TARGETS, None, "tool_call")) for text in texts]
    per_rollout = structure_gate_payload(
        completions=texts, annotations=annotations, format_type="tool_call"
    )
    gate = (
        frozenset().union(*(reads for reads, _errors in per_rollout)),
        frozenset().union(*(errors for _reads, errors in per_rollout)),
    )
    counts = value_gate_payload(completions=texts, annotations=annotations, targets=TARGETS)

    kwargs = dict(
        completions=texts,
        annotations=annotations,
        targets=TARGETS,
        tokenizer=_FakeTokenizer(),
        format_type="tool_call",
    )
    implicit = compute_group_advantages(**kwargs)
    explicit = compute_group_advantages(
        **kwargs, group_structure_slots=gate, group_value_field_counts=counts
    )
    assert implicit == explicit, "整组在场时显式载荷必须与本地判据完全等价（dp=1 逐位不变）"


# ══════════════════════════════════════════════════════════════════════════════
# 3. 流程层辅助与算法层同口径，且真的接上了
# ══════════════════════════════════════════════════════════════════════════════


def _stub_trainer(texts: list[str], *, max_new_tokens: int):
    """只借 ``RolloutMixin`` 的两个载荷辅助（不需要完整初始化）。"""
    from types import SimpleNamespace

    from graspo.flow.backend.native.trainer.rollout import RolloutMixin

    trainer = RolloutMixin.__new__(RolloutMixin)
    trainer.runtime = SimpleNamespace(
        _require_adapter=lambda: SimpleNamespace(tokenizer=_FakeTokenizer())
    )
    trainer.config = SimpleNamespace(training=SimpleNamespace(max_new_tokens=max_new_tokens))
    trainer.reward = SimpleNamespace(config=SimpleNamespace(numeric_tolerance=0.2))
    state = SimpleNamespace(sample=SimpleNamespace(expects_tool_calls=True, targets=TARGETS))
    generation = SimpleNamespace(completions=texts)
    return trainer, state, generation


def test_flow_helpers_share_the_algorithm_layer() -> None:
    """★ 流程层的两份载荷辅助必须与 ``ripple`` 的出处**同口径**（含截断标志）。"""
    from graspo.ripple.annotation.advantages import (
        structure_gate_payload,
        value_gate_payload,
    )
    from graspo.ripple.annotation.labeler import AnnotationInput, annotate

    texts = [GOOD, GOOD, WRONG_ENUM, WRONG_ENUM]
    annotations = [annotate(AnnotationInput(text, TARGETS, None, "tool_call")) for text in texts]
    trainer, state, generation = _stub_trainer(texts, max_new_tokens=4096)

    per_rollout = structure_gate_payload(
        completions=texts, annotations=annotations, format_type="tool_call"
    )
    expected_gate = (
        frozenset().union(*(reads for reads, _errors in per_rollout)),
        frozenset().union(*(errors for _reads, errors in per_rollout)),
    )
    assert trainer._prompt_structure_gate_payload(state, generation, annotations) == expected_gate
    assert trainer._prompt_value_gate_payload(state, generation, annotations) == value_gate_payload(
        completions=texts, annotations=annotations, targets=TARGETS
    )

    # ★ 能失败对照：这些文本都被 max_new_tokens 判成硬截断 ⇒ 不标末尾 E
    #   ⇒ 「写错」集合与不截断时不同（口径必须跟着走，不能流程层自己拍一个）。
    tight, tight_state, tight_generation = _stub_trainer(texts, max_new_tokens=1)
    tight_payload = structure_gate_payload(
        completions=texts,
        annotations=annotations,
        format_type="tool_call",
        truncated_by_max=[True] * len(texts),
    )
    assert tight._prompt_structure_gate_payload(tight_state, tight_generation, annotations) == (
        frozenset().union(*(reads for reads, _errors in tight_payload)),
        frozenset().union(*(errors for _reads, errors in tight_payload)),
    )


def test_finalize_wires_the_gathered_payload_into_the_algorithm() -> None:
    """★ 接线（源码级）：会合结果必须真的流到 ``compute_group_advantages`` 的两个参数上。"""
    from graspo.flow.backend.native.trainer.rollout import RolloutMixin

    source = inspect.getsource(RolloutMixin)
    for needle in (
        "gather_structure_gate(",
        "gather_value_field_counts(",
        "group_structure_slots=group_structure_slots",
        "group_value_field_counts=group_value_field_counts",
    ):
        assert needle in source, f"流程层缺少接线：{needle}"
