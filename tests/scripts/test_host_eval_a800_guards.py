"""主机侧 chroot 评测入口（`scripts/host/eval_a800.sh`）的取证护栏 —— 每条都必须**能红**。

## 为什么有本文件

矩阵回填是**整批 fail-closed**：跑通的档缺判据②④ 的证据 ⇒ 整批拒收、该档保持「待测试」。
没有 docker 的主机上，判据②④ 的评测报告只有 `scripts/host/eval_a800.sh`（chroot 版）能产出,
所以"它产出不了报告"和"它产出的是错档的报告"都必须被钉住：

 ① after 侧 `checkpoint_path` 的改指必须被 `[ "$FORM" != full ]` 门控 —— 旧实现**无条件**改成
    `/evalout/merged-hf-<档号>`，而全参档（本矩阵 28/68）永远不会创建那个目录 ⇒
    `graspo eval run` 在 `resolve_eval_target` 就报 checkpoint directory not found ⇒ 无报告；
 ② 形态必须**实测**（rootfs 里 `run_guards.py form`），显式 FORM 只核通道 —— 不许按
    `tuner_type` 猜（native 的 LoRA 也要先合并）；
 ③ OPD 教师侧要走现算的真相源（`find_teacher_tier` / `teacher_merge_dirname`），
    ⛔ 脚本里不许出现写死的教师档号或落点目录名模板；
 ④ 报告必须**每侧评完立刻同步**进本档目录（`SIDE=after` 也要留证）。

纯标准库：只读源文件文本，不执行脚本（跑一次会起 vLLM 占卡）。
"""
from __future__ import annotations

import re
from pathlib import Path

SRC = Path("scripts/host/eval_a800.sh").read_text(encoding="utf-8")
LINES = SRC.splitlines()


def _teacher_branch() -> str:
    """教师分支正文（从 `if [ "$SIDE" = teacher ]` 到它自己的 `exit 0`）。"""
    body = SRC.split('if [ "$SIDE" = teacher ]', 1)[1]
    return body.split("exit 0", 1)[0]


def test_after_checkpoint_rewrite_is_gated_by_measured_form():
    """① 改指 `checkpoint_path` 必须紧跟在 `[ "$FORM" != full ]` 门控之后（⛔ 不得无条件）。"""
    hits = [i for i, line in enumerate(LINES) if 'sed -i "s#^checkpoint_path' in line]
    assert len(hits) == 1, f"改指 checkpoint_path 的 sed 只该有一处，实得 {len(hits)}"
    assert LINES[hits[0] - 1].strip() == 'if [ "$FORM" != full ]; then', (
        "sed 必须被 `[ \"$FORM\" != full ]` 门控：全参档（实测 full）无改指，"
        "否则会指向一个永不创建的 merged-hf-<档号> ⇒ 评测 rc≠0 且无报告"
    )


def test_form_is_measured_not_guessed():
    """② 形态实测：rootfs 里问 run_guards；显式 FORM 只核通道（full vs 需合并）。"""
    assert "scripts/run_guards.py form --checkpoint" in SRC, "形态必须实测（§7），不得按 tuner_type 猜"
    assert re.search(r'FORM="\$\(measure_form "\$CK"\)"', SRC), "FORM 必须来自实测函数"
    assert re.search(r'full\)\s*\[\s*"\$FORM" = full \]', SRC), \
        "显式 FORM=full 但实测非 full ⇒ 必须拒跑（否则拿错通道）"
    assert re.search(r"adapter\|native_rank\)\s*\[\s*\"\$FORM\" != full \]", SRC), \
        "explicit FORM=adapter|native_rank 必须接受实测 native_rank（两者同走合并通道）"
    assert 'exit 7' in SRC, "形态前置不成立要 fail-closed（rc=7），⛔ 不猜通道继续跑"


def test_teacher_side_uses_the_single_source_of_truth():
    """③ 教师侧：现算教师档号与落点目录名，⛔ 不写死档号/目录名模板。"""
    assert "--role teacher" in SRC, "教师侧必须由 `gen_eval.py --role teacher` 生成评测配置"
    assert "find_teacher_tier" in SRC and "teacher_merge_dirname" in SRC, \
        "教师档号与合并落点目录名必须取现算的真相源（⛔ 本脚本不另写一份）"
    assert not re.search(r"merged-hf-teacher-M0\d\d", SRC), "⛔ 脚本里不得写死教师档号"
    assert not re.search(r"merged-hf-teacher-\$", SRC), \
        "⛔ 脚本里不得自己拼落点目录名模板（模板归 record_checks.teacher_merge_dirname）"


def test_reports_are_synced_per_side_and_teacher_runs_one_side_only():
    """④ 每侧评完立刻同步（`SIDE=after` 也要留证）；教师分支只有一侧、不做合并。"""
    assert SRC.count("sync_reports") >= 4, "sync_reports 必须被 after / base / teacher 三处调用"
    after_short_circuit = next(
        (i for i, line in enumerate(LINES) if line.startswith('[ "$SIDE" = after ] &&')), None)
    assert after_short_circuit is not None, "SIDE=after 的短路分支不能丢"
    assert any("sync_reports" in line for line in LINES[:after_short_circuit]), \
        "同步必须发生在 SIDE=after 短路之前（否则 after-only 跑完本档没有报告）"
    teacher = _teacher_branch()
    for step in ("graspo eval export", "eval delta", "judge4.json"):
        assert step not in teacher, f"教师分支不该出现 {step}（教师侧只有一侧、且不做合并）"
