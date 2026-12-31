"""E2 单测：存量备注规范化脚本（`tools/matrix/normalize_notes.py`）。

铁律：**dry-run 必须一个字节都不写**；语义守卫必须拦下「把不通过洗成通过」这类篡改。
（真正的落盘要等主席看 dry-run 差异后批准，故本文件只钉 dry-run 与守卫。）
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools" / "matrix"))
import note_style as ns  # noqa: E402
import normalize_notes as nn  # noqa: E402

#: ★ 2026-12-31：按轮副本（`-20261025` 那对）已归档出 `docs/`（`.local/docs-archive-20261231/`）
#:   ⇒ 夹具改指**基准两件**（常驻在盘的那一对；`tools/matrix/paths.py` 是文件名的唯一真相源）。
DATA = ROOT / "docs" / "capability-matrix.data.json"
HTML = ROOT / "docs" / "GRASPO训练框架功能测试报告.html"
TEMPLATE = ROOT / "tools" / "matrix" / "template.html"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_dry_run_touches_no_file():
    before = (_sha(DATA), _sha(HTML))
    out = subprocess.run([sys.executable, str(ROOT / "tools/matrix/normalize_notes.py"),
                          "--data", str(DATA), "--html-out", str(HTML),
                          "--template", str(TEMPLATE), "--quiet-diff"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-800:]
    assert "未写任何文件" in out.stdout, out.stdout[-500:]
    assert (_sha(DATA), _sha(HTML)) == before, "dry-run 竟然改了文件"


def test_guard_rejects_washing_a_failure_into_pass():
    old = "退出码 1；判据结论：① 未过，②③④ 未判定（详见跑次证据）"
    bad = "退出码 1；判据结论：①②③④ 过"
    problems = nn.guard("M011", old, bad)
    assert any("fail_ids" in p for p in problems), problems


def test_guard_rejects_dropped_load_bearing_numbers():
    old = "退出码 1；实跑步数 6400；峰值显存：26717.0 MiB；判据结论：①②③④ 过"
    bad = "退出码 1；判据结论：①②③④ 过"
    problems = nn.guard("M016", old, bad)
    assert any("steps" in p or "峰值显存" in p for p in problems), problems


def test_guard_accepts_the_normalised_form():
    old = ("训练崩溃，未产生有效训练：exit_code=1，ValueError: x（stdout.log:20）；退出码 1；"
           "实跑步数 0；判据结论：① 未过，②③④ 未判定")
    new = ns.normalize_legacy(old)
    assert nn.guard("M011", old, new) == [], (new, nn.guard("M011", old, new))


# ── 机核「除 note 外逐字段相同」必须**能失败**（⛔ 不是空转断言）────────────────
def _doc(note="退出码 0；判据结论：①②③④ 过"):
    return {"schema": "capability-matrix/v3-official",
            "meta": {"verdict": "PASS"},
            "rows": [{"tier": "M001", "status": "通过", "note": note, "effect": "after acc=46%"},
                     {"tier": "M002", "status": "待测试", "note": "", "effect": "—"}]}


def test_differences_outside_note_is_empty_when_only_note_changes():
    assert nn.differences_outside_note(_doc(), _doc(note="新的短句")) == []


def test_differences_outside_note_names_a_changed_status():
    new = _doc()
    new["rows"][0]["status"] = "不通过"
    drift = nn.differences_outside_note(_doc(), new)
    assert drift and "status" in drift[0], drift


def test_differences_outside_note_names_a_changed_meta_or_effect():
    new = _doc()
    new["meta"]["verdict"] = "FAIL"
    new["rows"][0]["effect"] = "after acc=99%"
    drift = nn.differences_outside_note(_doc(), new)
    assert any("meta.verdict" in d for d in drift), drift
    assert any("effect" in d for d in drift), drift
