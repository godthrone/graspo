"""★ 端到端：**生成后的产物**必须含 `export.final_formats`（★ 教训：断言过了 ≠ 产物对了）。

★ 档号是现行 68-M 的 M 编号（旧 54-T 世代已退役，那套号在现行数据件里不存在）。
  生效集合 = 获批的 5 档：M015 / M025 / M030 / M047 / M061。
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "docs" / "capability-matrix.data.json"


def test_m047_artifact_carries_final_formats(tmp_path):
    """★ 真跑生成器（输出到临时目录）⇒ 断言 M047 **产物文件**里含该字段。"""
    r = subprocess.run(
        [sys.executable, str(REPO / "tools/matrix/gen_configs.py"),
         "--data", str(DATA), "--out-dir", str(tmp_path)],
        capture_output=True, text=True, cwd=str(REPO), timeout=300,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    text = (tmp_path / "M047.yaml").read_text(encoding="utf-8")
    assert "final_formats" in text, "★ 产物缺失该字段（只加门没造钥匙）"
    assert '"merged-hf"' in text


def test_effective_set_matches_the_approved_list(tmp_path):
    """★ 生效集合 = 获批的 5 档（M015/M025/M030/M047/M061）；其余档**产物不得**含该字段。"""
    r = subprocess.run(
        [sys.executable, str(REPO / "tools/matrix/gen_configs.py"),
         "--data", str(DATA), "--out-dir", str(tmp_path)],
        capture_output=True, text=True, cwd=str(REPO), timeout=300,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    for tier in ("M015", "M025", "M030", "M047", "M061"):
        assert "final_formats" in (tmp_path / f"{tier}.yaml").read_text(encoding="utf-8"), tier
    # ★ 反向：生效集合**外**的档产物不得含该字段。四档都真实存在且是「同组但 tp≠卡数」
    #   （或同族的非获批档）：M044 / M020 / M056 是 M047 / M025 / M061 的同组 tp=1 兄弟，
    #   M026 与旧 T034 逐字段恒等（GRASPO 9B 全参 native 1 卡）。
    for tier in ("M044", "M020", "M026", "M056"):
        assert "final_formats" not in (tmp_path / f"{tier}.yaml").read_text(encoding="utf-8"), tier
