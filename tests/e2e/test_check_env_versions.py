"""版本门禁的负向测试：**故意错一个版本号必须报错**。

门禁若不能负向失败，它就不是门禁。这里用 `--observed-json` 离线模式验证
比较逻辑，不需要起容器（本轮红线禁止 docker run）。
另外验证**包集合自动派生**（不再手工列举，避免漏包）与**显式排除清单**。
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_env_versions.py"

_spec = importlib.util.spec_from_file_location("check_env_versions", _SCRIPT)
assert _spec is not None and _spec.loader is not None
check_env_versions = importlib.util.module_from_spec(_spec)
sys.modules["check_env_versions"] = check_env_versions
_spec.loader.exec_module(check_env_versions)


def _gated() -> dict[str, str]:
    return check_env_versions.gated_packages()


def _run(observed: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), "--observed-json", json.dumps(observed)],
        capture_output=True,
        text=True,
        check=False,
    )


# ── 包集合自动派生（裁定 2）─────────────────────────────────────────────────


def test_gated_packages_are_auto_derived_and_include_pydantic():
    """包集合自动派生自 pyproject 全部 `==` pin——必须包含 pydantic（旧版漏过它）。"""
    gated = _gated()

    assert "pydantic" in gated
    assert "torch" in gated
    assert "transformers" in gated
    assert "ms-swift" in gated
    # 与 pyproject 实际 pin 对齐，而不是硬编码一份列表
    declared = check_env_versions.declared_pins()
    for name in gated:
        assert gated[name] == declared[name], name
    assert len(gated) >= 9


def test_dev_only_packages_are_excluded_explicitly():
    """dev 工具走**显式排除清单**（带理由），不是靠"没写进列表"。"""
    gated = _gated()

    for dev_only in ("pytest", "ruff", "mypy", "openpyxl"):
        assert dev_only not in gated, dev_only
        assert dev_only in check_env_versions.EXCLUDED_FROM_GATE, dev_only
        assert check_env_versions.EXCLUDED_FROM_GATE[dev_only].strip(), dev_only


# ── 正/负向 ─────────────────────────────────────────────────────────────────


def test_gate_passes_when_image_matches_declaration():
    declared = _gated()
    observed = {name: declared[name] for name in declared}
    # torch 镜像里带本地标签 +cu130，归一化后必须仍然通过。
    observed["torch"] = declared["torch"] + "+cu130"

    completed = _run(observed)

    assert completed.returncode == 0, completed.stderr
    assert "VERSION GATE OK" in completed.stdout


def test_gate_fails_when_pydantic_version_is_wrong():
    """裁定 2 的直接回归：pydantic 现在在门禁内。"""
    declared = _gated()
    observed = {name: declared[name] for name in declared}
    observed["pydantic"] = "9.9.9"

    completed = _run(observed)

    assert completed.returncode == 1
    assert "pydantic" in completed.stderr


def test_gate_fails_when_torch_version_is_wrong():
    declared = _gated()
    observed = {name: declared[name] for name in declared}
    observed["torch"] = "2.99.9"

    completed = _run(observed)

    assert completed.returncode == 1
    assert "VERSION GATE FAILED" in completed.stderr
    assert "torch" in completed.stderr
    assert "2.99.9" in completed.stderr


def test_gate_fails_when_transformers_or_ms_swift_is_wrong():
    declared = _gated()
    for package, wrong in (("transformers", "0.0.1"), ("ms-swift", "4.4.0")):
        observed = {name: declared[name] for name in declared}
        observed[package] = wrong

        completed = _run(observed)

        assert completed.returncode == 1, package
        assert package in completed.stderr


def test_gate_fails_when_package_missing_from_image():
    declared = _gated()
    observed = {name: declared[name] for name in declared}
    del observed["transformers"]

    completed = _run(observed)

    assert completed.returncode == 1
    assert "镜像内缺失" in completed.stderr


# ── 两个声明点不得分叉 ──────────────────────────────────────────────────────


def test_dockerfile_pins_match_pyproject_declarations():
    declared = check_env_versions.declared_pins()

    problems = check_env_versions.compare_declaration_sites(declared)

    assert problems == [], problems


def test_dockerfile_pin_parser_finds_all_pinned_packages():
    """两个 Dockerfile 的 pip pin 都要被自动解析到（用于跨声明点比对）。"""
    msswift_pins = check_env_versions.parse_dockerfile_pins(
        check_env_versions.PROJECT_ROOT / "docker" / "Dockerfile.msswift"
    )
    product_pins = check_env_versions.parse_dockerfile_pins(
        check_env_versions.PROJECT_ROOT / "docker" / "Dockerfile"
    )

    assert msswift_pins.get("torch") == "2.11.0"
    assert msswift_pins.get("transformers") == "5.12.1"
    assert msswift_pins.get("ms-swift") == "4.5.3"
    assert product_pins.get("torch") == "2.11.0"
    assert product_pins.get("pydantic") == "2.11.10"


# ── F-5：门禁对**真镜像**必须通过（三项声明对齐实测值）────────────────────────

#: `graspo-msswift:4.5.3` 的实测血统（来源：task-r2-onmachine §0.4，
#: `python3 scripts/check_env_versions.py --from-container graspo-msswift:4.5.3`；
#: 15 项取自 2026-12-30 在 228 上重建的
#: `graspo-msswift:4.5.3-rebuild20261230`，同一条命令，rc=0，与原镜像 15/15 逐项相同）。
#: **这是实测快照，不是"希望值"**——若谁改了声明或换了镜像，这里就会失败，
#: 逼他跑一次真门禁并更新快照。
_MEASURED_MSSWIFT_45_3: dict[str, str] = {
    "decord": "0.6.0",
    "deepspeed": "0.19.7",
    "ms-swift": "4.5.3",
    "msgspec": "0.22.0",
    "numpy": "1.26.4",
    "nvidia-cuda-nvcc": "13.0.88",
    "pillow": "11.3.0",
    "pyarrow": "25.0.1",
    "pydantic": "2.11.10",
    "pyyaml": "6.0.3",
    "qwen-vl-utils": "0.0.14",
    "safetensors": "0.8.0",
    "torch": "2.11.0+cu130",
    "torchvision": "0.26.0+cu130",
    "transformers": "5.12.1",
}


def test_gate_passes_against_measured_msswift_image_lineage():
    """★F-5 回归：把真镜像实测值喂给门禁，**必须 rc=0**。

    修前三项不一致（numpy 声明 2.4.5 / pillow 12.2.0 / safetensors 0.7.0）⇒ rc=1。
    """
    completed = _run(_MEASURED_MSSWIFT_45_3)

    assert completed.returncode == 0, completed.stderr
    assert "VERSION GATE OK" in completed.stdout


def test_gate_still_fails_against_pre_fix_lineage():
    """★不放松：门禁没有被"改成永远通过"——把三项调回**修前**声明仍必须 rc=1。"""
    pre_fix = dict(_MEASURED_MSSWIFT_45_3)
    pre_fix["numpy"] = "2.4.5"
    pre_fix["pillow"] = "12.2.0"
    pre_fix["safetensors"] = "0.7.0"

    completed = _run(pre_fix)

    assert completed.returncode == 1
    for name in ("numpy", "pillow", "safetensors"):  # type: ignore[assignment]
        assert name in completed.stderr


def test_f5_three_declarations_equal_measured_image_values():
    """声明值 == 实测值（逐项钉住，防止只改口径不改声明）。"""
    declared = _gated()

    for name in ("numpy", "pillow", "safetensors"):
        assert declared[name] == check_env_versions.release_segment(_MEASURED_MSSWIFT_45_3[name]), (
            name
        )


def test_measured_snapshot_covers_every_gated_package():
    """实测快照必须覆盖门禁集合——否则门禁会报"镜像内缺失"而掩盖真问题。"""
    gated = _gated()

    assert set(gated) == set(_MEASURED_MSSWIFT_45_3)


def test_release_segment_normalizes_local_labels():
    assert check_env_versions.release_segment("2.11.0+cu130") == "2.11.0"
    assert check_env_versions.release_segment("5.12.1") == "5.12.1"
