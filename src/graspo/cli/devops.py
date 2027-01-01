"""稳定 CLI 入口：把 ``scripts/`` 下被制度化的宿主/运维工具登记为 ``graspo`` 子命令。"""

import argparse
import runpy
import sys
from collections.abc import Sequence
from pathlib import Path

#: 稳定子命令名 → 被登记的脚本文件名（唯一映射点；顺序 = 文档顺序）。
DEVOPS_ENTRIES: dict[str, str] = {
    "gpu-lock-guard": "gpu_lock_guard.py",
    "gpu-idle-assert": "gpu_idle_assert.py",
    "check-env-versions": "check_env_versions.py",
    "collect-results": "collect_results.py",
}


def repo_root() -> Path:
    """仓根：本文件 = ⇒ ``parents[3]``。"""
    return Path(__file__).resolve().parents[3]


def scripts_dir() -> Path:
    """被登记脚本所在目录（同一仓根推导口径）。"""
    return repo_root() / "scripts"


def run_script_entry(script_name: str, argv: Sequence[str]) -> int:
    """
    以 ``__main__`` 身份执行 ``scripts/<script_name>``，参数原样透传。
    Args:
    script_name: ``scripts/`` 下的文件名。
    argv: 透传给被登记脚本的参数（含 ``--help``）；不含脚本名。
    Returns:
    被登记脚本的退出码。脚本抛 ``SystemExit`` 时归一为 ``int``
    （``None`` ⇒ 0；非 int 的 payload ⇒ 1），与直接执行脚本同语义。
    脚本不存在 ⇒ 2（fail-closed，绝不静默成功）。
    """
    script = scripts_dir() / script_name
    if not script.is_file():
        print(f"找不到被登记的脚本：{script}", file=sys.stderr)
        return 2
    saved_argv = sys.argv
    # 脚本用自己的 ``sys.argv``（``check_env_versions`` / ``collect_results`` 直接读它）
    # ⇒ 必须把 argv[0] 设成脚本路径，argv[1:] 为透传参数。
    sys.argv = [str(script), *argv]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:  # 脚本的 `raise SystemExit(main())`
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    finally:
        sys.argv = saved_argv
    return 0


def build_devops_parser(subparsers: argparse._SubParsersAction) -> None:
    """登记稳定子命令（供 ``graspo --help`` 列出；参数透传由 ``main`` 分派）。

    这里**不**声明任何参数：参数契约的唯一声明处是被登记脚本的 argparse。
    ``add_help=False`` 是刻意的——``graspo gpu-lock-guard --help`` 必须落到
    脚本自己的 ``--help``（真实参数表），而不是本壳的占位帮助。
    """
    for name, script_name in DEVOPS_ENTRIES.items():
        parser = subparsers.add_parser(
            name,
            help=f"Stable CLI entry for scripts/{script_name} (§10.2).",
            add_help=False,
        )
        parser.set_defaults(func=lambda args, _script=script_name: run_script_entry(_script, []))


def dispatch_argv(argv: Sequence[str]) -> int | None:
    """
    若 ``argv`` 指向被登记的稳定子命令则执行并把参数透传，否则返回 ``None``。
    argparse **之前**调用：被登记脚本的参数表里既有
    ``--manifest`` 这类选项，argparse 的 ``REMAINDER`` 无法把「首个 token 即选项」
    的序列原样收下（会把未知选项判成用法错误）⇒ 透传必须在这里完成。
    """
    if argv and argv[0] in DEVOPS_ENTRIES:
        return run_script_entry(DEVOPS_ENTRIES[argv[0]], list(argv[1:]))
    return None
