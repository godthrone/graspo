"""SFT 训练循环**退出路径**的契约测试（纯逻辑，不触 GPU、不建真实进程组）。

**背景（2027-01-01 33 真机，M044：native 27B LoRA · pp=2 · 2 卡，753s 后 exit=1）**：
``train()`` 的 ``finally`` 无条件执行 ``self.runtime.close()``，而它内部的
``destroy_parallel_state`` 带一道 WORLD ``dist.barrier()``。一侧 stage 抛错时（M044 大概率
OOM：GPU7 恒定 78,281 MiB 十分钟），另一侧正阻塞在读梯度的集合上 ⇒ 这道 barrier 永远等
不到对端，10 分钟后由 NCCL watchdog 用 SIGABRT 收尸：

- ``pp_debug`` 最后两行后 10 分钟零输出；20:31:16 rank1 的捕获栈 =
  ``barrier ← destroy_parallel_state ← close ← sft_trainer.train:412``；
- ``error.log`` **0 字节**、stdout **无 traceback** —— 原始异常在它被打印之前就丢了。

本文件把修后的契约钉死（与 RL 侧 ``test_train_loop_exit.py`` 同源同义）：

1. **正常退出**（含 smoke 边界的 ``return``）：语义逐字不变 —— 仍走 ``runtime.close()``
   （先 WORLD 对齐再销毁）；
2. **异常退出**：**不得**做任何 WORLD 对齐，只做非阻塞 abort；清理失败也只记 WARNING，
   绝不替换正在传播的首错；
3. **原始异常留痕**：异常路径在收尾**之前**就把首个异常的 traceback 写进 ERROR 日志
   （rank 0 落 ``error.log``）与 stderr（每个 rank 都成立）。
"""

from __future__ import annotations

import inspect
import logging

import pytest

import graspo.flow.backend.native.trainer.sft_trainer as sft_module
from graspo.flow.backend.native.trainer.sft_trainer import SFTTrainer


class _FakeDist:
    """最小 ``torch.distributed`` 鸭子类型：只记录被调用的集合通信入口。"""

    def __init__(self, *, initialized: bool = True, destroy_raises: bool = False) -> None:
        self.calls: list[str] = []
        self._initialized = initialized
        self._destroy_raises = destroy_raises

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return self._initialized

    def barrier(self, *args: object, **kwargs: object) -> None:
        self.calls.append("barrier")

    def destroy_process_group(self, *args: object, **kwargs: object) -> None:
        self.calls.append("destroy_process_group")
        if self._destroy_raises:
            raise RuntimeError("destroy_process_group 失败（模拟）")


class _FakeRuntime:
    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


def _make_trainer() -> tuple[SFTTrainer, _FakeRuntime]:
    """只造出退出路径需要的两个协作者（绕过 ``__init__``：不建 runtime、不碰 GPU）。"""
    trainer = SFTTrainer.__new__(SFTTrainer)
    runtime = _FakeRuntime()
    trainer.runtime = runtime  # type: ignore[assignment]
    return trainer, runtime


@pytest.fixture
def fake_dist(monkeypatch: pytest.MonkeyPatch):
    def _install(*, initialized: bool = True, destroy_raises: bool = False) -> _FakeDist:
        fake = _FakeDist(initialized=initialized, destroy_raises=destroy_raises)
        monkeypatch.setattr(sft_module, "dist", fake)
        return fake

    return _install


# ── 异常退出路径：不得 rendezvous（修 M044 的 10 分钟白等）────────────────────


class TestExceptionalExitNeverRendezvous:
    def test_no_barrier_on_exception_path(self, fake_dist) -> None:
        """★ 核心回归：异常路径**绝不**碰 barrier（碰了就是重新引入 M044 的 10 分钟白等）。"""
        fake = fake_dist()
        trainer, runtime = _make_trainer()
        trainer._abort_distributed()
        assert "barrier" not in fake.calls
        assert fake.calls == ["destroy_process_group"]
        # 也**不得**走 runtime.close()：其内部 destroy_parallel_state 仍带 WORLD barrier。
        assert runtime.close_calls == 0

    def test_abort_is_non_blocking_when_not_initialized(self, fake_dist) -> None:
        fake = fake_dist(initialized=False)
        trainer, _ = _make_trainer()
        trainer._abort_distributed()
        assert fake.calls == []

    def test_abort_never_masks_the_original_error(self, fake_dist, caplog) -> None:
        """清理失败只记 WARNING：异常路径的二次失败绝不能替换正在传播的首错。"""
        fake = fake_dist(destroy_raises=True)
        trainer, _ = _make_trainer()
        with caplog.at_level(logging.WARNING, logger="graspo.sft_trainer"):
            trainer._abort_distributed()  # 不得抛出
        assert fake.calls == ["destroy_process_group"]
        assert any("以免覆盖原始异常" in record.message for record in caplog.records), caplog.text


# ── 原始异常留痕（M044 的 error.log 0 字节）──────────────────────────────────


class TestOriginalExceptionIsRecorded:
    def test_traceback_reaches_the_error_log(self, caplog) -> None:
        """★ 核心回归：ERROR 日志里必须带**原始异常**的完整 traceback。

        ``flow/logging.setup_logging`` 把 ERROR+ 的日志接到
        ``logs/<run_id>/error.log``，所以"异常路径留一条带 exc_info 的 ERROR"就是
        "traceback 进了 error.log"。修复前这条日志不存在（error.log 0 字节）。
        """
        trainer, _ = _make_trainer()
        with caplog.at_level(logging.ERROR, logger="graspo.sft_trainer"):
            try:
                raise RuntimeError("模拟 OOM：显存不足")
            except RuntimeError:
                trainer._log_failure_traceback()

        records = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert len(records) == 1, caplog.text
        assert records[0].exc_info is not None, (
            "ERROR 必须带 exc_info（否则 error.log 里没有 traceback）"
        )
        assert "模拟 OOM：显存不足" in caplog.text

    def test_traceback_reaches_stderr_on_every_rank(self, capsys) -> None:
        """rank≠0 没有 error.log 文件 handler ⇒ stderr 是每个 rank 都成立的落点。"""
        trainer, _ = _make_trainer()
        try:
            raise RuntimeError("模拟 OOM：显存不足")
        except RuntimeError:
            trainer._log_failure_traceback()
        assert "模拟 OOM：显存不足" in capsys.readouterr().err


# ── 接线契约：train() 必须把两条出口分派到上述两个方法 ──────────────────────


class TestTrainExitWiring:
    def test_train_dispatches_exception_exit_to_abort(self) -> None:
        src = inspect.getsource(SFTTrainer.train)
        assert "except BaseException" in src, "异常退出必须被显式捕获，才能走非阻塞 abort"
        assert "self._abort_distributed()" in src
        assert "raise" in src, "捕获后必须原样抛出首个异常（不得吞掉）"

    def test_traceback_is_recorded_before_the_teardown(self) -> None:
        """留痕必须先于收尾：否则收尾一挂，原始异常又跟着丢了（M044 的原形态）。"""
        src = inspect.getsource(SFTTrainer.train)
        assert "self._log_failure_traceback()" in src
        assert src.index("self._log_failure_traceback()") < src.index("self._abort_distributed()")

    def test_train_keeps_close_on_normal_exit(self) -> None:
        src = inspect.getsource(SFTTrainer.train)
        assert "if not aborted:" in src, "正常退出分支必须保留（含 smoke 的 return 路径）"
        assert "self.runtime.close()" in src
        # WORLD barrier 只允许作为 runtime.close() 的内部语义存在；train() 自身不得直接调。
        assert "dist.barrier(" not in src

    def test_barrier_lives_only_in_the_normal_exit_path(self) -> None:
        abnormal = inspect.getsource(SFTTrainer._abort_distributed)
        assert "dist.barrier(" not in abnormal
        assert "destroy_process_group" in abnormal
        # 异常路径不得调 runtime.close()（它内部有那道 WORLD barrier）。
        assert "self.runtime.close()" not in abnormal
