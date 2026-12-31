"""PipelineComm 单元测试 — 验证双向通道/校验/背压（纯 CPU mock，不触 GPU 与真进程组）。

设计目标（§1.3 计算与设施分离、§2.1 契约即防呆）：
1. forward-hidden 与 backward-grad 分别走 fwd_group / bwd_group，且 tag 区间正确。
2. tag 越界立即报错（而非 NCCL 静默挂起）。
3. max_inflight>0 时背压生效：超过窗口则等待最旧 send work。
4. recv 在无 CUDA stream 时退化为底层 work.wait()。
5. **有界等待（缺陷 P6 的 a1）**：``wait_timeout_s`` 未配置时逐字旧行为（
   ``work.wait()`` 不带参）；配置后把 ``timedelta`` 透传下去，超时抛具名
   ``PipelineP2PTimeoutError``（含 direction/peer/shape）。**真进程组的端到端
   版本**在 ``tests/flow/backend/native/parallel/test_pp_rendezvous_e2e.py``（gloo/NCCL）。
6. **发送 buffer 的跨流使用登记（缺陷 B）**：通信流分支上的 ``dist.isend`` 之后
   必须对发送张量调 ``record_stream(comm_stream)``，否则发送 buffer 会被 caching
   allocator 提前复用、与在途 NCCL 读抢同一块显存（PP>1 第 2 步梯度 1e8）。
7. **发送张量的保活（缺陷 B，第二包）**：``isend`` 之后、``wait()`` 之前，发送张量
   必须被设施层**真实引用**（不依赖 allocator 语义）；``wait()`` 之后必须放掉，
   不许拖到步末。释放点有两个：``comm.wait``/``comm.wait_all``，以及训练热路径
   真正走的**模块级** ``wait_all``。
8. **recv 的"数据就绪"（缺陷 B，第三包）**：``_RecvHandle.wait()`` 的非超时分支必须
   走底层 ``work.wait()``（= 让当前流等 NCCL 自己的完成事件）；**不许**再在通信流上
   自录事件让计算流等它——那个事件盖不到 ncclStream 上的完成事件。
"""

from __future__ import annotations

import contextlib
import weakref
from datetime import timedelta
from typing import Any

import pytest
import torch

from graspo.flow.backend.native.parallel.pipeline_comm import (
    PipelineComm,
    PipelineP2PTimeoutError,
    bounded_broadcast,
    pp_rendezvous_timeout,
    wait_all,
)


class _FakeWork:
    """模拟 dist.isend/irecv 返回的 work。"""

    def __init__(self, *, on_wait: Any | None = None) -> None:
        self.wait_calls = 0
        self.wait_args: list[Any] = []
        self._on_wait = on_wait

    def wait(self, timeout: Any = None) -> Any:
        self.wait_calls += 1
        self.wait_args.append(timeout)
        if self._on_wait is not None:
            return self._on_wait()
        return True


class _FakeGroup:
    """模拟 dist.ProcessGroup。"""

    def __init__(self, name: str) -> None:
        self.name = name


class _FakeStream:
    """模拟 CUDA 流（计算流或通信流）：只记下它等过几个事件。"""

    def __init__(self) -> None:
        self.waited_events = 0

    def wait_event(self, ev: Any) -> None:
        assert isinstance(ev, _FakeEvent), "等的事件必须是本用例的假事件"
        self.waited_events += 1


class _FakeEvent:
    """模拟 ``torch.cuda.Event``：本用例不校验事件本身，只要求它能被记上、被等待。"""

    def record(self, stream: Any) -> None:
        """无卡环境下"记事件"无事可做（本用例只关心发送张量的跨流登记）。"""


@pytest.fixture
def fake_dist(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Patch dist.isend/irecv 为记录调用 + 返回 _FakeWork，返回 send/recv 调用列表。"""
    import graspo.flow.backend.native.parallel.pipeline_comm as pc

    send_calls: list[dict[str, Any]] = []
    recv_calls: list[dict[str, Any]] = []

    def fake_isend(tensor: torch.Tensor, dst: int, group: Any, tag: int) -> _FakeWork:
        send_calls.append({"tensor": tensor, "dst": dst, "group": group, "tag": tag})
        return _FakeWork()

    def fake_irecv(tensor: torch.Tensor, src: int, group: Any, tag: int) -> _FakeWork:
        recv_calls.append({"tensor": tensor, "src": src, "group": group, "tag": tag})
        return _FakeWork()

    monkeypatch.setattr(pc.dist, "isend", fake_isend)
    monkeypatch.setattr(pc.dist, "irecv", fake_irecv)
    return send_calls, recv_calls


@pytest.fixture
def cuda_comm_path(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[tuple[Any, Any]], _FakeStream, _FakeStream, _FakeStream]:
    """让 ``_post_send`` / ``_post_recv`` 的**通信流分支**在无 GPU 的机器上跑得起来。

    只替换 ``torch.cuda`` 的流/事件耗材（本机没有卡），并记录 ``record_stream``；
    ``dist.isend`` / ``dist.irecv`` 仍由 ``fake_dist`` 提供。
    返回 ``(recorded, compute_stream, fwd_stream, bwd_stream)``：被登记跨流使用的
    ``(tensor, stream)`` 列表 + 一条假计算流 + 两条假通信流。
    """
    recorded: list[tuple[Any, Any]] = []
    compute_stream = _FakeStream()
    fwd_stream = _FakeStream()
    bwd_stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args, **kwargs: compute_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda self, stream: recorded.append((self, stream))
    )
    return recorded, compute_stream, fwd_stream, bwd_stream


def _comm(
    chunk_count: int = 2, max_inflight: int = 0, wait_timeout_s: float | None = None
) -> PipelineComm:
    return PipelineComm(
        device=torch.device("cpu"),
        fwd_group=_FakeGroup("fwd"),
        bwd_group=_FakeGroup("bwd"),
        chunk_count=chunk_count,
        max_inflight=max_inflight,
        wait_timeout_s=wait_timeout_s,
    )


def test_directions_use_correct_group_and_tag(fake_dist) -> None:
    send_calls, recv_calls = fake_dist
    comm = _comm(chunk_count=3)

    # forward-hidden：fwd_group，tag∈[0,3)
    h = torch.randn(1, 4, 8)
    comm.fwd_send(h, dst=1, tag=2)
    out_recv = torch.empty_like(h)
    comm.fwd_recv(out_recv, src=0, tag=1)

    # backward-grad：bwd_group，tag∈[3,6)
    g = torch.randn(1, 4, 8)
    comm.bwd_send(g, dst=0, tag=4)
    comm.bwd_recv(out_recv, src=1, tag=3)

    fwd_group = send_calls[0]["group"]
    bwd_group = send_calls[1]["group"]
    assert fwd_group.name == "fwd"
    assert bwd_group.name == "bwd"
    # send direction-group mapping
    assert recv_calls[0]["group"].name == "fwd"
    assert recv_calls[1]["group"].name == "bwd"
    # tag values forwarded as-is
    assert send_calls[0]["tag"] == 2
    assert send_calls[1]["tag"] == 4
    assert recv_calls[0]["tag"] == 1
    assert recv_calls[1]["tag"] == 3


def test_tag_out_of_range_raises(fake_dist) -> None:
    _ = fake_dist
    comm = _comm(chunk_count=2)
    h = torch.randn(1, 4, 8)
    # fwd tag must be in [0,2)
    with pytest.raises(RuntimeError, match="fwd tag out of range"):
        comm.fwd_send(h, dst=1, tag=2)
    # bwd tag must be in [2,4)
    with pytest.raises(RuntimeError, match="bwd tag out of range"):
        comm.bwd_send(h, dst=0, tag=4)  # 4 在 [2,4) 之外


def test_max_inflight_backpressure_waits_oldest(fake_dist) -> None:
    send_calls, _ = fake_dist
    comm = _comm(chunk_count=4, max_inflight=1)
    h = torch.randn(1, 4, 8)
    # 第一个 send 进入窗口
    first = comm.fwd_send(h, dst=1, tag=0)
    assert first.wait_calls == 0
    # 第二个 send 触发背压：等待最旧的 first 完成
    second = comm.fwd_send(h, dst=1, tag=1)
    assert first.wait_calls == 1
    assert second.wait_calls == 0


def test_recv_wait_uses_work_wait_on_cpu(fake_dist) -> None:
    _, recv_calls = fake_dist
    comm = _comm(chunk_count=2)
    h = torch.randn(1, 4, 8)
    out = torch.empty_like(h)
    handle = comm.fwd_recv(out, src=0, tag=0)
    comm.wait(handle)
    # CPU（无 CUDA stream）下退化为底层 irecv work.wait()
    assert recv_calls[0] is not None
    assert handle._work.wait_calls == 1


def test_comm_supports_chunk_count_zero_no_validation(fake_dist) -> None:
    send_calls, _ = fake_dist
    comm = _comm(chunk_count=0)
    h = torch.randn(1, 4, 8)
    # chunk_count=0：跳过 tag 区间校验（兼容旧调用）
    comm.fwd_send(h, dst=1, tag=999)
    assert send_calls[0]["tag"] == 999


# ── 发送 buffer 的跨流使用登记（缺陷 B）──────────────────────────────────────


def test_send_records_comm_stream_use(fake_dist, cuda_comm_path) -> None:
    """**会先失败的回归测试**：通信流分支上必须把发送张量登记给 ``comm_stream``。

    为什么这条断言就是缺陷 B 的护栏：send 的读在通信流、显存块归计算流管，
    不登记 ⇒ allocator 提前复用 ⇒ 复用后的写与在途 NCCL 读抢同一块内存。
    """
    send_calls, _ = fake_dist
    recorded, _compute_stream, fwd_stream, bwd_stream = cuda_comm_path
    comm = _comm(chunk_count=3)
    # 模拟 CUDA 设备的通信流（构造时拿不到卡，直接给两个假流）。
    comm._fwd_stream = fwd_stream
    comm._bwd_stream = bwd_stream

    comm.fwd_send(torch.randn(1, 4, 8), dst=1, tag=0)
    comm.bwd_send(torch.randn(1, 4, 8), dst=0, tag=3)

    # 确实走的是通信流分支（通信流等了计算流的事件），否则下面的断言毫无意义。
    assert fwd_stream.waited_events == 1
    assert bwd_stream.waited_events == 1
    # 两个方向的发送张量，各自登记在**该方向自己的**通信流上。
    assert len(recorded) == 2
    assert recorded[0][0] is send_calls[0]["tensor"]
    assert recorded[0][1] is fwd_stream
    assert recorded[1][0] is send_calls[1]["tensor"]
    assert recorded[1][1] is bwd_stream


# ── recv 侧"数据就绪"由 Work.wait() 担保（缺陷 B 第三包）──────────────────────


def test_recv_wait_waits_the_underlying_work(fake_dist, cuda_comm_path) -> None:
    """**会先失败的回归测试**：通信流分支上的 recv，``wait()`` 必须让底层 ``work.wait()`` 发话。

    为什么：NCCL 把 P2P 的完成事件记在 PG 内部的 ncclStream 上，自录在本类 comm_stream 上
    的事件盖不到它 ⇒ 让计算流等那个自录事件等于没等，读到的是未初始化 buffer
    （PP>1 第 2 步 loss 非有限 / 梯度 1e8）。所以断言两件事：真调了 ``work.wait()``，
    且**没有任何**自录事件被等过。
    """
    _recorded, compute_stream, fwd_stream, _bwd_stream = cuda_comm_path
    comm = _comm(chunk_count=1)
    comm._fwd_stream = fwd_stream  # 走通信流分支（CUDA 路径）
    handle = comm.fwd_recv(torch.empty(2, 3), src=0, tag=0)

    comm.wait(handle)

    assert handle._work.wait_calls == 1, "数据就绪必须由 work.wait() 担保"
    assert compute_stream.waited_events == 0, "不许再让计算流等自录事件"


# ── 发送张量的保活（缺陷 B，第二包）──────────────────────────────────────────


def test_send_tensor_is_kept_alive_until_work_is_waited(fake_dist) -> None:
    """**会先失败的回归测试**：在途期间发送张量必须被保活，``wait()`` 之后必须放掉。

    为什么不能用 allocator 语义代替：``record_stream`` 生效与否取决于 allocator 的
    实现与段策略（本环境开着 ``expandable_segments:True``，实测它单独挡不住第 2 步）。
    用 ``weakref`` 判存活，是因为"还有人引用"正是这块 buffer 不被回收的充分条件。
    """
    send_calls, _ = fake_dist
    comm = _comm(chunk_count=1)
    sent = torch.randn(2, 3)
    alive = weakref.ref(sent)

    work = comm.fwd_send(sent, dst=1, tag=0)
    # fake_dist 自己把张量记进了调用记录——那份引用先放掉，否则测不出设施层有没有保活。
    send_calls.clear()
    del sent
    assert alive() is not None, "isend 之后、wait() 之前，发送张量必须被设施层引用着"

    comm.wait(work)
    assert alive() is None, "wait() 之后必须放掉（引用随 work 的在途记录一起丢）"


def test_module_level_wait_all_releases_the_keepalive(fake_dist) -> None:
    """训练热路径等发送用的是**模块级** ``wait_all``（``training.py`` 的
    ``wait_all(send_works)``），不是 ``comm.wait`` ⇒ 保活必须在那里也能放开。
    """
    send_calls, _ = fake_dist
    comm = _comm(chunk_count=1)
    sent = torch.randn(2, 3)
    alive = weakref.ref(sent)

    work = comm.fwd_send(sent, dst=1, tag=0)
    send_calls.clear()
    del sent
    assert alive() is not None

    wait_all([work])
    assert alive() is None


def test_send_tensor_is_released_when_wait_times_out(fake_dist) -> None:
    """超时抛错这条路径同样必须释放保活引用（否则 buffer 永久钉住）。"""
    send_calls, _ = fake_dist
    comm = _comm(chunk_count=1, wait_timeout_s=2)
    sent = torch.randn(2, 3)
    alive = weakref.ref(sent)

    work = comm.fwd_send(sent, dst=1, tag=0)
    send_calls.clear()
    del sent

    def timed_out(timeout: Any = None) -> Any:
        raise RuntimeError(f"send timed out after {timeout}")

    work._on_wait = timed_out
    with pytest.raises(PipelineP2PTimeoutError, match="send"):
        comm.wait(work, label="keepalive.send")
    assert alive() is None


# ── 有界等待（缺陷 P6 的 a1）────────────────────────────────────────────────


def test_timeout_conversion_is_the_single_source_of_truth() -> None:
    """``秒 → timedelta`` 的转换只有一个入口；0/None ⇒ 不设超时。"""
    assert pp_rendezvous_timeout(None) is None
    assert pp_rendezvous_timeout(0) is None
    assert pp_rendezvous_timeout(-1) is None
    assert pp_rendezvous_timeout(5) == timedelta(seconds=5)
    assert pp_rendezvous_timeout(2.5) == timedelta(seconds=2.5)


def test_unconfigured_timeout_keeps_legacy_wait_byte_identical(fake_dist) -> None:
    """**pp_size=1 与既有档位的保护**：未配置超时时 ``work.wait()`` 不带参。"""
    _, recv_calls = fake_dist
    comm = _comm(chunk_count=1, wait_timeout_s=None)
    send_work = comm.fwd_send(torch.randn(1, 4, 8), dst=1)
    comm.wait(send_work)
    assert send_work.wait_calls == 1
    assert send_work.wait_args == [None], "旧行为要求 wait() 不收任何参数"
    # recv 侧同样退化到 work.wait()（CPU 无 stream）
    out = torch.empty(1, 4, 8)
    handle = comm.fwd_recv(out, src=0)
    comm.wait(handle, label="legacy.recv")
    assert handle._work.wait_args == [None]
    assert recv_calls[0] is not None


def test_configured_timeout_is_forwarded_as_timedelta(fake_dist) -> None:
    comm = _comm(chunk_count=1, wait_timeout_s=7)
    work = comm.fwd_send(torch.randn(1, 4, 8), dst=1)
    comm.wait(work, label="bounded.send")
    assert work.wait_args == [timedelta(seconds=7)]


def test_send_timeout_raises_named_error_with_context(fake_dist) -> None:
    """超时必须是**具名异常**，且带上 direction/peer/shape（判据侧要能分类）。"""
    comm = _comm(chunk_count=1, wait_timeout_s=3)
    work = comm.fwd_send(torch.randn(2, 3), dst=1)

    def timed_out(timeout: Any = None) -> Any:
        raise RuntimeError(f"NCCL work timed out after {timeout}")

    work._on_wait = timed_out
    with pytest.raises(PipelineP2PTimeoutError) as info:
        comm.wait(work, label="pp_rollout.prefill.send")
    err = info.value
    assert err.label == "pp_rollout.prefill.send"
    assert err.direction == "fwd_send"
    assert err.peer == "dst=1"
    assert err.shape == (2, 3)
    assert err.timeout_s == 3
    assert "PP rendezvous timeout" in str(err)


def test_wait_returning_false_is_a_timeout(fake_dist) -> None:
    """torch 的 ``Work.wait(timeout)`` 也可能以返回值表达未完成 ⇒ 同样必须报错。"""
    comm = _comm(chunk_count=1, wait_timeout_s=1)
    work = comm.fwd_send(torch.randn(1, 4, 8), dst=1)
    work._on_wait = lambda: False
    with pytest.raises(PipelineP2PTimeoutError, match="fwd_send"):
        comm.wait(work, label="bounded.false")


def test_recv_timeout_raises_named_error_on_cpu_path(fake_dist) -> None:
    comm = _comm(chunk_count=1, wait_timeout_s=2)
    out = torch.empty(1, 4, 8)
    handle = comm.fwd_recv(out, src=0)

    def timed_out(timeout: Any = None) -> Any:
        raise RuntimeError("recv timed out")

    handle._work._on_wait = timed_out
    with pytest.raises(PipelineP2PTimeoutError) as info:
        comm.wait(handle, label="pp_rollout.prefill.recv")
    assert info.value.direction == "fwd_recv"
    assert info.value.peer == "src=0"
    assert info.value.timeout_s == 2


def test_non_timeout_exception_is_not_masked(fake_dist) -> None:
    """只有"确认是超时"的异常才翻译成具名类型；其它错误原样抛出（不掩盖首错）。"""
    comm = _comm(chunk_count=1, wait_timeout_s=5)
    work = comm.fwd_send(torch.randn(1, 4, 8), dst=1)

    def boom(timeout: Any = None) -> Any:
        raise ValueError("shape mismatch, not a timeout")

    work._on_wait = boom
    with pytest.raises(ValueError, match="not a timeout"):
        comm.wait(work, label="bounded.other")


def test_bounded_broadcast_uses_async_op_and_raises(monkeypatch) -> None:
    """a2：有界广播用 ``async_op=True`` + 有界 wait；未配置超时时逐字旧行为。"""
    import graspo.flow.backend.native.parallel.pipeline_comm as pc

    calls: list[dict[str, Any]] = []

    class _Handle:
        def __init__(self, *, fail: bool) -> None:
            self.fail = fail

        def wait(self, timeout: Any = None) -> Any:
            calls.append({"phase": "wait", "timeout": timeout})
            if self.fail:
                raise RuntimeError(f"broadcast timed out ({timeout})")
            return True

    def fake_broadcast(tensor: Any, *, src: int, group: Any, async_op: bool = False) -> Any:
        calls.append({"phase": "broadcast", "src": src, "async_op": async_op})
        return _Handle(fail=async_op)

    monkeypatch.setattr(pc.dist, "broadcast", fake_broadcast)
    group = _FakeGroup("pp")

    # 未配置超时 ⇒ 同步调用，逐字旧行为
    t = torch.zeros(2, dtype=torch.long)
    bounded_broadcast(t, src=1, group=group, timeout_s=0, label="pp.token")
    assert calls[-1] == {"phase": "broadcast", "src": 1, "async_op": False}

    calls.clear()
    with pytest.raises(PipelineP2PTimeoutError) as info:
        bounded_broadcast(t, src=1, group=group, timeout_s=4, label="pp.token.step=1")
    assert calls[0] == {"phase": "broadcast", "src": 1, "async_op": True}
    assert calls[1]["timeout"] == timedelta(seconds=4)
    assert info.value.direction == "pp_group_broadcast"
    assert info.value.peer == "src=1"
    assert info.value.label == "pp.token.step=1"
