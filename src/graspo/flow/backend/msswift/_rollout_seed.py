"""ms-swift on-policy rollout 的**可复现播种**（集成层补丁，不改 ms-swift 源码）。"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import os
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)

#: ms-swift 里"真正从全局 RNG 取随机数"的那个 rollout 引擎方法。
#: 路径与类名逐字取自 ms-swift 4.5.3。
_ENGINE_MODULE = "swift.infer_engine.transformers_engine"
_ENGINE_CLASS = "TransformersEngine"
_ENGINE_METHOD = "infer"

#: 派生种子时给进程 rank 预留的步长。
#:
#: 取值理由（不是"越大越好"，是"必然不撞"）：同一个 rank 在一次运行里的
#: rollout 调用次数 = 优化步数 / ``steps_per_generation``，实测量级是 10^2
#: （T033: 40 步 / 2 = 20 次）。10**6 比它大四个数量级，因此
#: ``seed + RANK_STRIDE*rank + call_index`` 在 rank ∈ [0, 世界大小) 内
#: **必然两两不等**（相邻 rank 的区间相隔 10**6，而 call_index 远小于它），
#: 也就不会出现"rank 1 的第 k 次调用"与"rank 0 的第 k+10**6 次调用"撞车。
#: 选 1000 而不是 10**6 则会在 1000 步以上发生跨 rank 撞车 —— 那是可预见的
#: 未来回归，不能接受。
_RANK_STRIDE = 10**6

#: prompt 身份留痕的**开关**（env，默认开）。
#:
#: 置 ``0`` / ``false`` / ``off`` / ``no``（大小写不敏感）即关闭；关闭后本模块的
#: 行为与打这条留痕之前**逐字相同**（少一行 INFO，不碰播种、不碰采样、不碰数据）。
#: 为什么给开关：留痕是"每次 infer 一行"，某些部署的日志解析脚本只认训练指标行，
#: 多出来的行会让它们报错 —— 那时可以不改代码、只改环境变量。
_PROMPT_TRACE_ENV = "GRASPO_ROLLOUT_PROMPT_TRACE"


def resolve_rollout_seed(config: Any) -> int:
    """
    从 graspo 配置取出本次运行的**基础**播种值（**唯一真相源** = ``training.seed``）。
    送给 ms-swift 的 ``--seed`` **是同一个值**：
    ``training.seed``。这里不发明第二个种子、不新增配置项、不读环境变量
    。**它只是基础种子**——每次调用实际用的种子由
    从它派生。
    Args:
    config: ``GraspoConfig``（或等价对象，带 ``training.seed``）。
    Returns:
    基础播种用的整数。
    Raises:
    ValueError: ``training.seed`` 缺失或不是整数 —— **拒绝静默通过**：
    播种值不确定时不能假装可复现。
    """
    training = getattr(config, "training", None)
    seed = getattr(training, "seed", None)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(
            "graspo rollout seeding: training.seed is required to be an int to pin the "
            f"on-policy rollout RNG (got {seed!r} from training.seed). Refusing to start, "
            "because an unseeded rollout makes same-config/same-seed reruns diverge."
        )
    return seed


def resolve_rollout_rank() -> tuple[int, str]:
    """
    取本进程的 **rank**，返回 ``(rank, 来源说明)``。
    来源优先级（**显式优先**）：``RANK`` 环境变量 → ``LOCAL_RANK`` 环境变量
    → torch.distributed.get_rank → 单进程兜底 ``0``。
    为什么先读环境变量：ms-swift 的 rank 由 ``torchrun`` 通过 ``RANK``/``LOCAL_RANK``
    下发；在分布式进程组尚未初始化时读 ``torch.distributed`` 会抛错，而环境变量
    在任何时刻都可用。来源说明会被写进日志账本，让"这个 rank 是怎么来的"可事后核对。
    返回 "(0, ...)" 只在**确实**是单进程时成立——此时 rank 区分退化为无操作，
    与上游 ``device_specific=True`` 在 ``process_index=0`` 上的行为一致。
    """
    for key in ("RANK", "LOCAL_RANK"):
        raw = os.environ.get(key)
        if raw is None or raw.strip() == "":
            continue
        try:
            return int(raw), f"env:{key}"
        except ValueError:
            logger.warning(
                "graspo rollout seeding: %s=%r is not an int; ignoring it for the rank offset.",
                key,
                raw,
            )
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank()), "torch.distributed"
    except ImportError:  # pragma: no cover - torch 总在 ms-swift 路径上
        # 无 torch ⇒ 显式落入单进程兜底（来源说明与下方逐字一致，口径不变）
        return 0, "single-process"
    return 0, "single-process"


def derive_rollout_seed(*, base_seed: int, rank: int, call_index: int) -> int:
    """
    把基础种子、rank、调用序号派生成**本次调用**的播种值（纯函数，可离线测试）。
    ``derived = base_seed + RANK_STRIDE * rank + call_index``
    三条性质（可复现 + GRPO 组内多样性）：
    1. **确定性**：纯函数，只依赖 ``(config.seed, rank, call_index)`` 三个显式入参，
    不读时钟、不读、不做随机化。
    2. **rank 区分**：不同 rank 的派生值落在互不相交的区间里（见 ``_RANK_STRIDE``），
    复现上游 ``set_seed(..., device_specific=True)`` 的意图——各进程生成不重复的补全。
    3. **调用序号区分**：同一 rank 内第 ``k`` 与第 ``k+1`` 次 rollout 从不同随机流起步，
    因此"相邻两次生成逐字相同"这种流复用不会发生。
    Args:
    base_seed: ``training.seed``（唯一真相源）。
    rank: 进程 rank，必须 ≥ 0。
    call_index: 本进程内第几次调用（从 0 起），必须 ≥ 0。
    Returns:
    派生后的非负种子。
    Raises:
    ValueError: ``rank``/``call_index`` 为负，或派生结果溢出到负数 ——
    ``torch.manual_seed`` 接受负数，但"负种子"只能来自整数溢出这类
    未经预期的输入，静默传下去等于把未定义语义当正常。
    """
    if rank < 0:
        raise ValueError(f"graspo rollout seeding: rank must be >= 0 (got {rank}).")
    if call_index < 0:
        raise ValueError(f"graspo rollout seeding: call_index must be >= 0 (got {call_index}).")
    derived = base_seed + _RANK_STRIDE * rank + call_index
    if derived < 0:
        raise ValueError(
            "graspo rollout seeding: derived seed overflowed to a negative value "
            f"(base_seed={base_seed}, rank={rank}, call_index={call_index}, derived={derived})."
        )
    return derived


def _reseed_before_rollout(seed: int) -> None:
    """把全局 torch RNG 钉到 ``seed``（每个 rollout 前调用一次）。

    ``torch`` 在此处**延迟导入**：本模块只在 ms-swift 引擎已存在（即真的要跑
    rollout）时才会走到这里，避免让"仅做链路接线/构造门面"的调用方被拖进重型导入。
    """
    import torch

    torch.manual_seed(seed)


def _prompt_trace_enabled() -> bool:
    """
    prompt 身份留痕是否开启（默认开）。
    每次调用都重新读环境变量（**不缓存**）：缓存会让"进程内改 env 再验证一次"
    的测试与被测行为不一致，而这是留痕层，一次的开销可以忽略。
    """
    raw = os.environ.get(_PROMPT_TRACE_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "off", "no"}


def _first_prompt_identity(infer_requests: Any) -> tuple[int | None, str | None, str | None]:
    """
    取"本批请求行数"与"首个 prompt 的指纹"（**只读、不抛、不碰 RNG**）。
    **为什么需要这一行**：ms-swift 的 rollout 日志里 prompt 标识恒为占位符
    ``'prompt_0'``（本轮 RNG 审计实测）——
    于是事后**分不出**"两臂塌缩率不同"是"采样变了"，还是"两臂采的压根不是
    同一批 prompt"。本函数只补一个事实：这次调用喂进去的第一个 prompt 是哪个。
    指纹来源按优先级取：``input_ids`` / ``prompt_token_ids``（请求已带 token 时）
    → ``messages``（**本层的常态**：chat template 在引擎内部应用，见
    ）→ ``prompt``。
    取到什么就对它的**规范 JSON**（``sort_keys=True``，中文不转义）算
    ``sha256`` 前 12 位 hex；取不到时指纹为 ``None``，**不编造**。
    Args:
    infer_requests: ``TransformersEngine.infer`` 的整批请求（list/tuple 或任何对象）。
    Returns:
    ``(行数, 字段名, 指纹前 12 位 hex)``；取不到的项为 ``None``。
    """
    rows: int | None
    try:
        rows = len(infer_requests) if infer_requests is not None else None
    except TypeError:
        rows = None
    first: Any = None
    if isinstance(infer_requests, (list, tuple)) and len(infer_requests) > 0:
        first = infer_requests[0]
    if first is None:
        return rows, None, None
    for field in ("input_ids", "prompt_token_ids", "messages", "prompt"):
        value = getattr(first, field, None)
        if value is None and isinstance(first, dict):
            value = first.get(field)  # type: ignore[union-attr]
        if value is None:
            continue
        try:
            payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except (TypeError, ValueError):  # pragma: no cover - 防御性：不可序列化就退到 repr
            payload = repr(value)
        return rows, field, hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return rows, None, None


def _emit_prompt_trace(*, rank: int, call_index: int, call_seed: int, infer_requests: Any) -> None:
    """每 call 打一行 INFO：本批行数 + 首个 prompt 指纹（开关关闭 ⇒ **零输出**）。

    **fail-open 是刻意的**（与本模块别处的 fail-closed 相反，理由写明）：留痕是
    诊断代码，它自己的故障代价必须小于它保护的东西——绝不能因为一个形状意外的
    请求对象把训练打断。因此这里吞掉异常并降到 ``debug``，训练照跑。
    """
    if not _prompt_trace_enabled():
        return
    try:
        rows, field, fingerprint = _first_prompt_identity(infer_requests)
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):  # pragma: no cover
        logger.debug(
            "graspo rollout prompt trace: failed to fingerprint the request batch.",
            exc_info=True,
        )
        return
    logger.info(
        "graspo rollout prompt trace: rank=%s call_index=%s call_seed=%s rows=%s "
        "first_prompt_field=%s first_prompt_sha12=%s",
        rank,
        call_index,
        call_seed,
        rows,
        field,
        fingerprint,
    )


def _first_step_probe_active() -> bool:
    """
    首步探针是否开启（判据**只有一处**：进程内绑定的 ``DeterminismSwitch``）。
    默认关 ⇒ 生成侧一次 import / 一次计算都不做（零行为变化、零开销）。
    """
    try:
        from graspo.core.determinism import active_switch
    except ImportError:  # pragma: no cover - core 恒可用
        return False
    return bool(active_switch().probe_first_step)


def _capture_first_step_probe_generation_inputs(
    *, rank: int, call_index: int, call_seed: int, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    """只读旁路：把本 rank **首次** rollout 的生成输入指纹交给首步探针（不落盘、不通信）。

    为什么在生成侧抓：``input_ids_sha256``（训练 micro-batch = prompt+completion）只能
    说明"整批输入变没变"，**分不出**是"prompt 变了（输入侧）"还是"prompt 没变、补全变了
    （采样/数值侧）"。补上"生成输入"的 sha 并列，E1 才能二选一：
    生成输入 sha 相同 + 训练 ``input_ids`` sha 不同 ⇒ 采样/数值侧。

    探针关闭（默认）⇒ **直接返回**，不 import 探针模块、不触摸请求对象。
    """
    if not _first_step_probe_active():
        return
    from graspo.flow.backend.msswift.first_step_probe import capture_generation_inputs

    infer_requests = args[0] if args else kwargs.get("infer_requests")
    capture_generation_inputs(
        rank=rank, call_index=call_index, call_seed=call_seed, infer_requests=infer_requests
    )


@contextlib.contextmanager
def rollout_seed_deterministic(config: Any) -> Iterator[Any]:
    """
    在 ms-swift 的 rollout 生成边界上**作用域内**钉定全局 RNG。
    包装：
    每次调用**先** ``torch.manual_seed(derive_rollout_seed(...))``，再走原方法。
    于是"每次 on-policy rollout 生成之前全局 RNG 都处于确定起点"，而生成本身
    （采样分布、温度、``num_generations``）逐字不变。
    **链式种子（本方案的核心）**：第 ``k`` 次调用用
    ``training.seed + RANK_STRIDE * rank + k``。因此
    - 同一 rank 的同一次两跑 → 同一个 ``k`` → 同一个种子 → 逐位相同（可复现）；
    - 不同 rank → 种子相差 ``RANK_STRIDE`` 的整数倍 → 互不相同的流
    （复现 ``device_specific=True`` 的意图，保住 GRPO 组内方差）；
    - 同一 rank 的相邻两次调用 → 相差 1 → 不复用同一条流。
    Args:
    config: ``GraspoConfig``（基础种子取 ``training.seed``）。
    Yields:
    一个可变账本 ``dict``：``{"reseed_count": int, "required": bool,
    "seed": int, "rank": int, "rank_source": str, "call_seeds": list[int]}``。
    调用方在训练结束后**必须**检查 ``reseed_count > 0``：为 0 说明
    ``TransformersEngine.infer`` 一次都没被调用过 —— 那么这次运行的
    "已播种"是**假的**，必须 fail-closed（边界校验即防呆）。
    Note:
    - 若 ms-swift 未安装 / 引擎类或方法不存在，本上下文**不做任何事**并把
    ``required`` 置 ``False``（此时连 ms-swift 都进不去，谈不上 rollout）；
    一旦类存在但方法缺失，抛 ``RuntimeError``（上游漂移必须显式暴露，
    不能静默失去播种）。
    - 包装是**幂等**的：重复进入不会叠加多层包装。
    - **每次 ``infer`` 只重播一次**：``num_generations`` 份补全是在**一次**
    调用内的批量采样，批量里每一行独立消耗随机流 ⇒ 组内样本天然不同。
    若改成"每份生成前各重播一次"，组内 8 份会逐字相同、advantage 全零
    （真机事故，负向对照）。
    """
    base_seed = resolve_rollout_seed(config)
    rank, rank_source = resolve_rollout_rank()
    ledger: dict[str, Any] = {
        "reseed_count": 0,
        "required": False,
        "seed": base_seed,
        "base_seed": base_seed,
        "rank": rank,
        "rank_source": rank_source,
        "call_seeds": [],
    }

    try:
        module = __import__(_ENGINE_MODULE, fromlist=[_ENGINE_CLASS])
    except ImportError:
        logger.debug(
            "graspo rollout seeding: ms-swift (%s) is not importable; skipping the patch.",
            _ENGINE_MODULE,
        )
        yield ledger
        return

    engine_cls = getattr(module, _ENGINE_CLASS, None)
    if engine_cls is None:
        logger.debug(
            "graspo rollout seeding: %s has no %s; skipping the patch.",
            _ENGINE_MODULE,
            _ENGINE_CLASS,
        )
        yield ledger
        return

    original = inspect.getattr_static(engine_cls, _ENGINE_METHOD, None)
    if original is None or not callable(original):
        raise RuntimeError(
            "graspo rollout seeding: ms-swift's "
            f"{_ENGINE_MODULE}.{_ENGINE_CLASS}.{_ENGINE_METHOD} is missing (upstream drift?). "
            "Refusing to continue: without this hook the on-policy rollout cannot be re-seeded "
            "and same-config/same-seed reruns would silently diverge again."
        )

    # 幂等：已经装过就复用既有包装（不叠第二层）。
    if getattr(original, "_graspo_rollout_seeded", False):
        ledger["required"] = True
        yield ledger
        return

    ledger["required"] = True

    def _graspo_infer(self: Any, *args: Any, **kwargs: Any) -> Any:
        """包装后的 ``infer``：每次调用前按调用序号重播种子，再转交原方法。

        Args:
            self: ms-swift 推理引擎实例（原方法绑定对象）。
            *args: 原样转交原 ``infer``。
            **kwargs: 原样转交原 ``infer``（并作为首步探针的输入留证）。
        """
        # 先取"这是第几次调用"，再自增 —— 于是第一次是 0。
        call_index = ledger["reseed_count"]
        call_seed = derive_rollout_seed(base_seed=base_seed, rank=rank, call_index=call_index)
        ledger["reseed_count"] += 1
        ledger["call_seeds"].append(call_seed)
        _reseed_before_rollout(call_seed)
        _capture_first_step_probe_generation_inputs(
            rank=rank, call_index=call_index, call_seed=call_seed, args=args, kwargs=kwargs
        )
        # SIGTERM 安全的播种凭证（真机教训，必读）：``rollout_seeding`` 退出时那条
        # WARNING 只有"训练正常结束"才打得出来；而诊断轮两臂都是 ``timeout`` 收口
        # （rc=124）⇒ 那条 WARNING **永远打不出来**，事后日志里
        # ``reseed|call_seed`` 零命中，"补丁到底装没装"只能靠读代码相信。
        # 因此把"第一次 infer 已经在生成之前重播过、重播的是哪个值"当场打一条 INFO：
        # 即使随后被 TERM 杀掉，这一行也已经落地（显式即防呆）。
        # 只打第一次：每次一行会把诊断日志淹掉，而"首次即证明接线"已经充分。
        if call_index == 0:
            logger.info(
                "graspo rollout seeding: first on-policy rollout re-seeded the global torch RNG "
                "before generation (base_seed=%s rank=%s rank_source=%s call_index=%s "
                "applied_seed=%s rank_stride=%s).",
                base_seed,
                rank,
                rank_source,
                call_index,
                call_seed,
                _RANK_STRIDE,
            )
        _emit_prompt_trace(
            rank=rank,
            call_index=call_index,
            call_seed=call_seed,
            infer_requests=args[0] if args else kwargs.get("infer_requests"),
        )
        return original(self, *args, **kwargs)

    # 保留描述符语义：``infer`` 是普通实例方法（非 classmethod/staticmethod），
    # 但用 ``functools.wraps`` 会丢掉可读的标记 —— 这里显式打标记 + 逐字转发签名。
    _graspo_infer.__name__ = _ENGINE_METHOD
    _graspo_infer.__doc__ = original.__doc__
    _graspo_infer._graspo_rollout_seeded = True  # type: ignore[attr-defined]
    _graspo_infer._graspo_original = original  # type: ignore[attr-defined]

    engine_cls.infer = _graspo_infer
    try:
        yield ledger
    finally:
        engine_cls.infer = original

    if ledger["reseed_count"] > 0:
        logger.info(
            "graspo rollout seeding: re-seeded the global torch RNG before each of %d on-policy "
            "rollout generation call(s); first=%s last=%s (base_seed=%s rank=%s rank_source=%s "
            "stride=%s).",
            ledger["reseed_count"],
            ledger["call_seeds"][0],
            ledger["call_seeds"][-1],
            base_seed,
            rank,
            rank_source,
            _RANK_STRIDE,
        )


def assert_rollout_seed_applied(ledger: dict[str, Any]) -> None:
    """
    训练结束后校验"播种真的接线了"（fail-closed）。
    Args:
    ledger: ``rollout_seed_deterministic`` 产出的账本。
    Raises:
    RuntimeError: 补丁装了（``required``）但一次都没触发 —— 说明这次运行的
    可复现性**没有被实际保证**，不能当成功交付。
    """
    if ledger.get("required") and ledger.get("reseed_count", 0) == 0:
        raise RuntimeError(
            "graspo rollout seeding: the patch was installed but "
            f"{_ENGINE_CLASS}.{_ENGINE_METHOD} was never called, so no on-policy rollout was "
            "re-seeded. This run's reproducibility is NOT guaranteed; refusing to report it "
            "as seeded."
        )


@contextlib.contextmanager
def rollout_seeding(config: Any) -> Iterator[dict[str, Any]]:
    """
    **唯一的 rollout 播种接线入口**：包住"跑训练的那一次调用"。
    OPD 与 GRPO 两条通道都只用 ``with rollout_seeding(config): <run training>``，
    不各自复制"装包装 + 退出校验"的组合逻辑。
    语义 = ``rollout_seed_deterministic``（进入时装作用域包装，退出即还原上游方法）
    **加上** ``assert_rollout_seed_applied``（退出时 fail-closed 校验播种真的触发过），
    并在退出前把账本**显式打进日志**（显式即防呆）——"播种生效"这件事必须
    能在运行日志里被看到，而不是只能靠读代码相信。
    Args:
    config: ``GraspoConfig``（基础种子取 ``training.seed``，单一真相源）。
    Yields:
    账本 ``dict``（``reseed_count`` / ``required`` / ``seed`` / ``base_seed`` /
    ``rank`` / ``rank_source`` / ``call_seeds``）；需要时调用方可读。
    Raises:
    RuntimeError: 补丁装了但一次都没触发（见 ``assert_rollout_seed_applied``）。
    """
    with rollout_seed_deterministic(config) as ledger:
        yield ledger
    # 显式性：这一行是"本次运行确实在每次 rollout 前重播了、重播的是什么值"的
    # **日志凭证**。必须同时能看见：基础种子、rank 区分方式、重播次数、以及实际用过的
    # 首/末种子 —— 否则"播种生效"只能靠读代码相信，而"各 rank 是否播了同一个值"
    # （正是上一版的塌缩事故根因）在日志里看不出来。
    # 用 warning 级（与 ``graspo msswift RL argv``/``OPD argv`` 同口径）——
    # 训练进程的 INFO 未必落地，而这条事实必须事后可查。
    call_seeds = ledger.get("call_seeds") or []
    logger.warning(
        "graspo rollout seeding applied: backend=msswift patch_installed=%s "
        "reseed_count=%s base_seed=%s rank=%s rank_source=%s rank_stride=%s "
        "first_call_seed=%s last_call_seed=%s",
        ledger.get("required"),
        ledger.get("reseed_count"),
        ledger.get("base_seed"),
        ledger.get("rank"),
        ledger.get("rank_source"),
        _RANK_STRIDE,
        call_seeds[0] if call_seeds else None,
        call_seeds[-1] if call_seeds else None,
    )
    assert_rollout_seed_applied(ledger)
