"""``data.sample_repeat_counts``（「题目构成比例」旋钮）的**加载期校验**测试。

覆盖两件事：

1. 取值契约 —— 只收「题目 id → **非负整数**」；负数、小数、字符串、布尔、非映射一律拒绝，
   报错里说清**哪个字段、期望什么、实际收到什么**（§7.2 配置加载即校验）。
2. 组合契约 —— 旋钮只有一个消费点（``native`` + ``graspo`` 的题表构建）。其余组合若放过，
   配置会被静默忽略 ⇒ 加载期就拒绝（§2.3 fail-closed，与 ``native.offload_*`` 同一手法）。

**为什么需要下面那段垫片**：与 ``tests/core/test_native_offload_config.py`` 同一原因 ——
``graspo/__init__.py`` 在 import 期经 Ripple 拉入 torch，本机（开发机）无 torch。
垫片只在 **torch 缺失时**替换 ``graspo.ripple.reward.reward`` 一个模块，**不改任何被测代码**。
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import sys
import types


@contextlib.contextmanager
def _no_torch_reward_stub():
    """本机无 torch 时，临时登记 ``graspo.ripple.reward.reward`` 垫片；退出即摘除。"""
    already_imported = "graspo.ripple.reward.reward" in sys.modules
    if importlib.util.find_spec("torch") is not None or already_imported:
        yield
        return
    stub = types.ModuleType("graspo.ripple.reward.reward")
    stub.REWARD_REGISTRY = {"graspo": object()}
    stub.GraspoReward = object
    stub.RewardConfig = object
    stub.RewardResult = object
    sys.modules["graspo.ripple.reward.reward"] = stub
    try:
        yield
    finally:
        sys.modules.pop("graspo.ripple.reward.reward", None)


with _no_torch_reward_stub():
    _schema = importlib.import_module("graspo.core.schema")

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

DataConfig = _schema.DataConfig
GraspoConfig = _schema.GraspoConfig
validate_sample_repeat_counts = _schema.validate_sample_repeat_counts
validate_sample_repeat_counts_combination = _schema.validate_sample_repeat_counts_combination


def _load(data: dict) -> object:
    """构造真实 ``GraspoConfig``（本机无 torch 时临时挂 reward 垫片）。"""
    with _no_torch_reward_stub():
        return GraspoConfig.model_validate(data)


# ── 默认：空 ⇒ 与不配置逐位一致 ────────────────────────────────────────────


def test_the_field_defaults_to_an_empty_mapping() -> None:
    assert DataConfig().sample_repeat_counts == {}
    assert _load({}).data.sample_repeat_counts == {}


def test_an_empty_mapping_is_accepted_as_the_identity_setting() -> None:
    """显式写 ``{}`` 与不写同义（都表示"全部 1 次"）。"""
    assert _load({"data": {"sample_repeat_counts": {}}}).data.sample_repeat_counts == {}


# ── 正向：非负整数进，原样出 ───────────────────────────────────────────────


def test_non_negative_integers_are_accepted_and_preserved() -> None:
    counts = {"v2_ind_2674": 3, "v2_ind_5698": 0, "v4_chain_dec_0964_chalk_step01": 1}
    loaded = _load({"data": {"sample_repeat_counts": counts}}).data.sample_repeat_counts
    assert loaded == counts


def test_zero_means_the_sample_stays_out_of_the_table() -> None:
    """``0`` 是**语义值**（该题不进题表），不是"未提供" ⇒ 必须原样保留，不得被归一掉。"""
    assert validate_sample_repeat_counts({"q0": 0}) == {"q0": 0}


# ── 负向：取值契约（报错必须说得清）────────────────────────────────────────


def test_negative_count_is_rejected() -> None:
    with pytest.raises(ValidationError, match="non-negative integer"):
        _load({"data": {"sample_repeat_counts": {"q0": -1}}})
    with pytest.raises(ValueError) as excinfo:
        validate_sample_repeat_counts({"q0": -1})
    message = str(excinfo.value)
    assert "sample_repeat_counts['q0']" in message
    assert "-1" in message


def test_non_integer_count_is_rejected() -> None:
    """小数／字符串／布尔都不是次数 —— 不做静默取整（``2.5`` 不能变成 ``2``）。"""
    for bad in (2.5, "2", True, None, [2]):
        with pytest.raises(ValueError):
            validate_sample_repeat_counts({"q0": bad})
        with pytest.raises(ValidationError):
            _load({"data": {"sample_repeat_counts": {"q0": bad}}})


def test_a_non_mapping_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected a mapping"):
        validate_sample_repeat_counts(["q0"])
    with pytest.raises(ValidationError):
        _load({"data": {"sample_repeat_counts": ["q0"]}})


def test_an_empty_or_non_string_key_is_rejected() -> None:
    for bad_key in ("", 7):
        with pytest.raises(ValueError):
            validate_sample_repeat_counts({bad_key: 1})


def test_a_typo_in_the_field_name_is_still_rejected() -> None:
    """§7.2：拼错的字段名不得静默忽略（``extra="forbid"``）。"""
    with pytest.raises(ValidationError, match="sample_repeat_count"):
        _load({"data": {"sample_repeat_count": {"q0": 2}}})


# ── 组合契约：旋钮两个后端都消费（都只在 RL 上），其余组合加载期即拒 ────────


@pytest.mark.parametrize("backend", ["native", "msswift"])
def test_both_backends_consume_the_knob(backend: str) -> None:
    """★ 2026-12-22 追加：在跑的 801 步臂是 ``backend: msswift`` ⇒ 它也必须放行。

    （改前 msswift 会被拒 —— 旋钮对实际在跑的臂零作用。）
    """
    cfg = _load(
        {"backend": backend, "train_method": "graspo", "data": {"sample_repeat_counts": {"q0": 2}}}
    )
    assert cfg.data.sample_repeat_counts == {"q0": 2}


@pytest.mark.parametrize(
    ("backend", "train_method"),
    [("native", "sft"), ("msswift", "sft"), ("msswift", "cpt"), ("msswift", "opd")],
)
def test_the_knob_is_rejected_for_non_rl_train_methods(backend: str, train_method: str) -> None:
    """SFT/CPT/OPD 的训练表本期不读本旋钮 ⇒ 放着会被静默忽略，必须拒。"""
    payload: dict = {
        "backend": backend,
        "train_method": train_method,
        "data": {"sample_repeat_counts": {"q0": 2}},
    }
    if train_method == "opd":
        payload["distill"] = {"teacher_model_path": "/models/Qwen3.8-27B"}
    with pytest.raises(ValidationError, match="only consumed by"):
        _load(payload)


def test_an_empty_knob_never_triggers_the_combination_rule() -> None:
    """★ 回归保护：不配置（或写 ``{}``）时，任何既有组合都**不受**新校验影响。"""
    validate_sample_repeat_counts_combination(
        repeat_counts={}, backend="msswift", train_method="cpt"
    )
    _load({"backend": "msswift", "train_method": "cpt", "pretrain": {}})


def test_rejection_message_points_at_the_way_out() -> None:
    """错误信息必须**可行动**（§2.3/§13.1）：说清为什么、怎么改。"""
    with pytest.raises(ValueError) as excinfo:
        validate_sample_repeat_counts_combination(
            repeat_counts={"q0": 2}, backend="msswift", train_method="sft"
        )
    message = str(excinfo.value)
    assert "data.sample_repeat_counts" in message
    assert "native" in message and "msswift" in message and "graspo" in message
