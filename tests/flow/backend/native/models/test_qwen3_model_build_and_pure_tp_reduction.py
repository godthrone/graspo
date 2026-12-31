"""Qwen3 native 模型：**建得起来** + 归约**恒为纯 TP** + 不静默吃掉 SP 开关（CPU，零进程组）。

三条断言各钉住一个已确诊缺陷：

1. ``build_native_qwen_model(family="qwen3", …)`` 曾把 ``use_sp`` 转发给
   ``Qwen3DenseModel``，而它的构造器没有这个形参 ⇒ qwen3 native 模型**一律建不起来**
   （``TypeError: … got an unexpected keyword argument 'use_sp'``）。
   ``qwen3/model_adapter.py`` 走的正是这个共享入口。
2. Qwen3 模型侧**从不切序列**（没有 scatter / all_gather），注意力却曾硬编码
   ``self._use_sp = tp_size > 1`` ⇒ ``tp>1`` 时调 ``_reduce_scatter_sp``，把完整序列
   再切一刀，残差 ``(B,S,H) + (B,S/tp,H)`` 当场崩。现改为恒 ``_all_reduce_tp``。
3. 不转发 ``use_sp`` 之后，``use_sp=True`` 会**静默建出纯 TP 模型**（配置写了却被忽略
   = 假配置）。现改为当场 ``ValueError``：要么关掉开关，要么先补 qwen3 模型侧的 SP。

★ 第二条用**调用计数**（计数探针）断言，不用形状：没有进程组时两个原语都是恒等映射，
光看形状分辨不出走的是哪一条 —— 计数才分得开。
"""

from __future__ import annotations

import zlib
from types import SimpleNamespace

import pytest
import torch

from graspo.flow.backend.native.models.common import layers_qwen3
from graspo.flow.backend.native.models.common.model_builders import build_native_qwen_model
from graspo.flow.backend.native.models.qwen3.model import Qwen3DenseModel

_CFG = SimpleNamespace(
    family="qwen3",
    key_prefix="model",
    num_hidden_layers=1,
    hidden_size=8,
    vocab_size=32,
    intermediate_size=16,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=4,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
)

_Q_DIM = _CFG.num_attention_heads * _CFG.head_dim
_LAYER_SHAPES = {
    "input_layernorm.weight": (_CFG.hidden_size,),
    "post_attention_layernorm.weight": (_CFG.hidden_size,),
    "self_attn.q_proj.weight": (_Q_DIM, _CFG.hidden_size),
    "self_attn.k_proj.weight": (_CFG.num_key_value_heads * _CFG.head_dim, _CFG.hidden_size),
    "self_attn.v_proj.weight": (_CFG.num_key_value_heads * _CFG.head_dim, _CFG.hidden_size),
    "self_attn.o_proj.weight": (_CFG.hidden_size, _Q_DIM),
    "mlp.gate_proj.weight": (_CFG.intermediate_size, _CFG.hidden_size),
    "mlp.up_proj.weight": (_CFG.intermediate_size, _CFG.hidden_size),
    "mlp.down_proj.weight": (_CFG.hidden_size, _CFG.intermediate_size),
}
_MODEL_SHAPES = {
    "model.embed_tokens.weight": (_CFG.vocab_size, _CFG.hidden_size),
    "model.norm.weight": (_CFG.hidden_size,),
    "lm_head.weight": (_CFG.vocab_size, _CFG.hidden_size),
}


def _shape_for(name: str) -> tuple[int, ...]:
    if name in _MODEL_SHAPES:
        return _MODEL_SHAPES[name]
    suffix = name.split("layers.")[-1].split(".", 1)[1]
    if suffix not in _LAYER_SHAPES:
        raise KeyError(f"测试假 loader 不认识这个权重名: {name}")
    return _LAYER_SHAPES[suffix]


class _Loader:
    """形状感知的假 loader：按权重名定种子 ⇒ 同一次跑内权重稳定可复现。"""

    def get(self, name: str) -> torch.Tensor:
        gen = torch.Generator().manual_seed(zlib.crc32(name.encode("utf-8")) % (2**31))
        return torch.randn(*_shape_for(name), generator=gen) * 0.02

    def get_optional(self, name: str) -> torch.Tensor | None:
        return None


def _build(*, tp_size: int, use_sp: bool = False) -> Qwen3DenseModel:
    """走共享入口建模型（与 ``qwen3/model_adapter.py`` 同一条路）。"""
    model = build_native_qwen_model(
        hf_config=_CFG,
        loader=_Loader(),
        tp_rank=0,
        tp_size=tp_size,
        use_sp=use_sp,
        lora_r=0,
        lora_alpha=1,
        lora_dropout=0.0,
        lora_targets=set(),
        gradient_checkpointing=False,
        torch_dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert isinstance(model, Qwen3DenseModel)
    return model


def test_qwen3_model_builds_through_the_shared_builder() -> None:
    """① 建得起来，且能跑一次前向（曾是 ``unexpected keyword argument 'use_sp'``）。"""
    model = _build(tp_size=1)
    logits = model(torch.randint(0, _CFG.vocab_size, (1, 5)))
    assert logits.shape == (1, 5, _CFG.vocab_size)


def test_qwen3_attention_reduces_with_all_reduce_only(monkeypatch) -> None:
    """② ``tp>1`` 下注意力归约恒为 ``_all_reduce_tp``，``_reduce_scatter_sp`` 零次。"""
    calls = {"all_reduce": 0, "reduce_scatter": 0}
    real_all_reduce = layers_qwen3._all_reduce_tp
    real_reduce_scatter = layers_qwen3._reduce_scatter_sp

    def counting_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
        calls["all_reduce"] += 1
        return real_all_reduce(tensor)

    def counting_reduce_scatter(tensor: torch.Tensor) -> torch.Tensor:
        calls["reduce_scatter"] += 1
        return real_reduce_scatter(tensor)

    monkeypatch.setattr(layers_qwen3, "_all_reduce_tp", counting_all_reduce)
    monkeypatch.setattr(layers_qwen3, "_reduce_scatter_sp", counting_reduce_scatter)

    model = _build(tp_size=2)
    logits = model(torch.randint(0, _CFG.vocab_size, (1, 5)))

    assert logits.shape == (1, 5, _CFG.vocab_size), "序列必须仍是完整的 5 个位置"
    assert calls["reduce_scatter"] == 0, "Qwen3 不切序列 ⇒ 一次 reduce_scatter 都不许发"
    assert calls["all_reduce"] == 2, "1 层 × (注意力 + MLP) 各一次纯 TP 归约"


def test_qwen3_rejects_sequence_parallel_instead_of_ignoring_it() -> None:
    """③ ``use_sp=True`` 必须当场报错，不许静默建出纯 TP 模型。"""
    with pytest.raises(ValueError, match="qwen3 模型侧没有 sequence_parallel 实现"):
        _build(tp_size=2, use_sp=True)
