"""SP × ``use_cache`` 的**真进程组**判别测试（gloo 双 rank，零 GPU）。

缺陷（现场）：``sequence_parallel: true`` + ``tp_size >= 2`` 时，GRASPO rollout
（``use_cache=True``）前向崩溃，现场形状 ``2099 vs 1049``（= ``4198/2`` 与
``4198/2/2``）。根因是**判据按构造期而不是按调用**：

- decoder layer 的 ``forward`` 已经按调用选路（``use_cache=True`` ⇒ ``_forward_tp``），
- 但被调用的 mixer / MLP 构造期 ``_use_sp`` 仍为 True ⇒ 内部仍调
  ``_reduce_scatter_sp``，把**已经不再切分**的序列再切一刀，
- 残差 ``hidden_states + mixer_output`` 于是 ``(B,S,H) + (B,S/tp,H)`` ⇒ 崩。

本文件钉住修法「call-time 模式」：``use_cache=True``（rollout）整栈退回**纯 TP**，
``use_cache=False``（训练 / logprob）的 SP 分片语义**逐位不变**。

1. **layer 级（两种 mixer 都测）**：真 ``TensorParallelQwen35DecoderLayer`` 在
   gloo 双 rank、``use_sp=True`` 下跑 ``use_cache ∈ {True, False}``，断言
   ``layer_in.shape[1] == mixer_out.shape[1]``（残差相加成立）——
   ``use_cache=True`` 时三者都等于完整序列长，``use_cache=False`` 时都等于
   ``ceil(S/tp)``（SP 分片仍在）。
2. ★ **阳性对照（能失败）**：把调用期下传的 ``use_sp`` 丢掉（= 修复前口径），
   同一次前向**必须**因残差形状失配而失败 ⇒ 证明上一条不是恒真式。
3. **模型级**：真 ``Qwen35HybridTextModel.forward_stage`` 在 SP 下跑
   prefill（``use_cache=True``）+ 一步 decode，断言 logits 仍是完整序列、
   KV cache 长度 = 输入序列长；并与 ``use_cache=False``（SP 路径）的 logits
   对拍 ⇒ 两条路径**数值一致**（rollout 只是退回纯 TP，不改变结果）。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="SP × use_cache 判别测试需要 torch（CPU/gloo 即可）")

if not torch.distributed.is_gloo_available():  # pragma: no cover - 环境相关
    pytest.skip("torch.distributed gloo 不可用", allow_module_level=True)

_REPO = Path(__file__).resolve().parents[5]
_SRC = _REPO / "src"

#: 奇数序列长：SP 路径要补齐到 36 再切成 18，纯 TP 路径不补 ⇒ 两条路径的
#: 序列长判据不会偶然相等。
_SEQ = 35
_SP_SEQ = 18  # ceil(35 / 2)

_CHILD = textwrap.dedent(
    '''
    """gloo 双子进程子脚本：真 decoder layer / 真模型在 SP × use_cache 下的前向。"""

    import json
    import sys
    import zlib
    from pathlib import Path
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist

    SRC, MODE, LAYER_TYPE, VARIANT, OUT, RANK, WORLD, PORT = sys.argv[1:9]
    RANK = int(RANK)
    WORLD = int(WORLD)
    OUT = Path(OUT)
    SEQ = 35  # 与父测试的 _SEQ 同值（跨进程，常量无法共享）

    torch.set_num_threads(1)
    sys.path.insert(0, SRC)

    from graspo.flow.backend.native.models.common.layers import TensorParallelQwen35DecoderLayer
    from graspo.flow.backend.native.models.qwen35_36.model import Qwen35HybridTextModel
    from graspo.flow.backend.native.parallel.tensor_utils import _set_tensor_parallel_group

    dist.init_process_group(
        backend="gloo", init_method="tcp://127.0.0.1:" + PORT, rank=RANK, world_size=WORLD
    )
    _set_tensor_parallel_group(dist.group.WORLD, WORLD)

    CFG = SimpleNamespace(
        num_hidden_layers=2,
        layer_types=["full_attention", "linear_attention"],
        hidden_size=8,
        vocab_size=32,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        rms_norm_eps=1e-6,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": (),
        },
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        key_prefix="model.language_model",
        has_vision_config=False,
    )

    _KEY_DIM = CFG.linear_num_key_heads * CFG.linear_key_head_dim
    _VALUE_DIM = CFG.linear_num_value_heads * CFG.linear_value_head_dim
    _Q_DIM = CFG.num_attention_heads * CFG.head_dim * 2
    _KV_DIM = CFG.num_key_value_heads * CFG.head_dim
    _O_DIM = CFG.num_attention_heads * CFG.head_dim

    _LAYER_SHAPES = {
        "input_layernorm.weight": (CFG.hidden_size,),
        "post_attention_layernorm.weight": (CFG.hidden_size,),
        "self_attn.q_proj.weight": (_Q_DIM, CFG.hidden_size),
        "self_attn.k_proj.weight": (_KV_DIM, CFG.hidden_size),
        "self_attn.v_proj.weight": (_KV_DIM, CFG.hidden_size),
        "self_attn.q_norm.weight": (CFG.head_dim,),
        "self_attn.k_norm.weight": (CFG.head_dim,),
        "self_attn.o_proj.weight": (CFG.hidden_size, _O_DIM),
        "linear_attn.in_proj_qkv.weight": (2 * _KEY_DIM + _VALUE_DIM, CFG.hidden_size),
        "linear_attn.conv1d.weight": (
            2 * _KEY_DIM + _VALUE_DIM,
            1,
            CFG.linear_conv_kernel_dim,
        ),
        "linear_attn.in_proj_z.weight": (_VALUE_DIM, CFG.hidden_size),
        "linear_attn.in_proj_b.weight": (CFG.linear_num_value_heads, CFG.hidden_size),
        "linear_attn.in_proj_a.weight": (CFG.linear_num_value_heads, CFG.hidden_size),
        "linear_attn.dt_bias": (CFG.linear_num_value_heads,),
        "linear_attn.A_log": (CFG.linear_num_value_heads,),
        "linear_attn.norm.weight": (CFG.linear_value_head_dim,),
        "linear_attn.out_proj.weight": (CFG.hidden_size, _VALUE_DIM),
        "mlp.gate_proj.weight": (CFG.intermediate_size, CFG.hidden_size),
        "mlp.up_proj.weight": (CFG.intermediate_size, CFG.hidden_size),
        "mlp.down_proj.weight": (CFG.hidden_size, CFG.intermediate_size),
    }
    _MODEL_SHAPES = {
        "model.language_model.embed_tokens.weight": (CFG.vocab_size, CFG.hidden_size),
        "model.language_model.norm.weight": (CFG.hidden_size,),
        "lm_head.weight": (CFG.vocab_size, CFG.hidden_size),
    }

    def _shape_for(name):
        if name in _MODEL_SHAPES:
            return _MODEL_SHAPES[name]
        suffix = name.split("layers.")[-1].split(".", 1)[1]
        if suffix not in _LAYER_SHAPES:
            raise KeyError("测试假 loader 不认识这个权重名: " + name)
        return _LAYER_SHAPES[suffix]

    class _Loader:
        """形状感知的假 loader：两个 rank 用同一份种子 ⇒ 拿到同一份全量权重。"""

        def get(self, name):
            gen = torch.Generator().manual_seed(zlib.crc32(name.encode("utf-8")) % (2**31))
            return torch.randn(*_shape_for(name), generator=gen) * 0.02

        def get_optional(self, name):
            return None

    def _drop_call_time_use_sp(module):
        """阳性对照：丢掉调用期下传的 use_sp ⇒ 回到构造期口径（= 修复前行为）。"""
        original = module.forward

        def forward(*args, **kwargs):
            kwargs.pop("use_sp", None)
            return original(*args, **kwargs)

        module.forward = forward

    def _run_layer(rows):
        layer = TensorParallelQwen35DecoderLayer(
            layer_idx=0,
            layer_type=LAYER_TYPE,
            key_prefix=CFG.key_prefix,
            hf_config=CFG,
            loader=_Loader(),
            tp_rank=RANK,
            tp_size=WORLD,
            use_sp=True,
            lora_r=0,
            lora_alpha=1,
            lora_dropout=0.0,
            lora_targets=set(),
            torch_dtype=torch.float32,
            device=torch.device("cpu"),
        )
        if VARIANT == "reverted":
            _drop_call_time_use_sp(layer.token_mixer)
            _drop_call_time_use_sp(layer.mlp)
        gen = torch.Generator().manual_seed(1234)
        # 补齐到 36 的完整序列：SP 路径下每 rank 收 18 个 token（= 模型侧
        # _forward_hidden 的 scatter 结果），纯 TP 路径收未经补齐的 35 个。
        padded = torch.randn(1, 36, CFG.hidden_size, generator=gen)
        chunk = 36 // WORLD
        scenarios = {
            True: (padded[:, :SEQ, :], SEQ),
            False: (padded[:, RANK * chunk : (RANK + 1) * chunk, :], 36),
        }
        for use_cache in (True, False):
            hidden, position_len = scenarios[use_cache]
            position_ids = torch.arange(position_len).unsqueeze(0)
            attention_mask = torch.ones(1, position_len, dtype=torch.bool)
            seen = {}
            handle = layer.token_mixer.register_forward_hook(
                lambda module, inputs, output: seen.update(mixer=output)
            )
            try:
                result = layer(hidden, position_ids, attention_mask, use_cache=use_cache)
            finally:
                handle.remove()
            mixer_output = seen["mixer"]
            if isinstance(mixer_output, tuple):
                mixer_output = mixer_output[0]
            layer_output = result[0] if use_cache else result
            rows.append(
                {
                    "scenario": "layer_" + LAYER_TYPE,
                    "rank": RANK,
                    "use_cache": bool(use_cache),
                    "layer_in_seq": int(hidden.shape[1]),
                    "mixer_out_seq": int(mixer_output.shape[1]),
                    "layer_out_seq": int(layer_output.shape[1]),
                }
            )

    def _run_model(rows):
        model = Qwen35HybridTextModel(
            hf_config=CFG,
            loader=_Loader(),
            tp_rank=RANK,
            tp_size=WORLD,
            use_sp=True,
            placement=None,
            lora_r=0,
            lora_alpha=1,
            lora_dropout=0.0,
            lora_targets=set(),
            gradient_checkpointing=False,
            torch_dtype=torch.float32,
            device=torch.device("cpu"),
        )
        gen = torch.Generator().manual_seed(7)
        input_ids = torch.randint(0, CFG.vocab_size, (1, SEQ), generator=gen)
        attention_mask = torch.ones(1, SEQ, dtype=torch.bool)
        rollout_logits, past = model.forward_stage(
            None, input_ids, attention_mask, use_cache=True, apply_lm_head=True
        )
        next_ids = torch.randint(0, CFG.vocab_size, (1, 1), generator=gen)
        extended_mask = torch.cat([attention_mask, torch.ones(1, 1, dtype=torch.bool)], dim=1)
        decode_logits, _ = model.forward_stage(
            None,
            next_ids,
            extended_mask,
            past_key_values=past,
            use_cache=True,
            apply_lm_head=True,
        )
        sp_logits = model.forward_stage(None, input_ids, attention_mask, apply_lm_head=True)
        rows.append(
            {
                "scenario": "model_rollout",
                "rank": RANK,
                "prefill_seq": int(rollout_logits.shape[1]),
                "decode_seq": int(decode_logits.shape[1]),
                "past_len": int(past[0][0].shape[2]),
                "sp_matches_tp": bool(
                    torch.allclose(sp_logits, rollout_logits, atol=1e-5, rtol=0.0)
                ),
                "max_abs_diff": float((sp_logits - rollout_logits).abs().max()),
            }
        )

    rows = []
    if MODE == "layer":
        _run_layer(rows)
    else:
        _run_model(rows)
    with OUT.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\\n")
    dist.barrier()
    dist.destroy_process_group()
    '''
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _launch(
    tmp_path: Path,
    *,
    mode: str,
    layer_type: str = "full_attention",
    variant: str = "production",
) -> list[dict]:
    """起两个 gloo 子进程跑同一个场景；失败时把两侧 stderr 一起抛出来。"""
    child = tmp_path / "gloo_child_sp_rollout.py"
    child.write_text(_CHILD, encoding="utf-8")
    out = tmp_path / f"sp_{mode}_{layer_type}_{variant}.jsonl"
    port = str(_free_port())
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SRC)
    env["OMP_NUM_THREADS"] = "1"
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                str(child),
                str(_SRC),
                mode,
                layer_type,
                variant,
                str(out),
                str(rank),
                "2",
                port,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for rank in range(2)
    ]
    errs: list[str] = []
    for proc in procs:
        _, stderr = proc.communicate(timeout=300)
        errs.append(stderr)
    if any(proc.returncode != 0 for proc in procs):
        detail = "\n".join(
            f"----- rank{index} (rc={proc.returncode}) -----\n{errs[index]}"
            for index, proc in enumerate(procs)
        )
        raise AssertionError(detail)
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def _launch_expecting_failure(tmp_path: Path, *, mode: str, layer_type: str) -> str:
    """阳性对照专用：断言子进程**真的失败**，返回两侧 stderr 合并文本。"""
    child = tmp_path / "gloo_child_sp_rollout.py"
    child.write_text(_CHILD, encoding="utf-8")
    out = tmp_path / f"sp_{mode}_{layer_type}_reverted.jsonl"
    port = str(_free_port())
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SRC)
    env["OMP_NUM_THREADS"] = "1"
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                str(child),
                str(_SRC),
                mode,
                layer_type,
                "reverted",
                str(out),
                str(rank),
                "2",
                port,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for rank in range(2)
    ]
    errs: list[str] = []
    for proc in procs:
        _, stderr = proc.communicate(timeout=300)
        errs.append(stderr)
    assert any(proc.returncode != 0 for proc in procs), (
        "阳性对照必须失败（丢掉调用期 use_sp ⇒ 残差形状失配），但它跑通了：\n" + "\n".join(errs)
    )
    return "\n".join(errs)


# ══════════════════════════════════════════════════════════════════════════════
# 1. layer 级：rollout 整栈纯 TP，训练路径 SP 分片不变
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("layer_type", ["full_attention", "linear_attention"])
def test_sp_rollout_layer_keeps_full_sequence_for_both_mixers(
    tmp_path: Path, layer_type: str
) -> None:
    """★ 缺陷现场：``use_cache=True`` 下 ``layer_in`` 与 ``mixer_out`` 必须同长。"""
    rows = _launch(tmp_path, mode="layer", layer_type=layer_type)
    assert len(rows) == 4, f"2 rank × 2 use_cache = 4 行，实得 {len(rows)}"
    for row in rows:
        if row["use_cache"]:
            assert row["layer_in_seq"] == _SEQ
            assert row["mixer_out_seq"] == _SEQ, (
                f"rank{row['rank']} {layer_type} rollout：mixer 输出被切成了 "
                f"{row['mixer_out_seq']}（应保持完整序列 {_SEQ}）"
            )
            assert row["layer_out_seq"] == _SEQ
        else:
            assert row["layer_in_seq"] == _SP_SEQ, "SP 路径的输入本来就是分片后的 18"
            assert row["mixer_out_seq"] == _SP_SEQ, (
                f"rank{row['rank']} {layer_type} 训练路径：SP 分片必须仍是 "
                f"{_SP_SEQ}，实得 {row['mixer_out_seq']}"
            )
            assert row["layer_out_seq"] == _SP_SEQ
        assert row["layer_in_seq"] == row["mixer_out_seq"], "残差相加要求两者同长"


def test_sp_rollout_layer_positive_control_fails_without_call_time_flag(
    tmp_path: Path,
) -> None:
    """★ 阳性对照：把调用期 ``use_sp`` 丢掉（修复前口径）⇒ 残差相加必须崩。"""
    stderr = _launch_expecting_failure(tmp_path, mode="layer", layer_type="full_attention")
    assert "size" in stderr.lower() or "shape" in stderr.lower(), (
        "阳性对照失败的原因应是张量形状失配：\n" + stderr
    )


# ══════════════════════════════════════════════════════════════════════════════
# 2. 模型级：SP 下 prefill + decode 跑通，且与 SP 训练路径数值一致
# ══════════════════════════════════════════════════════════════════════════════


def test_sp_model_rollout_prefill_and_decode_under_sp(tmp_path: Path) -> None:
    """★ 现场路径：SP 档位上 ``use_cache=True`` 的 prefill + 一步 decode。"""
    rows = _launch(tmp_path, mode="model")
    assert len(rows) == 2
    for row in rows:
        assert row["prefill_seq"] == _SEQ, "rollout prefill 的 logits 必须是完整序列"
        assert row["past_len"] == _SEQ, "KV cache 必须按完整序列长度记录"
        assert row["decode_seq"] == 1, "一步 decode 只出一个位置的 logits"
        assert row["sp_matches_tp"], (
            f"rank{row['rank']}：rollout（纯 TP）与 SP 训练路径的 logits 必须一致，"
            f"最大差 {row['max_abs_diff']}"
        )
