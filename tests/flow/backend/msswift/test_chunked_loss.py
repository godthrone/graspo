"""分块 CE 的**数值等价**证据 + 落点事实（对拍上游 ``ForCausalLMLoss``，CPU 即可）。

本文件回答五件事：

1. **等价**：同一份输入，分块实现与上游 ``ForCausalLMLoss`` 的 loss 与梯度一致
   （含 ``num_items_in_batch`` / 外部 ``shift_labels`` / ``ignore_index`` 三种形态）。
2. **每行自己的损失不被分块改变**：逐行算的 CE 与上游逐位相同 —— 分块只改**归约顺序**。
3. **真的分块了**：每块喂给 ``F.cross_entropy`` 的元素数 ≤ 预算（不靠"我觉得分了"）。
4. **落点**：``LOSS_MAPPING`` 里所有 ``ForCausalLMLoss`` 表项在作用域内被换、退出还原，
   别的表项不动；上游符号不在时 fail-closed（⛔ 不许"看起来装了"）。
5. **接线**：CPT 通道在 ``pretrain_main`` 期间确实装上了补丁（替身拦截 ms-swift 入口）。

上游是**真的** transformers（本地与 33 同为 5.12.1）；没装 transformers 时本文件整体跳过。
"""

import json
import sys
import types
from pathlib import Path

import pytest

from graspo.flow.backend.msswift import _chunked_loss as ch

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers.loss import loss_utils as lu  # noqa: E402


def _inputs(batch: int = 3, seq: int = 11, vocab: int = 97, seed: int = 0):
    """bf16 logits + 带 -100 的标签；**首列也有真标签**（CPT 的口径：每个位置都计损）。"""
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(batch, seq, vocab, generator=generator).to(torch.bfloat16)
    labels = torch.randint(1, vocab, (batch, seq), generator=generator)
    labels[:, :4] = -100
    return logits, labels


def _row_losses(shift_labels, logits, vocab_size, ignore_index=-100):
    """逐行损失（float32，与两条实现的口径相同）。"""
    flat_logits = logits.float().view(-1, vocab_size)
    flat_labels = shift_labels.view(-1)
    return torch.nn.functional.cross_entropy(
        flat_logits, flat_labels, ignore_index=ignore_index, reduction="none"
    )


def _shift(labels, ignore_index=-100):
    padded = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)
    return padded[..., 1:].contiguous()


@pytest.mark.parametrize("chunk_rows", [1, 3, None])
def test_loss_matches_upstream(chunk_rows):
    logits, labels = _inputs()
    vocab = logits.shape[-1]

    expected = lu.ForCausalLMLoss(logits=logits, labels=labels, vocab_size=vocab)
    got = ch.chunked_for_causal_lm_loss(
        logits=logits, labels=labels, vocab_size=vocab, chunk_rows=chunk_rows
    )

    assert got.dtype == expected.dtype == torch.float32
    assert got.item() == pytest.approx(expected.item(), rel=1e-6, abs=1e-7)


def test_num_items_in_batch_matches_upstream():
    logits, labels = _inputs(seed=1)
    vocab = logits.shape[-1]
    n_items = (labels[:, 1:] != -100).sum()

    expected = lu.ForCausalLMLoss(
        logits=logits, labels=labels, vocab_size=vocab, num_items_in_batch=n_items
    )
    for chunk_rows in (1, 4, None):
        got = ch.chunked_for_causal_lm_loss(
            logits=logits,
            labels=labels,
            vocab_size=vocab,
            num_items_in_batch=n_items,
            chunk_rows=chunk_rows,
        )
        assert got.item() == pytest.approx(expected.item(), rel=1e-6, abs=1e-7)

    # 上游允许 int（注释里点名的情形）：按它归一，不按有效 token 数。
    as_int = int(n_items)
    expected_int = lu.ForCausalLMLoss(
        logits=logits, labels=labels, vocab_size=vocab, num_items_in_batch=as_int
    )
    got_int = ch.chunked_for_causal_lm_loss(
        logits=logits, labels=labels, vocab_size=vocab, num_items_in_batch=as_int
    )
    assert got_int.item() == pytest.approx(expected_int.item(), rel=1e-6, abs=1e-7)


def test_external_shift_labels_matches_upstream():
    logits, labels = _inputs(seed=2)
    vocab = logits.shape[-1]
    shift_labels = _shift(labels)

    expected = lu.ForCausalLMLoss(
        logits=logits, labels=labels, vocab_size=vocab, shift_labels=shift_labels
    )
    got = ch.chunked_for_causal_lm_loss(
        logits=logits,
        labels=labels,
        vocab_size=vocab,
        shift_labels=shift_labels,
        chunk_rows=5,
    )
    assert got.item() == pytest.approx(expected.item(), rel=1e-6, abs=1e-7)


def test_custom_ignore_index_matches_upstream():
    logits, labels = _inputs(seed=3)
    vocab = logits.shape[-1]
    labels = torch.where(labels == -100, torch.tensor(-7), labels)
    labels[:, :2] = -7

    expected = lu.ForCausalLMLoss(logits=logits, labels=labels, vocab_size=vocab, ignore_index=-7)
    got = ch.chunked_for_causal_lm_loss(
        logits=logits, labels=labels, vocab_size=vocab, ignore_index=-7, chunk_rows=2
    )
    assert got.item() == pytest.approx(expected.item(), rel=1e-6, abs=1e-7)


def test_reduction_order_is_the_only_difference():
    """两条实现都等于「逐行 CE 在有效行上的均值」⇒ 分块没改任何一行的取值。"""
    logits, labels = _inputs(seed=4)
    vocab = logits.shape[-1]
    shift_labels = _shift(labels)

    flat_logits = logits.float().view(-1, vocab)
    flat_labels = shift_labels.view(-1)
    per_row = _row_losses(shift_labels, logits, vocab)
    mean_over_valid = per_row[flat_labels != -100].mean()

    # 逐行取值本身不受分块影响：整块算 vs 逐行算**逐位相同**。
    one_row_at_a_time = torch.cat(
        [
            torch.nn.functional.cross_entropy(
                flat_logits[i : i + 1], flat_labels[i : i + 1], ignore_index=-100, reduction="none"
            )
            for i in range(flat_labels.numel())
        ]
    )
    assert torch.equal(per_row, one_row_at_a_time)

    expected = lu.ForCausalLMLoss(logits=logits, labels=labels, vocab_size=vocab)
    got = ch.chunked_for_causal_lm_loss(
        logits=logits, labels=labels, vocab_size=vocab, chunk_rows=4
    )
    assert expected.item() == pytest.approx(mean_over_valid.item(), rel=1e-6)
    assert got.item() == pytest.approx(mean_over_valid.item(), rel=1e-6)


def test_blocks_are_wrapped_in_checkpoint_so_float32_is_not_kept(monkeypatch):
    """反向不保留每块的 float32 log_softmax —— 否则所有块加起来仍是 31 GiB，分块白做。"""
    calls: list[object] = []
    original = torch.utils.checkpoint.checkpoint

    def recording(function, *args, **kwargs):
        calls.append(kwargs.get("use_reentrant", True))
        return original(function, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", recording)

    logits, labels = _inputs(batch=2, seq=8, vocab=64, seed=7)
    vocab = logits.shape[-1]
    trainable = logits.clone().requires_grad_(True)

    ch.chunked_for_causal_lm_loss(logits=trainable, labels=labels, vocab_size=vocab, chunk_rows=5)
    assert len(calls) == 4, "16 rows / 5 per chunk ⇒ 4 blocks"
    assert all(flag is False for flag in calls), "must use non-reentrant checkpoint"

    calls.clear()
    with torch.no_grad():
        ch.chunked_for_causal_lm_loss(
            logits=trainable, labels=labels, vocab_size=vocab, chunk_rows=5
        )
    assert calls == [], "no_grad must not pay for recomputation"


def test_gradients_match_upstream():
    logits, labels = _inputs(seed=5)
    vocab = logits.shape[-1]

    want = logits.clone().requires_grad_(True)
    expected = lu.ForCausalLMLoss(logits=want, labels=labels, vocab_size=vocab)
    expected.backward()

    got_logits = logits.clone().requires_grad_(True)
    got = ch.chunked_for_causal_lm_loss(
        logits=got_logits, labels=labels, vocab_size=vocab, chunk_rows=2
    )
    got.backward()

    assert got.item() == pytest.approx(expected.item(), rel=1e-6, abs=1e-7)
    assert got_logits.grad is not None
    torch.testing.assert_close(got_logits.grad, want.grad, rtol=1e-5, atol=1e-7)
    # 不计损的行（移位后目标仍是 ignore_index）梯度必须**恰好为零**。
    keep_rows = (_shift(labels).view(-1) != -100).to(got_logits.grad.device)
    dropped = got_logits.grad.view(-1, vocab)[~keep_rows]
    assert dropped.numel() > 0, "the fixture must contain ignored positions"
    assert torch.equal(dropped, torch.zeros_like(dropped))


def test_chunks_really_bounded(monkeypatch):
    """每块的实际元素数 ≤ 预算；分块确实发生了（否则省显存是空话）。"""
    logits, labels = _inputs(batch=4, seq=9, vocab=113, seed=6)
    vocab = logits.shape[-1]
    budget = 113 * 4 * 3  # 3 行一块
    seen: list[int] = []
    original = torch.nn.functional.cross_entropy

    def recording(inputs, targets, **kwargs):
        seen.append(int(inputs.numel()))
        return original(inputs, targets, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "cross_entropy", recording)

    ch.chunked_for_causal_lm_loss(
        logits=logits,
        labels=labels,
        vocab_size=vocab,
        chunk_rows=ch.rows_per_chunk(vocab, budget),
    )

    assert len(seen) == 12, f"36 rows / 3 per chunk ⇒ 12 chunks, got {len(seen)}"
    assert max(seen) <= 3 * vocab, f"a chunk materialised {max(seen)} elements"
    # 不分块的参照：一次就是 36 × vocab 个 float32，是预算的 12 倍。
    assert max(seen) * 12 >= 4 * 9 * vocab


def test_default_budget_scales_with_vocab():
    assert ch.rows_per_chunk(248320) == max(1, ch.CHUNK_BYTES_BUDGET // (248320 * 4))
    assert ch.rows_per_chunk(1000) > ch.rows_per_chunk(248320)
    with pytest.raises(ValueError):
        ch.rows_per_chunk(1 << 30, budget_bytes=1024)


def test_patch_replaces_every_alias_and_restores():
    upstream = lu.LOSS_MAPPING["ForCausalLM"]
    aliases = {k for k, v in lu.LOSS_MAPPING.items() if v is upstream}
    untouched = {k: v for k, v in lu.LOSS_MAPPING.items() if k not in aliases}

    with ch.chunked_causal_lm_loss():
        assert all(lu.LOSS_MAPPING[k] is ch.chunked_for_causal_lm_loss for k in aliases)
        for key, value in untouched.items():
            assert lu.LOSS_MAPPING[key] is value, f"{key} must not be touched"
        assert "ForCausalLM" in aliases

    assert all(lu.LOSS_MAPPING[k] is upstream for k in aliases), "context must restore"


def test_patch_restores_on_exception():
    upstream = lu.LOSS_MAPPING["ForCausalLM"]
    with pytest.raises(RuntimeError):
        with ch.chunked_causal_lm_loss():
            raise RuntimeError("boom")
    assert lu.LOSS_MAPPING["ForCausalLM"] is upstream


def test_patch_fails_closed_when_upstream_symbol_is_gone(monkeypatch):
    monkeypatch.setitem(lu.LOSS_MAPPING, "ForCausalLM", lambda **kwargs: None)
    with pytest.raises(RuntimeError, match="ForCausalLMLoss"):
        with ch.chunked_causal_lm_loss():
            pass  # pragma: no cover - 装不上就进不来
    assert lu.LOSS_MAPPING["ForCausalLM"] is not ch.chunked_for_causal_lm_loss


# ══════════════════════════════════════════════════════════════════════════════════════
# 接线：CPT 通道在 ms-swift 的预训练入口**期间**确实装上了补丁
# ══════════════════════════════════════════════════════════════════════════════════════

_ARD_SAMPLE = {
    "id": "sample-1",
    "source": "unit-test",
    "data_source": "ard_text",
    "schema_version": "3.0.0",
    "messages": [{"role": "user", "content": "列出 2 的平方"}],
    "targets": [{"id": None, "output": {"content": '{"answer": "4"}', "reasoning": None}}],
}


def _cpt_config(tmp_path: Path):
    from graspo.core.schema import GraspoConfig

    sample_path = tmp_path / "ard.jsonl"
    sample_path.write_text(json.dumps(_ARD_SAMPLE, ensure_ascii=False) + "\n", encoding="utf-8")
    return GraspoConfig.model_validate(
        {
            "train_method": "cpt",
            "backend": "msswift",
            "model": {"model_path": "models/Qwen3.5-9B"},
            "data": {"train_path": str(sample_path)},
            "training": {
                "output_dir": str(tmp_path / "out"),
                "run_name": "unit",
                "overwrite_output_dir": True,
            },
            "msswift": {"sequence_parallel_size": 1},
        }
    )


@pytest.fixture()
def stub_pretrain(monkeypatch):
    """替身拦截 ``swift.pipelines.pretrain_main``，并把当时的 LOSS_MAPPING 表项记下来。"""
    seen: dict[str, object] = {}

    def _pretrain_main(argv):
        seen.setdefault("argv", list(argv))
        seen["loss_function"] = lu.LOSS_MAPPING["ForCausalLM"]

    pipelines_module = types.ModuleType("swift.pipelines")
    pipelines_module.pretrain_main = _pretrain_main
    monkeypatch.setitem(sys.modules, "swift", types.ModuleType("swift"))
    monkeypatch.setitem(sys.modules, "swift.pipelines", pipelines_module)
    return seen


def test_cpt_trainer_installs_chunked_loss_around_pretrain(tmp_path, stub_pretrain):
    from graspo.flow.backend.msswift.cpt_trainer import create_msswift_cpt_trainer

    upstream = lu.LOSS_MAPPING["ForCausalLM"]
    trainer = create_msswift_cpt_trainer(_cpt_config(tmp_path), None)

    trainer.train(smoke=True)

    assert stub_pretrain["loss_function"] is ch.chunked_for_causal_lm_loss, (
        "CPT 通道必须在 pretrain_main 期间把因果 LM loss 换成分块实现"
    )
    assert lu.LOSS_MAPPING["ForCausalLM"] is upstream, "跑完必须还原"
    argv = stub_pretrain["argv"]
    assert "--max_steps" in argv and argv[argv.index("--max_steps") + 1] == "1"
