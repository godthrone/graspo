"""GRASPORippleLoss（PPO-clip）与共享 log-prob 实现的单元测试。"""

import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)

from torch.nn import functional  # noqa: E402

from graspo.ripple.loss import (  # noqa: E402
    GRASPORippleLoss,
    masked_mean,
    masked_token_log_probs_from_hidden,
)


def test_ppo_clip_loss_matches_original_formula():
    log_probs = torch.tensor([[0.0, 0.2, -0.1], [0.1, -0.3, 0.4]])
    old_log_probs = torch.tensor([[-0.1, 0.1, -0.1], [0.0, -0.1, 0.2]])
    advantages = torch.tensor([[1.0, 1.0, 1.0], [-0.5, -0.5, -0.5]])
    action_mask = torch.tensor([[True, True, False], [True, False, True]])

    ratio = (log_probs - old_log_probs).exp()
    surr1 = ratio * advantages
    surr2 = ratio.clamp(0.8, 1.2) * advantages
    expected = -torch.min(surr1, surr2)
    expected = ((expected * action_mask).sum(dim=-1) / action_mask.sum(dim=-1)).mean()

    actual = GRASPORippleLoss(policy_ratio_clip_eps=0.2)(
        log_probs, old_log_probs, advantages, action_mask
    )

    assert torch.allclose(actual, expected)


def _random_case(batch, seq, hidden_dim, vocab, seed=0):
    """构造随机 hidden/lm_head/labels，vocab 取跨 chunk 边界的值（如 70000 > 32768×2）。"""
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(batch, seq, hidden_dim, generator=gen)
    lm_head = torch.randn(vocab, hidden_dim, generator=gen) * 0.02
    labels = torch.randint(0, vocab, (batch, seq), generator=gen)
    labels[:, : seq // 2] = -100  # 一半位置 mask 掉，模拟 SFT 的 prompt 部分
    return hidden, lm_head, labels


def _full_log_probs_reference(hidden, lm_head, labels, ignore_index=-100):
    """完整 logits 的参考实现（对拍基准）：log_softmax 后 gather。"""
    logits = functional.linear(hidden.float(), lm_head.float())
    log_probs = (
        functional.log_softmax(logits, dim=-1)
        .gather(-1, labels.clamp(min=0).unsqueeze(-1))
        .squeeze(-1)
    )
    return log_probs.masked_fill(labels == ignore_index, 0.0)


def test_masked_token_log_probs_matches_full_logits():
    """对拍：分块实现与完整 logits 参考实现数值一致（v0.24.0 共享 loss 防回归测试）。"""
    hidden, lm_head, labels = _random_case(batch=2, seq=8, hidden_dim=32, vocab=70000)
    expected = _full_log_probs_reference(hidden, lm_head, labels)
    actual = masked_token_log_probs_from_hidden(hidden, lm_head, labels, ignore_index=-100)
    assert actual.shape == expected.shape == (2, 8)
    assert torch.allclose(actual, expected, atol=1e-4)


def test_masked_token_log_probs_without_ignore_matches_full():
    """RL 场景：token_ids 无 -100（全有效）时结果与完整 logits 一致。"""
    hidden, lm_head, labels = _random_case(batch=2, seq=8, hidden_dim=32, vocab=70000)
    valid_ids = labels.clamp(min=0)
    expected = (
        functional.log_softmax(functional.linear(hidden.float(), lm_head.float()), -1)
        .gather(-1, valid_ids.unsqueeze(-1))
        .squeeze(-1)
    )
    actual = masked_token_log_probs_from_hidden(hidden, lm_head, valid_ids, ignore_index=-100)
    assert torch.allclose(actual, expected, atol=1e-4)


def test_sft_loss_equals_cross_entropy_reference():
    """SFT loss（共享实现 + 全局均值）与 functional.cross_entropy(ignore_index) 参考语义一致。"""
    hidden, lm_head, labels = _random_case(batch=2, seq=8, hidden_dim=32, vocab=70000)
    shift_hidden = hidden[:, :-1]
    shift_labels = labels[:, 1:]

    log_probs = masked_token_log_probs_from_hidden(
        shift_hidden.float(), lm_head.float(), shift_labels, ignore_index=-100
    )
    mask = shift_labels != -100
    actual = -(log_probs * mask).sum() / mask.sum().clamp_min(1)

    logits = functional.linear(shift_hidden.float(), lm_head.float())
    expected = functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )
    assert torch.allclose(actual, expected, atol=1e-4)


def test_masked_mean_global():
    """masked_mean 基础行为。"""
    tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    mask = torch.tensor([[True, True, False], [False, True, True]])
    actual = masked_mean(tensor, mask, dim=-1)
    assert torch.allclose(actual, torch.tensor([1.5, 5.5]))


# ── ★ 缺陷 A（2026-11-24 裁定）：分母 = 真正进入训练的 token 数 ──────────────


def _loss_from_advantages(advantages: list[list[float]]) -> torch.Tensor:
    """单批的 loss 真值：``log_probs == old_log_probs`` ⇒ ratio ≡ 1 ⇒ 每个 token 的
    ``loss = -advantage``，于是 loss 只由"分子"和"分母"决定（便于逐项断言）。"""
    adv = torch.tensor(advantages, dtype=torch.float64)
    base = torch.zeros_like(adv, requires_grad=True)
    return GRASPORippleLoss(policy_ratio_clip_eps=0.2, diag_enabled=False)(
        base, base.detach(), adv, torch.ones_like(adv, dtype=torch.bool)
    )


def test_loss_denominator_counts_only_participating_tokens():
    """★ 同样 adv 内容、输出长度不同（多塞 adv=0 的 D/W）⇒ loss **相同**。

    负责人的判据：「平均分当然是进入训练的 token 数做分母啊，怎么能把没进入训练的放进来？」

    改前分母是"序列内有效 token 数"（``action_mask.sum()``）：2 个 +1 的 completion 得
    ``-2/2 = -1.0``，而同样 2 个 +1 后面跟 6 个 D（adv=0）的 completion 得 ``-2/8 = -0.25``
    ——**输出越长、单位惩罚越小**，"多输出废话"因此成了规避惩罚的手段（实测退化长输出的
    ``Σ|adv|/token`` 只有正常完成的 1/46）。改后两者都是 ``-1.0``。

    本测试在改前**红**（-1.0 vs -0.25），改后绿。
    """
    short = _loss_from_advantages([[1.0, 1.0]])
    padded = _loss_from_advantages([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    assert torch.allclose(short.detach(), torch.tensor(-1.0, dtype=torch.float64))
    assert torch.allclose(
        short, padded
    ), f"分母放进了 adv=0 的 token：{float(short)} vs {float(padded)}"


def test_loss_skips_completion_without_participating_tokens():
    """整条全是 D/W（adv≡0）⇒ **跳过该条**（不进批均值），不是拉低别人的均值。

    改前：``mean(-1.0, 0.0) = -0.5``（那条 0 优势的 completion 稀释了另一条）；
    改后：只对"有参与 token 的行"求均值 ⇒ ``-1.0``。本测试在改前**红**。
    """
    loss = _loss_from_advantages([[1.0, 1.0], [0.0, 0.0]])
    assert torch.allclose(loss.detach(), torch.tensor(-1.0, dtype=torch.float64))


def test_loss_is_zero_with_gradient_when_no_token_participates():
    """整批没有任何参与训练的 token ⇒ loss 恰为 0，且**保留计算图**（反传得到零梯度）。

    边界：不能除零，也不能因为"没有可反传的 loss"让训练循环炸。
    """
    adv = torch.zeros(2, 3, dtype=torch.float64)
    base = torch.zeros_like(adv, requires_grad=True)
    loss = GRASPORippleLoss(policy_ratio_clip_eps=0.2, diag_enabled=False)(
        base, base.detach(), adv, torch.ones_like(adv, dtype=torch.bool)
    )
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert base.grad is not None
    assert torch.allclose(base.grad, torch.zeros_like(adv))


def test_loss_denominator_ignores_action_masked_positions():
    """``action_mask=False`` 的位置即使 advantage≠0 也不进分母（生成区之外不参与训练）。"""
    adv = torch.tensor([[1.0, 1.0, 5.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False]])
    base = torch.zeros_like(adv, requires_grad=True)
    loss = GRASPORippleLoss(policy_ratio_clip_eps=0.2, diag_enabled=False)(
        base, base.detach(), adv, mask
    )
    assert torch.allclose(loss.detach(), torch.tensor(-1.0, dtype=torch.float64))
