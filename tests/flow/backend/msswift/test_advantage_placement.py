"""±1 的**落点**：文本 token 下标 → 批的 ``completion_mask`` 列（2026-12-23 WP-X）。

真机现场（N2c）：``completion_text`` 含 Qwen3 的 non-thinking 前缀 4 个 token，而批的
``completion_mask`` 不含它们（注入前缀时 ``loss_mask=0`` ⇒ ``labels=-100``）⇒
「文本第 i 个 token 的 ±1」被写到「mask 第 i 个 True 列」= **晚 4 个正文 token**。
800 条真 rollout 实测：非零 a_t 2161 个、**100% 落错**（54% 落到结构 token、46% 落到截断
token、原位 0），而结构 token 上 π≈1 ⇒ ∇log π≈0 ⇒ 有效信号 ≈0。

本文件钉住三件事：
1. ±1 必须落在**标注指向的那个 token** 上（按 token id 对齐，⛔ 不写死位移）—— 修前必红；
2. 前缀长度换一个（0/1/4/7）照样对得上 ⇒ 不是特判「减 4」；
3. 文本与批**一个 token 都对不上**时显式失败（⛔ 不按长度硬塞、不静默）。
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from graspo.flow.adapter.contract import AlignmentError  # noqa: E402
from graspo.flow.backend.msswift import trainer as trainer_module  # noqa: E402


class _FakeTokenizer:
    """每字符一个 token 的假分词器（与既有 wiring 测试同一模式）。"""

    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(char) % 1000 for char in text]

    def __call__(self, text: str, return_offsets_mapping: bool = False, **kwargs):
        ids = self.encode(text)
        offsets = [(index, index + 1) for index in range(len(text))]

        class _Encoding:
            input_ids = ids
            offset_mapping = offsets

            @staticmethod
            def get(key, default=None):
                return getattr(_Encoding, key, default)

        return _Encoding()


#: 正文（工具调用那一段）—— 真机上它就是批的 completion_mask 覆盖的部分
BODY = "<tool_call>\n<function=rotate_arm>\n<parameter=action_type>\n逆时针旋转\n</parameter>"
#: 落在正文里、且「晚 4 位」后仍在掩码范围内的一个字符位置（用来放那一个非零 a_t）
HIT = BODY.index("rotate")


def _text(prefix_length: int) -> str:
    """文本 = 前缀（不进 mask 的那些 token）+ 正文。"""
    return "\n" * prefix_length + BODY


def _sample(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        request_id="r1",
        prompt_id="p1",
        is_truncated=False,
        messages=[{"role": "assistant", "content": text}],
    )


def _stub(per_token: list[float] | None) -> SimpleNamespace:
    from graspo.flow.backend.msswift import trainer as trainer_module

    stub = SimpleNamespace(
        _graspo_token_advantages={"r1": per_token} if per_token is not None else {},
        _graspo_skipped_keys=set(),
        _graspo_advantages_injected=False,
        _graspo_advantage_state="",
        _graspo_injection_failures=0,
        _graspo_completion_text={},
        _metrics={"train": defaultdict(list), "eval": defaultdict(list)},
        model=SimpleNamespace(training=True),
        _resolve_tokenizer=lambda: _FakeTokenizer(),
        split_by_mini_batches=lambda samples: [samples],
        _warn_injection=lambda reason: trainer_module.GraspoMsSwiftGRPOTrainer._warn_injection(
            stub, reason
        ),
        _completion_text=lambda sample: sample.messages[-1]["content"],
        _graspo_text_to_columns=lambda chunk, keys, encoded, mask: (
            trainer_module.GraspoMsSwiftGRPOTrainer._graspo_text_to_columns(
                stub, chunk, keys, encoded, mask
            )
        ),
        _record_alignment_metrics=lambda mappings: (
            trainer_module.GraspoMsSwiftGRPOTrainer._record_alignment_metrics(stub, mappings)
        ),
    )
    return stub


def _encoded(prefix_length: int, body_ids: list[int]) -> dict[str, object]:
    """批：``completion_mask`` 只盖正文（前缀那几列是 −100），``input_ids`` 末尾 = 正文 id。"""
    window = len(body_ids)
    input_ids = torch.zeros(1, prefix_length + window, dtype=torch.long)
    input_ids[0, prefix_length:] = torch.tensor(body_ids, dtype=torch.long)
    batch = SimpleNamespace(
        completion_mask=torch.ones(1, window),
        advantages=torch.ones(1, window),  # 父类标量优势（应当被整片覆盖）
        old_per_token_logps=torch.zeros(1, window),
        logits_to_keep=window,
    )
    return {"grpo_batch": batch, "model_inputs": {"input_ids": input_ids}}


@pytest.mark.parametrize("prefix_length", [0, 1, 4, 7])
def test_the_advantage_lands_on_the_token_the_annotation_means(prefix_length: int) -> None:
    """★ 修前必红：±1 必须落在批里**与文本同一个 token** 的那一列上。

    构造：文本 = 前缀（``prefix_length`` 个 token）+ 正文；批的 mask 只盖正文。
    修前实现把「文本下标」当「mask 列号」用 ⇒ ±1 落点整体晚 ``prefix_length`` 位。
    参数化 0/1/4/7 ⇒ 证明不是特判「减 4」。
    """
    text = _text(prefix_length)
    body_ids = [ord(char) % 1000 for char in BODY]
    per_token = [0.0] * prefix_length + [0.0] * len(BODY)
    per_token[prefix_length + HIT] = 1.0

    stub = _stub(per_token)
    encoded = _encoded(prefix_length, body_ids)
    trainer_module.GraspoMsSwiftGRPOTrainer._overwrite_advantages(stub, [_sample(text)], [encoded])
    advantages = encoded["grpo_batch"].advantages
    landed = advantages[0].nonzero(as_tuple=True)[0].tolist()
    assert landed == [HIT], (
        f"±1 必须落在标注指向的那个 token（正文第 {HIT} 位），实测落在列 {landed}"
        "（整体晚 prefix 位 = 2026-12-23 那个 bug）"
    )
    assert float(advantages[0, HIT]) == pytest.approx(1.0)
    # 落一个**覆盖量**（对上几个 token）。⚠ 它不是「落点修好了没有」的判据：映射的形状
    # （``{prefix+j → j}`` = 文本比批多 prefix 个 token）修前修后一样，拿它当验收会误判。
    assert stub._metrics["train"]["graspo/advantage_alignment_matched_tokens"] == [float(len(BODY))]
    assert not [key for key in stub._metrics["train"] if "alignment_lead" in key], (
        "「下标−列」这类量**不再落账**：零区分度，会让人读出「修后还是 4 ⇒ 没修对」"
    )


def test_a_row_whose_tokens_never_match_the_mask_fails_loudly() -> None:
    """文本与批一个 token 都对不上 ⇒ 显式失败（⛔ 不按长度硬塞、不静默留 0）。"""
    stub = _stub([1.0] * 8)
    body_ids = [900 + index for index in range(8)]  # 与文本的 id 完全不同源
    encoded = _encoded(0, body_ids)
    with pytest.raises(AlignmentError, match="一个 token 都对不上"):
        trainer_module.GraspoMsSwiftGRPOTrainer._overwrite_advantages(
            stub, [_sample(BODY)], [encoded]
        )


def test_a_missing_input_ids_fails_loudly() -> None:
    """没有 ``model_inputs.input_ids`` ⇒ 落点无法确定 ⇒ 显式失败（⛔ 回退到老映射）。"""
    stub = _stub([1.0] * 4)
    encoded = _encoded(0, [ord(char) % 1000 for char in BODY])
    encoded.pop("model_inputs")
    with pytest.raises(AlignmentError, match="input_ids"):
        trainer_module.GraspoMsSwiftGRPOTrainer._overwrite_advantages(
            stub, [_sample(BODY)], [encoded]
        )
