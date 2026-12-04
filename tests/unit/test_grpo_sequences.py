"""Per-sequence GRPO contracts for arbitrarily sized replay microbatches."""

import math

import pytest
import torch

from fluxrl.training import grpo


@pytest.mark.parametrize("advantage", [2.3, -0.7])
def test_single_sequence_uses_supplied_advantage_and_matches_scalar_kl_gradient(advantage):
    current = torch.tensor([[-0.9, -1.4]], dtype=torch.float64, requires_grad=True)
    behavior = torch.tensor([[-1.0, -1.0]], dtype=torch.float64, requires_grad=True)
    reference = torch.tensor([[-1.2, -1.1]], dtype=torch.float64, requires_grad=True)
    advantages = torch.tensor([advantage], dtype=torch.float64, requires_grad=True)
    mask = torch.ones_like(current, dtype=torch.bool)
    actual = grpo.grpo_sequence_losses(
        current, behavior, advantages, mask, reference_logprobs=reference, beta=0.07
    )

    def scalar(values):
        losses = []
        for value, old, ref in zip(values, [-1.0, -1.0], [-1.2, -1.1], strict=True):
            ratio = math.exp(value - old)
            surrogate = min(ratio * advantage, min(1.2, max(0.8, ratio)) * advantage)
            delta = ref - value
            losses.append(-surrogate + 0.07 * (math.expm1(delta) - delta))
        return sum(losses) / 2

    assert actual.shape == (1,)
    assert actual.item() == pytest.approx(scalar(current.detach()[0].tolist()), abs=1e-12)
    actual.sum().backward()
    for t in range(2):
        plus, minus = current.detach()[0].tolist(), current.detach()[0].tolist()
        plus[t] += 1e-6
        minus[t] -= 1e-6
        expected = (scalar(plus) - scalar(minus)) / 2e-6
        assert current.grad[0, t].item() == pytest.approx(expected, abs=1e-8)
    assert behavior.grad is None
    assert reference.grad is None
    assert advantages.grad is None


@pytest.mark.parametrize("microbatch_size", [1, 4, 6])
def test_uneven_sequence_lengths_and_microbatches_match_grouped_loss_gradients(microbatch_size):
    current = torch.tensor(
        [
            [[-0.9, -1.4, 99.0], [-1.6, 88.0, 99.0], [-1.1, -1.05, -0.7]],
            [[-1.3, -0.95, 99.0], [-0.95, -1.1, -1.3], [-1.05, 88.0, 99.0]],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    behavior = torch.full_like(current, -1.0)
    reference = torch.full_like(current, -1.2)
    advantages = torch.tensor([[1.3, -0.6, 0.2], [-1.1, 0.0, 0.7]], dtype=torch.float64)
    mask = current.detach() < 0
    grouped = grpo.grpo_loss(
        current, behavior, advantages, mask, reference_logprobs=reference, beta=0.13
    )
    grouped.backward()
    flattened = current.detach().flatten(0, 1).clone().requires_grad_()
    losses = []
    for start in range(0, 6, microbatch_size):
        part = slice(start, start + microbatch_size)
        losses.append(
            grpo.grpo_sequence_losses(
                flattened[part],
                behavior.flatten(0, 1)[part],
                advantages.flatten()[part],
                mask.flatten(0, 1)[part],
                reference_logprobs=reference.flatten(0, 1)[part],
                beta=0.13,
            )
        )
    sequence_losses = torch.cat(losses)
    assert sequence_losses.shape == (6,)
    torch.testing.assert_close(sequence_losses.mean(), grouped)
    sequence_losses.mean().backward()
    torch.testing.assert_close(flattened.grad, current.grad.flatten(0, 1))


def test_each_sequence_is_normalized_by_its_own_valid_tokens():
    current = torch.full((3, 3), -1.0, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True, False, False], [True, True, False], [True, True, True]])
    losses = grpo.grpo_sequence_losses(
        current, current.detach(), torch.tensor([2.0, -3.0, 0.5]), mask
    )
    torch.testing.assert_close(losses, torch.tensor([-2.0, 3.0, -0.5], dtype=torch.float64))
    losses.mean().backward()
    expected = torch.tensor(
        [[-2 / 3, 0.0, 0.0], [0.5, 0.5, 0.0], [-1 / 18, -1 / 18, -1 / 18]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(current.grad, expected)


def test_poisoned_padding_is_ignored_in_policy_and_reference_terms():
    current = torch.tensor([[-1.0, float("nan"), float("inf")]], requires_grad=True)
    behavior = torch.tensor([[-1.0, float("inf"), float("nan")]])
    reference = torch.tensor([[-1.0, float("nan"), float("inf")]], requires_grad=True)
    mask = torch.tensor([[True, False, False]])
    losses = grpo.grpo_sequence_losses(
        current,
        behavior,
        torch.tensor([2.0]),
        mask,
        reference_logprobs=reference,
        beta=0.3,
    )
    torch.testing.assert_close(losses, torch.tensor([-2.0]))
    losses.sum().backward()
    torch.testing.assert_close(current.grad, torch.tensor([[-2.0, 0.0, 0.0]]))
    assert reference.grad is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_sequence_reductions_accumulate_in_at_least_fp32(dtype):
    current = torch.full((1, 2), -1.0, dtype=dtype, requires_grad=True)
    losses = grpo.grpo_sequence_losses(
        current, current.detach(), torch.tensor([1.0]), torch.ones_like(current, dtype=torch.bool)
    )
    assert losses.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    losses.sum().backward()
    assert torch.isfinite(current.grad).all()


@pytest.mark.parametrize(
    "change",
    [
        "empty_batch",
        "empty_tokens",
        "grouped_shape",
        "empty_completion",
        "mask_shape",
        "mask_dtype",
        "advantage_shape",
        "advantage_dtype",
        "advantage_nonfinite",
        "current_dtype",
        "current_nonfinite",
        "behavior_shape",
        "behavior_nonfinite",
        "reference_shape",
        "reference_nonfinite",
        "reference_without_kl_nonfinite",
        "missing_reference",
        "negative_beta",
        "nonfinite_beta",
        "boolean_beta",
        "negative_clip",
        "unit_clip",
        "nonfinite_clip",
        "boolean_clip",
        "ratio_overflow",
        "kl_overflow",
        "reduction_overflow",
    ],
)
def test_invalid_sequence_loss_inputs_are_rejected(change):
    current = torch.full((2, 2), -1.0)
    behavior = current.clone()
    reference = current.clone()
    advantages = torch.tensor([1.0, -1.0])
    mask = torch.ones_like(current, dtype=torch.bool)
    kwargs = {"reference_logprobs": reference, "beta": 0.1}
    if change == "empty_batch":
        current = current[:0]
    elif change == "empty_tokens":
        current = current[:, :0]
    elif change == "grouped_shape":
        current = current.unsqueeze(0)
    elif change == "empty_completion":
        mask[0] = False
    elif change == "mask_shape":
        mask = mask[:, :1]
    elif change == "mask_dtype":
        mask = mask.float()
    elif change == "advantage_shape":
        advantages = advantages[:, None]
    elif change == "advantage_dtype":
        advantages = advantages.long()
    elif change == "advantage_nonfinite":
        advantages[0] = float("nan")
    elif change == "current_dtype":
        current = current.long()
    elif change == "current_nonfinite":
        current[0, 0] = float("nan")
    elif change == "behavior_shape":
        behavior = behavior[:, :1]
    elif change == "behavior_nonfinite":
        behavior[0, 0] = float("inf")
    elif change == "reference_shape":
        kwargs["reference_logprobs"] = reference[:, :1]
    elif change in ("reference_nonfinite", "reference_without_kl_nonfinite"):
        reference[0, 0] = float("nan")
        if change == "reference_without_kl_nonfinite":
            kwargs["beta"] = 0.0
    elif change == "missing_reference":
        kwargs["reference_logprobs"] = None
    elif change == "negative_beta":
        kwargs["beta"] = -0.1
    elif change == "nonfinite_beta":
        kwargs["beta"] = float("inf")
    elif change == "boolean_beta":
        kwargs["beta"] = True
    elif change == "negative_clip":
        kwargs["clip_epsilon"] = -0.1
    elif change == "unit_clip":
        kwargs["clip_epsilon"] = 1.0
    elif change == "nonfinite_clip":
        kwargs["clip_epsilon"] = float("nan")
    elif change == "boolean_clip":
        kwargs["clip_epsilon"] = False
    elif change == "ratio_overflow":
        behavior[0, 0] = -1000.0
    elif change == "kl_overflow":
        current[0, 0] = -1000.0
    elif change == "reduction_overflow":
        advantages[:] = 3e38
    with pytest.raises(ValueError):
        grpo.grpo_sequence_losses(current, behavior, advantages, mask, **kwargs)


@pytest.mark.parametrize("shape", [(1, 1, 2), (0, 2, 2), (1, 2, 0), (2, 2)])
def test_grouped_loss_still_rejects_incomplete_or_empty_groups(shape):
    current = torch.full(shape, -1.0)
    with pytest.raises(ValueError):
        grpo.grpo_loss(
            current,
            current,
            torch.ones(shape[:-1]),
            torch.ones_like(current, dtype=torch.bool),
        )
