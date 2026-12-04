"""Independent scalar/finite-difference oracle for the mathematical contract."""

import math

import pytest
import torch

from fluxrl.training.grpo import group_advantages, grpo_loss


def scalar_loss(current, behavior, advantages, mask, reference, beta=0.07):
    sequences = []
    for p, group in enumerate(current):
        for g, sequence in enumerate(group):
            tokens = []
            for t, logprob in enumerate(sequence):
                if not mask[p][g][t]:
                    continue
                ratio = math.exp(logprob - behavior[p][g][t])
                clipped = min(1.2, max(0.8, ratio))
                surrogate = min(ratio * advantages[p][g], clipped * advantages[p][g])
                delta = reference[p][g][t] - logprob
                tokens.append(-surrogate + beta * (math.expm1(delta) - delta))
            sequences.append(sum(tokens) / len(tokens))
    return sum(sequences) / len(sequences)


def test_loss_and_gradients_match_independent_scalar_oracle():
    current = torch.tensor([[[-0.2, -1.4, 99.0], [-2.1, -0.4, -0.9]]], dtype=torch.float64)
    behavior = torch.tensor([[[-0.7, -1.2, 0.0], [-1.6, -0.8, -1.0]]], dtype=torch.float64)
    reference = torch.tensor([[[-0.9, -1.8, 0.0], [-2.0, -1.2, -0.7]]], dtype=torch.float64)
    advantages = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    mask = torch.tensor([[[True, True, False], [True, True, True]]])
    current.requires_grad_()
    actual = grpo_loss(current, behavior, advantages, mask, reference_logprobs=reference, beta=0.07)
    args = [behavior.tolist(), advantages.tolist(), mask.tolist(), reference.tolist()]
    assert actual.item() == pytest.approx(scalar_loss(current.tolist(), *args), abs=1e-12)
    actual.backward()
    for g in range(2):
        for t in range(3):
            plus, minus = current.detach().tolist(), current.detach().tolist()
            plus[0][g][t] += 1e-6
            minus[0][g][t] -= 1e-6
            expected = (scalar_loss(plus, *args) - scalar_loss(minus, *args)) / 2e-6
            assert current.grad[0, g, t].item() == pytest.approx(expected, abs=1e-8)


def test_clipped_branches_have_zero_gradient():
    current = torch.tensor([[[-1.0 + math.log(1.5)], [-1.0 + math.log(0.5)]]], requires_grad=True)
    old = torch.full_like(current, -1.0, requires_grad=True)
    advantages = torch.tensor([[1.0, -1.0]], requires_grad=True)
    loss = grpo_loss(current, old, advantages, torch.ones_like(current, dtype=torch.bool))
    assert loss.item() == pytest.approx(-0.2)
    loss.backward()
    assert torch.equal(current.grad, torch.zeros_like(current))
    assert old.grad is None
    assert advantages.grad is None


def test_reference_is_frozen_and_kl_is_zero_at_equality():
    current = torch.full((1, 2, 2), -2.0, dtype=torch.float64, requires_grad=True)
    reference = current.detach().clone().requires_grad_()
    loss = grpo_loss(
        current,
        current.detach(),
        torch.zeros(1, 2),
        torch.ones_like(current, dtype=torch.bool),
        reference_logprobs=reference,
        beta=0.3,
    )
    assert loss.item() == 0
    loss.backward()
    assert torch.equal(current.grad, torch.zeros_like(current))
    assert reference.grad is None


def test_padding_cannot_change_loss_or_gradients_even_with_poisoned_values():
    current = torch.tensor([[[-1.0, float("nan")], [-1.0, float("inf")]]], requires_grad=True)
    behavior = torch.tensor([[[-1.0, float("inf")], [-1.0, float("nan")]]])
    mask = torch.tensor([[[True, False], [True, False]]])
    loss = grpo_loss(current, behavior, torch.tensor([[1.0, -1.0]]), mask)
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[[-0.5, 0.0], [0.5, 0.0]]]))


def test_population_group_advantages_and_constant_groups():
    rewards = torch.tensor([[0.0, 2.0], [4.0, 4.0]], requires_grad=True)
    result = group_advantages(rewards)
    torch.testing.assert_close(result, torch.tensor([[-1.0, 1.0], [0.0, 0.0]]))
    assert not result.requires_grad


@pytest.mark.parametrize("reward,size", [(0.1, 16), (123.456, 10), (-0.1, 16)])
def test_constant_noninteger_rewards_have_exactly_zero_advantage(reward, size):
    result = group_advantages(torch.full((2, size), reward))
    assert torch.equal(result, torch.zeros_like(result))


def test_reward_variance_overflow_is_rejected_instead_of_suppressing_advantages():
    with pytest.raises(ValueError, match="range"):
        group_advantages(torch.tensor([[-1e200, 1e200]], dtype=torch.float64))


@pytest.mark.parametrize(
    "rewards",
    [torch.ones(2), torch.ones(1, 1), torch.ones(0, 2), torch.tensor([[0.0, float("nan")]])],
)
def test_invalid_reward_groups_are_rejected(rewards):
    with pytest.raises(ValueError):
        group_advantages(rewards)


@pytest.mark.parametrize(
    "change",
    [
        "empty_sequence",
        "wrong_advantages",
        "nonfinite",
        "mask_dtype",
        "shape",
        "beta",
        "clip",
        "missing_reference",
        "overflow",
    ],
)
def test_invalid_loss_inputs_are_rejected(change):
    current = torch.full((1, 2, 2), -1.0)
    behavior = current.clone()
    advantages = torch.tensor([[1.0, -1.0]])
    mask = torch.ones_like(current, dtype=torch.bool)
    kwargs = {}
    if change == "empty_sequence":
        mask[0, 0] = False
    elif change == "wrong_advantages":
        advantages = torch.ones(2)
    elif change == "nonfinite":
        current[0, 0, 0] = float("nan")
    elif change == "mask_dtype":
        mask = mask.float()
    elif change == "shape":
        behavior = behavior[:, :, :1]
    elif change == "beta":
        kwargs["beta"] = -1.0
    elif change == "clip":
        kwargs["clip_epsilon"] = float("nan")
    elif change == "missing_reference":
        kwargs["beta"] = 0.1
    elif change == "overflow":
        behavior[0, 0, 0] = -1000.0
    with pytest.raises(ValueError):
        grpo_loss(current, behavior, advantages, mask, **kwargs)


def test_low_precision_inputs_accumulate_in_fp32():
    current = torch.full((1, 2, 3), -2.0, dtype=torch.float16, requires_grad=True)
    loss = grpo_loss(
        current,
        current.detach(),
        torch.tensor([[1.0, -1.0]]),
        torch.ones_like(current, dtype=torch.bool),
    )
    assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(current.grad).all()


def test_autograd_gradcheck_away_from_clip_boundaries():
    current = torch.tensor(
        [[[-1.02, -0.98], [-1.05, -0.95]]], dtype=torch.float64, requires_grad=True
    )
    behavior = torch.full_like(current, -1.0)
    reference = torch.full_like(current, -1.1)
    advantages = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    mask = torch.ones_like(current, dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda x: grpo_loss(x, behavior, advantages, mask, reference_logprobs=reference, beta=0.1),
        (current,),
    )
