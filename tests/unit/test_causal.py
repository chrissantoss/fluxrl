from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fluxrl.contracts import Rollout, ScoredRollout


def rollout(prompt=(1, 2), completion=(3, 1), mask=(True, True), **changes):
    values = dict(
        prompt_id="p",
        group_id="g",
        request_id="r",
        policy_version=0,
        prompt_ids=prompt,
        completion_ids=completion,
        completion_mask=mask,
        behavior_logprobs=tuple(-1.0 for _ in completion),
        termination="length",
        created_at_monotonic=0.0,
    )
    values.update(changes)
    return Rollout(**values)


class MarkovLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(5, 5)
        with torch.no_grad():
            self.table.weight.copy_(torch.arange(25).reshape(5, 5).square() / 100)

    def forward(self, input_ids, attention_mask, use_cache):
        assert use_cache is False
        return SimpleNamespace(logits=self.table(input_ids))


def test_replay_shifts_targets_and_excludes_prompt_and_padding():
    from fluxrl.training.causal import completion_logprobs

    model = MarkovLM()
    rows = [rollout(), rollout(prompt=(4,), completion=(2, 999), mask=(True, False))]
    actual, mask = completion_logprobs(model, rows, pad_token_id=0)
    # Token 3 is predicted by prompt token 2; token 1 by completion token 3.
    expected = torch.stack(
        [
            torch.log_softmax(torch.tensor([1.0, 1.21, 1.44, 1.69, 1.96]), 0)[3],
            torch.log_softmax(torch.tensor([2.25, 2.56, 2.89, 3.24, 3.61]), 0)[1],
            torch.log_softmax(torch.tensor([4.0, 4.41, 4.84, 5.29, 5.76]), 0)[2],
        ]
    )
    torch.testing.assert_close(actual[mask], expected)
    assert mask.tolist() == [[True, True], [True, False]]
    assert actual[1, 1].item() == 0
    actual.sum().backward()
    assert model.table.weight.grad[1].abs().sum() == 0  # prompt-only prediction
    assert model.table.weight.grad[2].abs().sum() > 0
    assert model.training  # standalone replay restores caller mode


def test_replay_keeps_valid_eos_when_pad_token_equals_eos():
    from fluxrl.training.causal import completion_logprobs

    result, mask = completion_logprobs(
        MarkovLM(),
        [rollout(completion=(0, 0), mask=(True, False), termination="eos")],
        pad_token_id=0,
    )
    assert result.shape == (1, 1)
    assert mask.tolist() == [[True]]
    assert result[0, 0] < 0


@pytest.mark.parametrize(
    "changes",
    [
        {"group_size": 1},
        {"microbatch_size": 0},
        {"pad_token_id": -1},
        {"learning_rate": float("nan")},
        {"beta": -1},
        {"clip_epsilon": 1},
        {"eos_token_ids": (True,)},
        {"microbatch_size": True},
    ],
)
def test_invalid_config(changes):
    from fluxrl.training.causal import CausalLMConfig

    with pytest.raises(ValueError):
        CausalLMConfig(**{"pad_token_id": 0, **changes})


@pytest.mark.parametrize("problem", ["incomplete", "stale", "duplicate", "mixed", "eos"])
def test_invalid_round_never_mutates_parameters(problem):
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    model = MarkovLM()
    trainer = CausalLMTrainer(model, CausalLMConfig(pad_token_id=0, eos_token_ids=(0,)))
    first = rollout(request_id="a")
    second = replace(first, request_id="b")
    groups = [[ScoredRollout(first, 1.0), ScoredRollout(second, 0.0)]]
    if problem == "incomplete":
        groups[0].pop()
    elif problem == "stale":
        groups = [
            [ScoredRollout(replace(s.rollout, policy_version=1), s.reward) for s in groups[0]]
        ]
    elif problem == "duplicate":
        groups[0][1] = ScoredRollout(first, 0.0)
    elif problem == "mixed":
        groups[0][1] = ScoredRollout(replace(second, policy_version=1), 0.0)
    else:
        groups[0][1] = ScoredRollout(replace(second, termination="eos"), 0.0)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError):
        trainer.step(groups)
    assert trainer.policy_version == 0
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_nonfinite_gradient_aborts_before_optimizer_step():
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    model = MarkovLM()
    model.table.weight.register_hook(lambda gradient: gradient * float("nan"))
    trainer = CausalLMTrainer(model, CausalLMConfig(pad_token_id=0))
    before = model.table.weight.detach().clone()
    groups = [
        [
            ScoredRollout(rollout(request_id="a"), 1.0),
            ScoredRollout(rollout(request_id="b", completion=(2, 1)), 0.0),
        ]
    ]
    with pytest.raises(FloatingPointError):
        trainer.step(groups)
    assert torch.equal(before, model.table.weight)
    assert trainer.policy_version == 0
    assert model.table.weight.grad is None


def test_optimizer_overflow_fails_closed_without_publishing_version():
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    model = MarkovLM()
    model.table.weight.register_hook(lambda gradient: torch.full_like(gradient, 1e30))
    trainer = CausalLMTrainer(model, CausalLMConfig(pad_token_id=0))
    groups = [
        [
            ScoredRollout(rollout(request_id="a"), 1.0),
            ScoredRollout(rollout(request_id="b", completion=(2, 1)), 0.0),
        ]
    ]
    with pytest.raises(FloatingPointError):
        trainer.step(groups)
    assert trainer.policy_version == 0
    with pytest.raises(RuntimeError):
        trainer.step(groups)


def test_checkpoint_rejects_changed_trainable_parameters(tmp_path):
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    class TwoMatrices(nn.Module):
        def __init__(self, first_trainable):
            super().__init__()
            self.first = nn.Parameter(torch.ones(2, 2), requires_grad=first_trainable)
            self.second = nn.Parameter(torch.zeros(2, 2), requires_grad=not first_trainable)

    config = CausalLMConfig(pad_token_id=0)
    source = CausalLMTrainer(TwoMatrices(True), config)
    source.model.first.grad = torch.ones_like(source.model.first)
    source.optimizer.step()
    path = tmp_path / "first.pt"
    source.save_checkpoint(path)
    destination = CausalLMTrainer(TwoMatrices(False), config)
    with pytest.raises(ValueError):
        destination.load_checkpoint(path)
    assert not destination.optimizer.state
