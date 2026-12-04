import copy
from dataclasses import replace

import pytest
import torch
from transformers import AutoModelForCausalLM, GPT2Config

from fluxrl.contracts import Rollout, ScoredRollout


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_model():
    with torch.random.fork_rng():
        torch.manual_seed(7)
        return AutoModelForCausalLM.from_config(
            GPT2Config(
                vocab_size=16,
                n_positions=32,
                n_embd=16,
                n_layer=1,
                n_head=2,
                resid_pdrop=0.2,
                embd_pdrop=0.2,
                attn_pdrop=0.2,
                bos_token_id=1,
                eos_token_id=0,
                pad_token_id=0,
            )
        )


def groups_for(model, version=0):
    from fluxrl.training.causal import completion_logprobs

    groups = []
    for index, (prompt, completions) in enumerate(
        [
            ((1, 2), ((3, 0), (4, 5, 0))),
            ((1,), ((2, 3, 4, 0), (5, 0))),
        ]
    ):
        rows = [
            Rollout(
                prompt_id=f"p{index}",
                group_id=f"g{index}",
                request_id=f"r{index}-{j}",
                policy_version=version,
                prompt_ids=prompt,
                completion_ids=tokens,
                completion_mask=(True,) * len(tokens),
                behavior_logprobs=(-1.0,) * len(tokens),
                termination="eos",
                created_at_monotonic=0.0,
            )
            for j, tokens in enumerate(completions)
        ]
        with torch.no_grad():
            values, _ = completion_logprobs(model, rows, pad_token_id=0)
        rows = [
            replace(row, behavior_logprobs=tuple(values[j, : len(row.completion_ids)].tolist()))
            for j, row in enumerate(rows)
        ]
        groups.append([ScoredRollout(rows[0], 1.0), ScoredRollout(rows[1], 0.0)])
    return groups


def test_batched_replay_matches_independent_prefix_predictions():
    from fluxrl.training.causal import completion_logprobs

    model = tiny_model().eval()
    groups = groups_for(model)
    rows = [s.rollout for group in groups for s in group]
    values, mask = completion_logprobs(model, rows, pad_token_id=0)
    for i, row in enumerate(rows):
        prefix = list(row.prompt_ids)
        for j, token in enumerate(row.completion_ids):
            with torch.no_grad():
                logits = model(torch.tensor([prefix]), use_cache=False).logits[0, -1]
                expected = logits.float().log_softmax(-1)[token]
            torch.testing.assert_close(values[i, j], expected, atol=2e-6, rtol=2e-6)
            prefix.append(token)
    assert mask.sum().item() == 11


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("microbatch", [1, 2, 3])
def test_microbatches_match_full_round_with_frozen_kl(microbatch, dtype):
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    model = tiny_model().to(dtype)
    config = CausalLMConfig(
        pad_token_id=0, eos_token_ids=(0,), beta=0.03, microbatch_size=4, learning_rate=0.001
    )
    full = CausalLMTrainer(model, config)
    split = CausalLMTrainer(copy.deepcopy(model), replace(config, microbatch_size=microbatch))
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    reference = {k: v.clone() for k, v in full.reference.state_dict().items()}
    for _ in range(2):
        groups = groups_for(full.model, full.policy_version)
        expected = full.step(groups)
        actual = split.step(groups)
        assert actual["trained_tokens"] == 11
        assert actual["policy_lag"] == 0
        assert actual["loss"] == pytest.approx(expected["loss"], abs=2e-6)
        for a, b in zip(full.model.parameters(), split.model.parameters(), strict=True):
            # FP32 reduction noise near a zero attention-key bias gradient is
            # amplified by Adam's epsilon; compare moments as well as parameters.
            tolerance = 1e-5 if dtype == torch.float32 else 1e-10
            torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(
                full.optimizer.state[a]["exp_avg"],
                split.optimizer.state[b]["exp_avg"],
                atol=1e-7 if dtype == torch.float32 else 1e-12,
                rtol=1e-5 if dtype == torch.float32 else 1e-10,
            )
    assert full.policy_version == split.policy_version == 2
    assert any(not torch.equal(v, initial[k]) for k, v in model.state_dict().items())
    for key, value in full.reference.state_dict().items():
        assert torch.equal(value, reference[key])
    assert all(p.grad is None for p in full.reference.parameters())


def test_constant_rewards_have_zero_gradient_without_weight_decay():
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    model = tiny_model()
    trainer = CausalLMTrainer(model, CausalLMConfig(pad_token_id=0, eos_token_ids=(0,)))
    groups = [[replace(scored, reward=0.1) for scored in group] for group in groups_for(model)]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = trainer.step(groups)
    assert result["loss"] == 0
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_float64_replay_retains_behavior_precision():
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    model = tiny_model().double()
    trainer = CausalLMTrainer(model, CausalLMConfig(pad_token_id=0, eos_token_ids=(0,)))
    result = trainer.step(groups_for(model))
    # On-policy ratios are exactly one, and each group's advantages sum to zero.
    assert abs(result["loss"]) < 1e-12


def test_reward_offset_does_not_erase_group_advantages():
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    config = CausalLMConfig(pad_token_id=0, eos_token_ids=(0,))
    standard = CausalLMTrainer(tiny_model(), config)
    shifted = CausalLMTrainer(tiny_model(), config)
    groups = groups_for(standard.model)
    offset_groups = [
        [replace(item, reward=item.reward + 100_000_000.0) for item in group] for group in groups
    ]
    standard.step(groups)
    shifted.step(offset_groups)
    for a, b in zip(standard.model.parameters(), shifted.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-7)


def test_checkpoint_rejects_different_precision_before_loading(tmp_path):
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    config = CausalLMConfig(pad_token_id=0, eos_token_ids=(0,))
    source = CausalLMTrainer(tiny_model().double(), config)
    source.step(groups_for(source.model))
    checkpoint = tmp_path / "double.pt"
    source.save_checkpoint(checkpoint)
    destination = CausalLMTrainer(tiny_model(), config)
    before = {k: v.clone() for k, v in destination.model.state_dict().items()}
    with pytest.raises(ValueError):
        destination.load_checkpoint(checkpoint)
    assert destination.policy_version == 0
    for key, value in destination.model.state_dict().items():
        assert torch.equal(value, before[key])


def test_checkpoint_resume_matches_next_update(tmp_path):
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    config = CausalLMConfig(pad_token_id=0, eos_token_ids=(0,), microbatch_size=1, beta=0.02)
    original = CausalLMTrainer(tiny_model(), config)
    original.step(groups_for(original.model))
    path = tmp_path / "checkpoint.pt"
    original.save_checkpoint(path)
    next_groups = groups_for(original.model, version=1)
    original.step(next_groups)
    resumed = CausalLMTrainer(tiny_model(), config)
    resumed.load_checkpoint(path)
    assert resumed.policy_version == 1
    resumed.step(next_groups)
    assert resumed.policy_version == 2
    for a, b in zip(original.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(a, b)
    for key, state in original.optimizer.state_dict()["state"].items():
        for field, value in state.items():
            other = resumed.optimizer.state_dict()["state"][key][field]
            assert torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other


def test_checkpoint_rejects_foreign_format_and_config(tmp_path):
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    config = CausalLMConfig(pad_token_id=0, eos_token_ids=(0,))
    trainer = CausalLMTrainer(tiny_model(), config)
    path = tmp_path / "bad.pt"
    torch.save({"format_version": 1}, path)
    with pytest.raises(ValueError):
        trainer.load_checkpoint(path)
    trainer.save_checkpoint(path)
    other = CausalLMTrainer(tiny_model(), replace(config, beta=0.1))
    with pytest.raises(ValueError):
        other.load_checkpoint(path)


def test_corrupt_optimizer_checkpoint_fails_closed_and_can_recover(tmp_path):
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    trainer = CausalLMTrainer(tiny_model(), CausalLMConfig(pad_token_id=0, eos_token_ids=(0,)))
    trainer.step(groups_for(trainer.model))
    valid = tmp_path / "valid.pt"
    corrupt = tmp_path / "corrupt.pt"
    trainer.save_checkpoint(valid)
    state = torch.load(valid, weights_only=True)
    next(iter(state["optimizer"]["state"].values()))["exp_avg_sq"].fill_(float("inf"))
    torch.save(state, corrupt)
    with pytest.raises(ValueError):
        trainer.load_checkpoint(corrupt)
    with pytest.raises(RuntimeError):
        trainer.step(groups_for(trainer.model, trainer.policy_version))
    trainer.load_checkpoint(valid)
    result = trainer.step(groups_for(trainer.model, trainer.policy_version))
    assert result["policy_version"] == 2


@pytest.mark.parametrize(
    "change", ["cross_group_duplicate", "duplicate_group", "early_eos", "vocab", "context"]
)
def test_round_validation_precedes_any_update(change):
    from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

    model = tiny_model()
    trainer = CausalLMTrainer(model, CausalLMConfig(pad_token_id=0, eos_token_ids=(0,)))
    groups = groups_for(model)
    target = groups[1][0]
    if change == "cross_group_duplicate":
        row = replace(target.rollout, request_id=groups[0][0].rollout.request_id)
        groups[1][0] = replace(target, rollout=row)
    elif change == "duplicate_group":
        groups[1] = groups[0]
    elif change == "early_eos":
        row = replace(target.rollout, completion_ids=(0, 3, 4, 0))
        groups[1][0] = replace(target, rollout=row)
    elif change == "vocab":
        row = replace(target.rollout, completion_ids=(99, 3, 4, 0))
        groups[1][0] = replace(target, rollout=row)
    else:
        groups[1] = [
            replace(s, rollout=replace(s.rollout, prompt_ids=(1,) * 32)) for s in groups[1]
        ]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(ValueError):
        trainer.step(groups)
    assert trainer.policy_version == 0
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])
