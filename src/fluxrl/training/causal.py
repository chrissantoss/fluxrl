"""Synchronous GRPO updates for an externally supplied causal language model.

The caller owns tokenization and generation. This trainer consumes complete,
scored groups at temperature one with unfiltered behavior probabilities.
"""

import copy
import math
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from fluxrl.contracts import Rollout, RolloutGroup, ScoredRollout
from fluxrl.training.grpo import group_advantages, grpo_sequence_losses


@dataclass(frozen=True)
class CausalLMConfig:
    pad_token_id: int
    eos_token_ids: tuple[int, ...] = ()
    group_size: int = 2
    microbatch_size: int = 2
    learning_rate: float = 1e-3
    clip_epsilon: float = 0.2
    beta: float = 0.0

    def __post_init__(self) -> None:
        for name, minimum in (("pad_token_id", 0), ("group_size", 2), ("microbatch_size", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(self.eos_token_ids, tuple) or any(
            type(token) is not int or token < 0 for token in self.eos_token_ids
        ):
            raise ValueError("eos_token_ids must be a tuple of nonnegative integers")
        for name in ("learning_rate", "clip_epsilon", "beta"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0 or self.beta < 0 or not 0 <= self.clip_epsilon < 1:
            raise ValueError("require learning_rate > 0, beta >= 0, and 0 <= clip_epsilon < 1")


@contextmanager
def _evaluation(model: nn.Module):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


def _device(model: nn.Module) -> torch.device:
    devices = {parameter.device for parameter in model.parameters()}
    if len(devices) != 1:
        raise ValueError("causal model must have parameters on exactly one device")
    return devices.pop()


def _validate_tokens(model: nn.Module, rows: Sequence[Rollout], pad_token_id: int) -> None:
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("pad_token_id must be a nonnegative integer")
    if not rows or any(not isinstance(row, Rollout) for row in rows):
        raise ValueError("replay requires nonempty Rollout records")
    config = getattr(model, "config", None)
    vocab_size = getattr(config, "vocab_size", None)
    context = getattr(config, "max_position_embeddings", None)
    if vocab_size is not None and pad_token_id >= vocab_size:
        raise ValueError("padding token is outside the model vocabulary")
    for row in rows:
        tokens = row.prompt_ids + row.completion_ids[: sum(row.completion_mask)]
        if vocab_size is not None and max(tokens) >= vocab_size:
            raise ValueError("valid token is outside the model vocabulary")
        if context is not None and len(tokens) > context:
            raise ValueError("prompt and completion exceed model context capacity")


def completion_logprobs(
    model: nn.Module, rollouts: Sequence[Rollout], *, pad_token_id: int
) -> tuple[Tensor, Tensor]:
    """Return differentiable [N,T] log-probabilities and a boolean valid mask.

    Completion j is predicted at prompt_length+j-1. Terminal EOS trains just
    like any other valid token; trailing padding is removed using metadata.
    Evaluation mode disables dropout but does not disable gradients.
    """
    rows = tuple(rollouts)
    _validate_tokens(model, rows, pad_token_id)
    device = _device(model)
    counts = [sum(row.completion_mask) for row in rows]
    lengths = [len(row.prompt_ids) + count for row, count in zip(rows, counts, strict=True)]
    inputs = torch.full((len(rows), max(lengths)), pad_token_id, device=device, dtype=torch.long)
    attention = torch.zeros_like(inputs, dtype=torch.bool)
    positions = torch.zeros((len(rows), max(counts)), device=device, dtype=torch.long)
    targets = torch.zeros_like(positions)
    mask = torch.zeros_like(positions, dtype=torch.bool)
    for i, (row, count, length) in enumerate(zip(rows, counts, lengths, strict=True)):
        tokens = row.prompt_ids + row.completion_ids[:count]
        inputs[i, :length] = torch.tensor(tokens, device=device)
        attention[i, :length] = True
        positions[i, :count] = torch.arange(len(row.prompt_ids) - 1, length - 1, device=device)
        targets[i, :count] = torch.tensor(row.completion_ids[:count], device=device)
        mask[i, :count] = True
    with _evaluation(model):
        logits = model(input_ids=inputs, attention_mask=attention, use_cache=False).logits
    if logits.ndim != 3 or logits.shape[:2] != inputs.shape:
        raise ValueError("causal model must return logits shaped [batch, sequence, vocabulary]")
    # Select completion positions before FP32 normalization; prompt logits are not
    # part of the loss. Sanitize unused padded positions before softmax as well.
    selected = logits[torch.arange(len(rows), device=device)[:, None], positions]
    selected = torch.where(mask[..., None], selected, 0.0)
    selected = selected if selected.dtype == torch.float64 else selected.float()
    logprobs = selected.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(logprobs[mask]).all():
        raise ValueError("model produced nonfinite completion log-probabilities")
    return logprobs.masked_fill(~mask, 0.0), mask


class CausalLMTrainer:
    """Own one model/optimizer and consume one complete synchronous round per step.

    Models stay in evaluation mode during gradient computation. Parameters must
    be FP32 (or FP64 for numerical checks). Mixed precision and distributed
    models are not implemented. Positive beta copies the initial model as a
    frozen reference, requiring an additional model's memory.
    """

    def __init__(self, model: nn.Module, config: CausalLMConfig):
        self.device = _device(model)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("trainer supports CPU or a single CUDA device")
        if any(p.dtype not in (torch.float32, torch.float64) for p in model.parameters()):
            raise ValueError("trainer requires FP32 or FP64 model parameters")
        parameters = [p for p in model.parameters() if p.requires_grad]
        if not parameters or any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("model needs finite parameters and at least one trainable parameter")
        self.model = model.eval()
        self.config = config
        self.reference = copy.deepcopy(model).requires_grad_(False).eval() if config.beta else None
        self.optimizer = torch.optim.AdamW(
            parameters, lr=config.learning_rate, weight_decay=0.0, foreach=False
        )
        self.policy_version = 0
        self._failed = False

    def _ready(self) -> None:
        if self._failed:
            raise RuntimeError("trainer state is invalid; restore a valid checkpoint before use")

    def _finite_state(self) -> bool:
        parameters = list(self.model.parameters())
        moments = [
            value
            for state in self.optimizer.state.values()
            for value in state.values()
            if isinstance(value, Tensor)
        ]
        return all(torch.isfinite(value).all() for value in parameters + moments)

    def _admit(self, groups: Sequence[Sequence[ScoredRollout]]) -> list[ScoredRollout]:
        if not groups:
            raise ValueError("a round requires complete scored groups")
        seen_groups, seen_requests = set(), set()
        admitted = []
        for group in groups:
            if len(group) != self.config.group_size or any(
                not isinstance(item, ScoredRollout) for item in group
            ):
                raise ValueError("every scored group must have the configured complete size")
            rows = tuple(item.rollout for item in group)
            first = rows[0]
            RolloutGroup(
                first.group_id, first.prompt_id, first.policy_version, self.config.group_size, rows
            )
            if first.policy_version != self.policy_version:
                raise ValueError("synchronous rounds require the current policy version")
            if first.group_id in seen_groups:
                raise ValueError("duplicate group ID in round")
            seen_groups.add(first.group_id)
            for row in rows:
                if row.request_id in seen_requests:
                    raise ValueError("duplicate request ID in round")
                seen_requests.add(row.request_id)
                tokens = row.completion_ids[: sum(row.completion_mask)]
                eos = [i for i, token in enumerate(tokens) if token in self.config.eos_token_ids]
                if row.termination == "eos" and eos != [len(tokens) - 1]:
                    raise ValueError("EOS completion must terminate at its first configured EOS")
                if row.termination == "length" and eos:
                    raise ValueError("length-truncated completion cannot contain EOS")
            admitted.extend(group)
        _validate_tokens(self.model, [item.rollout for item in admitted], self.config.pad_token_id)
        return admitted

    def step(self, groups: Sequence[Sequence[ScoredRollout]]) -> dict[str, int | float]:
        self._ready()
        scored = self._admit(groups)
        rewards = torch.tensor(
            [item.reward for item in scored], device=self.device, dtype=torch.float64
        ).reshape(-1, self.config.group_size)
        # Normalize Python double scores before casting: shared large offsets
        # must not erase meaningful within-group differences.
        advantages = group_advantages(rewards).flatten()
        if next(self.model.parameters()).dtype != torch.float64:
            advantages = advantages.float()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        count = len(scored)
        version = self.policy_version
        try:
            for start in range(0, count, self.config.microbatch_size):
                rows = [
                    item.rollout for item in scored[start : start + self.config.microbatch_size]
                ]
                current, mask = completion_logprobs(
                    self.model, rows, pad_token_id=self.config.pad_token_id
                )
                behavior = torch.zeros_like(current)
                for i, row in enumerate(rows):
                    n = sum(row.completion_mask)
                    behavior[i, :n] = torch.tensor(
                        row.behavior_logprobs[:n], device=self.device, dtype=current.dtype
                    )
                reference = None
                if self.reference is not None:
                    with torch.no_grad():
                        reference, _ = completion_logprobs(
                            self.reference, rows, pad_token_id=self.config.pad_token_id
                        )
                loss = (
                    grpo_sequence_losses(
                        current,
                        behavior,
                        advantages[start : start + len(rows)],
                        mask,
                        reference_logprobs=reference,
                        clip_epsilon=self.config.clip_epsilon,
                        beta=self.config.beta,
                    ).sum()
                    / count
                )
                loss.backward()
                total_loss += loss.detach().item()
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
                raise FloatingPointError("optimizer step aborted after missing/nonfinite gradients")
            # An optimizer failure can partially mutate state. Fail closed until
            # a known checkpoint has been restored; never publish a new version.
            self._failed = True
            self.optimizer.step()
            if not self._finite_state():
                raise FloatingPointError("optimizer produced nonfinite parameters or moments")
            self.policy_version += 1
            self._failed = False
        finally:
            self.optimizer.zero_grad(set_to_none=True)
        return {
            "loss": total_loss,
            "mean_reward": rewards.mean().item(),
            "completions": count,
            "trained_tokens": sum(sum(s.rollout.completion_mask) for s in scored),
            "behavior_policy_version": version,
            "policy_version": self.policy_version,
            "policy_lag": 0,
        }

    def save_checkpoint(self, path: Path) -> None:
        from fluxrl.training.causal_checkpoint import save

        self._ready()
        save(self, Path(path))

    def load_checkpoint(self, path: Path) -> None:
        from fluxrl.training.causal_checkpoint import load

        load(self, Path(path))
