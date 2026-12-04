"""Sequence-normalized clipped GRPO. See docs/objective.md for exact semantics."""

import math

import torch
from torch import Tensor


def _finite_nonnegative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")


def _accumulation_tensor(value: Tensor) -> Tensor:
    return value if value.dtype == torch.float64 else value.float()


def group_advantages(rewards: Tensor, eps: float = 1e-8) -> Tensor:
    """Detached, population-standardized rewards for complete [prompt, group] batches.

    Constant groups have zero advantage. Reward normalization accumulates in at
    least FP32; float64 remains available for the independent correctness oracle.
    """
    _finite_nonnegative(eps, "eps")
    if eps == 0:
        raise ValueError("eps must be positive")
    if rewards.ndim != 2 or rewards.shape[0] == 0 or rewards.shape[1] < 2:
        raise ValueError("rewards must have shape [prompts > 0, group_size >= 2]")
    if not rewards.is_floating_point() or not torch.isfinite(rewards).all():
        raise ValueError("rewards must be finite floating-point values")
    rewards = _accumulation_tensor(rewards.detach())
    # Subtract a represented row value before reducing: the mean of repeated
    # non-integer floats can round differently from each element. An anchor
    # makes constant groups exactly zero and reduces cancellation for offsets.
    shifted = rewards - rewards[:, :1]
    centered = shifted - shifted.mean(dim=-1, keepdim=True)
    denominator = shifted.std(dim=-1, correction=0, keepdim=True) + eps
    if not torch.isfinite(denominator).all():
        raise ValueError("reward variance exceeded the accumulation dtype's range")
    advantages = centered / denominator
    if not torch.isfinite(advantages).all():
        raise ValueError("reward normalization exceeded the accumulation dtype's range")
    return advantages


def grpo_sequence_losses(
    current_logprobs: Tensor,
    behavior_logprobs: Tensor,
    advantages: Tensor,
    completion_mask: Tensor,
    *,
    reference_logprobs: Tensor | None = None,
    clip_epsilon: float = 0.2,
    beta: float = 0.0,
) -> Tensor:
    """Return one token-mean loss per sequence in a [batch, tokens] microbatch.

    Advantages have shape [batch] and must already have been computed from full
    prompt groups. This function never normalizes them, so a singleton replay
    microbatch is valid. Callers must weight every sequence equally across
    microbatches. Only current log-probabilities receive gradients. Masked padding
    is sanitized before exponentiation. Out-of-range finite inputs raise instead
    of silently clipping and changing the objective.
    This eager correctness oracle includes synchronization for validation; it is
    not the future GPU hot path or a throughput benchmark.
    """
    _finite_nonnegative(clip_epsilon, "clip_epsilon")
    _finite_nonnegative(beta, "beta")
    if clip_epsilon >= 1:
        raise ValueError("clip_epsilon must be less than one")
    shape = current_logprobs.shape
    if len(shape) != 2 or shape[0] == 0 or shape[1] == 0:
        raise ValueError("log-probabilities require [batch > 0, tokens > 0]")
    if completion_mask.shape != shape or completion_mask.dtype != torch.bool:
        raise ValueError("completion_mask must be boolean and match log-probability shape")
    if completion_mask.device != current_logprobs.device:
        raise ValueError("completion_mask and log-probabilities must share a device")
    valid_counts = completion_mask.sum(dim=-1)
    if (valid_counts == 0).any():
        raise ValueError("every completion must contain at least one valid token")
    if advantages.shape != shape[:1] or advantages.device != current_logprobs.device:
        raise ValueError("advantages must have shape [batch] on the same device")
    if not advantages.is_floating_point() or not torch.isfinite(advantages).all():
        raise ValueError("advantages must be finite floating-point values")
    if beta > 0 and reference_logprobs is None:
        raise ValueError("reference_logprobs are required when beta is positive")

    def checked(value: Tensor, name: str) -> Tensor:
        if value.shape != shape or value.device != current_logprobs.device:
            raise ValueError(f"{name} must match current log-probability shape and device")
        if not value.is_floating_point() or not torch.isfinite(value[completion_mask]).all():
            raise ValueError(f"{name} must contain finite floating-point valid tokens")
        return torch.where(completion_mask, _accumulation_tensor(value), 0.0)

    current = checked(current_logprobs, "current_logprobs")
    behavior = checked(behavior_logprobs.detach(), "behavior_logprobs")
    reference = None
    if reference_logprobs is not None:
        reference = checked(reference_logprobs.detach(), "reference_logprobs")
    ratio = torch.exp(current - behavior)
    advantage = _accumulation_tensor(advantages.detach()).unsqueeze(-1)
    clipped_ratio = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    token_loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage)
    if beta > 0:
        delta = reference - current
        token_loss = token_loss + beta * (torch.expm1(delta) - delta)
    if not torch.isfinite(token_loss[completion_mask]).all() or not torch.isfinite(ratio).all():
        raise ValueError("loss exponentiation exceeded the accumulation dtype's range")
    sequence_loss = token_loss.masked_fill(~completion_mask, 0.0).sum(-1) / valid_counts
    if not torch.isfinite(sequence_loss).all():
        raise ValueError("loss reduction exceeded the accumulation dtype's range")
    return sequence_loss


def grpo_loss(
    current_logprobs: Tensor,
    behavior_logprobs: Tensor,
    advantages: Tensor,
    completion_mask: Tensor,
    *,
    reference_logprobs: Tensor | None = None,
    clip_epsilon: float = 0.2,
    beta: float = 0.0,
) -> Tensor:
    """Mean per-completion token loss, then mean across complete prompt groups.

    Log-probabilities and boolean masks have shape [prompts, group, tokens].
    Advantages have shape [prompts, group]. Each group must have at least two
    completions. See ``grpo_sequence_losses`` for shared arithmetic semantics.
    """
    _finite_nonnegative(clip_epsilon, "clip_epsilon")
    _finite_nonnegative(beta, "beta")
    if clip_epsilon >= 1:
        raise ValueError("clip_epsilon must be less than one")
    shape = current_logprobs.shape
    if len(shape) != 3 or shape[0] == 0 or shape[1] < 2 or shape[2] == 0:
        raise ValueError("log-probabilities require [prompts > 0, group >= 2, tokens > 0]")
    if completion_mask.shape != shape or completion_mask.dtype != torch.bool:
        raise ValueError("completion_mask must be boolean and match log-probability shape")
    if advantages.shape != shape[:2] or advantages.device != current_logprobs.device:
        raise ValueError("advantages must have shape [prompts, group] on the same device")
    for value, name in (
        (behavior_logprobs, "behavior_logprobs"),
        (reference_logprobs, "reference_logprobs"),
    ):
        if value is not None and value.shape != shape:
            raise ValueError(f"{name} must match current log-probability shape and device")
    sequence_loss = grpo_sequence_losses(
        current_logprobs.flatten(0, 1),
        behavior_logprobs.flatten(0, 1),
        advantages.flatten(),
        completion_mask.flatten(0, 1),
        reference_logprobs=(
            None if reference_logprobs is None else reference_logprobs.flatten(0, 1)
        ),
        clip_epsilon=clip_epsilon,
        beta=beta,
    )
    loss = sequence_loss.mean()
    if not torch.isfinite(loss):
        raise ValueError("loss reduction exceeded the accumulation dtype's range")
    return loss
