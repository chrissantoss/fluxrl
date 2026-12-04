"""Immutable CPU metadata for the future worker boundary; no GPU tensor ownership."""

import math
from dataclasses import dataclass
from typing import Literal


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class Rollout:
    prompt_id: str
    group_id: str
    request_id: str
    policy_version: int
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    completion_mask: tuple[bool, ...]
    behavior_logprobs: tuple[float, ...]
    termination: Literal["eos", "length"]
    created_at_monotonic: float

    def __post_init__(self) -> None:
        for name in ("prompt_id", "group_id", "request_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")
        _integer(self.policy_version, "policy_version")
        for name in ("prompt_ids", "completion_ids", "completion_mask", "behavior_logprobs"):
            if not isinstance(getattr(self, name), tuple) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty immutable tuple")
        for token in self.prompt_ids + self.completion_ids:
            _integer(token, "token ID")
        if (
            len({len(self.completion_ids), len(self.completion_mask), len(self.behavior_logprobs)})
            != 1
        ):
            raise ValueError("completion IDs, mask and log-probabilities must align")
        if any(type(valid) is not bool for valid in self.completion_mask):
            raise ValueError("completion_mask must contain booleans")
        if not any(self.completion_mask):
            raise ValueError("completion must contain valid tokens")
        if tuple(sorted(self.completion_mask, reverse=True)) != self.completion_mask:
            raise ValueError("completion padding must follow all valid tokens")
        for value in self.behavior_logprobs:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("behavior log-probabilities must be finite numbers")
            if not math.isfinite(value) or value > 0:
                raise ValueError("behavior log-probabilities must be finite and nonpositive")
        if self.termination not in ("eos", "length"):
            raise ValueError("termination must distinguish EOS from length truncation")
        if (
            not isinstance(self.created_at_monotonic, (int, float))
            or isinstance(self.created_at_monotonic, bool)
            or not math.isfinite(self.created_at_monotonic)
            or self.created_at_monotonic < 0
        ):
            raise ValueError("created_at_monotonic must be finite and nonnegative")


@dataclass(frozen=True)
class RolloutGroup:
    group_id: str
    prompt_id: str
    policy_version: int
    expected_size: int
    rollouts: tuple[Rollout, ...]

    def __post_init__(self) -> None:
        _integer(self.expected_size, "expected_size", 2)
        _integer(self.policy_version, "policy_version")
        if not isinstance(self.rollouts, tuple) or len(self.rollouts) != self.expected_size:
            raise ValueError("only complete immutable prompt groups may be admitted")
        seen = set()
        for rollout in self.rollouts:
            if not isinstance(rollout, Rollout):
                raise ValueError("group members must be Rollout instances")
            if (rollout.group_id, rollout.prompt_id, rollout.policy_version) != (
                self.group_id,
                self.prompt_id,
                self.policy_version,
            ):
                raise ValueError("group members must share prompt, group and policy version")
            if rollout.prompt_ids != self.rollouts[0].prompt_ids:
                raise ValueError("group members must share identical prompt tokens")
            if rollout.request_id in seen:
                raise ValueError("duplicate rollout request ID")
            seen.add(rollout.request_id)


@dataclass(frozen=True)
class ScoredRollout:
    rollout: Rollout
    reward: float

    def __post_init__(self) -> None:
        if not isinstance(self.rollout, Rollout):
            raise ValueError("rollout must be a Rollout instance")
        if isinstance(self.reward, bool) or not isinstance(self.reward, (int, float)):
            raise ValueError("reward must be a finite number")
        if not math.isfinite(self.reward):
            raise ValueError("reward must be finite")
