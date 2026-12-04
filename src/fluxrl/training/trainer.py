"""Synchronous CPU reference training on a finite, single-digit addition task."""

import copy
import math
import os
import platform
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import torch
from torch import Tensor, nn

from fluxrl import __version__
from fluxrl.training.checkpoint import (
    append_metric,
    load_checkpoint,
    lock_output,
    open_metrics,
    save_checkpoint,
    save_summary,
)
from fluxrl.training.grpo import group_advantages, grpo_loss

_CPU = torch.device("cpu")
_DIGIT_COUNT = 10
_PLUS = 10
_EQUALS = 11
# PyTorch's CPU thread count and model initialization RNG are process-wide.
_TORCH_SETUP_LOCK = Lock()


@dataclass(frozen=True, slots=True)
class TrainConfig:
    seed: int = 7
    rounds: int = 80
    prompts_per_round: int = 8
    group_size: int = 16
    learning_rate: float = 0.01
    hidden_size: int = 32
    beta: float = 0.01
    clip_epsilon: float = 0.2
    max_operand: int = 3
    torch_threads: int = 1
    device: str = "cpu"

    def __post_init__(self) -> None:
        integer_ranges = (
            ("seed", self.seed, 0, 2**64 - 1),
            ("rounds", self.rounds, 1, None),
            ("prompts_per_round", self.prompts_per_round, 1, None),
            ("group_size", self.group_size, 2, None),
            ("hidden_size", self.hidden_size, 1, None),
            ("max_operand", self.max_operand, 0, 4),
            ("torch_threads", self.torch_threads, 1, os.cpu_count() or 1),
        )
        for name, value, lower, upper in integer_ranges:
            if type(value) is not int or value < lower or (upper is not None and value > upper):
                bounds = f"from {lower} to {upper}" if upper is not None else f"at least {lower}"
                raise ValueError(f"{name} must be an integer {bounds}")
        for name in ("learning_rate", "beta", "clip_epsilon"):
            value = getattr(self, name)
            try:
                finite = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"{name} must be a finite number")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.beta < 0:
            raise ValueError("beta must be nonnegative")
        if not 0 <= self.clip_epsilon < 1:
            raise ValueError("clip_epsilon must be in [0, 1)")
        if self.device != "cpu":
            raise ValueError("device must be 'cpu' for the reference trainer")


class _AdditionPolicy(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        options = {"device": _CPU, "dtype": torch.float32}
        self.embedding = nn.Embedding(_DIGIT_COUNT + 2, hidden_size, **options)
        self.recurrent = nn.GRU(hidden_size, hidden_size, batch_first=True, **options)
        self.head = nn.Linear(hidden_size, _DIGIT_COUNT, **options)

    def forward(self, prompt_ids: Tensor) -> Tensor:
        hidden, _ = self.recurrent(self.embedding(prompt_ids))
        return self.head(hidden[:, -1])


def _task(max_operand: int) -> tuple[Tensor, Tensor]:
    pairs = list(product(range(max_operand + 1), repeat=2))
    prompts = torch.tensor([(a, _PLUS, b, _EQUALS) for a, b in pairs], device=_CPU)
    answers = torch.tensor([a + b for a, b in pairs], device=_CPU)
    return prompts, answers


@torch.no_grad()
def _evaluate(policy: _AdditionPolicy, prompts: Tensor, answers: Tensor) -> dict[str, Any]:
    logits = policy(prompts)
    correct_probabilities = logits.softmax(dim=-1).gather(1, answers.unsqueeze(1))
    return {
        "scope": "training_task",
        "prompt_count": len(prompts),
        "expected_reward": correct_probabilities.mean().item(),
        "greedy_accuracy": (logits.argmax(dim=-1) == answers).float().mean().item(),
    }


def _step(
    policy: _AdditionPolicy,
    reference: _AdditionPolicy | None,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    config: TrainConfig,
    prompts: Tensor,
    answers: Tensor,
) -> tuple[float, float, int]:
    """Own complete [prompt, group, token] tensors under one policy version.

    The only completion token is sampled from all ten digits at temperature one.
    The length cap ends every completion. A single update consumes the entire
    round, so the behavior policy and the pre-update policy share a version.
    """
    with torch.no_grad():
        distribution = policy(prompts).log_softmax(dim=-1)
        completions = torch.multinomial(
            distribution.exp(), config.group_size, replacement=True, generator=generator
        )
        behavior = distribution.gather(1, completions).unsqueeze(-1)
        rewards = (completions == answers.unsqueeze(-1)).float()
        reference_logprobs = None
        if reference is not None:
            reference_logprobs = (
                reference(prompts).log_softmax(dim=-1).gather(1, completions).unsqueeze(-1)
            )

    current = policy(prompts).log_softmax(dim=-1).gather(1, completions).unsqueeze(-1)
    loss = grpo_loss(
        current,
        behavior,
        group_advantages(rewards),
        torch.ones_like(behavior, dtype=torch.bool),
        reference_logprobs=reference_logprobs,
        clip_epsilon=config.clip_epsilon,
        beta=config.beta,
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in policy.parameters()):
        raise FloatingPointError("optimizer step aborted after a nonfinite or missing gradient")
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in policy.parameters()):
        raise FloatingPointError("optimizer produced nonfinite policy parameters")
    return loss.item(), rewards.mean().item(), completions.numel()


def _read_resume(path: Path, config: TrainConfig) -> dict[str, Any]:
    snapshot = load_checkpoint(path)
    stored_config = snapshot["config"]
    config_values = asdict(config)
    if not isinstance(stored_config, dict) or stored_config.keys() != config_values.keys():
        raise ValueError("resume checkpoint has an invalid configuration")
    try:
        previous_config = TrainConfig(**stored_config)
    except ValueError as exc:
        raise ValueError("resume checkpoint has an invalid configuration") from exc
    for name, value in config_values.items():
        if name != "rounds" and value != stored_config[name]:
            raise ValueError(f"resume configuration mismatch for {name}")
    round_number = snapshot["completed_rounds"]
    if type(round_number) is not int or round_number < 0:
        raise ValueError("resume checkpoint has an invalid completed round")
    policy_version = snapshot["policy_version"]
    if type(policy_version) is not int or policy_version != round_number:
        raise ValueError("resume checkpoint policy_version must equal completed_rounds")
    if previous_config.rounds < round_number:
        raise ValueError("resume checkpoint configuration rounds are behind the completed round")
    if config.rounds < round_number:
        raise ValueError("resume rounds must be at least the number of completed rounds")
    if (snapshot["reference"] is None) != (config.beta == 0):
        raise ValueError("resume checkpoint has incompatible reference state")
    metrics_bytes = snapshot["metrics_bytes"]
    if type(metrics_bytes) is not int or metrics_bytes < 0:
        raise ValueError("resume checkpoint has an invalid metrics offset")
    return snapshot


def _run(
    config: TrainConfig, directory: Path, resume: dict[str, Any] | None, in_place: bool
) -> dict[str, Any]:
    checkpoint_path = directory / "checkpoint.pt"
    metrics_path = directory / "metrics.jsonl"
    summary_path = directory / "summary.json"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        policy = _AdditionPolicy(config.hidden_size)
    reference = copy.deepcopy(policy).requires_grad_(False).eval() if config.beta > 0 else None
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    generator = torch.Generator(device=_CPU).manual_seed(config.seed)
    prompts, answers = _task(config.max_operand)

    completed = 0
    metrics_bytes = 0
    if resume is None:
        run_id = uuid4().hex
        initial = _evaluate(policy, prompts, answers)
    else:
        run_id = resume["run_id"]
        initial = resume["initial_evaluation"]
        completed = resume["completed_rounds"]
        metrics_bytes = resume["metrics_bytes"] if in_place else 0
        try:
            policy.load_state_dict(resume["model"])
            optimizer.load_state_dict(resume["optimizer"])
            generator.set_state(resume["rng_state"])
            if reference is not None:
                reference.load_state_dict(resume["reference"])
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("resume checkpoint contains invalid training state") from exc

    config_values = asdict(config)
    reference_state = reference.state_dict() if reference is not None else None

    def commit_round() -> None:
        save_checkpoint(
            checkpoint_path,
            {
                "config": config_values,
                "completed_rounds": completed,
                "policy_version": completed,
                "model": policy.state_dict(),
                "optimizer": optimizer.state_dict(),
                "reference": reference_state,
                "rng_state": generator.get_state(),
                "initial_evaluation": initial,
                "run_id": run_id,
                "metrics_bytes": metrics_bytes,
            },
        )

    if not in_place:
        commit_round()
    with open_metrics(metrics_path, metrics_bytes, run_id, completed) as metrics:
        for round_number in range(completed + 1, config.rounds + 1):
            ids = torch.randint(
                len(prompts), (config.prompts_per_round,), generator=generator, device=_CPU
            )
            loss, sampled_reward, trained_tokens = _step(
                policy, reference, optimizer, generator, config, prompts[ids], answers[ids]
            )
            completed = round_number
            metrics_bytes = append_metric(
                metrics,
                {
                    "timestamp_monotonic": time.monotonic(),
                    "run_id": run_id,
                    "round": completed,
                    "behavior_policy_version": completed - 1,
                    "policy_version": completed,
                    "policy_lag": 0,
                    "sampled_reward": sampled_reward,
                    "loss": loss,
                    "trained_tokens": trained_tokens,
                },
            )
            commit_round()

    summary = {
        "run_id": run_id,
        "config": config_values,
        "completed_rounds": completed,
        "policy_version": completed,
        "trained_tokens": completed * config.prompts_per_round * config.group_size,
        "initial_evaluation": initial,
        "final_evaluation": _evaluate(policy, prompts, answers),
        "checkpoint_path": str(checkpoint_path),
        "metrics_path": str(metrics_path),
        "summary_path": str(summary_path),
        "runtime": {
            "fluxrl": __version__,
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "platform": platform.platform(),
            "device": config.device,
            "torch_threads": config.torch_threads,
        },
    }
    save_summary(summary_path, summary)
    return summary


def train(config: TrainConfig, output_dir: Path, resume: Path | None = None) -> dict[str, Any]:
    """Train to the configured round count and return a JSON-serializable summary.

    Resume in-place from the latest checkpoint to keep committed metrics. An
    external checkpoint starts a new log segment in a fresh output directory.
    """
    directory = Path(output_dir).resolve()
    source = Path(resume).resolve(strict=True) if resume is not None else None
    in_place = source == directory / "checkpoint.pt"
    snapshot = _read_resume(source, config) if source is not None and not in_place else None

    with lock_output(directory):
        for name in ("checkpoint.pt", "metrics.jsonl", "summary.json"):
            path = directory / name
            if path.is_symlink() or (path.exists() and (not in_place or not path.is_file())):
                raise FileExistsError(f"run output already exists in {directory}")
        if in_place:
            snapshot = _read_resume(source, config)

        with _TORCH_SETUP_LOCK:
            previous_threads = torch.get_num_threads()
            try:
                torch.set_num_threads(config.torch_threads)
                return _run(config, directory, snapshot, in_place)
            finally:
                torch.set_num_threads(previous_threads)
