"""Atomic causal trainer state, deliberately distinct from arithmetic checkpoints."""

import pickle
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fluxrl.training.checkpoint import _atomic_write, lock_output

if TYPE_CHECKING:
    from fluxrl.training.causal import CausalLMTrainer


def _architecture(trainer: "CausalLMTrainer") -> dict:
    config = getattr(trainer.model, "config", None)
    return {
        "class": type(trainer.model).__module__ + "." + type(trainer.model).__qualname__,
        "config": config.to_dict() if config is not None else None,
        # Optimizer state is restored by parameter order. Model config alone
        # cannot detect changed freezing or silent precision conversions.
        "parameters": [
            (name, tuple(value.shape), str(value.dtype), value.requires_grad)
            for name, value in trainer.model.named_parameters()
        ],
        "buffers": [
            (name, tuple(value.shape), str(value.dtype))
            for name, value in trainer.model.named_buffers()
        ],
    }


def save(trainer: "CausalLMTrainer", path: Path) -> None:
    state = {
        "kind": "fluxrl-causal-lm",
        "format_version": 1,
        "config": asdict(trainer.config),
        "architecture": _architecture(trainer),
        "policy_version": trainer.policy_version,
        "model": trainer.model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "reference": trainer.reference.state_dict() if trainer.reference is not None else None,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(trainer.device)
        if trainer.device.type == "cuda"
        else None,
    }
    with lock_output(path.parent):
        _atomic_write(path, lambda stream: torch.save(state, stream))


def load(trainer: "CausalLMTrainer", path: Path) -> None:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ValueError("unreadable causal trainer checkpoint") from exc
    required = {"model", "optimizer", "reference", "rng_state", "cuda_rng_state"}
    if (
        not isinstance(state, dict)
        or state.get("kind") != "fluxrl-causal-lm"
        or state.get("format_version") != 1
        or not required <= state.keys()
    ):
        raise ValueError("incompatible causal trainer checkpoint")
    if state.get("config") != asdict(trainer.config):
        raise ValueError("causal trainer checkpoint configuration mismatch")
    if state.get("architecture") != _architecture(trainer):
        raise ValueError("causal model architecture mismatch")
    version = state.get("policy_version")
    if type(version) is not int or version < 0:
        raise ValueError("invalid checkpoint policy version")
    if (state["reference"] is None) != (trainer.reference is None):
        raise ValueError("incompatible frozen reference checkpoint")
    if (state["cuda_rng_state"] is None) != (trainer.device.type != "cuda"):
        raise ValueError("checkpoint device type differs; exact recovery requires the same type")
    # Once loading begins, any partial failure must leave the trainer unusable.
    trainer._failed = True
    try:
        trainer.model.load_state_dict(state["model"], strict=True)
        trainer.optimizer.load_state_dict(state["optimizer"])
        if trainer.reference is not None:
            trainer.reference.load_state_dict(state["reference"], strict=True)
        models = [trainer.model] + ([trainer.reference] if trainer.reference is not None else [])
        if not trainer._finite_state() or any(
            not torch.isfinite(p).all() for model in models for p in model.parameters()
        ):
            raise ValueError("nonfinite parameters or optimizer state in checkpoint")
        torch.set_rng_state(state["rng_state"])
        if trainer.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng_state"], trainer.device)
    except (KeyError, TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("invalid causal training state; restore a valid checkpoint") from exc
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.policy_version = version
    trainer._failed = False
