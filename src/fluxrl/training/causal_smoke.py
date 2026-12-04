"""Two CPU GRPO updates on a random tiny transformer, without model downloads."""

import time
from pathlib import Path

import torch

from fluxrl.contracts import Rollout, ScoredRollout
from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer
from fluxrl.training.checkpoint import append_metric, lock_output, save_summary
from fluxrl.training.trainer import _TORCH_SETUP_LOCK


@torch.no_grad()
def _sample_groups(trainer: CausalLMTrainer) -> list[list[ScoredRollout]]:
    """Sample unfiltered temperature-one completions; terminal EOS remains valid."""
    groups = []
    for index, prompt in enumerate(((1, 2), (1, 3, 4))):
        group = []
        group_id = f"v{trainer.policy_version}-p{index}"
        for member in range(trainer.config.group_size):
            completion, behavior = [], []
            for _ in range(4):
                inputs = torch.tensor([list(prompt) + completion], dtype=torch.long)
                logits = trainer.model(input_ids=inputs, use_cache=False).logits[0, -1]
                logprobs = logits.float().log_softmax(-1)
                token = torch.multinomial(logprobs.exp(), 1).item()
                completion.append(token)
                behavior.append(logprobs[token].item())
                if token == 0:
                    break
            row = Rollout(
                prompt_id=f"p{index}",
                group_id=group_id,
                request_id=f"{group_id}-{member}",
                policy_version=trainer.policy_version,
                prompt_ids=prompt,
                completion_ids=tuple(completion),
                completion_mask=(True,) * len(completion),
                behavior_logprobs=tuple(behavior),
                termination="eos" if completion[-1] == 0 else "length",
                created_at_monotonic=time.monotonic(),
            )
            group.append(ScoredRollout(row, float(completion[0] % 2 == 0)))
        groups.append(group)
    return groups


def run_smoke(output_dir: Path) -> dict:
    """Write a bounded correctness smoke to a fresh, previously nonexistent directory."""
    try:
        from transformers import AutoModelForCausalLM, GPT2Config
    except ImportError as error:
        raise ValueError(
            "lm-smoke requires Transformers; install with `uv sync --extra llm` "
            "or `pip install 'fluxrl[llm]'`"
        ) from error

    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    with _TORCH_SETUP_LOCK, torch.random.fork_rng(devices=[]):
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            torch.random.default_generator.manual_seed(7)
            model = AutoModelForCausalLM.from_config(
                GPT2Config(
                    vocab_size=16,
                    n_positions=32,
                    n_embd=16,
                    n_layer=1,
                    n_head=2,
                    resid_pdrop=0.0,
                    embd_pdrop=0.0,
                    attn_pdrop=0.0,
                    bos_token_id=1,
                    eos_token_id=0,
                    pad_token_id=0,
                )
            ).to(device="cpu", dtype=torch.float32)
            trainer = CausalLMTrainer(
                model,
                CausalLMConfig(
                    pad_token_id=0,
                    eos_token_ids=(0,),
                    group_size=4,
                    microbatch_size=3,
                ),
            )
            records = []
            with lock_output(directory), (directory / "metrics.jsonl").open("xb") as metrics:
                for round_number in range(1, 3):
                    groups = _sample_groups(trainer)
                    before = [parameter.detach().clone() for parameter in model.parameters()]
                    result = trainer.step(groups)
                    delta = (
                        sum(
                            (parameter.detach().double() - previous.double()).square().sum().item()
                            for parameter, previous in zip(model.parameters(), before, strict=True)
                        )
                        ** 0.5
                    )
                    if delta <= 0:
                        raise RuntimeError("smoke fixture failed to produce a parameter update")
                    record = {"round": round_number, "parameter_delta_l2": delta, **result}
                    append_metric(metrics, record)
                    records.append(record)
            # Checkpoint saving owns its lock. Fresh-directory claiming above
            # prevents another smoke invocation from replacing these artifacts.
            trainer.save_checkpoint(directory / "checkpoint.pt")
            summary = {
                "scope": "CPU causal-LM training correctness smoke",
                "seed": 7,
                "model": "randomly initialized tiny GPT-2",
                "pretrained_weights": False,
                "tokenizer": "synthetic token IDs; no text tokenizer",
                "reward": "1 if the first generated token ID is even, otherwise 0",
                "reward_purpose": "toy reward to verify gradient plumbing; no quality claim",
                "generation": {"temperature": 1.0, "filters": None, "max_completion_tokens": 4},
                "completed_rounds": 2,
                "policy_version": trainer.policy_version,
                "trained_tokens": sum(record["trained_tokens"] for record in records),
                "gpu_integration_verified": False,
                "runtime": {"device": "cpu", "pytorch": str(torch.__version__), "torch_threads": 1},
                "checkpoint_path": str(directory / "checkpoint.pt"),
                "metrics_path": str(directory / "metrics.jsonl"),
                "summary_path": str(directory / "summary.json"),
            }
            with lock_output(directory):
                save_summary(directory / "summary.json", summary)
            return summary
        finally:
            torch.set_num_threads(previous_threads)
