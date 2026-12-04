# Causal-LM training slice

The first LLM training component is implemented: `CausalLMTrainer` performs one
synchronous GRPO optimizer update from complete groups of `ScoredRollout`
records. The existing arithmetic trainer remains the original CPU fixture.
The new smoke uses an actual, tiny GPT-2 transformer initialized locally with
random weights. It downloads no model or tokenizer.

## Run the correctness smoke

```sh
uv sync --locked --extra llm
uv run --locked --extra llm fluxrl lm-smoke
```

An optional `--output-dir runs/my-lm-smoke` must name a directory that does not
already exist. The command writes `metrics.jsonl`, `checkpoint.pt` and
`summary.json`. Two prompts each receive four serial autoregressive completions
per round, capped at four tokens. Sampling uses the full vocabulary at
temperature one. Token 0 is EOS and padding; terminal EOS is part of the loss.
The deterministic toy reward is one when the first sampled token ID is even,
otherwise zero. Both rounds must make a measured parameter update.

This checks sampling, replay, gradients, and persistence. The synthetic token
IDs and random tiny model do not measure language quality, pretrained-model
learning, GPU performance, or the eventual task reward. Transformers is optional
at runtime (`fluxrl[llm]`) and included in the development test environment.

## Use a local causal model

```python
from pathlib import Path

from transformers import AutoModelForCausalLM
from fluxrl.training.causal import CausalLMConfig, CausalLMTrainer

model = AutoModelForCausalLM.from_pretrained(
    "/absolute/path/to/local/model", local_files_only=True,
).float()
trainer = CausalLMTrainer(model, CausalLMConfig(
    pad_token_id=0,          # use this model/tokenizer's actual IDs
    eos_token_ids=(0,),
    group_size=4,
    microbatch_size=1,
    learning_rate=1e-5,
    beta=0.0,
))
# scored_groups is a list of complete lists of ScoredRollout records.
# Generation/tokenization belongs to the caller; retain the actual sampled
# tokens and behavior log-probabilities from the current policy version.
metrics = trainer.step(scored_groups)
trainer.save_checkpoint(Path("runs/local-model/checkpoint.pt"))
```

Every group must have the configured size, matching prompt tokens and a single
current policy version. Group IDs and request IDs must be unique within the
round. The trainer rejects stale, mixed-version, incomplete and malformed groups
before backward. Scores must be finite. This interface intentionally does not
infer grouping or retokenize text.

## Token and loss contract

For a prompt of length `p`, completion token `j` is predicted by logits at
position `p+j-1`. Replay concatenates the prompt and valid completion, then
right-pads whole sequences. Attention masks come from lengths, so a valid EOS
is never removed merely because its ID equals the padding ID. Prompt positions
and trailing padding do not contribute to loss. EOS termination must end at the
first configured EOS; length termination cannot contain an EOS. There is no
silent token truncation to fit context or vocabulary limits.

The model receives explicit attention masks with `use_cache=False`. Dropout is
disabled with evaluation mode while autograd stays enabled. Completion logits
are selected before FP32 log-softmax; FP64 stays FP64 for numerical checks.
`completion_logprobs` returns log-probabilities and a boolean completion mask,
and restores the caller's module modes when used independently.

Advantages are computed over each complete group before microbatching. Incoming
Python scores are normalized in FP64 before converting the advantages to the
model's working precision, preserving small differences around large offsets.
`grpo_sequence_losses` shares the original oracle's clipped objective and
optional frozen-reference KL. Each sequence contributes its mean valid-token
loss divided by the total number of completions in the round. Consequently,
singleton microbatches, unequal lengths and partial final microbatches retain
the same objective. One optimizer step advances the policy version once.

The trainer uses AdamW with zero weight decay. `beta > 0` copies the initial
model into a frozen reference, with the associated extra memory cost. Model
parameters must be FP32 (FP64 is supported for checks). This slice does not
implement autocast, gradient scaling, distributed models or quantized training.
CUDA placement is accepted by the library but remains unverified on hardware;
all reported checks here run on CPU. FP32 microbatch reductions need numerical
tolerances; bitwise identity across batch sizes or devices is not promised.

## Recovery and failure behavior

`save_checkpoint` atomically replaces a training-state file under a directory
lock. `load_checkpoint` restores policy, optimizer, optional frozen reference,
policy version and PyTorch RNG state into an already constructed trainer with
matching architecture and configuration. Parameter order, shapes, dtypes and
trainability are also checked before loading optimizer state; precision changes
and different frozen parameter subsets cannot silently inherit old momentum.
CPU and CUDA device types must match.
The schema is tagged `fluxrl-causal-lm` and rejects arithmetic checkpoints.
PyTorch RNG state is process-wide: use a dedicated training process when other
work also consumes that RNG. Tokenization and any separate caller-owned RNG or
data cursor are outside this trainer checkpoint.

Invalid input and nonfinite gradients prevent the optimizer step. An optimizer
failure, nonfinite optimizer state, or a partially failed state restoration
disables the trainer until a valid checkpoint is loaded. There is no expensive
full-model rollback copy on every update. A checkpoint is not an immutable
Hugging Face export, and this library does not implement metrics-log recovery
or multi-process coordination for the future LLM runner.

## Next boundary

The next component is the vLLM adapter and immutable model/tokenizer snapshot
publication. It must verify actual behavior log-probabilities and weight reloads
against this trainer, then run the prepared single-GPU checks. TensorRT, Triton,
telemetry and adaptive control remain later work. See [GPU smoke](gpu-smoke.md).

API references checked during implementation: [AutoModelForCausalLM](https://huggingface.co/docs/transformers/en/model_doc/auto#transformers.AutoModelForCausalLM),
[GPT-2 forward contract](https://huggingface.co/docs/transformers/en/model_doc/gpt2#transformers.GPT2LMHeadModel),
and [local model loading](https://huggingface.co/docs/transformers/en/main_classes/model#transformers.PreTrainedModel.from_pretrained).
