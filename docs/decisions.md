# Design decisions

## Keep a small CPU reference

The arithmetic smoke uses a locally initialized GRU, a fixed arithmetic task,
and an exact-answer reward. It exercises real sampling, gradients, optimizer
updates, and restart behavior in a quick test with no model downloads. The
causal-LM smoke applies the same objective to variable-length completions
from a tiny randomly initialized GPT-2 using synthetic token IDs and a toy
reward. These runs establish functional correctness. The arithmetic
evaluation covers the same finite task used for training. GPU performance and
pretrained-model learning remain unmeasured. [Arithmetic evidence](../results/milestone-1/README.md) ·
[Causal-LM evidence](../results/causal-lm/README.md)

Python 3.12 and the CPU dependency lock define the development environment.
The CPU Docker image uses digest-pinned base images and the same lock. The
candidate NVIDIA environment uses a separate vendor stack that requires
validation on hardware. [GPU compatibility](compatibility.md)

## Use sequence-normalized GRPO

Normalize each prompt group's rewards with the population standard deviation.
Constant rewards produce zero advantage. Use the clipped policy ratio and an
optional sampled-token k3 KL penalty against a frozen reference policy. Average
the loss over valid tokens in each completion, then give each completion equal
weight. The eager PyTorch loss is the reference for future Triton parity.
[Objective and numerical conventions](objective.md)

Compute advantages from complete groups before splitting the round into
microbatches. Each microbatch contributes its sum of per-completion losses
divided by the total number of completions in the round. This preserves the
objective across microbatch sizes, variable sequence lengths, and a partial
final microbatch. Floating-point reductions are compared with numerical
tolerances. [Causal-LM token and loss contract](causal-lm.md#token-and-loss-contract)

## Update synchronously

Sample complete groups from one policy version and retain sampled token IDs,
behavior log-probabilities, and termination metadata. The reference uses
temperature one with an unfiltered categorical distribution. The causal-LM
trainer rejects incomplete, stale, or mixed-version groups before backward.
Replay masks are derived from sequence lengths, so a valid EOS contributes
to the loss even when its ID is shared with padding. One successful optimizer
step advances the policy version once. [Causal-LM trainer](causal-lm.md)

The planned vLLM runner will publish the model, tokenizer, version, and content
hash as one immutable snapshot. At a round boundary, the rollout worker will
drain and restart from that snapshot. Verify sampled-token log-probabilities
and snapshot reload parity before introducing overlapping rounds.
[Single-GPU smoke plan](gpu-smoke.md#implementation-order)

## Recover at round boundaries

Checkpoints capture model and optimizer state, the optional frozen reference,
the policy version, and RNG state. Local writes use atomic file replacement
under a directory lock. The arithmetic CLI reconciles its metrics log with
the last committed round when resuming in place. The causal-LM trainer
restores into a compatible trainer and checks configuration, parameter order,
shapes, dtypes, and trainability. Its caller owns tokenization, any separate
RNG or data cursor, and metrics-log recovery. The current recovery guarantees
cover local round restarts in the same environment. Immutable rollout snapshots
and distributed crash recovery are future work.
[Causal-LM recovery contract](causal-lm.md#recovery-and-failure-behavior)

## Validate the GPU path in stages

Start with two synchronous rollout and training rounds on one NVIDIA GPU.
Check behavior log-probabilities, real updates, zero policy lag, checkpoint
reload, and observed memory headroom. TensorRT reward parity and Triton loss
parity follow before the two-GPU baseline, telemetry, and adaptive scheduling.
[GPU acceptance checks](gpu-smoke.md#acceptance-checks)

Historical evidence retains the project branding, metadata, and source hashes
recorded at the time of each run.
