# CPU GRPO reference objective

This file defines this repository's oracle, not equivalence to every GRPO
implementation. The original method is described in
[DeepSeekMath](https://arxiv.org/abs/2402.03300v3). Current
[TRL documentation](https://huggingface.co/docs/trl/grpo_trainer#loss-types)
distinguishes sequence-normalized GRPO from token-normalized and fixed-length
variants. FluxRL deliberately starts with the sequence-normalized form. Sources
checked 2026-11-27; this is an implementation choice, not a claim that it is the
best formulation for variable-length reasoning tasks.

## Shapes and definitions

Let `P` be prompts, `G >= 2` completions per prompt, `T` padded completion length.
Rewards and advantages have shape `[P,G]`; sampled-token log-probabilities and
boolean completion masks have shape `[P,G,T]`. Every completion has at least one
valid token. All groups in a tensor batch are complete and equally sized.

For each prompt, normalize rewards using the **population** standard deviation
(`correction=0`) and epsilon outside the square root:

```text
adv[p,g] = (reward[p,g] - mean_g(reward[p,:])) / (std_population(reward[p,:]) + 1e-8)
ratio[p,g,t] = exp(current_logprob[p,g,t] - behavior_logprob[p,g,t])
surrogate = min(ratio * adv, clamp(ratio, 1-epsilon, 1+epsilon) * adv)
delta = reference_logprob - current_logprob
k3 = expm1(delta) - delta
token_loss = -surrogate + beta * k3
loss = mean_p,g(sum_t(mask * token_loss) / sum_t(mask))
```

Default clipping epsilon is 0.2. `beta=0` in the pure loss API disables reference
KL; the smoke configuration uses `beta=0.01` to exercise the frozen reference.
Constant-reward groups produce zero advantage. Advantages, behavior probabilities
and reference probabilities are detached; only current probabilities receive
gradients. The reference is frozen at initialization. The k3 term is the chosen
sampled-token regularizer, not an exact vocabulary-wide KL calculation. With
off-policy samples its expectation and gradient need not equal an on-policy KL.

Half/bfloat16 inputs accumulate in FP32; FP64 is preserved for numerical checks.
Padding is sanitized before arithmetic, so ignored NaN/Inf padding cannot poison
the loss or gradients. Nonfinite valid tokens, empty completions, invalid shapes,
and overflowing exponentials/reductions are rejected explicitly. We do not clamp
the log ratio silently. Clipping ties use PyTorch's autograd conventions; finite
difference tests stay away from nondifferentiable clipping boundaries.

## Sampling and policy versions

The CPU fixture is a small GRU over arithmetic prompts `a+b=`. Each completion is
one sampled digit, with a fixed one-token budget. There is no EOS or padding in
this fixture; it ends by length. All ten digits are available, temperature is 1,
and there is no top-k/top-p processing. A reward of 1 means the digit equals the
sum, otherwise 0. Operands are drawn from `0..max_operand`, with `max_operand <= 4`.

The trainer owns tensor batches directly. It samples a complete `[P,G,1]` batch
from version `v`, retains detached behavior log-probabilities, performs one
optimizer update, and then publishes version `v+1`. No rollouts from another
version are mixed into an update. Because there is one update per rollout batch,
the ratio is 1 at the loss evaluation; clipping behavior away from 1 is exercised
by unit tests. The `Rollout`/`RolloutGroup` records separately validate metadata
for the future process boundary; they are not a queue implementation.

Evaluation enumerates the same finite arithmetic task used for training and
reports expected reward and greedy accuracy. These are fit-task checks, not
held-out generalization, pretrained-language-model quality, or GPU results.

## Validation

The [causal-LM trainer](causal-lm.md) applies this same objective to variable-length
completion tokens. Its shared `grpo_sequence_losses` helper accepts arbitrary
microbatches with already-normalized full-group advantages. The original
`grpo_loss` API still requires complete `[P,G,T]` groups. Microbatch losses are
summed and divided by the round's completion count, preserving sequence weighting.

Tests compare the vectorized loss to an independent scalar implementation and
central finite differences, plus PyTorch gradcheck. They exercise both clipped
branches, frozen inputs, unequal valid lengths, poisoned padding, degenerate
reward groups, dtype promotion, and invalid inputs. The training checks compare
checkpoint-resumed execution with uninterrupted execution, including optimizer
and RNG state. Numerical equivalence across hardware/PyTorch versions is not
promised; the lockfile and runtime metadata identify the tested environment.
