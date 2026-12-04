# FluxRL

An experimental runtime for adaptive GPU scheduling in LLM post-training.

FluxRL aims to improve training throughput by measuring generation, reward
scoring, and optimization, then adjusting scheduling as bottlenecks change.
The current implementation provides a tested CPU GRPO reference and a causal-LM
trainer. GPU workers and adaptive scheduling are the next development stages.

## Status

| Component | Status |
| --- | --- |
| PyTorch GRPO objective, rollout validation, and arithmetic training | Implemented and CPU-tested |
| Causal-LM token replay, microbatching, and checkpoint recovery | Implemented and CPU-tested with a tiny random transformer |
| vLLM generation and versioned model/tokenizer snapshots | Next integration |
| TensorRT reward inference and Triton loss kernels | Planned |
| Multi-GPU runtime, telemetry, and adaptive controller | Planned |

Pretrained-model integration and NVIDIA execution remain unverified. No GPU
speedup or held-out language-model quality result has been measured.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Run these commands from
the repository root. The examples run on CPU and download no model weights.

```sh
uv sync --locked
uv run --locked fluxrl doctor
bash scripts/smoke.sh
```

The arithmetic smoke trains a tiny, locally initialized GRU on single-digit
addition for 80 rounds. Each round samples 16 one-token answers for each of
8 prompts, scores exact answers, and performs a GRPO update.

Each invocation creates a fresh directory under `runs/` containing:

| File | Contents |
| --- | --- |
| `metrics.jsonl` | Per-round training measurements |
| `checkpoint.pt` | Model, optimizer, reference, RNG, and round state |
| `summary.json` | Configuration and final evaluation |

To exercise the causal-LM trainer with a tiny random transformer:

```sh
uv run --locked --extra llm fluxrl lm-smoke
```

This completes two autoregressive sampling and training rounds using synthetic
token IDs and a toy reward. It checks the training machinery; it does not
evaluate language quality. See the [causal-LM guide](docs/causal-lm.md) for the
library API and recovery limitations.

## Resume an arithmetic run

Choose an explicit output directory for the initial run:

```sh
bash scripts/smoke.sh --output-dir runs/example
```

Copy `configs/smoke.yaml` to a local configuration file, increase `rounds`, and
keep the other settings unchanged. Then resume from the saved checkpoint:

```sh
uv run --locked fluxrl train --config path/to/continued.yaml \
  --output-dir runs/example --resume runs/example/checkpoint.pt
```

`rounds` is the total target. An in-place resume preserves committed metrics and
removes an incomplete tail beyond the checkpoint. Checkpoints use atomic file
replacement and a single-writer directory lock. Recovery is supported at round
boundaries; distributed worker-crash recovery is not implemented.

## Architecture

The target system separates the learning pipeline from a scheduling feedback
loop:

```mermaid
flowchart TD
    P[Prompts] --> S[Scheduler]
    S --> G[vLLM generation]
    G --> Q[Bounded queue of complete groups]
    Q --> R[Task reward or TensorRT reward model]
    R --> T[PyTorch trainer with Triton loss]
    T --> W[Versioned model snapshots]
    W --> G
    G -. metrics .-> M[Telemetry]
    R -. metrics .-> M
    T -. metrics .-> M
    Q -. queue depth .-> M
    M --> C[Adaptive controller]
    C --> S
```

The implemented CPU paths run synchronously in one process. Each update consumes
complete groups from one policy version. The causal-LM trainer computes
group-relative advantages before splitting computation into microbatches,
preserving the effective training batch and equal per-sequence weighting.

The planned controller will adjust concurrency, batching, and queue admission
within memory and policy-lag limits. Its evaluation will compare useful trained
tokens per second against the same GPU stack with fixed scheduling, including
weight synchronization and reconfiguration costs.

See the [design decisions](docs/decisions.md) and
[GRPO objective](docs/objective.md) for the current contracts.

## Validation

The saved CPU evidence records commands, environments, metrics, and source hashes:

| Run | Observed result | Scope |
| --- | --- | --- |
| [Arithmetic reference](results/milestone-1/README.md) | Expected reward increased from 0.1004 to 0.9401 over 80 rounds | One seed, evaluated on the same 16 training-task prompts |
| [Causal-LM smoke](results/causal-lm/README.md) | Two real updates, policy versions 0 → 1 → 2, 60 completion tokens | Random tiny GPT-2, synthetic token IDs, CPU only |

Tests cover independent loss and gradient comparisons, clipping, padding,
complete-group admission, microbatch equivalence within declared tolerances,
and same-environment model/optimizer/RNG recovery. CPU results do not establish
GPU parity or held-out generalization.

```sh
uv run --locked pytest -q
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv build
```

## CPU container

The Dockerfile uses digest-pinned Python and uv images and installs from
`uv.lock` with CPU-only Linux PyTorch wheels.

```sh
docker build -t fluxrl:cpu .
docker run --rm fluxrl:cpu
docker run --rm fluxrl:cpu fluxrl train --config configs/smoke.yaml
```

The default command reports the environment. Training artifacts in an unmounted
container are ephemeral; bind-mount an output directory to retain them.

## Roadmap

1. Publish immutable model/tokenizer snapshots and integrate vLLM generation.
2. Validate two complete training rounds, reload parity, recovery, and memory
   headroom on one NVIDIA GPU.
3. Implement TensorRT reward inference and Triton loss kernels with parity tests.
4. Establish a two-GPU static baseline and stage telemetry.
5. Add bounded scheduling adjustments and evaluate them under changing workloads.

The [single-GPU proposal](docs/gpu-smoke.md) defines the next hardware checks.
The [compatibility matrix](docs/compatibility.md) records an unverified candidate
stack; the local CPU lockfile must not replace a matched CUDA/PyTorch/vLLM
environment. The [related-work review](docs/related_work.md) describes the
experimental context and comparison criteria.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, checks, and guidance
on reproducible results. Keep generated runs and model artifacts local; publish
small, documented evidence bundles under `results/`.

## License

FluxRL is licensed under the [MIT License](LICENSE).
