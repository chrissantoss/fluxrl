# Milestone 1 CPU validation

Executed 2026-11-27 America/Toronto (the container run crossed into 2026-11-28 UTC).
These are functional correctness results from one seed on a tiny initialized
GRU. There are no GPU, throughput, held-out accuracy, or pretrained-model claims.

## Observed results

| Metric | Initial | After 80 rounds |
| --- | ---: | ---: |
| Mean probability of the correct answer (expected reward) | 0.1003587097 | 0.9400501251 |
| Greedy accuracy across the 16 training-task prompts | 0.0625 | 1.0 |
| Useful completion tokens consumed by updates | 0 | 10,240 |
| Published policy version | 0 | 80 |

The same summary values were observed on the local Mac and in the Linux arm64
container. This does not establish cross-platform bitwise reproducibility in
general. Exact resume checks compare runs inside the same environment.

## Commands actually executed

| Command | Observed result |
| --- | --- |
| `uv sync --locked` / locked command environment synchronization | Python 3.12.7, PyTorch 2.15.0, macOS arm64 |
| `uv run --locked fluxrl doctor` | CPU available; CUDA build null, zero CUDA devices; GPU integration unverified |
| `uv run --locked pytest -q` | 84 passed in 1.89 s |
| `uv run --locked ruff check src tests` | All checks passed |
| `uv run --locked ruff format --check src tests` | 11 files already formatted |
| `uv build` | Built wheel and source distribution |
| `bash scripts/smoke.sh --output-dir runs/milestone-1-verified` | 80 rounds, finite metrics, summary/checkpoint written |
| `docker build -t fluxrl:cpu .` | Built successfully using pinned base image digests and CPU lock |
| `docker run --rm fluxrl:cpu` | Python 3.12.16, PyTorch 2.15.0+cpu, Linux aarch64; no CUDA |
| `docker run --rm fluxrl:cpu fluxrl train --config configs/smoke.yaml` | Same fit-task summary values as the local run |
| `docker run --rm fluxrl:cpu uv run --locked pytest -q` | 84 passed in 6.98 s |

Test duration is recorded for audit only, not as a performance benchmark. Tests
cover independent scalar loss/finite-difference gradient parity, constant and
overflowing rewards, padding, clipping, frozen KL reference, group completeness,
invalid config, restart equivalence, inconsistent versions and log recovery.

An independent reviewer also killed a subprocess after metric row 12 was durable
but the checkpoint still held round 11. Resuming produced 80 complete rows and
matched an uninterrupted run's final summary. This was a manual process-kill
check; the automated suite covers interrupted log tails and exact resume state.

## Artifacts

- [summary.json](summary.json): real local-run summary; artifact paths made
  relative to the repository, numerical fields unchanged.
- [metrics.jsonl](metrics.jsonl): all 80 original local metric records.
- [config.yaml](config.yaml): exact smoke settings.
- [environment.json](environment.json): observed local environment.
- [container-summary.json](container-summary.json) and
  [container-environment.json](container-environment.json): actual container
  outputs. Paths inside the removed container describe ephemeral artifacts.
- [source-sha256.json](source-sha256.json): code/config/lock hashes for this run.

The local checkpoint remains under `runs/milestone-1-verified/` and is deliberately
excluded from the small evidence bundle. Run IDs and monotonic timestamps differ
between invocations. No multi-seed learning claim is made.

## Remaining gate

Run the [single-GPU proposal](../../docs/gpu-smoke.md) on approved NVIDIA resources.
CUDA/vLLM weight reload, peak VRAM, pretrained-model behavior, TensorRT parity,
Triton parity and multi-GPU collectives remain unverified. The candidate GPU
environment is intentionally distinct from this CPU lockfile.
