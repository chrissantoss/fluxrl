# Contributing to FluxRL

FluxRL is in early development. The CPU GRPO reference and causal-LM trainer
are implemented; the GPU pipeline and adaptive controller are planned.

## Development setup

Use Python 3.12 and uv from the repository root:

```sh
uv sync --locked
uv run --locked fluxrl doctor
```

The development environment includes pytest, Ruff, and Transformers. CPU tests
use locally initialized models and do not download pretrained weights.

## Checks

Run the relevant tests during development and these checks before submitting a
code change:

```sh
uv run --locked pytest -q
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv build
```

For changes to training, sampling, or persistence, also run the corresponding
smoke:

```sh
bash scripts/smoke.sh
uv run --locked --extra llm fluxrl lm-smoke
```

Both commands create new directories under `runs/`. For documentation changes,
check commands against the CLI and ensure relative links resolve to files
included in Git.

## Changes and results

- Keep changes focused and describe the behavior they change and how it was
  checked. Add regression tests for changes to training or recovery semantics.
- Preserve complete prompt groups, explicit policy versions, and the documented
  [GRPO objective](docs/objective.md). Changing microbatch size must preserve the
  effective update.
- Keep local environments, credentials, generated runs, model weights, and
  build outputs out of Git. A tracked `.env.example` must contain placeholders
  only.
- Put small, reproducible result bundles in `results/`, with commands,
  configuration, environment, source revision or hashes, and measured outcomes.
  Preserve historical evidence; record new runs in a separate bundle.
- Separate measured CPU behavior from GPU proposals. Label synthetic rewards
  and injected delays, and report failed checks and limitations alongside results.
- Follow the [GPU validation proposal](docs/gpu-smoke.md) for hardware work.
  Establish resource access and a spending limit before paid experiments.

FluxRL is licensed under the [MIT License](LICENSE).
