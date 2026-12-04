# Causal-LM CPU validation

Executed 2026-11-29 America/Toronto (2026-11-30 UTC). This is a correctness run of
a randomly initialized tiny GPT-2 using synthetic token IDs. No pretrained
weights, external tokenizer, NVIDIA execution or quality benchmark is involved.

The final smoke completed two actual autoregressive rollout/update rounds,
advanced policy versions `0 → 1 → 2`, and trained on 60 valid completion tokens.
Both rounds made a measured nonzero parameter change: L2 deltas
0.06036050009901055 and 0.041933797046211. Group size is four, microbatch size
three, and the final partial microbatch is included. Seed, model/training
configuration and runtime versions are stored alongside the results.

| Command | Observed result |
| --- | --- |
| `uv run --locked pytest -q` | 165 passed in 3.85 seconds after final review fixes |
| `uv run --locked ruff check src tests` | Passed |
| `uv run --locked ruff format --check src tests` | 18 files already formatted |
| `uv build --offline` | Wheel and source distribution built after final fixes |
| `uv run --locked --extra llm fluxrl lm-smoke --output-dir runs/causal-lm-verified-20261129` | Two rounds, 60 tokens, real updates, checkpoint and metrics written |
| `bash scripts/smoke.sh` | Original 80-round arithmetic smoke retained expected reward 0.9400501251 |
| `uv run --locked fluxrl doctor` | CPU available; no CUDA build/device |

Tests cover independent prefix replay, EOS/padding, unequal lengths, singleton
and uneven microbatches, frozen reference, exact same-environment recovery,
failure containment, and the unchanged arithmetic trainer. Independent review
found two issues that were reproduced with failing tests and fixed: premature
FP32 score conversion erasing large-offset reward differences, and checkpoint
loads accepting changed precision or trainable parameter subsets.

- `summary.json`: real smoke summary, with artifact paths made repository-relative.
- `metrics.jsonl`: original per-round smoke records.
- `config.json`: model and trainer settings extracted from the actual checkpoint.
- `environment.json`: observed Python, PyTorch, Transformers and CUDA availability.
- `source-sha256.json`: source, tests, package and lockfile hashes for this run.

The checkpoint stays under `runs/causal-lm-verified-20261129/` and is not copied
into this small evidence bundle. The remaining boundary is vLLM generation and
immutable model/tokenizer export/reload, followed by the approved hardware smoke.
