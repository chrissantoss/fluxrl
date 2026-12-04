# Single-GPU smoke test proposal

**Status: UNVERIFIED.** This proposal is for one 24 GB NVIDIA RTX 4090 on the [candidate Linux stack](compatibility.md). No GPU resources have been provisioned or used. Approval is required before paid execution. The smoke tests sequential phases on one GPU. Two-GPU DDP and NCCL weight transfer have separate acceptance runs.

## Implementation order

**Update:** the [causal-LM training slice](causal-lm.md) is now implemented and
validated with a tiny random transformer on CPU. Its new `fluxrl lm-smoke`
command includes serial PyTorch sampling for correctness. The vLLM adapter,
immutable model/tokenizer exports, and hardware checks below remain open.

Reviewed 2026-11-28 against the current source. This is a proposed next slice;
the `fluxrl train` command still runs only the CPU arithmetic fixture. The
vendor probes below do not implement the project's LLM training loop.

1. **Make the rollout/update/reload slice executable.** Keep the CPU fixture as
   the loss and recovery oracle. Add a separate causal-LM trainer using the same
   GRPO objective, with correctly shifted completion-token log-probabilities,
   EOS/truncation masks, complete-group advantages, and an effective batch that
   is unchanged by gradient accumulation. Use deterministic task reward first.
2. **Connect versioned generation.** Add the vLLM adapter and a serial process
   runner. Generate complete groups from one immutable snapshot; preserve token
   IDs, sampled-token log-probabilities, termination, request IDs and version.
   Reject incomplete or mixed-version groups before the update. Publish model,
   tokenizer, hash and version together, then restart generation on the new
   snapshot. Record drain, save, restart and warm-up time.
3. **Validate locally before reserving hardware.** Exercise token alignment,
   padding, group admission, snapshot publication and trainer recovery with
   tiny locally initialized fixtures. Keep GPU-only tests separate and explicitly
   unverified on the Mac. Recheck the candidate vendor APIs and image availability
   when implementing; the CPU lockfile must not replace the vendor CUDA stack.
4. **Run the first hardware gate.** On approved resources, record the actual
   environment and execute `v0 → v1 → v2` plus final generation. Pass acceptance
   checks 1–3 below: real updates in both rounds, policy lag zero, snapshot reload
   parity, round-boundary recovery, and at least 4 GiB measured memory headroom.
   An import check or text-generation demo alone does not satisfy this gate.
5. **Complete the remaining component gates.** Implement the learned-reward
   exporter/runner and TensorRT parity (check 4), then the Triton loss and backward
   parity (check 5). Integrate them into the same training round before proceeding
   to the two-GPU static baseline, telemetry and adaptive controller.

The original Milestone 1 hardware exit remains open. The first loop above is an
intermediate gate, not proof that TensorRT, Triton, multi-GPU execution or adaptive
scheduling works. Record pass/fail checks, configuration, source revision,
snapshot hashes, phase timings and observed memory in a new evidence bundle;
preserve the historical CPU evidence. Hardware access and a spending cap are
needed for paid execution, not for the local implementation work.

## Run configuration

| Setting | Proposed value |
| --- | --- |
| Host | Ubuntu 24.04 x86-64, NVIDIA driver 580.126.20 or newer, one otherwise idle RTX 4090. Plan for at least 32 GiB host RAM and 60 GiB free local disk for images, cached models, checkpoints and engine artifacts. |
| Policy | Pinned Qwen2.5-0.5B-Instruct revision and tokenizer from the [compatibility matrix](compatibility.md#policy-and-vllm-synchronization). BF16 vLLM weights and KV cache. |
| Rollouts | Two prompts per round, group size 2, two optimization rounds, one final generation check. Prompt length at most 128 tokens after templating, at most 64 completion tokens, model context cap 256. Seed 7, temperature 1.0, top-p 1.0, top-k disabled, neutral penalties. |
| vLLM | Tensor parallel size 1, max 4 active sequences, max 256 batched tokens, eager mode, prefix caching disabled, explicit 512 MiB KV cache. The explicit KV size overrides utilization-based cache sizing. [Versioned engine args](https://docs.vllm.ai/en/v0.34.0/configuration/engine_args/#cacheconfig). |
| Training | Full FP32 policy and AdamW state, BF16 autocast, FP32 log-softmax and GRPO loss/reductions. Two completions per microbatch, one optimizer step per round. Compute advantages from complete groups before splitting. Weight each sequence mean by the inverse of the round's completion count when accumulating gradients. Disable optional reference KL for the first run. |
| Reward | Frozen MiniLM encoder from the [compatibility matrix](compatibility.md#frozen-encoder-for-the-reward-path), with dynamic profile min `1×8`, opt `2×128`, max `4×256` (batch × tokens). Use deterministic task reward for the first full training pass. Apply the same frozen encoder to its trajectories in the independent TensorRT compatibility pass. |

Run the rollout worker, reward worker and trainer in separate processes, sequentially. Move token IDs, log-probabilities, rewards and snapshot paths across phases on the host. Exit each GPU process and verify that its memory returns to the idle baseline before starting the next phase. Save resumable trainer state and publish model weights, tokenizer and version manifest for the next rollout process.

## Estimated memory budget

All figures below are planning estimates in GiB. The policy parameter count and attention layout come from Qwen's published metadata. Allocator reserves, build workspace beyond the cap, device-side temporaries and driver overhead must be measured. [Policy parameter metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct), [Policy architecture config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json).

| Phase | Approximate device memory | Planning peak |
| --- | --- | --- |
| vLLM | 494,032,768 parameters × 2 bytes = 0.92 GiB. Raw BF16 KV data is 2 (K and V) × 24 layers × 2 KV heads × 64 elements/head × 2 bytes = 12 KiB/token. Four sequences at the full length cap use about 12 MiB before paging and alignment. Budget the full configured 512 MiB cache and up to 4 GiB for load/forward workspaces, framework and context. | About 5.5 GiB |
| TensorRT reward | 22.7M parameters × 2 bytes ≈ 0.04 GiB of FP16 weights. Allow up to 1 GiB workspace for builder tactics and an estimated 3 GiB for the engine, parser/build temporaries, buffers and context. The workspace limit applies to tactics. | About 4.1 GiB |
| PyTorch + Triton | FP32 parameters, gradients and two AdamW moments use 16 bytes per parameter, about 7.36 GiB total. Allow 0.92 GiB for BF16 casts, up to 4 GiB for saved activations/logits (one FP32 `2×256×151936` logit tensor is about 0.29 GiB), 2 GiB for optimizer temporaries, and 1.5 GiB for CUDA context and allocator overhead. Use `AdamW(foreach=False)` in the first run. | About 16 GiB |

The largest estimated phase leaves about 8 GiB on a nominal 24 GiB device. Require at least 4 GiB of observed free VRAM throughout each phase and use actual NVML `memory.total` for the denominator. Capture both warm-up and steady allocations. Log PyTorch peak allocated and peak reserved memory separately, and record that sampled NVML peaks can miss brief transients. If the observed headroom falls below 4 GiB, reduce the trainer microbatch to one completion and adjust accumulation to preserve the same effective update. Rerun and report the changed configuration.

## Commands

The commands below use vendor tools and public APIs. They are intended to run after approval on a prepared Linux GPU host. The image tags and model paths must already be staged locally. The commands use `--pull=never` to avoid implicit image pulls.

Collect host and container facts from the repository root.

```sh
uname -srm
nvidia-smi --query-gpu=index,uuid,name,driver_version,compute_cap,memory.total,memory.free --format=csv
docker image inspect --format '{{json .RepoDigests}}' \
  vllm/vllm-openai:v0.34.0 nvcr.io/nvidia/tensorrt:25.10-py3

docker run --rm --pull=never --gpus device=0 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  --entrypoint python vllm/vllm-openai:v0.34.0 \
  -c 'import sys, torch, triton, vllm; print(sys.version, torch.__version__, torch.version.cuda, triton.__version__, vllm.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.nccl.version()); assert torch.ones(8, device="cuda").sum().item() == 8'

docker run --rm --pull=never --gpus device=0 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  --entrypoint python nvcr.io/nvidia/tensorrt:25.10-py3 \
  -c 'import sys, tensorrt as trt; print(sys.version, trt.__version__); logger = trt.Logger(); assert trt.Builder(logger) is not None'
```

In a second terminal, collect device samples during warm-up, active work and teardown. The loop runs until interrupted.

```sh
nvidia-smi -i 0 --query-gpu=timestamp,uuid,memory.total,memory.used,memory.free,utilization.gpu \
  --format=csv --loop-ms=100
```

Run a standalone rollout probe with `POLICY_DIR` pointing to a self-contained copy of the pinned model files. Resolve any cache symlinks that point outside this directory before mounting it. Use the same probe with a later exported model directory for reload. A full project check also verifies parity with a fresh PyTorch load.

```sh
docker run --rm -i --pull=never --gpus device=0 --shm-size=2g \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e HF_HUB_OFFLINE=1 \
  --mount "type=bind,src=${POLICY_DIR:?set to the absolute local snapshot directory},dst=/model,readonly" \
  --entrypoint /bin/sh vllm/vllm-openai:v0.34.0 \
  -c 'cat >/tmp/rollout_probe.py && python /tmp/rollout_probe.py' <<'PY'
import math

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def main():
    tokenizer = AutoTokenizer.from_pretrained("/model", local_files_only=True)
    messages = [{"role": "user", "content": "What is 3 + 4? Reply with one integer."}]
    prompt_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False,
    )
    assert len(prompt_ids) <= 128
    llm = LLM(
        model="/model",
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=256,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        enforce_eager=True,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=536_870_912,
        generation_config="vllm",
        logprobs_mode="raw_logprobs",
    )
    rows = llm.generate(
        [{"prompt_token_ids": prompt_ids}],
        SamplingParams(
            n=2, seed=7, temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0,
            presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0,
            max_tokens=64, logprobs=1,
        ),
    )[0].outputs
    assert len(rows) == 2
    for row in rows:
        assert row.logprobs is not None and 0 < len(row.token_ids) <= 64
        selected = [
            entry[token].logprob
            for token, entry in zip(row.token_ids, row.logprobs, strict=True)
        ]
        assert all(math.isfinite(value) for value in selected)
        print({"tokens": list(row.token_ids), "logprobs": selected, "finish": row.finish_reason})


if __name__ == "__main__":
    main()
PY
```

Once the reward exporter produces `reward.onnx` with the named dynamic inputs, build an engine with TensorRT 10.13.3 on the smoke GPU. The build flag allows FP16 tactics. Run the parity test with actual tokenizer output after the build. [TensorRT command-line options](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/reference/command-line-programs.html), [NGC tool path](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html).

```sh
docker run --rm --pull=never --gpus device=0 \
  --mount "type=bind,src=${ARTIFACT_DIR:?set to the absolute artifact directory},dst=/artifacts" \
  --entrypoint /opt/tensorrt/bin/trtexec nvcr.io/nvidia/tensorrt:25.10-py3 \
  --onnx=/artifacts/reward.onnx --saveEngine=/artifacts/reward.plan \
  --minShapes=input_ids:1x8,attention_mask:1x8,token_type_ids:1x8 \
  --optShapes=input_ids:2x128,attention_mask:2x128,token_type_ids:2x128 \
  --maxShapes=input_ids:4x256,attention_mask:4x256,token_type_ids:4x256 \
  --fp16 --memPoolSize=workspace:1024 --profilingVerbosity=detailed \
  --skipInference
```

Run `bash scripts/smoke.sh` for the implemented CPU reference. The project GPU rollout/training, TensorRT parity and Triton integrations remain to be implemented. The vendor commands above provide preflight evidence and component probes. Complete the following checks when those project integrations are available.

## Acceptance checks

1. **Hardware and packages.** Record actual image digests and package versions. Require a successful CUDA operation, usable TensorRT builder, and NVML readings tagged with the expected GPU UUID. Require at least 4 GiB free in every phase, with memory back near the idle baseline between phases.
2. **Rollouts and update.** Run `v0 → v1 → v2` using two full synchronous rounds with deterministic task rewards. Require exactly two completions per prompt, aligned sampled-token log-probabilities and masks, finite loss and gradients, and at least one nonzero-advantage group driving a real parameter update per round. Use an exact-match task with a fixed prompt set and reject the trial if every group gets constant rewards. Check that incomplete and mixed-version groups are rejected. Require policy lag zero and successful trainer-state reload at a round boundary.
3. **Checkpoint synchronization.** Record checkpoint hashes and versions. Verify the BF16 snapshot contents changed after an update, reload by immutable path, and probe the same fixed token prefixes after each reload. The reloaded worker should match a fresh PyTorch replay of the new snapshot. Record absolute differences and use an initial cross-engine ceiling of 0.15 nats per sampled log-probability for matching BF16 weights, inputs and masks. Require a fixed-token probe that distinguishes the two snapshots. A control fixture with an intentional weight change can diagnose weak update signal. Count drain, save, restart and warm-up wall time.
4. **Learned reward.** Check min, opt, max and interior shapes and mixed-length padding with the same tokenized pairs in PyTorch FP32 and TensorRT FP16-enabled inference. Require finite logits, absolute error at most 0.02, and at least 99% agreement over pairwise rankings among FP32 score pairs whose difference exceeds `1e-6`. Record the number of comparisons and FP32 ties. Require a nonempty comparison set. Save the engine manifest and layer precisions.
5. **Triton.** Run the project's token-loss kernel on actual rollout tensors and synthetic edge fixtures with padding, variable valid-token counts, clipping boundaries and extreme finite inputs. Compare forward and current-log-probability gradients to the PyTorch oracle using FP32 inputs and accumulation, with initial `atol=1e-6`, `rtol=1e-4`. Use the oracle's boundary gradient convention. Report which operations actually ran in Triton and record compilation separately from the warm run.

Keep the resolved configuration, per-phase times and memory, software and GPU inventory, snapshot identifiers and pass/fail checks as small artifacts. Run an integrated learned-reward and Triton path once those components can participate in the same training round. This staged smoke establishes functional feasibility. Throughput comparisons, live updates and multi-GPU behavior require the later experiments.
