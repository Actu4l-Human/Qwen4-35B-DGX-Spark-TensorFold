# Proposal

## Why

TensorFold already serves the contributor’s Qwen4-35B-A3B TFQ5 checkpoint on GB10, but we have not independently reproduced the upstream results. Qualify that implementation and record a single-Spark baseline before changing inference kernels, checkpoint formats, or serving defaults.

## What Changes

- Define a repeatable qualification run for unmodified TensorFold `ec06631733c5cf3cec917c124d40f7518c34602d` and `aakaashj/Qwen4-35B-A3B-TFQ-Ultra@5453343ff4fe246641031f5eca59652936c8f7f9` (TFP5 routed experts, BF16 backbone, FP8 PLE). Keep the original CUDA receipt source and cached-snapshot provenance separate from these public pins.
- Establish the baseline on Spark 1 at TP=1 (Tier 1). Reuse upstream host/device tests, the packed eager reference and served clients. Require non-vacuous copied drafts, in-process cache reuse, cancellation recovery and deterministic outputs before scoring performance. Require independent TP=1 replay on Spark 2 before a performance claim uses this baseline (Tier 2); it is not a second rank.
- Record reproducible cold-prefill, warm-prefix, solo and concurrent decode baselines and scoped memory observations. Preserve the known eager top-1 disagreement; require no new discrepancy and no weakening of the checks. Record unsupported and untested capabilities separately.
- Add only a local operator runbook, a thin qualification harness and machine-readable evidence. Exercise the harness against failing evidence before using it to accept a hardware run. No production source, API, model or kernel changes; no substituted revision on failure.

## Capabilities

### New Capabilities

- `qwen4-spark-qualification`: Reproducible native CUDA qualification, evidence collection, and baseline acceptance for a pinned Qwen4 checkpoint on DGX Spark.

### Modified Capabilities

None.

## Impact

- Reuses the native Qwen4 backend landed in [CUDA #6286](https://github.com/ashhart/TensorFold/pull/6286) and carried by [Metal #6287](https://github.com/ashhart/TensorFold/pull/6287), the upstream `docs/receipts/qwen4-moe-tfq5/` data, and existing validation tools. Metal is evidence and context, not a hardware requirement for this change.
- Both hosts were identified as ARM64 GB10, driver `580.178.04`, nvcc `13.0.88`. This establishes feasibility, not admission or qualification. Neither has the required Zig `0.17.0` in the surveyed toolchain (Spark 2 has `0.17.1`) or the pinned snapshot in the surveyed cache. Spark 1 also lacks the CPU oracle dependencies. Obtain separate approval for the 47.07 GB download, user-local toolchains and reference environment, and each hardware window/transfer. Planning approval is not permission to install, run or publish.
- Excludes the similarly named 1.3.10 TFP6 pack, direct official BF16/FP8 and ModelOpt NVFP4 serving, trained MTP and external draft heads, graph replay, multi-rank serving, multimodal support, and kernel or quantization optimization. The 1M configured context in the receipt is not a 1M-input qualification. Full Transformers and cross-backend numerical parity are not claimed.
