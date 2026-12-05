# Qwen4 upstream qualification — plan ready to apply

The user approved these four planning-only revisions. The checkout is read-only in plan mode: these are proposed file contents, not applied changes or hardware results.

## Findings resolved

- The receipt has two producing source revisions, neither the landed engine pin. Match each fixture to its source; an unexplained mismatch on a required fixture still fails.
- The eight native outputs reproduce a different invariant from packed-eager top-1 agreement. Require eight exact CUDA targets and the specific seven-of-eight agreement, not an accuracy threshold. Full real-model logits and intermediate comparisons are unavailable through this serving path.
- Two MoE cases and eight planted controls are not coverage of TFQ5 arithmetic or shared live launches. Check the serving dependencies by binding, not by family substring.
- Numeric parallelism, host memory reserve, absent GPU counters and process ownership matter on GB10. A 1M window is not 1M input tokens, and mapped pages, RSS and GPU counters cannot be added to produce a physical peak.
- Retained chat, identical cache-disabled controls, a cancelled raw request and true copied-draft acceptance prove different behaviors. Do not substitute one for another.
- Preserve two independent TP=1 runs: Tier 1 establishes a local baseline, Tier 2 is required before a performance claim. No production kernel changes, installations, downloads, or qualification runs are part of this review.

## Application

When the checkout is writable, apply only the four planning artifacts below under openspec/changes/qwen4-upstream-qualification/. They are reconciled against the reviewed files (proposal 8236, design 08A6, spec 7683, tasks ACD0); if they have changed, merge the corresponding revisions instead of overwriting user work. Leave .openspec.yaml untouched. Then run openspec validate qwen4-upstream-qualification --strict and openspec status --change qwen4-upstream-qualification --json. Confirm all four planning artifacts are done and no implementation task was marked complete. The first implementation step is scoped approval and input preparation, not a GPU run.

## proposal.md

````markdown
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
````

## design.md

````markdown
# Design

## Context

The CUDA port landed in [#6286](https://github.com/ashhart/TensorFold/pull/6286) (`9eee929ac659aabe2f91a348b2b9fbb9db5de1ce`); the project pin includes it and the Metal companion. The packed checkpoint selects the native `families/qwen4` backend, not the legacy Flash Next runtime, despite the model-type alias. The path uses existing shared lanes and Flash Next graph/operator code, one CUDA stream per engine, and eager launches; the forward graph in the source is not CUDA graph replay.

For this pack, the loader handles 40 layers (30 GDN and 10 QSA), hidden width 2,048, four hyper-connection streams, 256 routed experts with top-8 selection and a 512-wide shared expert. It stages BF16 activations, reads TFP5 expert shards with their PWV5 codebook, and gathers selected E4M3 PLE rows from mapped shards using the stored BF16 scale. K/V and index state are BF16; GDN recurrent state is FP32. The 16-row per-stream window and 128 shared-row cap are existing limits. PLE mappings, CUDA allocations and the operating system contend for the same GB10 memory pool. See upstream `zig/src/native/qwen4_cuda.zig` and `zig/src/families/qwen4/{native_admission,device_weights,state_layout,lanes_adapter,lane_snapshots}.zig`.

## Goals / Non-Goals

**Goals:** Supply a reproducible local runbook, immutable inputs, narrow validation orchestration, and evidence from two independent TP=1 runs. Distinguish reproducing the upstream CUDA output, agreement with the eager reference, and measurements we obtained on our own boxes.

**Non-Goals:** No production code, kernel, checkpoint, tokenizer, template, runtime precision, or default changes. No new serving integration or generic benchmark framework. No inference work on Spark 2 as a second rank, and no cross-backend speed or fidelity claim.

## Decisions

### Use the landed public pins; keep the receipt-source replay separate

| Role | Exact identity |
| --- | --- |
| Main qualification source | `ashhart/TensorFold@ec06631733c5cf3cec917c124d40f7518c34602d` |
| Model assets | `aakaashj/Qwen4-35B-A3B-TFQ-Ultra@5453343ff4fe246641031f5eca59652936c8f7f9` |
| Final CUDA receipt source | `aakaash9/TensorFold@00cb34334f896d07419d6921b7afa0ad7ebc715d` (diagnostic replay only) |
| Earlier receipt source | `724fab26cedac9150d67d001aa1eefbce6843ca5`; top-level cache/disconnect fixtures and eager top-8 rows |
| Expected-results file | `docs/receipts/qwen4-moe-tfq5/cuda.json` at the main source pin, SHA-256 `b6716d94a94fa73c278a50e8022e304c39d4e5c3476bfd4dc78c297d1d026abb` |
| Receipt’s separate cached snapshot label | `0af8c5821b3f428dc3a5dce9c856ad9da8c14777` (not retrievable from the public Hub revision API during exploration) |
| Toolchain and oracle | Zig `0.17.0`; ARM64 CUDA `13.0` as the reference compiler series, recording exact nvcc/host compiler and driver versions (receipt driver `580.178.04`); Transformers `5.26.0` eager CPU plus the pinned Zig binary64 expert reference. Lock and record the exact test-only Python, PyTorch, NumPy, tokenizers and safetensors versions before the first scored run. |

Use a clean, detached source worktree and an explicit local checkpoint path; no model-name resolution during the run. Verify file membership, sizes and available Hub hashes against the public revision, and record SHA-256 of all consumed bytes, including config/index, codebook, expert shards, PLE shards, root tokenizer and `tokenizer-compat/chat_template.jinja`. Verify the same manifest byte-for-byte on both Sparks. Preserve the hashes of the server, runner and embedded or external fatbin set, exact build flags and effective runtime settings. Independently built binaries need separate recorded digests, not necessarily identical binaries if build paths differ. Record any toolchain differences before comparing results. Do not replace the TFP5 pack with 1.3.10 TFP6 or assume the public snapshot equals the historical cache. If the public pair differs from a receipt, isolate source and asset differences with the available receipt source or independently verified cache, label the result, and leave the failed reproduction visible.

Keep the harness/runbook under `tools/bench/qwen4_qualification/` in the development checkout; **run the engine, reference and upstream clients from the clean pinned worktree**, not the development branch. Follow the small receipt-runner and offline-verifier pattern in `tools/bench/mtp2485/`. Store raw bundles outside Git. The input manifest identifies the harness revision or file digests too.

Separate setup from replay. After approval, unpack the official `zig-aarch64-linux-0.17.0.tar.xz` (SHA-256 `9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8`) in a user-local directory; set `ZIG` to that binary and `NVCC=/usr/local/cuda/bin/nvcc`. On Spark 1 use `hf download aakaashj/Qwen4-35B-A3B-TFQ-Ultra --revision 5453343ff4fe246641031f5eca59652936c8f7f9 --local-dir "$SNAPSHOT"` only after checking the destination and free space. Verify the 88 published paths (47,069,251,820 bytes) against pinned Hub metadata: LFS SHA-256 or Git blob identity as appropriate. Exclude downloader bookkeeping, not model files. Freeze a relative-path SHA-256 list for offline verification. In a separate Spark 1 venv resolve ARM64 CPU wheels, verify imports and freeze exact versions, wheel hashes and Python version before scoring. An unavailable wheel, digest mismatch or unverified asset blocks its phase; no system install or remote model code is required.

Build expected results from the hashed receipt. Use `review_validation.reference_comparisons`, `.concurrency` and `.long_chat` for final native targets. Associate top-level cache/disconnect targets with the earlier source, not the final build. On mismatch, retain the failing public-pin run, repeat with identical settings and fresh state to distinguish instability, and, if the exact producing commit is available, replay there as a diagnostic. A stable difference is not proof of its cause. Neither determinism nor an alternate-source pass overrides a failed required witness.

### Preflight with explicit stop conditions

On each approved host, collect architecture, OS/kernel, GPU and compute capability (`nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv`), Zig/nvcc versions, free disk and `MemAvailable`/swap from OS counters, GPU occupancy from other processes, and starting temperature/clock state. Require Linux ARM64, GB10 SM121, the existing compatible R580-or-newer driver, a matched SM121 toolchain, and the owner's GPU lock for the lifetime of the run. Keep one model process per host; run the eager CPU reference offline in a separate process before or after serving, not alongside the loaded model. Compare offline reference rows with saved HTTP results when concurrent residency would be unsafe.

Budget the not-yet-local bytes from the checkpoint manifest (up to 47.07 GB), plus a documented workspace/results allowance (initially 10 GiB on the relevant filesystem). Freeze a per-box memory budget before testing: preserve at least 8 GiB of OS `MemAvailable` headroom (or a stricter owner reserve), no sustained swapping, and no relaxation of native admission. Before larger runs, check the admitted context and lane count, estimate model/state/cache allocations using the native layout and observe a smaller run. Stop on sustained loss of headroom, swapping, OOM or an owner-approved thermal stop threshold; report the run as incomplete. A failed preflight blocks the affected phase; don't silently reduce its target or disable safety controls. No package, driver, firmware, affinity, clock, carveout, system-wide cache or service changes without approval. Do not download weights on a cache miss without approval.

Take the owner's host-wide GPU lock before checking occupancy and keep it until owned children have exited. Require at least 100 GiB `MemAvailable` before model load and disk for outstanding downloads, build cache, venv and results (at least 10 GiB free beyond staged assets). Reject a busy GPU, occupied serving port, or missing safety telemetry. Sample headroom, swap and device/zone temperatures every 5 s; stop after three consecutive readings below 8 GiB available or at/above 95 °C, immediately on swap growth over 1 GiB or a stricter owner's limit, OOM or deadline. Do not disable `earlyoom` or adjust clocks to make a run fit. Bound build/host checks (90 min per phase), device checks (20 min per scoped run; 120 min for the broad contract), readiness (10 min), eager reference (120 min), ordinary fixture requests (15 min), and long generation (30 min). Require a bounded phase deadline for each batch of requests, not just a socket timeout.

Capacity estimate, **not a measured peak**: ten indexed layers each store BF16 K/V plus raw and pooled index rows. For these capacities that is `10 × (2 × 2 × 256 × 2 + 128 × 2 + 128 × 2 / 4)` = 23,680 bytes per token **per lane**, or 23.125 GiB at 1,048,576 and about 2.89 GiB at 131,072. Two receipt lanes reserve 46.25 GiB just for KV/index. Add the per-lane `window + 2` recurrent frames, weights, scratch, drawer, prompt-cache budget and OS/mapped PLE working set; do not assume they fit from the advertised RAM size. Numeric `--parallel` is fixed: admission refusal is an incomplete run, not permission to use fewer lanes. Check `/health.max_batch_size` and `/v1/models` context after startup.

### Reuse the pinned build and separate test phases

From the clean source, after preflight:

```sh
"$ZIG" build test-qwen4-host test-qwen4-device-host test-qwen4-reference-host \
  test-qwen4-cuda-exact-host test-qwen4-cuda-nodes-host test-qwen4-gdn-host \
  test-qwen4-projection-host test-qwen4-qsa-host test-qwen4-ple-host \
  test-qwen4-native-mixers-host test-qwen4-cuda-bodies test-cuda-host test-kernel-contract
"$ZIG" build native install-cuda-contract-runner -Dsm=121 -Dnvcc="$NVCC"
zig-out/bin/tf-cuda-test qwen4
zig-out/bin/tf-cuda-test kernel-contract 'cuda Qwen4 MoE'
zig-out/bin/tf-cuda-test kernel-contract Qwen4 qwen4_
zig-out/bin/tf-cuda-test tfq5-contract
zig-out/bin/tf-cuda-test kernel-contract
```

Save exits and raw summaries. Also replay the Zig host command recorded in `review_validation.host_suite` verbatim with the pinned Zig; report skips, not just its exit status. Do not claim to have repeated upstream's separate full Python CI suite. The `'cuda Qwen4 MoE'` filter selects two kernels and eight controls, not live launch records. `Qwen4 qwen4_` selects family cases and image-prefixed records; require actual `PASS limits live` lines on SM121, not `0 limit problems` alone. `tfq5-contract` tests the packed expert arithmetic. The unfiltered serial run also visits shared operators: cross-reference in-scope cases/records with the pinned loader (including `flashnext_attn`, `flashnext_batch`, `flashnext_hc`, and drawing kernels), not a `Qwen4` substring. Record applicable passes, controls, missing coverage and unrelated findings separately. A failure in a reachable operator, or an interrupted run leaving required cases unseen, blocks acceptance. These are synthetic tests, not real-checkpoint layer/logit comparisons. The [server-only Spark build](../../../RUNBOOK.md#build-a-server-for-one-gpu) is not a substitute for building the runner.

Run the receipt-shaped server locally; replay long chat with `--parallel 1` and otherwise equivalent settings:

```sh
zig-out/native/bin/tensorfold-native serve "$SNAPSHOT" \
  --name Qwen4-35B-A3B-TFQ-Ultra --host 127.0.0.1 --port 8888 \
  --context 1048576 --parallel 2 \
  --chat-template "$SNAPSHOT/tokenizer-compat/chat_template.jinja"
```

Use an explicit loopback port and separate process and evidence directory for each profile. `receipt` is the command above; `receipt-nocache` adds `--prompt-cache-gib 0`; `long` replaces `--parallel 2` with `--parallel 1`. For performance use `plain` (`--context 131072 --parallel 2 --no-drafts --prompt-cache-gib 0`) and `default` (`--context 131072 --parallel 2`, cache/drafts as served). For warm-vs-cold chat isolate retention: use `default` versus the same flags with `--prompt-cache-gib 0`, leaving draft settings identical. Keep model, tokenizer, template and request bodies fixed. Start the cache-positive probe before any other inference on `receipt`; health/model queries are not inference.

- Use `tools/zig/qwen4_moe_reference.py "$SNAPSHOT" --zig zig` to regenerate eight eager rows. Their raw IDs and reference top-8 scores are recorded in `docs/receipts/qwen4-moe-tfq5/cuda.json`. Exercise native raw-ID `/v1/completions` on the same arrays, greedy, `draft:false`, one token; compare the native receipt hash separately from eager top-1. The upstream tool’s optional `--url` returns nonzero on the known mismatch; do not suppress or globally reinterpret exit 1 as success. Use the same canonical token hash as the receipt, not hashes of decoded text.
- Use `tools/bench_concurrent.py` with `--levels 1,2 --reps 1 --tokens 48 --alone --serial --temperatures 0,0.7`, then repeat with the receipt’s `repeated_pattern` as a `completion` entry in a `--prompts` JSON file. Inspect counters, completion, and overlap; the client reports unequal or vacuous results without treating them as a test failure. Replay the receipt’s cold/reused chat and raw disconnect probes directly; the raw benchmark is not a proxy for chat cache cuts. For final long chat, preserve seed `123`, greedy thinking-off behavior, requested drafts, 12,800-token cap, and one-lane configuration. Retain request bodies and hashes and keep an explicit timeout budget that permits the upstream run (~663 s) plus margin.
- Smoke `/health`, `/v1/models`, `/v1/tokenize`, `/v1/completions` and `/v1/chat/completions` (whole and SSE); check model identity, effective capability limits, raw IDs, usage, output hashes and finish reasons, not just HTTP 200. Compare `/v1/tokenize` against the pinned compatibility assets on a frozen plain-text panel; compare the exact upstream chat fixture separately. A positive thinking-off result does not prove official control-token ID parity or reasoning/tool compatibility. Probe a context overflow, image input and logprobs for named refusal, and preflight-reject unsupported startup options rather than launching a benchmark with them. Required tools/structured output and `libtfgrammar` are not baseline dependencies.

For the eight prompts join the earlier prompt strings/top-8 to the final comparisons by **identical input IDs**, not just row position. `/v1/tokenize` with `add_special_tokens:false` must return those IDs; raw completions with `return_token_ids:true` must match the expected ID and its SHA-256 (ASCII decimal IDs joined by commas). Archive every eager top-8 row; distinguish lower-rank/logit drift from a new top-1 discrepancy. The server cannot export full logits on this path. The thinking-off short and long chat have 48 and 38 prompt tokens respectively. Record a literal `<think>` in user content separately; do not treat ordinary-text success as official control-token parity.

The 12 concurrency cells yield 18 requests: key each by suite, prompt, temperature, streams and request index/seed. Require complete length-48 replies, positive solo/plain comparisons, client-observed overlap at level 2, and accepted copied tokens on the positive greedy pattern; do not infer concurrent GPU kernels from overlapping replies. For cancellation use `prefix_and_disconnect.fixture`: IDs `1200 + (11*i mod 153)`, `i=0..4352`, eight greedy tokens, drafts off. Compare before/repeat/after full replies; close a longer streamed copy after its first nonempty output and **before** its terminal event. The final-review 173-token disconnect result has no published input array; report it as not replayable, not as reproduced by this test. For negative API cases retain route, body, status, error and a successful subsequent control; startup refusals must identify the requested feature, not merely fail on a bad model path.

### Use a benchmark matrix and memory evidence, not a throughput target

Run correctness before scored performance. Use fresh, cache-disabled (`--prompt-cache-gib 0`) server processes for cold prefill at 2,048 and 8,192 exact input IDs; exercise 32,768 and 65,536 where admitted and within the approved resource and time budgets. Freeze public prompt ID arrays, settings, fixture hashes and timeouts before running. Reuse `tools/bench_cache.py --prompt-file … --expected-prompt-tokens N --require-cold` where its socket deadline and repeated/concurrent requests fit the case; when they do not, reuse its shared client/metric conventions with a bounded single-request fixture driver and record the difference. Verify zero cached input for **every** cold sample. Cold here means fresh inference state and no prefix cache, not an OS-wide page-cache flush. Call warm measurements warm only when usage reports a positive cache hit and output matches the fresh control.

Use `tools/bench_openai.py` (solo) and `tools/bench_concurrent.py` (levels 1 and 2, distinct public prompts) for plain decode on a separate `--no-drafts` server. Record actual output counts; do not compare early-stop rates as if the requested output length was reached. Use one unscored warm-up and at least three measured samples per required performance cell. Record individual samples and median/range for startup, cold prefill, TTFT, decode after first token, and aggregate concurrent decode (separate from per-stream rates). Keep 1M **configured** context, actual input/output occupancy and memory headroom separate. Verify identical tokens/hashes for matched settings before comparing rates; report Spark 2 separately. No paired speedup or `perf_receipt.py` claim against a base that cannot load the pack.

From the pinned source use `URL=http://127.0.0.1:8888` and `NAME=Qwen4-35B-A3B-TFQ-Ultra`. Freeze numeric seeds, prompt-file bytes and output paths per run. Example cells (set `N`, `IDS`, `OUT` per case):

```sh
python3 tools/bench_cache.py "$URL" "$NAME" --prompt-file "$IDS" --expected-prompt-tokens "$N" --tokens 8 --repeats 3 --streams 1 --require-cold --output "$OUT/cold-$N.json"
python3 tools/bench_openai.py "$URL" "$NAME" --tokens 256 --temperatures 0 --reps 3 --output "$OUT/solo.json"
python3 tools/bench_concurrent.py "$URL" "$NAME" --levels 1,2 --prompts tools/bench_prompts.json --tokens 256 --temperatures 0 --reps 3 --alone --serial --output "$OUT/lanes.json"
```

Generate cold arrays from the cancellation formula extended to `0 <= i < N`. Start a fresh process per length; discard its first timing, then verify *each* repeat's length, zero cached tokens, full hash and completion. Use the same decode commands under both performance profiles with separate output directories. Where a CLI summary elides full hashes or individual timings (notably `bench_openai.py`), collect the same client's `stream()` result per sample rather than reconstructing it from rounded medians. Label prompt tokens / client TTFT as `prompt_ttft_tps`, not engine-only prefill. For warm-turn timing use a frozen two-turn chat, positive cached tokens on the continuation, and its exact no-cache control; reuse the chat/stream helpers from `tools/bench_warm_turns.py` without requiring its unrelated 4,096-token background warm-pass assertion. Log timed-out attempts; 32K/64K are optional under a predeclared per-cell budget, never new targets substituted for a failed required cell.

Reuse `tools/memory_receipts.py` under the owner lock, plus `/memory` or `/metrics` counters where emitted and timestamped host `MemAvailable`/swap samples. Capture before load, ready, workload high-water observations, and after clean stop. Record native tracked CUDA device/pinned peaks only if the family emits them; otherwise report scoped counters as sampled or unmeasured. Record lifetime `ru_maxrss` and separate sampled RSS/PSS/locked memory where available. Do not add these values or infer a Linux unified physical-footprint peak from them; see [CUDA memory receipts](../../../docs/cuda-memory-receipts.md). Note missing lifecycle markers and counter scopes instead of implying full accounting.

The Qwen4 family does not emit the wrapper's `TF_MEMORY` lifecycle. On the surveyed GB10, `nvidia-smi` returned `[N/A]` for GPU used/total memory; the MTP runner's `receipt_monitor.Monitor` parses both as integers and discards that sample. Reuse its nullable `compute_apps()` for process discovery instead of depending on that monitor. Keep wait4 RSS and procfs sampling in `tools/memory_receipts.py --rank 0 --context-tokens N --interval 1 --output NEW_DIR -- <serve command>`; give it a new directory and forward termination to the owned child. Missing GPU fields, empty `/health.memory` and absent native markers are `unmeasured`, not zero. They must not disable host memory/thermal safety monitoring.

Store a manifest with profile IDs and an evidence index referencing raw commands, sources, binary/asset digests, request bodies, counters, token/hash comparisons, statuses, and redacted logs. Mark `pass`, `known-discrepancy`, `fail`, `skip`, `unsupported` and `unmeasured` explicitly. An isolated receipt-and-summary workflow is preferable to altering live server paths to expose extra diagnostics.

## Risks / Trade-offs

- **The eager planet disagreement persists** → require the seven other agreements and exact CUDA receipt output for all eight; log the fixed expected eager/CUDA disagreement and margins. The Metal token is context only. Do not widen tolerances or infer a cause from the attention rounding profile.
- **Short raw prompts do not prove chat parity; raw disconnect does not prove cache reuse** → require separate positive cache and no-hit controls, and record the literal-marker and tool/reasoning qualification limits.
- **Load, long prefill and memory/thermal behavior vary on GB10** → use scoped timeouts, isolated fresh processes, headroom checks and per-host samples. A 1M configured window or an API handshake is not evidence of full context occupancy or correctness.
- **Future hotspot guesses** → eager-launch gaps, BF16 projections/head, expert staging and mapped PLE are hypotheses for this pin. Report counters without attributing a bottleneck or selecting an optimization in this change.

## Migration Plan

Tier 1 accepts the unmodified Spark 1 baseline only after all required checks and measurements have evidence; the specified planet discrepancy is the sole top-1 exception. Correctness-preserving follow-up work requires its own change. Tier 2 uses the approved SSH target from the operator environment: transfer the verified snapshot, harness, fixtures and tagged Spark 1 oracle rows, not a prebuilt server. Verify all digests again, independently build and run the same host/device, served and benchmark cases; label reused eager rows as the Spark 1 reference, not a second eager run. Match outputs before comparing timings. Without Tier 2, make no performance claim based on the baseline. Keep separate bundles and never pool rates. Stop only owned processes on failure, retain partial receipts and release the lock. Neither publication nor optimization is part of qualification.
````

## specs/qwen4-spark-qualification/spec.md

````markdown
# Qwen4 Spark qualification

## Purpose

Define the evidence required to reproduce upstream Qwen4 inference on DGX Spark and establish a single-device baseline that future changes can compare against.

## ADDED Requirements

### Requirement: Immutable qualification inputs

The workflow SHALL qualify only the declared upstream source and checkpoint bytes. It MUST record the source revision, toolchain, build flags, device and runtime versions, binary and kernel image digests, checkpoint file hashes, tokenizer/template digests, fixture hashes, and effective server configuration.

#### Scenario: Build the public qualification pair
- **WHEN** an approved Spark runs the qualification
- **THEN** the source is clean TensorFold `ec06631733c5cf3cec917c124d40f7518c34602d`, the checkpoint is `aakaashj/Qwen4-35B-A3B-TFQ-Ultra@5453343ff4fe246641031f5eca59652936c8f7f9`, and the server is built for ARM64/SM121 with Zig 0.17.0
- **AND** missing or mismatched consumed assets block the run rather than triggering a substitute or an unapproved download.

#### Scenario: Historical receipt assets cannot be matched
- **WHEN** the historical receipt source or cached-snapshot identity differs from the public qualification pair
- **THEN** the workflow records both identities and the available evidence without asserting byte equivalence, and labels any alternate replay diagnostic rather than passing it as the public qualification.
- **AND** every expected result identifies its receipt section and producing commit; a discrepancy on any required reproducible fixture blocks that tier, even if stable across runs. Undefined historical inputs are labeled not replayable.

### Requirement: Safe single-device execution

The workflow SHALL admit only an authorized, isolated Linux ARM64 GB10/SM121 run at TP=1 within a declared disk, memory, thermal and elapsed-time budget. It MUST preserve owner controls and stop only processes it started.

#### Scenario: Resource checks do not pass
- **WHEN** GPU ownership, compatible toolchain or driver, verified assets, workspace capacity, or the required memory reserve cannot be established
- **THEN** the affected run is blocked before load and the reason is retained.

#### Scenario: A running phase exceeds its budget
- **WHEN** the run reaches its deadline or thermal stop condition, loses its OS memory reserve for a sustained interval, swaps under load, or fails native memory admission
- **THEN** the workflow stops the affected phase safely, preserves incomplete evidence, and does not claim a pass or silently relax limits.

#### Scenario: Two-lane receipt profile is not admitted
- **WHEN** the requested profile fails admission or the ready service reports a different lane count or context
- **THEN** the target is not qualified; a smaller profile is not scored in its place.

### Requirement: Device and eager-reference correctness

The workflow SHALL compare synthetic state and kernel checks against the pinned upstream tests and real-model next tokens on identical raw IDs against both the CUDA receipt and the packed eager reference. It MUST NOT use tolerance to accept token or hash differences.

#### Scenario: Reproduce the eight reference prompts
- **WHEN** the eight fixed prompts run on the declared public pair with greedy plain decoding
- **THEN** all eight native next-token IDs or canonical token hashes equal the CUDA receipt, and seven top-1 tokens agree with the pinned eager reference
- **AND** the only expected eager mismatch is the planet prompt: eager ID `48017` versus CUDA ID `25`; Metal ID `198` is documented separately and is not a CUDA acceptance target
- **AND** the evidence retains prompt IDs, top-8 eager values and contender margins, with no full-model logits parity claim.
- **AND** in receipt order native IDs are `11, 11, 11751, 220, 414, 25, 271, 13` and eager IDs are `11, 11, 11751, 220, 414, 48017, 271, 13`. The canonical hash is SHA-256 of comma-joined decimal IDs, without spaces or newline. Changed top-1 fails even if the expected token remains in the top eight.

#### Scenario: Pass upstream device gates non-vacuously
- **WHEN** the synthetic Qwen4 device suite and the scoped routed-kernel contract run on SM121
- **THEN** state cuts, resume, rollback, concurrency and copied drafts pass the native checks, both selected kernels pass gates 1–4, and all eight planted controls fail as intended
- **AND** the evidence identifies the scoped contract as filtered and does not claim full CUDA or all-SM coverage.

#### Scenario: Shared CUDA operators and packed expert arithmetic are checked
- **WHEN** the host, TFQ5 and device contract suites run on the unmodified source
- **THEN** the evidence distinguishes synthetic intermediate/state checks, operator arithmetic, and applicable live SM121 launch checks, including operators shared with Flash Next
- **AND** a missed control, zero matches in an expected category, a reachable operator failure, or a missing required result cannot pass because an aggregate summary reports no limit problems. Document operators without a registered check as uncovered, not passed.

#### Scenario: Replay long generation without overstating context
- **WHEN** the final CUDA receipt's greedy thinking-off, seed-123 long chat runs at one lane with a 12,800-token output cap
- **THEN** the run reproduces 11,291 output tokens, the receipt token hash and `finish_reason=stop`, or is recorded as a failed or incomplete reproduction
- **AND** input length and configured context are recorded separately; this is not a million-token input test.

### Requirement: Shared-lane and cache exactness

The workflow SHALL demonstrate same-engine token equality across the declared plain, copied-draft, solo, concurrent, and retained-prefix paths using exact token IDs or canonical token hashes. It MUST distinguish lack of actual draft acceptance, overlap, or cache reuse from a positive check.

#### Scenario: Reproduce the CUDA receipt concurrency cells
- **WHEN** the code, chat and repeated-pattern fixtures run at 1 and 2 lanes with greedy and fixed-seed sampled requests
- **THEN** all 12 cells complete with all 18 expected request token hashes and 48 output tokens per request, each concurrent reply matches its solo control, and each drafted reply matches its plain control
- **AND** two-lane overlap is observed and the repeated-pattern greedy case accepts at least one copied token; zero-acceptance cells are not counted as positive draft evidence.

#### Scenario: Distinguish positive cache reuse from cancellation recovery
- **WHEN** the short chat fixture runs cold and then twice with retention, and the raw disconnect fixture runs before and after client cancellation
- **THEN** the short chat reports cached counts `0, 32, 32` with identical output hashes, and the raw disconnect control reproduces its expected hash with zero cached input
- **AND** a cache-disabled fresh control has zero cached tokens and returns the same token hash for the identical request.
- **AND** the 48-token chat (12 output tokens) runs first on a fresh server. The raw 4,353-ID control has eight output tokens each time, including after the client closes a stream upon its first nonempty output. The undefined 173-token fixture is not evidence for this gate.

### Requirement: Native text API smoke and scope reporting

The workflow SHALL check the pinned server's observable text API behavior on loopback. It MUST report capabilities as qualified, implemented but untested, unsupported, or blocked by missing evidence; a feature present in checkpoint metadata alone is not evidence of serving support.

#### Scenario: Smoke the text API beyond startup
- **WHEN** the server is ready
- **THEN** health and model listings identify the expected service, tokenization matches the pinned compat tokenizer on the plain-text fixtures, raw completion emits the expected token hash, and whole and streamed chat complete with matching token hashes, output counts and finish reason under equal settings
- **AND** the chat probe verifies thinking off and records usage; it does not qualify official Qwen control-token IDs, thinking-history modes, tools or schema-constrained output.
- **AND** the eight ordinary prompts tokenize to the published input IDs without added special tokens; the long chat counts 38 input tokens. Literal control-marker behavior is recorded separately, not inferred from token counts.

#### Scenario: Record unsupported and unqualified behavior
- **WHEN** the qualification requests out-of-window context, image input, or logprobs, or considers unsupported startup settings
- **THEN** it observes explicit API rejection for the request cases, rejects MTP/external drafter, FP8 KV and multi-rank benchmark configurations in preflight, and does not silently fall back
- **AND** it identifies copied drafts versus trained MTP, in-process reuse versus restart persistence, and eager CUDA launches versus graph replay; TFP6, direct BF16/FP8/ModelOpt NVFP4 serving, multimodal use and full 1M occupancy remain outside this hardware claim.
- **AND** negative startup probes for `--mtp-drafts 2`, `--kv-cache fp8`, `--tp 2`, `--vision` and `--precision checkpoint` on an otherwise valid profile refuse the requested feature without serving. An unrelated error, timeout or silently ignored flag is not a passing refusal.

### Requirement: Comparable performance observations

The workflow SHALL retain per-sample startup time, cold prefill, warm-prefix measurements, TTFT, plain decode and concurrent aggregate throughput under declared settings. It MUST record workload size, effective lanes, draft/cache state, completion and hashes, and not claim a speedup or treat the upstream rate as a qualification threshold.

#### Scenario: Measure cold and warm paths independently
- **WHEN** running the public 2,048- and 8,192-token cold inputs, and 32,768/65,536 where admitted within budget
- **THEN** each scored cold input uses fresh inference state with prefix retention disabled and reports zero cached tokens, and each scored reused input reports a positive hit and matches the corresponding full execution
- **AND** required performance cells have at least three measured samples after an unscored warm-up, with raw observations, median and range; longer deferred cells are labeled with reasons.

#### Scenario: Measure decode and concurrency
- **WHEN** measuring plain solo and distinct-prompt two-stream decode
- **THEN** the evidence keeps post-first-token decode and TTFT separate, reports per-stream and aggregate rates separately, and retains measured output lengths, valid overlap, and completion status without scoring short or failed output as a full-length sample.
- **AND** plain and default-draft results remain separate; prompt tokens per client TTFT are not labeled device-only prefill throughput. A warm-chat control changes retention alone and verifies the identical continuation's full token hash.

### Requirement: Scoped memory evidence

The workflow SHALL report device/pinned allocations and OS memory observations with their scopes, sample intervals and workload context. It MUST NOT present RSS, CUDA counts, or their sum as total physical unified-memory peak.

#### Scenario: Memory observations across one model lifecycle
- **WHEN** the server proceeds from pre-load through idle, workload and cleanup
- **THEN** the evidence includes host headroom/swap, process lifetime peak RSS where available, sampled process memory and available native allocation counters, plus context and lane counts
- **AND** unsupported counters or missing native lifecycle markers are explicitly unmeasured rather than zero or peak estimates.

### Requirement: Two-tier acceptance

The workflow SHALL accept a Spark 1 baseline separately from its independent Spark 2 confirmation. A performance claim based on that baseline MUST require both tiers. It MUST retain missing, failed, skipped, unsupported and unmeasured results distinctly.

#### Scenario: Tier 1 establishes the local baseline
- **WHEN** Spark 1 has passed every required pinned-input, host/device, served correctness, API, performance-evidence and memory-scope gate
- **THEN** the local baseline is established for separately approved correctness-preserving work; the exact known discrepancy and unqualified features remain visible.

#### Scenario: Tier 2 independently confirms the baseline
- **WHEN** Spark 2 independently builds the pinned engine, verifies checkpoint and fixture bytes, and replays the required cases at TP=1
- **THEN** its own checks must pass and its token witnesses must match Spark 1 before a performance claim may use the baseline; timings and build identities are reported per host, not pooled. A copied eager result is labeled with its producing host.

#### Scenario: A required result is missing or vacuous
- **WHEN** the verifier receives incomplete samples, an unexpected token, absent evidence, or a purported positive control without the required overlap, accepted draft, or cache hit
- **THEN** it rejects the affected tier from saved evidence alone; a diagnostic replay or the other host's success cannot turn it into a pass.
````

## tasks.md

````markdown
# Tasks

## 1. Freeze inputs and preflight

- [ ] 1.1 Obtain separate approval for one checkpoint download (47,069,251,820 bytes), checksummed user-local Zig installs, a CPU reference venv on Spark 1, and the relevant per-host idle windows and Spark 2 transfer. No system package, driver, publication or public check-in is implied. Verify scope before the affected operation; an unavailable second host need not block Tier 1.
- [ ] 1.2 Write a qualification runbook and immutable input manifest for the public source/checkpoint pair, receipt-source comparison, reference dependencies, and exact server profiles. Verify the source SHA, Zig version and all consumed checkpoint and tokenizer digests; demonstrate that a missing or mismatched asset stops before load without fetching or substituting weights.
- [ ] 1.3 Record approved Spark 1 and Spark 2 test windows, GPU lock/owner policy, ARM64/SM121 identity, driver and nvcc versions, disk and memory headroom, thermal limits and per-phase deadlines. Verify the preflight blocks an incompatible or over-budget profile and that failure cleanup cannot stop an unrelated process. Obtain separate approval if weights must be downloaded or dependencies changed.
- [ ] 1.4 Stage the approved inputs outside Git, check Hub file identities and all 88 local digests, verify the Zig archive digest and binary version, and import the eager model from the locked ARM64 CPU environment. Record wheel hashes and exact versions; a missing artifact stops setup rather than selecting another checkpoint or runtime.
- [ ] 1.5 Build the thin driver and offline verifier under `tools/bench/qwen4_qualification/`, using the clean upstream worktree as an input. Extract expected values from the hashed receipt by section; unit-test rejection of a missing cell, wrong/absent full hash, early EOF, false overlap, zero accepted drafts, false cache hit, and a mismatched fixture. Test that unavailable GPU counters preserve host safety readings and that failed cleanup never signals an unowned process. Keep these tests independent of model weights.

## 2. Build and verify native CUDA on Spark 1

- [ ] 2.1 Build the server and runner and run the design's named host checks and the receipt's Zig host suite. Save commands, binary/image digests, `--version`, exits, counts and skips. Verify no production source changed and distinguish compile-only and host checks from GPU executions.
- [ ] 2.2 Run `tf-cuda-test qwen4` and `tf-cuda-test kernel-contract 'cuda Qwen4 MoE'` on SM121, with no model server running. Require the complete device state-suite pass line, two passing kernels and eight detected controls. Do not infer live limits coverage from this name filter.
- [ ] 2.3 Run the family/launch filter, `tfq5-contract`, and the unfiltered serial contract from the design. Save per-case/live-record evidence, classify shared operator failures by the actual loader bindings, and list coverage gaps. Block on missing required evidence or a reachable failure; do not report other chips as tested.

## 3. Reproduce served correctness on Spark 1

- [ ] 3.1 Freeze and save the raw-ID and chat requests with expected witnesses from `docs/receipts/qwen4-moe-tfq5/cuda.json`. Run the packed eager reference offline and the native next-token requests separately. Require all eight native outputs and the exact seven-agree/one-disagree eager result; preserve complete top-8 rows and identify the known planet mismatch. If a hash changes, retain the failure and use the receipt-source comparison only as a diagnostic.
- [ ] 3.2 Verify loopback health, model identity and capabilities, plain token IDs, whole/streamed chat equality and completion usage. Verify explicit refusal of oversized context, image input and logprobs; record the unsupported startup settings and unqualified protocol modes in the runbook. Save actual request/response witnesses for each case.
- [ ] 3.3 Run each negative startup probe in the spec with the valid snapshot. Save exit, diagnostic and evidence the request was never served. Verify tokenization of the eight prompt strings against exact receipt IDs and report literal-marker behavior separately.
- [ ] 3.4 Replay the 12 concurrency cells with `tools/bench_concurrent.py` and the repeated-pattern fixture; check expected hashes, matched solo/plain controls, real overlap and copied-token acceptance in the positive case rather than trusting client exit status. Document any vacuous cell without counting it as positive draft evidence.
- [ ] 3.5 Replay the cache-positive chat, fresh cache-disabled control and raw disconnect fixture. Require matching hashes, cached counts of `0, 32, 32` for chat and zero for the raw control, and correct continuation after cancellation. Save raw counters and test a deliberately cache-disabled negative case against the positive-hit assertion.
- [ ] 3.6 Replay final long chat at one lane and save source, binary, request, elapsed time, prompt/output lengths, reason and hash. Compare 11,291 output tokens and `stop` against the final review receipt; do not equate a configured 1M window with 1M actual input.

## 4. Measure the unmodified baseline on Spark 1

- [ ] 4.1 Freeze the performance manifest (pre-generated IDs and digests, explicit runtime/context/lanes, draft/cache state, prefill lengths, output caps, seeds, repetitions and deadlines). Record the exact commands using `tools/bench_openai.py`, `tools/bench_concurrent.py` and `tools/bench_cache.py` where applicable, plus any small fixture driver needed for timeout or exact-request coverage. Verify it rejects missing counters, unequal hashes and invalid benchmark samples rather than scoring them.
- [ ] 4.2 Collect the required cache-disabled 2K/8K prefill, cache-positive warm chat, solo plain and distinct two-stream plain results; attempt 32K/64K only within the declared budgets. Require independent measured samples with completion and cache counters, hashes, startup, TTFT, prefill and post-first-token decode separated, and per-stream versus aggregate rates. Retain excluded attempts and any optional-cell skip reasons.
- [ ] 4.3 Collect memory evidence with `tools/memory_receipts.py` and available native/host counters for an owned process from before load through cleanup. Verify all reported measurements identify their scope and boundaries, and any missing lifecycle marker or total physical UMA peak is explicitly unmeasured.
- [ ] 4.4 Run the same solo and distinct-lane decode clients on the default-draft performance profile. For warm turns use a matching drafts-on no-cache control. Save per-request hashes, actual prompt/output counts and raw timings before computing summaries. Do not score non-overlap, early-stop or unverified samples.
- [ ] 4.5 Verify Tier 1 offline against every required Spark 1 result. Write a redacted local summary with the known planet discrepancy, unsupported features, skipped optional cases and unmeasured counters. Demonstrate that removing a required result makes verification fail. Only a passing bundle establishes the local baseline.

## 5. Confirm the baseline independently on Spark 2

- [ ] 5.1 During the approved Spark 2 window, transfer the snapshot by checksum, verify the staged manifest and pinned user-local Zig (not the 0.17.1 snap), and build in a separate clean worktree. Replay the host/device, served correctness, API and required performance/memory cases at TP=1. Use Spark 1's frozen eager rows as a labeled oracle; do not copy its native results or binary as Spark 2 evidence.
- [ ] 5.2 Verify Tier 2 from both saved bundles: require equal inputs and corresponding native token witnesses, separate local build/host evidence and non-vacuous required checks. Report per-host measurements side by side, not pooled. A missing or failed replay blocks performance claims, not the already demonstrated Spark 1 result. Leave production changes and optimization to a separate approved change.
````
