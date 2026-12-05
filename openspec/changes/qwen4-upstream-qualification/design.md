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
