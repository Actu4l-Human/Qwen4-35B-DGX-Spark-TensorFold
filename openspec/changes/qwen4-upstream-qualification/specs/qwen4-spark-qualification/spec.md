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
