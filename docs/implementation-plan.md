# Drafts on Two Clocks — Implementation Plan

Prepared: 5 December 2026

Project folder: `/Users/shantanusingh/Desktop/iicpc hackathon`

Repository: <https://github.com/shantanu-1607/drafts-on-two-clocks>

Starting checkpoint: `6c5717f` — `Set up hackathon environment and Colab validation`

## 1. The recommendation

Build a correct, measurable inference engine first, then improve **decode batching and prefill scheduling**. Start with the supplied Transformers model and PyTorch SDPA. Keep speculative decoding, prefix caching, custom attention kernels, and compilation as optional experiments after the main submission works.

The central hypothesis is: combining compatible decode requests into fewer forwards can reduce repeated model work, while choosing prefill work according to current load can prevent long stalls without making new requests wait excessively. This is a hypothesis to test on the required T4, not a promised speedup.

There is no defensible way to name the fastest final design before collecting measurements. This plan aims for the strongest practical outcome by preserving a correct fallback, changing one mechanism at a time, and selecting the final design from reproducible evidence. Passing public tests cannot prove correctness on every hidden input.

Our working order:

1. Single-request generation and independent oracle.
2. Exact FIFO baseline, replay driver, and trustworthy measurements.
3. Decode batching with fixed 128-token prefill.
4. Load-aware prefill chunk selection, if numerical checks permit it.
5. Controlled ablation, additional valid workloads, and final measurements.
6. Reproducible repository, team-written report, and live demonstration.

The optimizer must remain useful for arbitrary valid arrived requests. It must never recognize a benchmark fixture or depend on request IDs.

## 2. What we are solving, in plain language

One GPU serves many requests. Some need their prompts processed before they can start answering; others are already answering and need another token.

- **Prefill:** process prompt tokens and build the request's key/value cache. The final prompt position predicts the first output token.
- **Decode:** feed the previously generated token into the model with its cache to predict the next token.
- **Scheduler:** choose which request computations to run next.
- **Batching:** run work for multiple requests together, while keeping their attention and caches isolated.
- **TTFT:** elapsed time from scheduled request arrival until the first token is committed.
- **Inter-token gap:** elapsed time between two consecutive committed output tokens.
- **Makespan:** last committed token time minus earliest scheduled arrival time.

We want new answers to start quickly and existing answers to continue smoothly. A change that improves streaming but leaves new prompts waiting too long can fail the scoring guards.

## 3. Sources and current status

The local [problem statement](../problem-statement.md) and [evaluation rules](../evaluation.md) are the authority for this plan. Keep them and the original [provenance record](kit-provenance.json) intact. If organizers publish a clarification, record it with its source and revise the affected decision explicitly.

Verified locally when writing this plan:

- The Desktop repository has the initial setup commit and an `origin` remote.
- `submission.py` still raises `NotImplementedError`.
- Environment checks, a model smoke-test script, public input generation, an upload packager, and setup notebooks exist.
- The user reports completing the Colab setup. The resulting evidence archive has not yet been independently reviewed here.
- No `results/practice.json` or `report.pdf` exists yet.
- The moved `.venv` activation script still points to the old folder; repair the local environment before relying on activation.
- The provenance checker currently treats editing `submission.py` as an integrity failure.
- The packager currently includes only known root files and `benchmark`, `scripts`, `docs`, and `notebooks`. It will omit a new `engine` or `tests` directory until updated.

All new local project files belong under the Desktop project folder. Do not recreate or write into the old Documents project location. Colab's `/content` is temporary execution storage; retain source on the Mac and in Git, and download measured evidence before deleting a runtime.

## 4. Rules that shape the implementation

| Requirement | Implementation consequence |
| --- | --- |
| One hosted Colab NVIDIA T4 | Collect submitted performance and model correctness evidence on that hardware. CPU tests check logic only. |
| Target `Qwen/Qwen2.5-1.5B`, FP16 | Keep target weights and precision fixed; use the base model, without chat templates or sampling. |
| Revision `8faed761d45a263340a0528343f099c05c9a4323` | Pin model and tokenizer; record revision in results. |
| Torch `2.12.0+cu126`, Transformers `5.15.1` | Use the supplied installer; keep TorchVision `0.27.0+cu126` and CUDA 12.6 checks. |
| Reference attention is SDPA | Load the practice target explicitly with SDPA and record its configuration. |
| `make_engine(context, variant)` | Return a fresh engine for `optimized` and `ablation`; use `context.target`, `.device`, `.eos_id`, `.max_active`. |
| `step(arrivals, emit)` | Accept each request once, retain unfinished work, and progress on empty arrivals. |
| At most eight active requests | Waiting requests remain queued without active inference/KV state. Honor the context limit. |
| Prompt 1–768 tokens; output 1–64 tokens | Handle boundaries and non-aligned lengths, including one-token requests. |
| Exact greedy output | Match token IDs and count against the single-request oracle; ties choose the smallest ID. |
| EOS does not stop generation | Stop only at the requested output count. |
| At most eight commits per request per step | Start with one; explicitly enforce the cap if adding speculation. |
| Synchronous host-ready callback | Emit Python `str`/`int` values during `step` as soon as committed tokens are available on the host. |
| Fresh state per factory call | Reset queue, caches, counters controlling policy, and prompt-derived state for every replay. |
| No future arrivals or workload recognition | Only the driver sees future fixtures and Pressure labels. |
| Prefix reuse only within a replay | Any optional prefix store is owned by the fresh engine, never a process-global prompt cache. |
| No outbound inference after timing starts | Download/load needed models beforehand; keep timed inference on the assigned GPU. |
| 90-second replay deadline | Include release waits; retain failures rather than silently dropping slow runs. |
| Public repository by submission | Development may remain private; change visibility before the deadline and submit the full commit SHA. |

Hidden workloads contain up to 24 requests and irregular releases up to 5,000 ms. Pressure includes four designated steady streams, each with 12–64 output tokens. Do not assume the public counts, lengths, four waves, or ID conventions.

## 5. Optimize the actual score

Correctness is worth 30 points, Burst latency 20, Pressure latency 20, reproducible evidence/report 20, and the live check 10.

For each trace, the judge takes the median of each timing metric over three runs. Correctness uses the lowest exact-request fraction across those three optimized runs, then averages equally over all eight hidden traces.

A trace earns latency points only when every request is exact in all three optimized runs and its guards pass:

- Burst: median makespan must be at most 1.25 times baseline.
- Pressure: median makespan and median p95 TTFT must each be at most 1.25 times baseline.

For an eligible trace, with baseline primary metric `B` and optimized metric `T` in milliseconds:

```text
normalized latency points = 20 × min(1, B / (2 × max(0.001, T)))
```

The four trace scores are averaged within each family. Baseline parity with exact output and passing guards yields 50/70 numerical points; roughly halving both primary metrics reaches the latency ceiling. These are scoring consequences, not predictions for our implementation.

Selection priorities:

1. Exact outputs and a valid adapter on every development test.
2. Comfortable guard margins, rather than a configuration barely passing 1.25× once.
3. Stable improvement in both families and on additional valid traces.
4. Simpler implementation and lower variance when candidates are effectively tied.

Do not optimize average token latency or throughput alone. Public Burst p95 is the maximum of 12 TTFT values; public Pressure p95 is the maximum of four per-stream worst gaps. Tail behavior matters.

## 6. Proposed source layout

The following files are planned, not already implemented. Keep the adapter small and the reusable implementation in a package.

```text
submission.py                    # Required factory, imports engine implementation
engine/
  __init__.py
  state.py                       # Request lifecycle and cache ownership
  model_ops.py                   # Prefill/decode operations around context.target
  fifo.py                        # Faithful reference scheduling
  scheduler.py                   # Optimized policy and ablation configuration
  batching.py                    # Cache packing, masks, row mapping, extraction
  config.py                      # Explicit, fixed experiment settings
benchmark/
  oracle.py                      # Independent single-request 128-token oracle
  replay.py                      # Arrival release, callbacks, warmup, deadline
  metrics.py                     # Exactness, nearest-rank p95, guards
  practice.py                    # One-command public experiment
  stress.py                      # Deterministic additional valid traces
  profile_ops.py                 # Diagnostic T4 profiling, separate from scoring
tests/
  test_contract.py
  test_fifo.py
  test_replay.py
  test_metrics.py
  test_cache_semantics.py
  test_t4_correctness.py
scripts/
  check_environment.py           # Retain with explicit adapter-edit policy
  package_project.py             # Extend to ship new implementation directories
notebooks/
  setup-colab.ipynb
  practice-colab.ipynb           # Thin commands around repository code
docs/
  implementation-plan.md         # This document
  experiment-log.md              # Actual observations and decisions
results/
  practice.json                  # Required measured evidence
  ...                            # Selected diagnostic artifacts if useful
README.md
requirements.txt
report.pdf                       # Team-written, 3–5 pages, added at submission
```

Keep benchmark fixtures, future releases, oracle outputs, and cohort labels outside the engine package. The adapter must run using only the official context and request fields, without a working-directory assumption or required private local file.

## 7. Phase 0 — Make the development workflow reliable

Tasks:

1. Inspect the downloaded environment/smoke evidence, if available. If missing, rerun the checks in the next T4 session. Do not treat smoke output as oracle validation.
2. Recreate the local virtual environment at the Desktop location when needed. Use `python -m pip` with the intended interpreter. Preserve the old environment until the replacement is usable.
3. Change the integrity checker to keep verifying immutable organizer artifacts while allowing the intended adapter implementation to evolve. Retain the original `submission.py` hash as provenance; do not replace it with a new hash and call the modified file original.
4. Extend the upload packager to include `engine/`, `tests/`, and any tracked configuration needed to run. Test an extracted archive from outside the project directory. Keep model caches, virtual environments, credentials, and generated archives out of it.
5. Use the Mac as the editing/Git location; transfer a known source version to Colab. Record the source commit and whether the working tree was dirty when measuring. Never embed a GitHub token into a notebook or URL.
6. Keep existing official files unchanged. Add benchmark modules alongside the supplied scripts.

Exit gate: an extracted source archive contains all imports needed by the future adapter, and environment checks distinguish source integrity from runtime verification.

## 8. Phase 1 — Single-request generation and independent oracle

### Request state

Use a small explicit state object:

```text
request_id, arrival_ms, admission_sequence
prompt_ids, prompt_cursor, output_budget
phase: WAITING | PREFILL | DECODE | DONE
kv_cache, processed_length
pending_token, emitted_count
```

`pending_token` is the last committed token that has not yet been fed through the model. This distinction prevents the most common off-by-one cache bug.

### Prefill algorithm

For the first implementation and oracle, use chunks of up to 128 prompt tokens:

1. Slice `prompt_ids[cursor:min(cursor + 128, prompt_length)]`.
2. Call the model with that slice, `use_cache=True`, and the request's existing cache.
3. Store the updated cache and advance the cursor by the real chunk length.
4. If prompt tokens remain, emit nothing.
5. Otherwise choose argmax at the last real prompt position, convert to a Python integer, and immediately emit the first output token.
6. If the output budget is one, finish. Otherwise store the emitted token as `pending_token` and enter DECODE.

### Decode algorithm

1. Feed only `pending_token`, with the existing KV cache.
2. The forward consumes that token and predicts the following output token.
3. Store the updated cache, emit argmax, and update `pending_token`.
4. Release the request's cache when the emitted count reaches its budget.

Invariant after emitting `k >= 1` tokens: the cache represents the full prompt plus the first `k - 1` output tokens. The kth output token is pending consumption. An output token being emitted does not mean it has already entered the cache.

Use evaluation mode and `torch.inference_mode()`. Start with the normal model forward path; avoid `generate()` because its defaults can hide EOS stopping and other generation behavior. Do not add BOS/EOS/chat formatting to already tokenized inputs.

### Independent oracle

Implement a deliberately small loop in `benchmark/oracle.py` that runs each request alone with 128-token prefill, then one-token decode. It must not call our optimized scheduler, cache-packing code, or FIFO engine to obtain expected results. Sharing the immutable model and request definitions is fine.

Compute expected token lists outside timed replays and retain those lists on CPU in the evaluator. Destroy oracle KV state before measuring. Never pass expected outputs to an engine.

Use the supplied synthetic canary to exercise the real commit/argmax path: expected IDs `[5, 2, 0, 7]` include an argmax tie and EOS before completion. The current setup check merely reads synthetic rows; it does not yet validate the new engine's behavior. If an official Qwen canary is provided later, add that independent check.

Exit gate: canary behavior passes; T4 single-request results match the independent oracle for short, boundary, and non-aligned prompts and output budgets 1, 2, and 64.

## 9. Phase 2 — Implement the organizer's FIFO baseline

Maintain an arrival-ordered waiting queue and an admission-ordered active collection. Initial admission fills free slots up to `context.max_active`.

One step:

```text
enqueue newly delivered arrivals in their supplied order
admit waiting requests into free slots
snapshot active requests already in DECODE, in admission order
for each request in that snapshot:
    perform one one-request decode forward
    emit immediately; retire if complete
select the oldest admitted request still in PREFILL
if there is one:
    process one chunk of at most 128 tokens, in a one-request forward
    emit only if that chunk finishes its prompt; retire if complete
```

A request that finishes prefill is not decoded again in that same step. Continue progress when `arrivals=[]`. Do not use a whole-answer generation loop inside `step`.

The text does not fully spell out whether newly freed slots are refilled within the same call or at the next step. Start with admission at step entry, document it, and check any organizer reference/clarification if available before freezing comparative evidence. Do not alter reference behavior to make our baseline artificially slower.

Freeze the reference scheduling order and chunk size. Use efficient normal inference settings consistently; keep unnecessary logging, extra synchronization, model reloads, and artificial delays out of the baseline. If changing a shared model helper later, rerun the baseline and report the change.

Exit gate: baseline output matches the independent oracle; a fake backend trace confirms the expected decode-before-prefill order, chunk boundaries, queue behavior, and one-request forwards.

## 10. Phase 3 — Build the replay driver and metrics

### Timing and arrivals

Use a host monotonic clock such as `time.perf_counter_ns()`, converted to elapsed milliseconds. Both variants use the same driver and callback path.

At each step boundary:

1. Collect all due requests in scheduled-time order, breaking ties by fixture order.
2. Deliver each exactly once, containing only the four allowed fields.
3. Invoke `engine.step(arrivals, emit)` even if arrivals is empty while unfinished delivered requests exist.
4. If no delivered unfinished work remains, wait until the next scheduled release. Use the actual clock after waking; do not backdate delivery.
5. Stop after the step that completes every required token budget.

The driver can track delivered requests versus emitted counts; it must not require extra methods beyond the official engine protocol.

For Pressure, retain `steady` labels only inside the driver. When any designated stream commits token four, capture that callback's timestamp once. Convert delayed offsets into absolute arrival times using that trigger. An offset-zero arrival is delivered at the next step boundary, not recursively inside the callback. Recompute the trigger independently for each trial and variant; never reuse the baseline's absolute release times for the optimized replay.

Every callback records its own timestamp, request ID, and Python integer token. Validate callback scope, known/delivered IDs, token counts, and at most eight commits per request per call. Do not delay ready outputs until the end of a step. A batch whose tokens become host-ready together may emit them consecutively in stable order without intentional waits.

Use a watchdog around replay execution for blocking failures as well as deadline checks between steps. A timeout/crash is a recorded failed run, not a discarded outlier.

### Warmup and memory

Before every measured replay:

1. Build a warmup engine and run the fixed pair at time zero: 32 copies of token 17 and 160 copies of token 21, each requesting three outputs.
2. Discard warmup request/KV state and ensure its GPU work is complete.
3. Build a fresh measured engine with empty request-derived state.
4. Reset `torch.cuda.reset_peak_memory_stats()` after warmup and before starting the replay clock. Include allocations for the fresh engine by resetting before constructing it where practical.
5. Run the replay, then read `torch.cuda.max_memory_allocated() / 2**20`.

Do not retain a prior trial's engine, baseline KV tensors, or GPU logits. Allocated peak includes live model weights and engine allocations; report it honestly rather than subtracting weights. Model loading and setup remain outside the replay. Request-specific preparation for unreleased requests is prohibited.

Host-visible token transfer provides the synchronization needed to timestamp committed output. CUDA events can help diagnostic profiling, but kernel timings are not a replacement for host-observed latency. Avoid full-device synchronization on every operation in measured runs.

The official judge uses worker/IPC receipt timestamps. Our direct callback practice driver is a local approximation; do not claim public practice timings reproduce the private score exactly.

### Metric formulas

```text
nearest_rank_p95(values) = sorted(values)[ceil(0.95 * len(values)) - 1]
TTFT[r] = commit_ms[r][0] - scheduled_arrival_ms[r]
gap[r, i] = commit_ms[r][i + 1] - commit_ms[r][i]
Burst primary = p95(TTFT for all requests)
Pressure primary = p95(max(gaps[r]) for the four designated streams)
makespan = maximum final commit time - minimum scheduled arrival time
exact_request_fraction = fully matching requests / total requests
```

Compute each trial's metrics first, then take each metric's median across three trials. Do not pool all timestamps into one p95, use interpolated percentiles, or substitute averages for the required maxima. Output-length-one requests have no inter-token gap; the four designated streams always have multiple tokens.

### Evidence format

The final public file must contain:

```text
environment:
  gpu, torch, transformers, target_revision
workloads:
  burst:
    baseline:  {trials: [trial_1, trial_2, trial_3]}
    optimized: {trials: [trial_1, trial_2, trial_3]}
    ablation:  {trials: [trial_1, trial_2, trial_3]}
  pressure:
    baseline:  {trials: [trial_1, trial_2, trial_3]}
    optimized: {trials: [trial_1, trial_2, trial_3]}
    ablation:  {trials: [trial_1, trial_2, trial_3]}

each trial:
  peak_allocated_mib
  token_ids:            {request_id: [Python integer IDs]}
  scheduled_arrival_ms: {request_id: elapsed milliseconds}
  commit_ms:            {request_id: [elapsed milliseconds]}
```

Record source SHA, configuration, run order, Python/CUDA versions, SDPA settings, failures, and diagnostics in additional metadata or a companion artifact. Required fields must remain present. JSON must be valid and finite, with token/time list lengths matching budgets. Write results after timing; keep diagnostic disk I/O out of callbacks.

Exit gate: fake-clock tests prove arrival ordering, dynamic Pressure triggering, p95, makespan, and guards; both real public workloads complete exactly on T4. Then preserve the first baseline evidence.

## 11. Phase 4 — Profile before choosing optimization details

In a separate diagnostic command, measure representative operations on the pinned T4:

- Prefill chunks 32, 64, 128, and 256 at several real context lengths, including 127/129 and near the maximum.
- Decode batches of 1, 2, 4, and 8, first with matching context lengths, then mixed lengths.
- Cache packing/unpacking, tensor allocation, host token transfer, and per-step overhead.
- Optional vocabulary projection cost versus transformer computation.

Use synthetic valid inputs independent of the benchmark fixtures. Repeat enough to detect noise. Record hardware and settings. Profiling may use CUDA events and synchronization because these are diagnostic runs.

The pinned local Qwen implementation and [Transformers 5.15.1 documentation](https://huggingface.co/docs/transformers/v5.15.1/en/model_doc/qwen2) expose `logits_to_keep`. Computing only needed final-position logits is a candidate for reducing unnecessary projection work. Verify exact token equality first; changing matrix shapes can change arithmetic. Apply shared helper changes consistently to comparisons, or isolate them as their own measured mechanism.

Deliverable: a short experiment log identifying the dominant measured costs and the first candidate to implement. Do not pick a chunk size from a paper's hardware results.

## 12. Phase 5 — Decode batching, with fixed prefill behavior

### First candidate: compatible lengths

Keep admission FIFO and prefill chunks at 128. Group currently ready decode requests with equal processed lengths, concatenate their compatible cache rows, and perform a one-token-per-request forward for each group. Never wait for future arrivals to fill a batch. A singleton uses the existing single-request path.

Maintain an explicit `row -> request` mapping through every pack, forward, and extraction. Emit each row's argmax as soon as the result vector is host-ready. Remove completed rows and safely recover per-request cache ownership. Check that mutating one request cannot mutate another's cache.

This limits initial masking complexity, but may provide little benefit if lengths rarely match. Profile the full cost, including cache movement. Fewer forward calls alone do not prove lower latency.

### Second candidate: differing context lengths

Proceed only if profiling suggests the potential gain justifies the extra state handling.

1. Maintain a true valid cached length for every row.
2. Pack past K/V into a shared physical length; mask every padded key position.
3. Feed one pending token per row and set its logical position to that row's real processed length.
4. Ensure the new key/value occupies the intended physical location, with the correct attention mask for that layout.
5. After the forward, extract valid old K/V plus the new K/V, excluding padding, or retain a persistent layout with correct row metadata.
6. Keep padding out of logical sequence lengths and rotary positions.

Inspect the installed 5.15.1 `Cache`/`DynamicCache` implementation rather than assuming an older tutorial's tuple format or `cache_position` signature. The currently inspected Qwen forward accepts `position_ids`, `attention_mask`, and `past_key_values`; unsupported keyword assumptions are a compatibility risk.

Start with explicit packing/extraction for auditability. Consider persistent slot buffers only after correctness passes and profiling shows copying is a real cost. Derive cache dimensions from model configuration; do not hard-code guessed layer/head counts.

Exit gate: complete generated token sequences match the independent oracle on T4 across cache lengths, batch membership changes, and all development traces. Reject batching configurations with unresolved token mismatches, even if their speed looks good.

## 13. Phase 6 — Prefill scheduling based on observed load

Only proceed after the fixed-128 candidate is understood. The proposed policy keeps FIFO admission, services all ready decoders each step, and grants bounded prefill work afterward. It uses no workload label, ID parsing, or future-arrival prediction.

First adaptive experiment:

- With no decoding requests: consider a larger profiled chunk, capped at 256 initially, to reduce prompt-processing overhead.
- With decoding requests: choose among validated chunk sizes 32, 64, and 128 using current decoder count, context lengths, and a fixed T4 cost estimate.
- Always advance the oldest admitted unfinished prefill when one exists. A decode-priority rule must not starve prompts.
- Keep at most one prefill chunk per step initially; this bounds how long the driver goes without checking arrivals.
- Use a fixed, measured per-step time budget rather than the public trace's release offsets. If no candidate fits, use the smallest validated chunk and record the budget overrun.

Conceptual selection:

```text
estimated decode time + estimated prefill time + measured scheduling overhead
    <= chosen step-time budget
```

The budget and cost table are explicit configuration derived from independent profiling. These estimates guide a scheduler; they are not hard timing guarantees. Freeze configuration before final evaluation and reset any online adaptation per engine. Avoid slow runtime autotuning inside the measured replay.

Compare against fixed 64 and fixed 128 alternatives. Adaptive behavior is worth keeping only if it improves the trade-off beyond a simpler fixed policy.

Do not introduce shortest-prompt-first ordering initially: it adds another variable and can increase tail waiting. A later admission/reordering experiment must include aging or another bounded-wait rule and be tested on 24-request queues.

Changing prefill chunk size also changes computation shape. It must pass the same exact-output checks as batching; a conceptually equivalent causal computation is not automatically numerically identical.

Exit gate: exact output, passing makespan/TTFT guards, and a measurable benefit across both public families and varied valid development traces.

## 14. Numerical correctness is an independent engineering problem

PyTorch documents that batched and unbatched operations can produce slightly different floating-point results. Consequently, mathematically equivalent batching or chunking can change an argmax near a tie. Setting a random seed does not eliminate that risk. [PyTorch 2.12 numerical accuracy](https://docs.pytorch.org/docs/2.12/notes/numerical_accuracy.html)

For each mismatch, find the first differing token and record, in a diagnostic run:

- The identical prompt and previously committed prefix used by both paths.
- Prompt cursor, cache length, position IDs, padding/attention masks, and batch membership.
- Expected/actual token IDs and the leading logits with their margin.
- Whether returning to the single-request, 128-token path restores equality.

First rule out state/mask errors, then investigate numerical differences. Do not accept near-equal logits as a substitute for matching token IDs. Do not claim a top-two-margin threshold is a proof of correctness; altered cached states can affect later tokens.

A fallback must also have valid reference-compatible cache state. Switching to a single-request forward after building a numerically different cache does not automatically restore the oracle path. Rebuilding from the observed prefix may be necessary and its time must count.

Our default response to an unresolved optimization mismatch is to disable that mechanism in the release candidate. We retain the separate oracle and faithful implementation throughout development.

## 15. Ablation design

The final optimized/ablation pair must differ in one clearly identified mechanism:

| Final mechanism being claimed | Optimized | Ablation |
| --- | --- | --- |
| Decode batching | Validated decode batches, fixed prefill policy | Single-request decode, identical prefill policy |
| Adaptive chunk selection | Same validated backend with load-aware chunks | Same backend with fixed 128-token chunks |
| Prefix reuse, if adopted later | Same engine with within-replay reuse | Same engine with reuse disabled |

Pick the row that matches the actual final evidence. Do not call an entirely different engine an ablation of several simultaneous changes. Keep environment, fixtures, timing, weights, precision, and unrelated optimizations constant.

If optimized and ablation have similar timings, report that. A sound experiment explaining a regression can still earn the report points. Avoid adding complexity merely to make the design sound more advanced.

## 16. Optional experiments and when to stop

Only attempt an optional direction after the required public experiment and a submission-quality fallback exist. Reserve time for reruns, report, and live practice.

| Direction | Potential benefit | Required evidence / stop condition |
| --- | --- | --- |
| True mixed prefill/decode execution | Share work across prompt and decode tokens | Requires a real common execution path and isolated per-request attention. Stop if padding/copy overhead or numerical errors erase the benefit. |
| Within-replay prefix reuse | Avoid repeated processing of exact shared token prefixes | Exact token comparison, immutable shared cache or copy-on-write, safe eviction, fresh replay state, and correct first-token logits for a full hit. Test near matches and cache aliasing. |
| Token-lookup speculation | Propose repeated continuations without another model | Target verification before emission, correct mismatch handling/cache rollback, proposal depth bounded by output and commit limits. Retain only if accepted-token gains beat verification overhead. |
| Optional Qwen2.5-0.5B draft | Potentially commit multiple verified tokens per target pass | Pin revision `060db6499f32faf8b98477b0a26969ef7d8b9987`; measure memory, draft overhead, and exact verification. Do not switch target precision. |
| Compilation or CUDA graphs | Reduce repeated launch overhead | Supported by the pinned T4 stack, correct dynamic state handling, and no fixture-derived precomputation. Record cold/shape behavior and keep an eager fallback. |

The [Sarathi-Serve paper](https://arxiv.org/html/2403.02310v1) motivates chunked prefill and co-scheduling decode work. Its results are not evidence that our small model on a T4 will achieve the same gain. Running separate prefill and decode forwards is not the same as implementing its mixed execution path.

If time becomes tight, stop adding features. Keep the strongest correct candidate and finish reproducibility, analysis, and live understanding.

## 17. Tests that protect real requirements

Use lightweight CPU tests with a fake backend for scheduling and driver behavior. Use T4 model comparisons for numerical correctness. Avoid tests that merely repeat implementation details.

| Area | Required cases |
| --- | --- |
| Greedy/termination | Synthetic tie; EOS in the middle; output budgets 1, 2, 64; no extra token |
| Prefill boundaries | Prompt lengths 1, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257, 767, 768 |
| Queue/lifecycle | 1, 8, 9, and 24 arrivals; simultaneous arrivals; slot release; completion during prefill; calls with no new arrivals |
| Baseline order | Existing decoders in admission order, then one oldest prefill chunk; no extra decode after final prefill in the same step |
| Driver | Stable tie order; fractional trigger-derived times; overdue arrivals; idle intervals; offset-zero Pressure release; callback outside step; watchdog failure |
| Metrics | Nearest-rank p95 with small n; public max behavior; makespan; median of per-run metrics; guard boundary at 1.25×; failing-run retention |
| Caches | Correct pending-token invariant; batch row reorder; mixed lengths; padding excluded from cache extraction; no cross-request mutation |
| Input variety | Diverse valid tokens, repeated prompts, shared prefixes, one-token near matches, irregular output budgets |
| Generalization | Irregular releases through 5,000 ms; changed opaque IDs; fixtures whose lengths differ from public values |
| Replay isolation | Fresh factory after a previous trial; warmup cannot populate reusable prompt state; optimized/ablation do not mutate shared weights or leave global configuration behind |

Use deterministic seeds for generated development fixtures, keep a separate validation set, and do not repeatedly retune on that validation set. Never expose the fixture seed or labels to scheduling decisions. Record which cases were actually run; planned tests are not passing tests.

## 18. Experiment protocol and decision log

1. Complete CPU contract/driver tests before using GPU time.
2. On a fresh T4 runtime, verify pins and SDPA, then run correctness checks.
3. Capture the baseline before tuning.
4. Use a small candidate grid: single decode vs validated batching; fixed 64/128 vs an adaptive policy. Expand only when a measured result suggests a reason.
5. During exploration, use short correctness and timing runs to reject weak candidates. Never present these as the required three-trial final evidence.
6. For each finalist, run baseline, optimized, and ablation three times on each public family: 18 measured replays in total, each with its own prescribed warmup and fresh state.
7. Rotate variant order across rounds to reduce systematic run-order effects. Keep all trials, including regressions and failures. If a runtime interruption invalidates a block, document it and rerun the complete block consistently.
8. Evaluate additional valid traces; freeze the selected configuration before final evidence.
9. Inspect per-request TTFT and worst-gap traces, guard ratios, and run spread. A tiny difference inside observed variability is inconclusive.
10. Preserve raw records and explain a win or regression with a concrete counter or timeline.

Useful counters: target-forward count, decode batch sizes, actual prefill chunk lengths, queue length, active count, prefill/decode work per step, cache-copy volume, and maximum step duration. Do not expose private cohort labels to the engine to obtain these counters.

Detailed profilers and tensor dumps belong in separate diagnostic runs. Lightweight counters can remain in measured code if identical across comparisons; do not add callback logging that changes the metric being studied.

For each experiment, record: hypothesis, source commit, changed parameter, correctness, both families' metrics, guard ratios, variance, relevant counter, and keep/reject decision. Do not invent benchmark numbers or convert public timing into a claimed hidden score.

## 19. Reproduction, report, and Git milestones

Planned single public reproduction command, to be implemented and documented:

```bash
python -m benchmark.practice --inputs public-inputs.json --trials 3 --out results/practice.json
```

This command does not exist yet. Its final implementation should run all three variants on both public families, perform the specified warmups, verify outputs, and write the required schema. README setup must also show the official installer and input-preparation command. A new user must be able to run it from the submitted source without hidden notebook variables.

Keep notebook cells thin: upload/extract or clone a known source version, install, prepare inputs, run commands, download evidence. Put reusable logic in Python modules. If experiments change code in Colab, transfer those exact changes back before recording the final source commit.

Suggested commit sequence, committing only work that actually passes its stated checks:

1. `Document implementation and validation plan`
2. `Prepare source packaging and editable adapter checks`
3. `Implement single-request generation and independent oracle`
4. `Add FIFO scheduler and replay validation`
5. `Record initial T4 baseline measurements`
6. `Add validated decode batching`
7. `Evaluate load-aware prefill scheduling`
8. `Add controlled ablation and final practice evidence`
9. `Document reproduction and submission results`

Use feature branches for experiments if useful, such as `feature/fifo-baseline` or `experiment/decode-batching`. Keep the last known correct commit available. Avoid committing model weights, caches, virtual environments, tokens, or installation logs. Selected result artifacts must be deliberately allowed by `.gitignore`; it currently ignores most of `results/`.

The required report is **3–5 pages, written and typed by the team in its own words**. This plan is an implementation aid, not report prose to submit. Cover hypothesis, design/cache ownership, measured comparisons, one explained win/regression, a real limit, contributions, reused code, and the organizer-required disclosure of AI-assisted coding. The report's technical narrative and interpretation remain the team's work.

For the live check, practice explaining one complete step using a new small trace: which work was chosen, why its cache is correct, which token was emitted, and which timestamp/counter shows the mechanism's effect. Keep the runtime ready for the five-minute check.

Before submission:

- [ ] Fresh-clone reproduction succeeds on a hosted T4.
- [ ] `make_engine` supports both required variants and has no fixture dependencies.
- [ ] All required public runs are real, exact, and retained; failures elsewhere are documented.
- [ ] Raw JSON has both families, all three variants, three trials each, and all required fields.
- [ ] Report tables can be recomputed from raw JSON.
- [ ] `README.md`, `submission.py`, `requirements.txt`, `report.pdf`, and `results/practice.json` are present in the judged commit.
- [ ] Original rules/provenance remain intact; reused code is identified.
- [ ] Repository is public before the deadline; submit its URL and full SHA through the announced channel.
- [ ] Colab evidence is downloaded before disconnecting the GPU.

No deadline or remaining GPU quota has been confirmed in this plan. Use exit gates rather than promising calendar dates. Reserve the final part of the available time for clean reproduction, team report writing, and live practice; optional optimization must not consume that reserve.

## 20. The next implementation session

Start with Phase 0, then implement only Phase 1:

1. Repair the environment/integrity/packaging issues needed to develop safely.
2. Add the request state and single-request prefill/decode operations.
3. Add the separate 128-token oracle and synthetic canary test.
4. Run the first T4 correctness checks and inspect actual token sequences/cache lengths.
5. Save a clear commit before introducing multiple requests.

The session is successful when we can explain exactly which tokens the cache contains after each forward and demonstrate the correct output count, including EOS. That provides the foundation for every later performance claim.
