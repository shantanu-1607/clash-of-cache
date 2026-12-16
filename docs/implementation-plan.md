# Clash of Cache implementation plan

Reviewed 16 December 2026 against `73306f9` in `~/Desktop/clash-of-cache`. The competition is **Drafts on Two Clocks**. The [participant brief](../problem-statement.md) and [scoring rules](../evaluation.md) govern this plan. [Decision log](../decision.md) D020–D022 covers FIFO admission, location and naming.

**First open task at review: R1 in `benchmark/replay.py`.** This document covers the remaining work through submission. The files on disk and saved results determine progress after this review. The old setup notes in README and D020 predate the FIFO tests.

## Handoff for Antigravity

Open the existing Desktop folder. Use this prompt with Hydrogen at xhigh, including after a context reset.

```text
Read docs/implementation-plan.md in ~/Desktop/clash-of-cache. Follow the route
and fixed contracts. Use git status, existing code, tests and my last checkpoint
to find the first unfinished required task. Start at R1 on the reviewed checkout.
Confirm the task ID, its single file and the acceptance check. Read only the
relevant dependencies and the matching organizer rules. Preserve local edits.
Do one task only. For an edit, change only its named file. For a run, edit
no source. For team tasks, give me the checklist and leave authorship to me.
Do not commit, push, change repository visibility or edit other documents.
Run the listed check. Report the exact outcome, any missing evidence and
the checkpoint line. Stop. Never claim a GPU run based on CPU tests.
```

For manual coding, replace the edit sentence with “Show the insertion point and code. I will type it.” Later you can specify an exact ID, such as “Do R3 only.” A failing test stays on its current task. If the cause is in another file, report a separate one-file repair before advancing. Preserve unrelated changes.

### Route and progress

| Order | Tasks | Completion evidence |
| --- | --- | --- |
| 1 | R1–R8 on Mac | A fake clock and fake engine demonstrate release, callback, failure and timing rules. |
| 2 | P1, P2, P3, P3b, P4 on Mac, P5 on T4 | FIFO matches the oracle on both workloads. The baseline file is downloaded. |
| 3 | A1–A7 on Mac, A8 on T4 | The judge factory runs both variants. One controlled mechanism has measured evidence. |
| 4 | V1–V3 for every candidate | A varied development set, a reserved validation set and a reliable raw-file checker exist. |
| 5 | Optional B or C | Follow the decision after V3. Skip either experiment without blocking release. |
| 6 | F1–F6 | Choose a candidate, measure, verify, document, rehearse and check the judged commit. |

Keep a checkpoint in the next prompt. For a durable handoff, use a **separate** documentation turn to append a dated entry to `decision.md` when a design changes or a milestone passes. Include the reason, observed result, evidence location, last verified task and next ID. Never check off a GPU task based on a file name. If results live only in Colab or Downloads, copy the real evidence into the Desktop checkout's `results/` before closing the runtime. Most exploratory files are ignored by Git.

```text
Last verified ID | file or SHA | check and result | evidence path | unresolved issue | next ID
At review | 73306f9 | 11 CPU tests and 15 single-request T4 cases passed | results/qwen-cases.json | replay incomplete | R1
```

### Read only what the task needs

- R tasks use `benchmark/replay.py`, the `Engine` protocol in `submission.py`, and the practice and streaming sections of the brief. The engine gets no access to the driver clock or prepared future requests.
- P and V tasks use `benchmark/oracle.py`, `benchmark/metrics.py`, `tests/test_metrics.py`, `scripts/check_environment.py` and `scripts/check_qwen_cases.py`. Preserve the independent oracle. The supplied input generator is `benchmark/prepare_inputs.py`.
- A, B and C use `engine/state.py`, `engine/model_ops.py`, `engine/fifo.py`, `submission.py` and `tests/test_fifo.py`. Reuse the existing request state. The judge imports the adapter from the repository root.
- F tasks use the deliverables in the brief and the full scoring rules. Keep the original organizer files and `docs/kit-provenance.json` intact. The supplied adapter is the editable exception. New benchmark modules are allowed.

All commands below assume the repository root. Commands for planned modules become runnable after the task that creates them. Use the listed module test for a test turn and run the full local checks after a source turn. For a missing test module, first check whether its creation task has been reached.

## Review and priorities

| Area | Evidence at the reviewed commit | Decision |
| --- | --- | --- |
| Local workflow | Kit integrity passed. The checker allows adapter edits. The packager includes engine and tests. The Desktop Python works. | Skip the old setup and relocation tasks. Keep the existing ZIP name for Colab. |
| Single request | The canary emitted `[5, 2, 0, 7]`. The 129-token check used `[128, 1]`. The local T4 file `results/qwen-cases.json` has 15/15 exact token lists, budgets and valid states. | Preserve the independent oracle and original forward path as controls. The local file is ignored by Git. |
| FIFO and metrics | All 4 FIFO and 7 metric tests passed on CPU. FIFO admits at step entry, including refilling slots on the next step. | Keep that convention unless organizers clarify. Reuse the existing metrics. Multi-request T4 validation is still due. |
| Replay | `benchmark/replay.py` ends after `_prepare_requests`. Memory hooks, warmup requests, parsing and four-field payloads exist. The public inputs split into 12/0 and 4/8 initial/held. | R1 starts here. No measured end-to-end replay exists yet. |
| Submission | `submission.py` raises `NotImplementedError`. The practice command, final JSON and report are missing. README still describes setup. | Get one complete, exact, switchable mechanism working before attempting more complex batching. Update README at release. |

### Why the optimization order changed

Counts below follow from the generated public inputs and current FIFO code. They describe work, not elapsed time. For each request count `ceil(prompt_length / 128)` prefill calls and `output_tokens - 1` decode calls. The final prefill supplies token one.

| Public trace | Prefill calls | Decode calls | Non-final prefill calls | Prompt positions projected today | Positions with intermediate-only reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burst | 30 | 276 | 18 | 3,840 | 1,554 |
| Pressure | 52 | 308 | 40 | 6,656 | 1,576 |

**Equal-length decode batching has zero pairs here under the current FIFO steps.** Only one prompt can finish per step. Two 128-token prompts reach their first shared decode step with cache lengths 129 and 128. Both advance once per step, so that difference persists. Distinct public prompt lengths differ by at least 128, far beyond the possible decode offsets. This argument applies to these traces and this scheduler. Other lengths or scheduling policies can change the result.

**Try reducing wasted prefill work first.** In the installed Transformers 5.15.1 Qwen2 forward, `self.model` builds the cache before `logits_to_keep` slices hidden states for `lm_head`. On intermediate chunks we throw away every score. Requesting just one position there removes 127 projections per full intermediate chunk. Keep the original final chunk and decode operations so every score used for a decision follows the reference shape. A one-chunk prompt should see zero changes. This is a small, reversible inference decision with a measurable counter.

**Measure decode cost next.** Decode dominates the number of calls. If it dominates elapsed time too, mixed-length batching could help both clocks. First show that two or more decoders frequently overlap and packing is affordable. Keep fixed 128-token chunks until that question is settled. Count reductions alone cannot establish a speedup.

## Fixed contracts for every task

- Use one hosted Colab T4, base `Qwen/Qwen2.5-1.5B`, revision `8faed761d45a263340a0528343f099c05c9a4323`, FP16, SDPA, Torch `2.12.0+cu126`, TorchVision `0.27.0+cu126`, CUDA 12.6 and Transformers `5.15.1`. Reuse `TARGET_REVISION` from the checker in practice code. The judge supplies its loaded target. Keep weights fixed. All timed inference runs locally on the assigned GPU.
- `submission.make_engine(context, variant)` supports `"optimized"` and `"ablation"`. Each call owns fresh queues, caches, counters and policy state. Use attribute access for `target`, `device`, `eos_id`, `max_active`. Queue excess arrivals without KV. At most eight active. Keep practice, oracle and fixtures out of judge imports.
- `step(arrivals, emit) -> None` receives each arrived request once. Continue on empty lists. The engine sees only `request_id`, `arrival_ms`, `prompt_ids`, `output_tokens`. IDs are opaque. No cohort guesses from release patterns, public constants or IDs, no future arrivals, no cross-replay prompt state. The driver alone schedules releases and knows labels.
- Limits include 1–24 Burst requests, 5–24 Pressure requests, prompts 1–768, outputs 1–64, four steady streams with 12–64 outputs, offsets 0–5,000 ms. Handle ties, irregular releases, fractional scheduled times and non-aligned lengths. Use actual lengths and budgets.
- Commit each host-ready token immediately inside `step` via `emit(str, int)`. Lowest ID wins an argmax tie. EOS counts as ordinary output. Exactly the requested count, up to eight commits **per request per step**. The current path emits at most one. Never delay output for scheduling or measurement.
- While decoding after output k, KV contains the prompt and outputs 1 through k−1. The kth token is pending. Final completion clears KV and pending token. The first token comes from final prefill. Preserve this for budget one.
- Reference `FifoEngine` admits in order, snapshots decoders, advances each once in admission order, then advances the oldest prefill by at most 128, one request per forward. Retire completed work. Keep ordinary inference settings equally efficient. Never slow the reference or alter `benchmark/oracle.py` to match a candidate.
- Only the driver can compare outputs. Compute reference sequences independently outside timing, retain CPU lists, discard KV. Verify baseline against oracle, then compare every candidate with both. For Pressure, recalculate arrival times inside **each** replay.

### Local checks

Run from the repository root. These passed at review. Use `-B` to avoid bytecode files.

```sh
.venv/bin/python -B scripts/check_environment.py
.venv/bin/python -B -m scripts.check_single_request
.venv/bin/python -B -m scripts.check_prefill_boundary
.venv/bin/python -B -m unittest discover -s tests -v
```

## R · Finish the driver on CPU

Use `benchmark/replay.py` for R1, R3, R5 and R7. Add tests only in the specified test turns. Existing `_prepare_requests`, `_PreparedRequest.to_engine_payload`, `MemoryTracker` and exceptions are the starting point. Keep synthetic driver fixtures small. Enforce the full public evidence requirements at the practice boundary.

**R1 · One step's callback · `benchmark/replay.py`**

Add a private `_CommitRecorder` for one replay. Inputs are the prepared requests, family and a callable returning elapsed milliseconds. Expose `mark_delivered(request, scheduled_ms)`, `begin_step()` returning an emit closure, and `end_step()`. Pass both initial and held requests to the recorder so it knows the budgets. Only `mark_delivered` permits a callback for that ID. Maintain `token_ids`, `commit_ms`, `scheduled_arrival_ms`, unfinished delivered IDs and optional `trigger_ms`. Keep release scheduling for R3.

- Record the callback time at entry. Give each closure a unique step identity. Reject use after return, including during a later step. Enforce same-thread synchronous calls, delivered ID, exact Python types (reject bool), nonnegative token, budget and per-ID step cap. Raise the existing `CallbackViolationError` before mutating lists on invalid input. Reset step counts at step entry.
- On the first designated fourth commit in Pressure set `trigger_ms` to that exact timestamp once. Zero is a valid time. End a request when its count reaches budget. The caller will close the step in `finally`. Remember any violation even if the engine catches the exception, so the trial still fails.
- Check in memory with a constant clock and one prepared steady request. Four emits at 2.5 ms give four timestamps and trigger 2.5. Save the closure, close the step, then confirm another call raises. Run the existing suite. Stop before adding the replay loop.

**R2 · Callback tests · `tests/test_replay.py`**

Use `unittest` and a manual clock. Test R1, two IDs with eight commits each, ninth rejected with budget remaining, reset on the next step, unknown/held ID, duplicate delivery, over-budget, non-int, stale closure during another step and the earliest of two fourth commits. Check rejected commits leave lists intact. Run `.venv/bin/python -B -m unittest tests.test_replay -v` after this and every remaining R task.

**R3 · Release loop · `benchmark/replay.py`**

Implement `_run_steps(engine, requests, family, *, clock_ns, sleep_s, deadline_s)` returning the three per-ID maps. Prepare immutable driver records before starting the monotonic clock. Store heap entries as `(scheduled_ms, fixture_index, request)`. Reuse the same time origin for elapsed ms and the deadline.

1. At the boundary, gather everything due by one clock reading. Mark delivered, send fresh four-field payloads in heap order. When no releases are due but delivered work is unfinished, pass an empty list.
2. If idle, sleep only until the earlier of next release or deadline. Re-read the clock. Fail clearly on impossible progress. An intermediate prefill may emit nothing.
3. Open the recorder, run one step, close in `finally`. Check the deadline before and after every step including the final one. A non-returning step needs R7.
4. Once triggered, put held requests on the heap exactly once using `trigger_ms + offset`. Deliver at the next eligible boundary. Keep the original scheduled time even if delivery is late. Stop after the step completing every budget.

Check with a tiny scripted engine and clock. A first release at 5 ms should cause an idle wait, followed by an empty-arrival step for a second output. Check both timestamps and R2.

**R4 · Timing tests · `tests/test_replay.py`**

Prove stable tie order, overdue releases, idle wakeups, no duplicate deliveries, stripped labels, a no-output step, and no recursive step. For example, take a fourth commit at 10.25 ms, step ends at 13 ms, offsets 0 and 40. Scheduled times must be 10.25 and 50.25. A first commit at 14 ms gives 3.75 ms TTFT. Repeat with a different trigger. Include deadline during idle, no progress and final step overrun. Use a fake clock that advances deterministically.

**R5 · Measured trial · `benchmark/replay.py`**

Expose `run_trial(make_engine, requests, family, *, device, memory_tracker=None, clock_ns=time.perf_counter_ns, sleep_s=time.sleep, deadline_s=DEFAULT_DEADLINE_S)`. Here `make_engine` is a zero-argument callable bound by the practice runner. Return the raw trial mapping consumed by `compute_trial_metrics`.

1. Use a separate engine and `make_warmup_requests()` as a simple Burst replay for **every** trial. Both at zero, `[17]` × 32 and `[21]` × 160, three outputs each. Release warmup state.
2. Synchronize and reset peak via the tracker. Construct a fresh measured engine, then start the timed loop. Include release waits in its 90 seconds. Read peak allocated MiB afterward. No GPU synchronization per callback, logging or disk writes inside timing.
3. Success returns the three maps plus `peak_allocated_mib`. A failed attempt carries a non-ok `status` and `error` for existing metrics. Retain the failure and available partial data separately. CPU mocks may use zero peak. A missing GPU must fail the actual practice command.

Check with an injected tracker and two distinct fake engines. Verify reset occurs between warmup completion and measurement, then read occurs after the measured step.

**R6 · End-to-end CPU test · `tests/test_replay.py`**

Test R5's call order, fresh state and failure records. Reuse `tests.test_fifo.FakeTarget`, `make_context`, real FIFO and oracle on a small mixed trace. Feed the returned mapping directly into `compute_trial_metrics`. Require exact tokens, matching time counts and a valid Pressure gap. Run the full local suite.

**R7 · Timeout handling · `benchmark/replay.py`**

Add a wall-time guard for a blocked Python step on the Colab main thread. Scope it to the measured loop, restore prior timer/handler in `finally`, retain elapsed checks for deterministic tests. Keep any synthetic clock independent of real waiting. Test a tiny deadline with a sleeping engine and a subsequent healthy replay. A Python timer may be delayed inside native GPU code. Expose an optional timing-boundary notification for P3's external supervisor, inactive by default.

**R8 · Timeout regression · `tests/test_replay.py`**

Cover a blocked step, exception cleanup and a successful subsequent run. Assert failed trials pass through `compute_trial_metrics` and invalidate the comparison. Run the full suite. Advance only after the replay tests pass.

## P · Get a trustworthy baseline

**P1 · Reference and result helpers · `benchmark/practice.py`**

Add pure helpers for expected outputs, one trial summary and assembling the raw file below. Reuse `greedy_oracle`, `compute_trial_metrics`, `summarize_variant` and `compare_against_baseline`. Pass the designated IDs only to Pressure metrics. Check valid public bounds and exactly four true steady flags at time zero with an offset-zero delayed arrival. Require real booleans in public inputs before the existing parser can coerce truthy strings. Keep different families' IDs separate. Smoke-check with the FIFO fake target and a tiny Burst input.

**P2 · Baseline command · `benchmark/practice.py`**

Add CLI flags `--inputs`, `--trials`, `--out`, and `--baseline-only`. Initially support the explicit baseline mode only. Refuse partial runs writing the final path. Check the pinned GPU environment in a fresh process before loading the model, following `scripts/check_qwen_cases.py`. Load once, build a context with all four attributes, run oracle outside timing and bind `lambda: FifoEngine(context)` for each family. Read the actual installed environment. Check `.venv/bin/python -B -m benchmark.practice --help` on CPU.

**P3 · Recoverable results · `benchmark/practice.py`**

Record the family, variant, round and source revision before each attempt, outside timing. After the attempt, persist success or failure in a separate progress file next to the requested output. Never overwrite a previous valid final file with incomplete data. Write strict JSON with `allow_nan=False` to a temporary sibling and atomically replace the destination after validation. Keep failed runs. A process that dies leaves a visibly incomplete attempt. Test interruption after one attempt using a temporary directory.

**P3b · Hard deadline · `benchmark/practice.py`**

Use one long-lived spawned worker for the command. Load the target once inside that worker. The parent monitors its exit and R7 start/end signals for each measured loop. Use a shared monotonic time base and include idle waits. Keep setup, oracle, warmup and output serialization outside the timed region. The worker owns the callback timestamps for every variant. The parent records timeout or crash, closes the failed worker, and exits with a failed status. Preserve successful records and the failed attempt. Verify a fake sleeping worker times out and a clean worker exits normally. Test with a short injected limit. Use 90 seconds for practice.

**P4 · Practice tests · `tests/test_practice.py`**

Use fake engines, supplied CPU inputs or small synthetic equivalents and temporary files. Test per-family oracle isolation, failure retention, rejection of partial final output, bad labels, mismatched budgets and invalid baseline. Include a clean run using the real metrics. Run `.venv/bin/python -B -m unittest tests.test_practice -v`.

**P5 · Run only · Hosted T4**

Package the current checkout with `.venv/bin/python scripts/package_project.py` on the Mac or use a clean checkout on Colab. The archive still extracts to `drafts-on-two-clocks`. Record the source SHA and any local diff. In a hosted T4 runtime, run from the extracted root or checkout. Repeat setup after a runtime change.

```sh
python benchmark/setup_t4.py
python scripts/check_environment.py --gpu
python benchmark/prepare_inputs.py --out public-inputs.json
python -m benchmark.practice --baseline-only --inputs public-inputs.json --trials 1 --out results/fifo-smoke.json
```

In a Colab Python cell, prefix shell commands with `!` or put the block under `%%bash` with `set -e`. After a runtime reset, rerun setup and verify the pinned versions before collecting evidence. If using the existing setup notebook, reuse its upload and extraction cells. Confirm the extracted source contains this session's changes. The ZIP omits `public-inputs.json` and Git history. Regenerate inputs and record the source SHA on the Mac. Use a clean checkout for final evidence.

First require exact sequences for all 24 requests across the pair. Inspect time maps, peak and trigger. Then repeat with `--trials 3 --out results/fifo-baseline.json`. Download the files. These runs guide experiments. Rerun the baseline with both variants for final evidence. If baseline disagrees with the oracle, stop tuning and locate the first divergence.

## A · First submission-ready experiment

**A1 · One optional prefill switch · `engine/model_ops.py`**

Add a keyword-only `reduce_intermediate_logits: bool = False` to `prefill_chunk`. Only when enabled and `end < len(state.prompt_ids)`, pass `logits_to_keep=1` to the target. Otherwise pass the existing arguments exactly, including for fake models with strict signatures. Keep all cache updates, last-position argmax, final chunk, decode, and emission semantics. Run both canaries and FIFO tests. A 129-token prompt should use the keyword only on the first of its two calls.

**A2 · Prove the boundary · `tests/test_prefill_policy.py`**

Wrap the fake target with a spy accepting the optional keyword and recording actual call lengths and projected positions. For lengths 1, 127, 128, 129, 256, 257 and 768 check that only non-final chunks opt in. A 256-token prompt keeps full logits on chunk two. Compare outputs with the oracle at budgets 1 and 3, check pending-token/cache lengths and cleanup. Run `.venv/bin/python -B -m unittest tests.test_prefill_policy -v`.

**A3 · Connect the switch · `engine/fifo.py`**

Reuse the same queue and step order. Add a default-off keyword-only option to the constructor and forward it only to prefill. Preserve `FifoEngine(context)` as the reference. Track intermediate chunks and projected prompt positions using identical integer bookkeeping for both paths, or compute these counts in a separate diagnostic replay. Keep callbacks immediate. Run FIFO and policy tests. Avoid copying the entire scheduler.

**A4 · Judge entry point · `submission.py`**

Keep supplied types and signature. Return a new engine each time. Optimized enables A1, ablation disables only A1, and practice baseline calls the reference directly. Reject unsupported variants. Reuse `context.target`. No model loads, fixture reads or benchmark imports here. Check both factories with a fake context and run the kit integrity check.

**A5 · Adapter contract · `tests/test_submission.py`**

Through the public factory, check both variants, simultaneous independent engines, empty steps, 9 and 24 requests, opaque renamed IDs, repeated and near-matching prompts, budget one and EOS. Assert the spy sees the expected difference and both match the oracle. Verify no state survives a new factory call. Run the full CPU suite.

**A6 · All-variant command · `benchmark/practice.py`**

Keep baseline-only mode. Default to both families × all three variants. Use the actual submission factory for candidates. Rotate variant order over three rounds per family, repeat the prescribed warmup every time, and keep trial indices. Allow one-round exploratory output at a separate path. Compute summaries from raw records outside timing. Keep the baseline and ablation as separate measured runs even when they share a configuration. Check help and P4 tests.

**A7 · Evidence tests · `tests/test_practice.py`**

Verify the 18 distinct measured trials, 18 separate warmups, stable order within each trial array, all required maps, failure handling, and guard comparisons. Validate non-finite times and wrong token or timestamp counts are rejected. Use a fake run in a temporary directory. Run all local checks.

**A8 · Run only · Candidate screen**

Run the following from the prepared T4 checkout after A7.

```sh
python -m benchmark.practice --inputs public-inputs.json --trials 1 --out results/screen.json
python -m benchmark.practice --inputs public-inputs.json --trials 3 --out results/candidate-a.json
```

Inspect the first output before starting the second command. Confirm the optimization ran using A3 counters. Recheck complete token sequences and both timing guards on three rounds for finalists. Compare against run-to-run spread. Keep this small candidate as a fallback if correct. If a regression persists, record it and try the next measured opportunity. A regression can still earn full experiment credit with sound analysis.

## V · Validate every candidate

**V1 · Varied traces · `benchmark/stress.py`**

Add a deterministic development and held-out generator using different fixed seeds. Store the seed and generated inputs on the driver side. Use ordinary valid vocabulary IDs, move IDs around without changing content, and include repeated prompts, shared prefixes, one-token near matches and unrelated text. Generate both families. Keep the public fixtures intact.

- Burst cases include a single budget-one request, 8 and 9 simultaneous arrivals, and a 24-request queue. Cover prompt lengths 1, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257, 767 and 768. Mix outputs 1, 2 and 64. Include ties and irregular releases up to 5,000 ms.
- Pressure cases include exactly four designated streams at zero with different lengths and budgets from 12 to 64. Try one delayed request and a larger queue. Include a zero offset and multiple nonzero offsets. Never pass labels to the engine.
- Reuse the practice and oracle helpers to run one correctness trial per trace and variant with fresh engines. Add `--split dev|heldout`, `--check-only` for CPU fixture checks and `--out` for results. Save the first differing request and token index. Freeze the held-out inputs now. Use them only after selecting the configuration at F1.

Check with `.venv/bin/python -B -m benchmark.stress --split dev --check-only`. Generate twice and compare serialized fixtures. Then run `python -m benchmark.stress --split dev --out results/dev-a.json` on T4. Require exact sequences, budget counts and valid callbacks. Give each later candidate its own output path.

**V2 · Independent evidence check · `benchmark/verify_results.py`**

Build a read-only CPU command accepting `--inputs` and `--results`. Load strict JSON. Require both families, all three variants and three trials each, matching environment pins and finite positive GPU peaks. Match every request key set to its fixture. For each ID verify exact integer tokens, expected count, same number of finite nondecreasing timestamps, and first commit at or after scheduled arrival. Validate the following identities for every trial.

```text
Burst scheduled[id]    = fixture arrival
Pressure steady time   = 0
Pressure trigger       = min(commit_ms[id][3] for the four designated IDs)
Pressure delayed time  = trigger + that request's fixture offset
```

Allow only rounding error for floating-point times. Compare all sequences with the first baseline for that family. P5 and the practice runner independently establish oracle agreement on T4. The CPU checker alone cannot establish that. Recompute per-trial metrics and summaries with the existing functions. Print exact fractions, median timings, peak MiB, both relevant guard ratios and per-trial spread. Flag ineligibility separately from invalid data. Return a failing exit code for invalid evidence or inexact output. Check the CLI help and a deliberately truncated in-memory example.

**V3 · Evidence regressions · `tests/test_verify_results.py`**

Exercise a valid synthetic 18-trial file, then corrupt one thing per case. Include missing trial, NaN, mismatched keys, wrong token, wrong budget, scheduled time set to delivery time, reused Pressure trigger, non-monotonic commits and a failed run. Run the full CPU suite. Verify the downloaded candidate with the command below.

```sh
.venv/bin/python -B -m benchmark.verify_results --inputs public-inputs.json --results results/candidate-a.json
```

### Decide whether to optimize further

A working A candidate plus V checks can proceed directly to F1. If a timing guard fails, investigate the affected requests before selecting that candidate. If time allows, do B1. Choose **one** branch from its measurements. Retain A's exact source revision, raw data and configuration for comparison. The profile and development workloads guide decisions. Held-out data stays reserved.

## B · Optional decode experiment

**B1 · Find the expensive operation · `benchmark/profile_ops.py`**

Implement `python -m benchmark.profile_ops --inputs public-inputs.json --out results/profile.json`. In a separate diagnostic run record ready decoder count, actual cache lengths, prompt chunk lengths, prefill and decode durations, and host transfer time per step. Tie the largest measured gap or TTFT to the operations between its endpoints. Keep synchronizations used for profiling outside official practice. Verify the counters reconcile with FIFO's call counts in the review table.

If few decoders overlap, skip B2–B8. If prefill dominates stalls, try C. If neither pattern is clear, keep A and finish release. Use V1 for varied traces throughout.

**B2 · Estimate the opportunity · `benchmark/profile_ops.py`**

Use B1's step records to count how often 2, 4 or 8 decoders are ready together. Compare the sum of individual decode times in each step to the largest single decode time in that step. The difference is an optimistic estimate of avoidable serial work. No batching implementation is needed here. Proceed only if overlap affects the slow requests or worst gaps and the opportunity exceeds the variation across the A runs.

**B3 · Pack and recover cache rows · `engine/batching.py`**

Inspect the installed 5.15.1 cache API. Use an explicit row-to-request mapping. Derive layer and head dimensions from the model. For real processed lengths 3 and 5, left-pad the short history to width 5. The attention masks including the next input are `[0,0,1,1,1,1]` and `[1,1,1,1,1,1]`. The one-token logical position IDs are 3 and 5. After appending, retain the last 4 and 6 real entries respectively. Validate that the model honors these logical positions and masks. Keep source caches isolated and remove padding from all layers. Check a synthetic round trip before a real forward.

**B4 · Cache tests · `tests/test_batching.py`**

Cover the B3 example, reordered rows, a singleton, one row finishing early, changing group membership and independent mutation of recovered caches. Check keys and values for every layer. Run `.venv/bin/python -B -m unittest tests.test_batching -v`.

**B5 · One batched forward · `engine/batching.py`**

Consume one pending token per row under inference mode. Map each argmax back to its request. Emit ready Python integers immediately in stable row order. Update lengths and budgets, clear completed rows, recover each surviving cache, and use the existing decode path for a singleton. Never wait for more arrivals. Check that a two-row decode matches two independent forwards and handles one finishing row.

**B6 · Measure the real implementation · `benchmark/profile_ops.py`**

Now time the actual B5 helper against independent decode on the same inputs, including packing, masks, transfer, callbacks and extraction. Test groups of 2, 4 and 8, mixed lengths, long contexts, and changing row order over multiple tokens. Recreate independent caches before each comparison. Reject a single token mismatch or a gain erased by copies. Save the observed costs and shapes.

**B7 · Scheduler integration · `engine/fifo.py`**

Add a default-off option for validated groups. Keep the reference unbatched. Maintain the decoder snapshot, one prefill step and A1 setting. Use only current ready state. Run the full suite and test the opt-in path with a small T4 replay before changing the factory.

**B8 · Controlled switch · `submission.py`**

Enable batching only for optimized. Use the same A1 setting for optimized and ablation. Keep practice baseline original. In a separate A5 turn, verify both variants and their intended flags. Repeat A8, V1 development checks and V3 verification with fresh result names. Compare end-to-end measurements to A. Restore the last exact candidate if this one fails.

## C · Optional prefill experiment

Choose a single hypothesis using B1. If vocabulary projection dominates, try `logits_to_keep=1` on the final prompt chunk too. If individual prefill chunks dominate the worst streaming gap, try a 64-token limit while decoders are present and 128 otherwise. A smaller chunk increases call count and can delay first tokens. Keep one chunk per step and always advance the oldest prefill. Changing FP16 projection or chunk shape can change token choices.

1. **C1 · `engine/model_ops.py`** Add one default-off option for the chosen hypothesis. Retain the A1 control and exact reference defaults. Check both existing canaries.
2. **C2 · `tests/test_prefill_policy.py`** Cover 63/64/65, 127/128/129, 768 and a one-token budget. Test exact chunk boundaries, pending tokens and cleanup. For final projection check every prefill call's keyword.
3. **C3 · `engine/fifo.py`** Pass the selected option. For the chunk policy, use decoder presence at step entry. Keep admission and decode order fixed. Check a synthetic step trace with and without active decoders.
4. **C4 · `submission.py`** Compare the new option on and off. Keep A1 identical in both. The baseline still uses ordinary 128-token chunks and full logits. Run the integrity and CPU checks.
5. **C5 · `tests/test_submission.py`** Verify the ablation differs by exactly that switch. Run the suite. Repeat A8, V1 development checks and V3 verification as separate runs. Keep C only if measured results justify it.

Defer draft models, prefix stores, compilation and custom kernels until a measured bottleneck warrants them.

### Reject an unsafe or inconclusive candidate

At the first mismatch capture the shared input prefix, token index, expected/actual ID, processed length, positions, masks and row mapping. Reproduce with a clean reference cache. A different cache can affect later tokens even when today's argmax matches. A logit margin cannot prove future equality. Disable any unresolved path for release. Never repair measured output with oracle values or silently discard a failing trial.

## F · Scoring and release

**F1 · Run only · Select one configuration.** Use nearest-rank p95 at one-based `ceil(0.95 × n)`. For each trial calculate TTFT from scheduled release to first commit for all requests, makespan from earliest scheduled release to last commit, and Pressure's maximum consecutive gap per designated stream. Take p95 across the four maxima. The public Burst p95 is the largest of 12 TTFTs. At 24 requests it is the 23rd value. Take medians of trial metrics separately. Never pool timestamps.

- Exact output is worth 30 points. For each of eight hidden traces use the lowest exact-request fraction across three optimized runs, then average equally. Timeout, crash or callback violation gives zero correctness on that trace. Investigate any reference failure before interpreting timings.
- Burst and Pressure are worth 20 each. Require exact output in all three runs. Both need median makespan ≤ 1.25 × baseline. Pressure also needs median all-request p95 TTFT ≤ 1.25 × baseline. Compare with margin for noise. A failed guard zeros that trace's latency points.
- Eligible trace points are `20 × min(1, B / (2 × max(0.001, T)))` for baseline and candidate median primary metric in ms. Average the four traces per family, including zeros. Round only the final total. Use public comparisons to choose the simplest repeatable gain across both families. Official timings use the judge's IPC receipt timestamps.

Select using the three-run development comparisons. Prefer gains that repeat across rounds and keep a margin under both guards. If one family regresses, compare the two equally weighted normalized scores and examine the worst individual requests. A tie favors the simpler exact implementation. Freeze the chosen flags, source revision and ablation. Run the reserved validation set once on T4.

```sh
python -m benchmark.stress --split heldout --out results/heldout.json
```

Require exact output and valid callbacks for all cases. If a failure forces a code change, preserve the failure as a regression case and use a fresh reserved set for the next candidate. Avoid tuning against the held-out timings.

**F2 · Run only · Final evidence.** From a clean source revision on the required T4, do P5 setup and run the planned command below. It becomes available after A6.

```sh
python -m benchmark.practice --inputs public-inputs.json --trials 3 --out results/practice.json
```

Check the raw output against the schema. Each family contains baseline, optimized and ablation. Each has exactly three measured trials. Times are finite elapsed milliseconds from that replay's start. The organizer requires these fields.

```text
environment.{gpu, torch, transformers, target_revision}
workloads.<family>.<variant>.trials[i].peak_allocated_mib
workloads.<family>.<variant>.trials[i].token_ids[request_id]              list[int]
workloads.<family>.<variant>.trials[i].scheduled_arrival_ms[request_id]  number
workloads.<family>.<variant>.trials[i].commit_ms[request_id]             list[number]
```

Keep source SHA, environment, variant flags, trial order, counters and failures alongside evidence. Retain interrupted attempts and document the reason for a full rerun. Download raw results before disconnecting. Recompute tables from the raw file. Separate direct callback practice timings from official scoring claims.

**F3 · Run only · Verify the downloaded evidence**

Run from the checkout containing the generated public inputs and final raw file.

```sh
.venv/bin/python -B -m benchmark.verify_results --inputs public-inputs.json --results results/practice.json
```

Expect 2 families × 3 variants × 3 trials = 18 measured replays. The public budgets give 288 Burst and 320 Pressure commits per trial, totaling 5,472 tokens and 5,472 timestamps across the file. These are checks for the public report only. Never use them to control the engine. Confirm the exact counts, both guards, any failed experiments and the selected mechanism's diagnostic counters. Resolve discrepancies before writing the report.

**F4 · `README.md` · Reproduction**

Replace stale setup status with verified install steps, input preparation, the single F2 command, the F3 check, design entry points and the exact optimized/ablation difference. Document initial admission and slot refill, warmup, timestamps, peak memory, and how to find per-request records. List any additional installable dependencies in a separate `requirements.txt` task only if needed. Test from a clean checkout on T4. Keep the rerun output separate from the original evidence. Compare exact tokens, schema and measured spread.

**F5 · Team only · Report and rehearsal**

The team hand-types its own 3–5 page `report.pdf`. The report carries 20 points. Use this checklist for coverage.

- State the hypothesis for each clock and explain one complete step, KV ownership and exactness. Cite the implementation files and the single ablation switch.
- Give six rows covering every workload and variant. Include worst-run exact-request fraction, median makespan, median p95 TTFT, Pressure median p95 worst gap, and peak allocated MiB with its aggregation labeled. Link the raw trials. Include the three individual values for any surprising result.
- Trace one real win or regression to a timestamp or counter and identify the responsible code. Describe a measured limitation, team contributions, reused code and AI-assisted coding. The technical interpretation and writing belong to the team.
- For the 10-point live check, rehearse a fresh mini-trace with four short Burst requests and a Pressure trace with four steady streams followed by two long prompts. Reuse the practice helpers with the optimized factory on T4. Show exact token comparisons, callback timestamps and one inference decision within five minutes. Use organizer inputs when supplied.

**F6 · Team only · Submission check**

Verify the judged commit from the repository root after the team has added its real artifacts. Run each command separately.

```sh
git status --short
git rev-parse HEAD
git ls-tree -r --name-only HEAD -- README.md submission.py requirements.txt report.pdf results/practice.json engine benchmark
git remote get-url origin
```

Confirm all five required paths, imported source modules and the documented command exist at that SHA. The source used for F2 may precede the evidence and report commit. Compare the measured and judged revisions for any changes to inference, runner, dependencies or inputs. Remeasure affected results if execution changed. Verify the judged SHA is available on the remote. The team makes the repository public before the event deadline and submits the URL and full SHA through the announced channel. Check the event announcement for the actual deadline and submission channel.
