# Project decisions

This is the running record of important project choices. Add an entry when a
choice is made; explain the problem, decision, reason, alternatives, and evidence
in plain language. If a choice changes, add a superseding entry instead of
silently rewriting its history. Planned checks are not passing checks.

## D001 — Work in the current workspace

- **Date:** 5 December 2026
- **Decision:** Keep source and new files in
  `/Users/shantanusingh/Documents/ChatGPT/iicpc hackathon`.
- **Why:** This is the workspace supplied for the current session. The existing
  plan's Desktop path is stale; following it would split the project across two
  locations.
- **Alternative:** Move or duplicate the project to Desktop. There is no current
  need to do that.
- **Evidence:** The repository, scripts, and working Python environment are here.

## D002 — Build and explain one verified milestone at a time

- **Date:** 5 December 2026
- **Decision:** Start with workflow preparation (Phase 0), then single-request
  generation, an independent oracle, FIFO scheduling, and measured optimization.
  Explain meaningful changes and their reasons as they happen.
- **Why:** This follows the existing implementation plan and the requested
  step-by-step learning style. A reliable correct implementation gives us a way
  to detect whether a later speed improvement changes the answers.
- **Alternative:** Begin with batching or speculative decoding. Those add cache
  and numerical complexity before we have a trustworthy reference.
- **Status:** Workflow preparation is the first milestone; inference and speedups
  are not yet implemented or measured.

## D003 — Preserve the working local Python environment

- **Date:** 5 December 2026
- **Decision:** Keep `.venv`; use `.venv/bin/python` for local commands.
- **Why:** Direct execution and shell activation both resolve to this project's
  Python 3.12.13 environment. Recreating it would not fix an observed problem.
- **Alternative:** Recreate the environment as the old plan suggested. Its
  assumption about a broken activation path does not hold in this workspace.
- **Evidence:** Checked interpreter location, activation, installed Transformers
  5.15.1, and the existing CPU environment check. This does not verify CUDA or T4.

## D004 — Allow adapter edits without changing original provenance

- **Date:** 5 December 2026
- **Decision:** Continue verifying fixed organizer files against their original
  SHA-256 hashes. Require `submission.py` to exist, but report whether its hash
  matches the original stub instead of rejecting intentional edits.
- **Why:** `submission.py` is the file we must implement. Treating every edit as
  an integrity failure would prevent development. Keeping the original hash
  preserves an honest record of what the organizers supplied.
- **Alternative:** Replace the original hash or stop checking all files. Either
  would weaken our ability to detect unintended changes to the supplied kit.
- **Validation planned:** Accept a changed adapter, reject a missing adapter,
  and reject changed or missing fixed artifacts in temporary test projects.

## D005 — Extend the explicit Colab source bundle

- **Date:** 5 December 2026
- **Decision:** Add `engine/`, `tests/`, and `decision.md` to the existing source
  archive policy. Keep collecting only named root files and supported source
  file types inside approved directories.
- **Why:** The current packager would omit the planned engine and its tests.
  A successful run on the Mac is insufficient if Colab receives incomplete code.
- **Alternative:** ZIP the entire workspace. That would include unrelated local
  files and make the upload harder to reproduce.
- **Validation planned:** Extract a bundle in a temporary directory, check its
  contents, and exercise imports without relying on the original working folder.

## D006 — Separate decisions from measured evidence

- **Date:** 5 December 2026
- **Decision:** Use this file for important choices and their reasons. Keep
  experiment observations in `docs/experiment-log.md` when experiments start,
  and actual machine-readable measurements under `results/`.
- **Why:** A design choice, an observation, and a measured result serve different
  purposes. Links between them will let us trace why a later choice was made.
- **Alternative:** Mix all three into one growing log. That makes it easier to
  mistake an expectation for a measured result.
- **Current evidence limit:** No saved T4 environment or smoke-test evidence was
  found in this workspace. No inference correctness or performance is claimed.

## D007 — User writes the implementation, with guided checkpoints

- **Date:** 5 December 2026
- **Decision:** Provide code, commands, and plain-language explanations one
  checkpoint at a time. The user writes and runs the implementation. Maintain
  this decision log directly as requested.
- **Why:** The user explicitly wants to code personally and understand each
  important choice as it happens. Small checkpoints make errors easier to locate
  and give the user an opportunity to inspect the output before continuing.
- **Alternative:** Implement the engine automatically and explain it afterward.
  That does not match the requested learning workflow.
- **Status:** Existing setup edits were already present when this guidance
  started. No engine implementation has been written during this checkpoint.

## D008 — Define single-request state before model operations

- **Date:** 5 December 2026
- **Decision:** Start the implementation with a small request-state dataclass,
  separating prompt progress, generated-token count, cache, and pending token.
  Keep this first module independent of PyTorch; initially use it only for an
  admitted single request. Add waiting/admission scheduling when FIFO begins.
- **Why:** After emitting output token k, the cache contains the prompt and
  outputs through k-1. Token k is pending consumption. Explicit fields make this
  distinction visible before adding GPU forwards or multiple requests. Keeping
  state independent of PyTorch lets us inspect it on the Mac.
- **Alternative:** Put all state into local variables inside the adapter, or
  introduce the complete multi-request scheduler immediately. Both make the
  first cache lifecycle harder to follow.
- **Validation planned:** Instantiate the state on the Mac, then check cursor,
  cache length, and output count during the later single-request model loop.
  The state module and model loop have not been implemented or verified yet.

## D009 — Start prefill with ordinary cached forwards in 128-token chunks

- **Date:** 5 December 2026
- **Decision:** Guide implementation of one prefill chunk per function call,
  capped at 128 tokens, using the supplied target model and its returned cache.
  Emit the first output only after the entire prompt is consumed. Use the normal
  logits output initially, without batching or projection optimizations.
- **Why:** This follows the prescribed reference chunking and exposes every
  state transition. Direct forwards give us explicit output-budget control,
  including the rule that EOS must not stop generation early. Starting with the
  normal forward path keeps optimization changes separate from correctness.
- **Alternative:** Use `generate()`, process the whole prompt in one forward,
  or start with optimized logits projection. These introduce behavior or
  computation-shape differences before we have a verified reference.
- **Evidence:** Inspected the installed Transformers 5.15.1 Qwen2 forward:
  it accepts `past_key_values` and `use_cache`, returns `past_key_values`, and
  derives default positions from the existing cache length for this unpadded
  single-request path. This is interface inspection, not GPU validation.
- **Checkpoint:** The user demonstrated that the request-state module imports
  and initializes with the expected values. Prefill implementation and model
  correctness are still pending.

## D010 — Decode one pending token per call

- **Date:** 5 December 2026
- **Decision:** Guide a separate decode function that consumes exactly the
  pending output token with the request's existing cache, predicts and emits
  one following token, and increments processed length by one. Reject calls
  outside decode phase or without the required pending token and cache.
- **Why:** Previously consumed tokens are already represented in the cache.
  Feeding only the pending token preserves the intended prefix without
  duplicating tokens. One output per call makes the cache lifecycle easy to
  inspect and matches the initial target-only reference behavior.
- **Termination:** Stop at the requested output count, including EOS as an
  ordinary output token. Clear the request's cache and pending-token references
  at completion because this implementation has no further work for it.
- **Alternative:** Resend the full prompt/output prefix with its existing
  cache, or add multi-token speculation immediately. The former duplicates
  cached context; the latter requires verification and rollback logic we have
  not implemented yet.
- **Checkpoint:** The user's saved state and prefill modules now pass Python
  syntax compilation after the indentation fix. Decode is being provided for
  the user to write. No real-model correctness or GPU performance is verified.

## D011 — Check the real prefill/decode functions with synthetic model outputs first

- **Date:** 5 December 2026
- **Decision:** Guide a small executable check using the supplied canary scores,
  a fake target, a length-only fake cache, and the actual prefill/decode functions.
  Check emitted IDs, inputs supplied to each forward, cache progress, and final
  cleanup. Use CPU tensors in the prepared Colab environment, where PyTorch is
  installed, rather than install GPU dependencies on the Mac.
- **Why:** The known outputs `[5, 2, 0, 7]` expose tie handling and continuation
  after EOS. Checking model inputs also detects feeding the wrong pending token.
  This isolates request bookkeeping before adding real-model numerical behavior.
- **Alternative:** Start by loading Qwen and diagnosing every failure together.
  That makes basic control-flow bugs harder to separate from model/runtime issues.
- **Limit:** A fake cache only checks bookkeeping. Passing this check cannot
  establish actual Qwen cache correctness, chunk-boundary correctness, or speed.
- **Checkpoint:** The user's saved decode function now has the corrected phase
  guard, model-call indentation, and `decode_one` name. Both modules pass syntax
  compilation. The synthetic execution check is not yet written or run.

## D012 — Transfer a current source bundle and run the canary in a fresh process

- **Date:** 5 December 2026
- **Decision:** Use the existing source packager to transfer the user's saved
  files to Colab. Extract into a new temporary directory and run the canary as
  a Python module in a subprocess with that extracted project as its working
  directory. Use the Colab environment's PyTorch on CPU for this synthetic test.
- **Why:** One ZIP preserves directories and avoids mixing newly edited source
  with an older uploaded project. A fresh subprocess avoids stale notebook
  imports and resolves the engine imports from the extracted source.
- **Alternative:** Upload individual files or reuse imported notebook modules.
  Those approaches make it easier to test an incomplete or stale source version.
- **Checkpoint:** The saved canary script and engine modules pass syntax
  compilation. A temporary source bundle contains byte-identical copies of
  the engine package, canary script, and supplied fixture. The canary has not
  yet been executed, and no model correctness or performance is claimed.

## D013 — Check the chunk boundary and one-token budget before real-model tests

- **Date:** 5 December 2026
- **Decision:** Next guide a focused synthetic case with 129 prompt tokens and
  an output budget of one. Require two prefill forwards of lengths 128 and 1,
  no early emission, and completion with no pending token or retained cache.
- **Why:** The original two-token canary fits in one prefill chunk. It cannot
  detect premature emission between chunks or incorrect final-chunk counting.
  A one-token budget also exercises completion directly from prefill.
- **Alternative:** Infer chunk behavior from the short canary or immediately
  load the real model. Neither isolates these boundary conditions as clearly.
- **Evidence:** The user supplied Colab output showing that
  `python -m scripts.check_single_request` completed with return code zero.
  Record the synthetic canary as passed based on that reported execution.
  The notebook did not display the test's stdout, and no T4 model correctness
  or performance follows from this synthetic result.
- **Status:** The boundary test is being provided for the user to write and run;
  it has not passed yet.

## D014 — Keep the greedy oracle independent of the engine helpers

- **Date:** 5 December 2026
- **Decision:** Guide a small `benchmark/oracle.py` function that runs the
  supplied target alone, with 128-token prefill chunks and one-token decode,
  returning exactly the requested number of Python integer token IDs. It owns
  its cache locally and does not import request state or model operations from
  `engine`. Use evaluation mode and inference mode; do not stop at EOS.
- **Why:** Real-model checks need an expected sequence computed outside the
  engine path under test. Calling `prefill_chunk` or `decode_one` to obtain
  expected outputs would reuse their bugs and weaken the comparison. The
  prescribed chunking keeps the reference computation aligned with the rules.
- **Alternative:** Use the engine itself or default `generate()` behavior as
  the reference. The former is circular; the latter can introduce different
  chunking or stopping behavior.
- **Evidence:** The user supplied Colab output reporting chunk lengths
  `[128, 1]`, emitted tokens `[5]`, and `Prefill boundary check passed.` The
  saved boundary script checks no early emission, exact counters, completion
  directly from prefill, and cache/pending-token cleanup. Record that synthetic
  boundary case as passed based on the reported execution.
- **Status:** The independent oracle and real-Qwen comparison are still to be
  implemented and run. Synthetic success is not a numerical correctness result.

## D015 — Validate real-model token equality before measuring speed

- **Date:** 6 December 2026
- **Decision:** After the independent oracle is written, compare its complete
  token lists with the engine on the required T4 using the pinned Qwen model,
  FP16, and SDPA. Share model weights but create separate request-local caches.
  Keep this correctness check outside performance measurements.
- **Why:** Synthetic scores verify control flow but cannot verify real attention
  caches or floating-point token choices. Speed measurements become useful only
  once the compared paths produce the required tokens.
- **Alternative:** Start benchmarking the engine after the two synthetic checks.
  That could measure a fast implementation with incorrect real-model outputs.
- **Evidence:** The user reported a successful canary process and supplied the
  boundary test's printed chunk lengths `[128, 1]`, output `[5]`, and pass line.
  Both reported synthetic checks are complete. Real-model equality and speed
  remain unverified; no expected token list is being invented.
- **Next checkpoint:** The user writes `benchmark/oracle.py` in VS Code. A
  separate comparison script and Colab T4 execution follow after review.

## D016 — Start real-model comparison with one short request and retain token lists

- **Date:** 6 December 2026
- **Decision:** Guide a standalone comparison script that verifies the required
  GPU environment, loads the pinned target in FP16 with SDPA, runs the oracle
  and engine separately on one short tokenized prompt, and saves both output
  lists plus model settings to `results/qwen-single-request.json` before
  checking equality. Bound engine calls using the prescribed chunk size and
  requested output count. Add larger cases after this first run passes.
- **Why:** One small case makes model-loading and cache issues easier to
  diagnose. Saving actual IDs preserves evidence for investigating a mismatch;
  readable generated text alone could hide token-level differences.
- **Alternative:** Begin with a large test matrix or only print decoded text.
  The former increases the first debugging task; the latter cannot establish
  exact token equality or preserve both paths' results.
- **Checkpoint:** The saved oracle and engine helpers pass syntax compilation.
  No real-model comparison has run yet. The user remains responsible for
  writing the comparison implementation; this entry records the chosen design.

## D017 — Resolve local PyTorch imports separately from the CUDA runtime

- **Date:** 6 December 2026
- **Decision:** Guide installation of the macOS PyTorch package into the existing
  `.venv` to support editor import resolution and CPU checks. Select that same
  interpreter in VS Code. Keep the prescribed CUDA dependency files and T4
  execution requirements intact; the full comparison still runs in Colab.
- **Why:** Local inspection confirms that `.venv` has no `torch` package. A
  selected interpreter cannot resolve a package that is absent from its own
  environment. A local Mac installation addresses this without trying to run
  the CUDA-only comparison on the Mac or hiding editor diagnostics.
- **Alternative:** Leave the local warning while using Colab for every import
  and execution check. That was acceptable earlier, but the user now wants
  the import underline resolved. Suppressing the warning would not supply
  the missing package.
- **Evidence:** The saved comparison script passes syntax compilation but has
  `sys.excecutable` and two `from_pretained` typos that would fail at runtime.
  Its `tokennizer` variable is spelled consistently and is not a runtime bug.
- **Status:** No source or dependency installation was performed during review.
  The user will make the code corrections and run the local installation.
- **Checkpoint — 6 December 2026:** The user's saved comparison script now uses
  `sys.executable`, `from_pretrained`, and the consistent name `tokenizer`.
  Local PyTorch 2.15.0 is installed in `.venv`; both synthetic scripts were
  independently rerun on CPU and exited successfully with the expected outputs.
  A temporary archive check confirms that the current oracle, engine helpers,
  and comparison script are bundled byte-for-byte. This local PyTorch version
  is only for Mac development; Colab still requires the organizer's pinned
  CUDA environment. Real-Qwen comparison remains pending.

## D018 — Preserve the first real-Qwen result and broaden correctness coverage

- **Date:** 6 December 2026
- **Decision:** Retain the first single-request evidence JSON and next expand
  real-model comparisons across prompt/chunk boundaries and output budgets
  before implementing multi-request FIFO scheduling or timing optimizations.
- **Why:** Agreement on one short prompt exercises real model loading, cached
  decode, token emission, and final cleanup. It does not exercise multi-chunk
  real prefills, long decode sequences, or multiple-request cache isolation.
- **Reported evidence:** The user supplied a successful Colab run on Tesla T4,
  Python 3.13.16, Torch 2.12.0+cu126, TorchVision 0.27.0+cu126, CUDA 12.6, and
  Transformers 5.15.1. The required revision and kit integrity checks passed.
  Oracle and engine both emitted `[40858, 13, 279, 6722]`; the script printed
  `Real-Qwen single-request comparison passed.`
- **Retention:** Colab saved `results/qwen-single-request.json`. At this
  checkpoint that file is not present in the local `results/` directory.
  Preserve the downloaded JSON before the runtime disappears. The supplied
  output does not record the source commit or a performance measurement.
- **Limit:** This is one reported real-model correctness case, not a complete
  correctness suite, baseline benchmark, or hidden-workload guarantee.
- **API cleanup:** Guide changing the comparison loader's deprecated
  `torch_dtype=torch.float16` argument to `dtype=torch.float16`. The installed
  Transformers source supports both and warns on the old spelling; the chosen
  precision remains FP16. No Python source was edited during this checkpoint.

## D019 — Run a small correctness matrix with fresh caches and one loaded target

- **Date:** 6 December 2026
- **Decision:** Guide a new `scripts/check_qwen_cases.py` diagnostic covering
  prompt lengths 1, 127, 128, 129, and 768, each with output budgets 1, 2, and
  64. Construct exact-length prompts by repeating and slicing a fixed tokenized
  sentence. Load the target once, but create new oracle and engine caches for
  every case. Save all completed cases to `results/qwen-cases.json`, updating
  the file before rejecting a completed failing comparison.
- **Why:** The selected lengths cover the minimum, both sides of the initial
  chunk boundary, and the maximum prompt size. The budgets exercise direct
  completion from prefill, one decode, and the longest required output sequence.
  Reusing immutable weights avoids repeated loading without reusing request
  context. A separate output file preserves the first successful short run.
- **Alternative:** Manually edit and rerun the short test for each case. That
  requires repeated loading and makes case coverage and result retention harder
  to audit. This matrix is an initial expansion, not every planned stress case.
- **Evidence:** The local `results/qwen-single-request.json` now exists and was
  inspected. It records the required model revision, FP16, SDPA, output budget
  four, equal lists `[40858, 13, 279, 6722]`, and `exact_match: true`.
- **Status:** The matrix script is being provided for the user to write. No
  matrix case has run yet; no timing or multi-request behavior is being claimed.
- **Checkpoint — 6 December 2026:** The user's saved matrix script was reviewed.
  Syntax compilation and local module import pass. The source packager includes
  the current script byte-for-byte. Its singular `cache_length_ok` variable is
  used consistently. No correction is needed from this review; all 15 real-Qwen
  cases still require Colab execution.
- **Environment preflight — 6 December 2026:** The user's attempted matrix run
  stopped before model loading because Colab had Torch 2.14.1+cu130 rather
  than the required 2.12.0+cu126. No matrix case ran, so this is not a token
  mismatch. Restore dependencies with the original `benchmark/setup_t4.py`
  installer and rerun the matrix in a fresh subprocess. Preserve the version
  checks and organizer requirement files.
- **Passed checkpoint — 6 December 2026:** Inspected the downloaded
  `qwen-cases.json` and copied an identical file to local `results/`. All 15
  selected length/budget combinations are present exactly once. Every case
  records matching token IDs, the requested token count, valid state checks,
  and a pass. Model revision, FP16, SDPA, and Tesla T4 metadata match the
  required settings. This completes the initial selected single-request
  matrix; it is not multi-request correctness or performance evidence.

## D020 — Build the FIFO reference scheduler around the verified model helpers

- **Date:** 6 December 2026
- **Decision:** Guide `engine/fifo.py` with an arrival-ordered deque of waiting
  requests and an admission-ordered active list. Admit only at step entry up
  to `context.max_active`. Snapshot existing decoders, advance each once, then
  process one chunk for the oldest unfinished prefill. Remove completed work.
  Preserve work across calls and continue when arrivals are empty.
- **Why:** This follows the prescribed reference order while reusing the
  single-request model operations already checked on T4. Snapshotting decoders
  prevents a newly prefilling request from also decoding in the same step.
  Waiting requests have no inference cache; every admitted request owns its
  own state and cache.
- **Alternative:** Generate a whole answer before servicing another request,
  decode newly prefilling work immediately, or start with batching. Those
  change the reference scheduling policy and complicate initial validation.
- **Admission clarification:** The supplied prose does not specify whether
  freed slots refill during a step. Admission at the next step entry is our
  provisional convention, as planned. Check any available organizer reference
  or clarification before freezing comparative performance evidence.
- **Status:** The FIFO class is being provided for the user to implement.
  Its scheduling order, queue limit, and interleaved cache behavior still need
  dedicated tests. No FIFO speed result or final adapter is implemented yet.

## D021 — Use the Desktop checkout

- **Decision:** Continue work in `~/Desktop/iicpc hackathon`. This supersedes
  D001's workspace location.
- **Why:** The user designated the Desktop checkout as the project location
  and asked to keep project directories out of ChatGPT and Codex folders.
- **Verification:** The Desktop checkout received the newer Git history,
  local edits, and both Qwen result files. Both CPU checks passed there.

## D022 — Rename the project Clash of Cache

- **Decision:** Use `clash-of-cache` for the GitHub repository and Desktop
  folder. Keep the Colab ZIP and extraction names to preserve the existing
  upload workflow. This supersedes the folder name in D021.

## D023 — Build the replay driver with injectable clock, strict emit guards, and retained failures

- **Date:** 16 December 2026
- **Decision:** Implement `benchmark/replay.py` around a `(scheduled_arrival_ms, fixture_index)`
  min-heap, an idle-only wait loop that re-reads the actual post-wake clock without
  backdating, a strict `in_step` callback gate enforcing types, delivered IDs, budgets,
  and the 8-commits-per-step cap, a one-shot 4th-token Pressure trigger that queues
  delayed requests for the next step boundary, a main-thread `SIGALRM` watchdog when
  running against wall-clock time, and explicit `run_warmup` / `run_measured_replay`
  wrappers that reset peak memory after warmup and before constructing the fresh engine.
  Catch timeouts and runtime/callback exceptions into `{"status": "timeout" | "error", ...}`
  trial dicts compatible with `benchmark/metrics.py`.
- **Why:** Releasing requests dynamically by elapsed time prevents engines from peeking at
  future arrivals, while keeping `steady` labels private inside the driver. Separating
  `MemoryTracker` and injecting `clock_ns` / `sleep_fn` lets deterministic CPU unit tests
  verify early wakeups, Pressure triggering, and deadlines in milliseconds without GPU time.
  Retaining failed trials prevents one timeout or crash from aborting a multi-trial sweep.
- **Alternative:** Sleep unconditionally between steps, pass all arrivals at `t=0`, or let
  trial exceptions abort the driver. Those either waste GPU time, break causality, or lose
  required failure records.
- **Evidence:** Removed an accidental `@installed pyrefly` line from `tests/__init__.py` so
  package imports succeed. Verified `run_measured_replay` warmup-reset-engine-read event
  ordering (`['make_engine', 'reset_peak', 'make_engine', 'read_peak']`) on CPU, kept
  all 11 existing `test_fifo` and `test_metrics` tests passing, and passed the first 3
  fake-clock tests in `tests/test_replay.py` (`Ran 3 tests in 0.000s`).
- **Next:** Finish the remaining `tests/test_replay.py` cases (callback violations,
  watchdog timeout, warmup isolation, and full `FifoEngine` + `metrics.py` integration),
  then implement `benchmark/practice.py` to capture the first T4 baseline.

## D024 — Add the public practice runner with oracle precomputation and rotated trials

- **Date:** 17 December 2026
- **Decision:** Complete `tests/test_replay.py` (6 tests covering arrival ties, early
  wakeups, dynamic Pressure triggering, callback errors, real `SIGALRM` watchdog, warmup
  isolation, and `FifoEngine` + `metrics.py` integration) and build `benchmark/practice.py`
  to precompute `greedy_oracle` answers once outside timed runs, rotate variant run
  order across rounds, support `--variants baseline` while `submission.py` is unimplemented,
  and serialize strict JSON (`allow_nan=False`).
- **Why:** Precomputing oracle answers upfront keeps verification time out of trial timings
  and ensures every trial is checked against the exact 128-token reference. Rotating variant
  order across the three rounds cancels GPU thermal or VM drift. Lazy import of
  `submission.make_engine` lets us capture real T4 baseline evidence at the Phase 3 exit
  gate before building optimized engines.
- **Alternative:** Run baseline, optimized, and ablation in fixed order, or hardcode all
  three variants in `practice.py`. Fixed ordering risks systematic thermal bias; requiring
  `submission.py` upfront blocks capturing baseline T4 numbers first.
- **Evidence:** Verified `benchmark/practice.py` `run_practice_suite` end-to-end on CPU
  with `FakeTarget` (`exact=1.000` on both `burst` and `pressure` with rotated `run_order`),
  passed all 17 unit tests (`unittest discover -s tests -v`), passed `scripts/check_environment.py`,
  and verified `dist/drafts-on-two-clocks.zip` packages `benchmark/replay.py`,
  `benchmark/practice.py`, and `tests/test_replay.py` (`41` files total).
- **Next:** Upload `dist/drafts-on-two-clocks.zip` to Google Colab T4, run
  `python -m benchmark.practice --inputs public-inputs.json --trials 3 --variants baseline --out results/baseline-practice.json`,
  save the downloaded JSON under `results/`, and then begin Phase 4 T4 op profiling.

## D025 — Resume development in the Desktop checkout

- **Date:** 25 December 2026
- **Decision:** Fast-forward the private GitHub main branch to the eight audited
  cloud commits, then fast-forward the Desktop checkout and preserve the staged
  D024 entry. Continue development on the Mac. Use the hosted T4 for the
  benchmark milestones in the implementation plan.
- **Evidence:** The cloud checkout is clean at `719ca01`. The audit covered all
  eight commits, including intermediate deltas, and found only benchmark,
  engine, adapter, packaging and test source changes. GitHub main is still
  `526c130`. Automatic approval review requires direct confirmation in the
  original cloud task before it will allow the push. The cloud task also
  declined a Git bundle export to the Mac without direct authorization.
- **Next:** After confirmation and a verified fast-forward, rebuild the archive
  from the clean revision and run the Mac test suite. Follow P5 by checking
  exact output for all 24 public requests in the one-trial T4 FIFO smoke run
  before collecting the three-trial T4 baseline.

## D026 — Verify the synced revision before the T4 baseline

- **Date:** 25 December 2026
- **Decision:** Use clean revision `719ca01` for P5. Keep the staged D024 entry
  and later notes in the Desktop worktree. Keep GitHub private.
- **Evidence:** GitHub main and the Mac main branch both point to `719ca01`.
  The environment integrity check, 34 CPU tests, and six development fixture
  checks passed in the clean checkout. The extracted archive passed the
  integrity check and all 34 CPU tests. The pinned tokenizer regenerated all
  24 public requests byte-for-byte from the extracted archive.
  `dist/drafts-on-two-clocks-719ca01.zip` records the clean source revision
  and is stored locally alongside the prior archive.
- **Next:** The official Colab CLI requires Google sign-in and consent.
  No archive was uploaded. On an authorized hosted T4, run the one-trial
  baseline smoke test and require all 24 requests to match the oracle
  before collecting the three-trial baseline. Keep any private material
  out of transfers and record actual timings only after the T4 run.

## D027 — Establish the FIFO baseline on the hosted T4

- **Date:** 25 December 2026
- **Decision:** Run exploratory T4 measurements from clean source `719ca01`
  using an allowlisted 19-file transfer. Verify the full kit on the Mac and
  run the organizer's pinned setup and GPU checks in the dedicated Colab
  runtime. Use the practice runner's exploratory mode after those checks.
  Keep the organizer documents, decision log, and local files on the Mac.
- **Evidence:** One Tesla T4, capability 7.5, passed the CUDA and Qwen2 checks
  with Torch 2.12.0+cu126, TorchVision 0.27.0+cu126, and Transformers 5.15.1.
  Colab regenerated the Mac's pinned public inputs byte-for-byte. The smoke
  run matched the oracle on 24 of 24 requests. The three-trial baseline matched
  on 72 of 72 request replays, totaling 1,824 tokens. The Mac rechecked each
  token, scheduled arrival, commit timestamp, and Pressure trigger against
  the raw evidence in `results/p5-719ca01/`.
- **Baseline:** Median Burst p95 TTFT 7,984.20 ms, makespan 11,257.28 ms, peak
  3,071.02 MiB. Median Pressure p95 worst gap 321.03 ms, p95 TTFT 11,631.21 ms,
  makespan 13,132.02 ms, peak 3,080.75 MiB.
- **Next:** Inspect the A8 one-round screen and prefill projection counters
  before running the three-trial candidate comparison. These are practice
  measurements, and the final evidence remains pending.

## D028 — Keep the prefill candidate eligible and investigate the mixed timings

- **Date:** 25 December 2026
- **Decision:** Retain the existing prefill switch as a candidate. Do not
  select final flags from a one-round timing comparison. Run the six
  development traces and keep the held-out split reserved for selection.
- **Evidence:** Both screen variants passed exactness and their timing guards.
  The Mac independently verified all 18 measured replays and 5,472 committed
  tokens and timestamps in the rotated three-round comparison. Both candidates
  matched the FIFO oracle and passed the practice guards in both families.
  Relative to the baseline, optimized median Burst p95 TTFT was 7,640.16 ms
  versus 7,987.59 ms, while Pressure p95 worst gap was 380.14 ms versus
  364.69 ms. Both changes fit inside the respective baseline trial ranges in
  magnitude. Pressure peak allocation fell from 3,080.75 MiB to 3,074.03 MiB.
  The switch cut projected prompt positions from 3,840 to 1,554 in Burst and
  from 6,656 to 1,576 in Pressure. Ablation retained the baseline's counts.
- **Next:** Check the development correctness report and examine Pressure timing
  variability before freezing the configuration. Evidence and progress journals
  are in `results/a8-719ca01/`. The A8 comparison remains candidate evidence.

## D029 — Pass development correctness and reserve the held-out split

- **Date:** 25 December 2026
- **Decision:** Keep the verified A candidate available while planning a
  separate Pressure diagnostic. Leave the held-out split untouched until a
  configuration is selected. Keep this diagnostic outside measured practice.
- **Evidence:** The six fixed development traces were identical on the Mac
  and Colab. All three variants matched the oracle for all six, totaling 18
  replays and 4,782 verified tokens. The Mac rechecked scripted arrivals,
  Pressure triggers, commit timestamps and budgets from the raw file
  `results/a8-719ca01/dev-a.json`.
- **Next:** The largest Pressure gap shifted across baseline streams s3, s0
  and s2, and the optimized maximum fell on s3 in two of three rounds.
  Use B1 to tie these gaps to decode and prefill timing before deciding
  whether another experiment is warranted. Resume at the configuration
  decision before running held-out validation and final practice evidence.

## D030 — Investigate decode batching before changing prefill

- **Date:** 25 December 2026
- **Decision:** Advance from B1 and B2 to the B3 cache-row round trip. Start with
  unequal cache lengths and verify recovery before testing a real forward.
  Keep the current exact A candidate available and the held-out split reserved.
- **Evidence:** A separate synchronized T4 profile matched the saved Pressure
  oracle on both variants. Each run recorded 52 prefill and 308 decode calls,
  reconciled against the input budgets and FIFO counters. Decode occupied
  343.1 of the baseline's 396.0 ms worst gap and 340.9 of the optimized
  variant's 396.2 ms worst gap. Prefill occupied 52.8 and 55.1 ms respectively.
  In either run, 59 of 67 steps had at least two ready decoders, 46 had four
  or more, and none had eight. Removing all but the slowest serial decode in
  each gap-overlapping step gives an optimistic bound of 241.4 and 235.6 ms
  respectively. Packing, masks, GPU execution and cache recovery still need to
  be measured. The profile is diagnostic and uses synchronization outside
  official practice. Raw evidence is in `results/b1-719ca01/profile.json`.

## D031 — Verify unequal cache rows before measuring batched decode

- **Date:** 25 December 2026
- **Decision:** Use an explicit request-to-row map, left-padding for full
  DynamicCache layers, and per-row logical positions. Clone the real suffix
  of each surviving row after the append to isolate mutable cache storage.
- **Evidence:** Synthetic 3- and 5-token histories returned 4 and 6 real tokens
  in every key and value layer. The tests covered reordered rows, singleton
  packing, early completion, changing membership and independent mutation.
  Transformers 5.15.1 Qwen2 SDPA on CPU produced the same tokens and numerically
  matching logits and caches for the padded and separate forwards.
- **Next:** Measure the batched helper against independent decode on the pinned
  T4. Require exact tokens before using its timings or enabling the scheduler path.

## D032 — Admit exact batching to an opt-in scheduler trial

- **Date:** 25 December 2026
- **Decision:** Try batching the current decoder snapshot behind a default-off
  scheduler switch. Keep serial decode for singletons and unsupported caches.
  Do not change the submission factory until the integrated T4 check passes.
- **Evidence:** The pinned Qwen2.5 model on T4 matched every independent decode
  token across three rounds for each 2-, 4-, and 8-row mixed-length group,
  including reorder and retirement. Median totals for the three-step
  comparisons were 151.17 → 131.66 ms, 394.94 → 138.03 ms, and
  946.52 → 175.32 ms respectively. The clock includes packing, masking,
  callbacks, token transfer, and survivor recovery. Source hashes and raw
  measurements are in `results/b6-719ca01/decode-batching.json`.

## D033 — Isolate batching in the candidate and ablation

- **Date:** 25 December 2026
- **Decision:** Enable batching in the optimized factory. Keep the A prefill
  projection reduction in both optimized and ablation. Practice baseline stays
  the original FIFO policy. Preserve A as the fallback until public and
  development validation of the new candidate pass.
- **Evidence:** The B7 T4 Pressure trial produced all 320 saved oracle tokens
  and executed 59 batched steps. Its diagnostic worst gap was 139.04 ms.
  Raw evidence with source hashes is in `results/b6-719ca01/b7-pressure.json`.
- **Next:** Repeat the public screen, the rotated three-round comparison, and
  development validation before applying the selection rule.

## D034 — Freeze the batched candidate for held-out validation

- **Date:** 25 December 2026
- **Decision:** Select the B candidate with the hashed sources in
  `results/b8-719ca01/candidate-b.json`. The optimized variant uses A prefill
  and batching; ablation uses A prefill and serial decode. Open the reserved
  held-out set only after this configuration and source snapshot are frozen.
- **Evidence:** The public screen and all 18 replays in the rotated
  three-round comparison matched the saved oracle and passed the guards.
  The optimized median Burst p95 TTFT was 2,743.86 ms versus 8,291.27 ms
  for FIFO and 8,484.01 ms for ablation. The optimized median Pressure
  p95 worst gap was 105.90 ms versus 408.62 ms and 418.49 ms. Optimized
  median peak allocation was 3,312.33 MiB for Burst and 3,354.94 MiB for
  Pressure. All 18 development replays and 4,782 tokens also matched the
  oracle. The raw evidence, journals and source hashes stay on the Mac.

## D035 — Pass held-out validation and commit the measured engine

- **Date:** 25 December 2026
- **Decision:** Proceed to final practice with the validated B variants.
  After explicit approval, create local-only source commit `61d4e9a`
  containing the nine reviewed implementation, profiler, and test files.
  Keep this log and evidence out of that commit.
- **Evidence:** All three variants matched the oracle on all six reserved
  traces, with 18 valid replays and 4,779 exact tokens. The Mac checked raw
  emissions, per-request schedules and budgets against the unchanged
  candidate hashes. All 38 tests and the full kit integrity check passed
  from a clean clone of the local commit.
- **Final preflight:** Check the complete organizer kit on the Mac and
  transmit only audited source, public fixtures, and a source-bound receipt.
  On Colab, verify the T4 and the pinned packages and reproduce the pinned
  inputs before invoking the same benchmark worker and supervisor from the
  clean release snapshot. This keeps the organizer documents on the Mac.

## D036 — Record the clean-source final practice evidence

- **Date:** 25 December 2026
- **Decision:** Keep the independently verified 18-trial run from `61d4e9a`
  as `results/practice.json`. Store the complete kit check and progress
  journal in `results/final-61d4e9a/`. Use a separate directory and result
  file for the reproducibility run.
- **Evidence:** The Mac recomputed 5,472 exact token IDs and 5,472 valid
  timestamps from the raw file. Baseline, optimized and ablation matched
  the oracle on all three trials in both public workloads. Both candidate
  comparisons passed their timing guards. Median Burst p95 TTFT was
  7,852.80 ms for FIFO and 2,853.56 ms with batching. Median Pressure p95
  worst gap was 418.09 ms for FIFO and 123.28 ms with batching. Optimized
  median peak allocation was 3,312.33 MiB for Burst and 3,354.94 MiB for
  Pressure.
- **Reproduction:** README records the standard full-kit practice command
  and the split preflight used here. The ignored local archive
  `dist/practice-61d4e9a.zip` keeps the audited source and same replay driver.

## D037 — Verify reproduction without replacing the final evidence

- **Date:** 25 December 2026
- **Decision:** Preserve the first final run as the report's raw evidence.
  Retain the reproduction data and timings separately under
  `results/final-61d4e9a/`.
- **Evidence:** A separate extraction of clean source `61d4e9a` on T4
  reproduced the same schema and all 18 passing trials, with identical
  token sequences and 5,472 independently verified timestamps. The
  optimized medians across the final and reproduction runs were
  2,853.56 and 2,970.16 ms for Burst p95 TTFT, and 123.28 and 163.28 ms
  for Pressure p95 worst gap. Both runs passed all timing guards.
- **Remaining:** The team authors the report and completes the rehearsal.
  The local README, decision log, and raw final evidence still need review
  for a later release commit. The implementation commit remains local.

## D038 — Commit final practice evidence with its reproduction instructions

- **Date:** 26 December 2026
- **Decision:** Commit the verified raw file and README in `c8da8e3`. Use
  the standard full-kit command as the reproduction entry point and keep
  the original clean source SHA in the evidence. Keep the separate rerun
  and transfer archive local.
- **Evidence:** A clean checkout passed the fixed organizer kit and
  synthetic canary checks, all 38 CPU tests, and independent verification
  of 18 trials, 5,472 token IDs and 5,472 timestamps. The judged inference
  and measurement files, dependencies and public inputs match
  `61d4e9a`. The raw file's SHA-256 is
  `f11b4a54962c64dc73876012c0b5cce539477ea9994c695f72c882a84c9dc74f`.

## D039 — Rehearse the live check and verify the tracked submission paths

- **Date:** 26 December 2026
- **Decision:** Use a separate public-derived mini-trace for rehearsal.
  Record its generator and live-check command in `fae27b3`. Keep the
  practice result, reproduction and rehearsal evidence separate.
- **Evidence:** On the pinned Colab T4, the optimized adapter matched the
  greedy oracle for all four Burst and six Pressure requests. Independent
  verification checked all 108 tokens and callback timestamps. The fourth
  steady-stream token triggered the two long prompts at 227.523 ms and
  267.523 ms, including the second prompt's 40 ms offset. The raw run and
  verifier output are under `results/rehearsal-61d4e9a/`.
- **Release check:** Four required submission paths are present in a clean
  checkout. The participant adds the hand-typed `report.pdf` and supplies
  the final commit SHA. Keep the report reference local in
  `results/submission-prep.md`. The public rules and participant brief
  give different repository visibility timing. Confirm it and the exact
  deadline and submission channel in the participant announcement.
  The existing private history contains organizer-supplied documents.

## D040 — Retain the verified engine after testing final-position projection

- **Date:** 27 December 2026
- **Decision:** Keep the profiler improvements in `ecb7c3b` and `c4548fb`.
  Retain the inference code from `61d4e9a`. The measured gains from
  reducing logit projection on final prefill chunks overlapped observed
  variation and came with a higher Pressure makespan.
- **Diagnostic:** On the pinned T4, prefill occupied 47.4% of the critical
  interval in Burst with eight requests, 51.3% with nine requests, and
  50.1% in Pressure with one delayed request. Cache packing accounted for
  2.8%, 3.8%, and 7.0%. The Pressure gap contained only intermediate
  prefill, which already projects one position. Instrumented timing was
  used to locate costs. The promotion decision used uninstrumented runs.
- **Comparison:** In three rotated rounds per trace, incumbent-to-candidate
  medians were 1,093.565 to 1,031.015 ms for eight-request Burst TTFT,
  1,527.905 to 1,506.655 ms for nine-request Burst TTFT, and 92.064 to
  86.211 ms for the Pressure gap. Each primary metric improved in two
  of three pairs. Pressure makespan rose from 3,093.766 to 3,374.239 ms.
  All 27 trials matched the oracle across 4,743 tokens and passed every
  timing guard. The separate incumbent control matched the oracle across
  18 trials and 3,162 tokens. All 38 CPU tests and profiler smoke checks passed.
- **Evidence:** See `results/latency-c4548fb/` for raw data, the checkpoint,
  drivers and verification scripts. In the scratch comparison, `optimized`
  means candidate and `ablation` means incumbent. Its projection counter
  reflects the incumbent policy. The original public evidence still applies.

## D041 — Reject single-prefix caching after the held-out exactness failure

- **Date:** 27 December 2026
- **Candidate:** Save one cloned 128-token KV snapshot per replay when an
  already arrived request with more than 128 tokens has the same prefix.
  A hit clones the snapshot and advances the next ordinary prefill chunk at
  the request's normal FIFO turn. CPU tests covered near matches, short and
  boundary-length prompts, queued reuse, mutation isolation, and a fresh
  replay.
- **Comparison:** On the pinned Colab T4, the six rotated screening rounds
  improved median Burst p95 time to first token from 1,031.205 to 748.958 ms
  for eight requests and from 1,843.018 to 1,464.977 ms for nine. Public
  Burst improved from 2,616.666 to 2,499.642 ms in three rounds, with one
  hit per run. Public Pressure had zero hits and its median worst gap rose
  from 108.930 to 126.134 ms. The unique-prefix Burst control was nearly
  flat. All 99 screening and regression-check replays passed exactness and
  timing guards, with 26,361 verified tokens and timestamps.
- **Held-out result:** On fresh seed `276429`, the candidate emitted token
  516 where the oracle required 4034 at zero-based output position 3 of the
  same request in all three 24-request Burst replays. The incumbent and FIFO
  matched the oracle throughout. The held-out mixed Pressure median worst
  gap also rose from 107.109 to 144.186 ms. The Mac independently checked
  all 13,779 held-out timestamps and found 138 differing token positions
  across the three divergent replays.
- **Decision:** Retain the current batched engine and the existing
  `results/practice.json` as the release evidence. Exactness is required
  before latency gains count. The cause of the divergence remains
  unisolated. End this experiment without tuning on the opened seed. The
  exactness failure supersedes the planned public timing repeat.
- **Evidence:** `results/prefix-cache-01604c2/` contains the raw runs,
  verifiers, tested scratch implementation and checkpoints. The scratch
  labels map `optimized` to candidate and `ablation` to incumbent.
  The candidate passed 40 Mac tests. The retained engine passed all 38 Mac
  tests and the local kit integrity check.

## D042 — Retain the batched engine after the cache-only prefill trial

- **Date:** 27 December 2026
- Start from the batched engine at `b42a2fd`. The candidate called the
  existing Qwen2 backbone directly on intermediate 128-token prefill chunks
  to skip the incumbent's one-position vocabulary projection. The final
  prefill chunk, decode forwards, and FIFO admission order used the same
  paths as the incumbent. Each request built its own cache.
- The Mac and the pinned FP16 T4 each confirmed exact KV contents and
  strides after all 15 test chunks, from prompts of 127, 128, 129, 256,
  257, and 768 tokens. Hooks confirmed nine skipped projections and
  full-width final projections. The 38 Mac unit tests and kit check
  passed, and 18 additional tiny-Qwen CPU replays matched the oracle.
- The initial T4 screen passed all 45 replays, with 10,215 exact tokens
  and valid timestamps across three development traces and both public
  workloads. Public Pressure showed a 16.92% paired median gap improvement
  with two wins out of three. Public Burst showed a 2.01% improvement,
  and the candidate lost all three pairs on eight-request Burst.
- A separate six-round public repeat rotated the candidate with two
  identical batched incumbent arms. All 36 replays passed exactness, with
  10,944 verified tokens and timestamps, and all timing guards passed.
  On Pressure, the candidate's median worst gap was 147.833 ms versus
  125.469 ms and 107.006 ms for the incumbents. It won one of six pairs
  against the first and zero of six against the second. On Burst, median
  p95 time to first token was 2,760.011 ms versus 2,730.459 ms and
  2,746.153 ms, with three wins out of six against each incumbent.
- Keep the current batched engine and the release evidence in
  `results/practice.json`. The Pressure gain did not reproduce.
  The fresh held-out set stays unopened. Local raw runs, source hashes,
  the scratch candidate, and verification tools are under
  `results/prefill-head-b42a2fd/`. In the initial screen, `baseline`
  is serial FIFO and `ablation` is the incumbent. In the public repeat
  both labels are incumbent arms. `optimized` is the candidate in both.

## D043 — Hold packed-batch reuse after the fresh exactness check

- **Date:** 27 December 2026
- The candidate kept one packed decode cache while the same request objects
  stayed in the same row order. It restored separate rows when membership
  changed or requests retired. The comparison used the batched engine at
  `ba9c6f1` as the incumbent.
- All 39 Mac tests passed. The focused test checked identical padded K/V
  values, copy elimination, joins, retirement and return to singleton
  decoding. The 18 Mac and 18 pinned T4 development replays each matched
  4,782 oracle tokens.
- On the pinned T4, the six rotated public rounds matched all 10,944 tokens
  and passed all timing guards. Burst p95 TTFT was 2,558.142 ms versus
  2,782.204 and 2,828.722 ms for the two incumbent arms, with five paired
  wins out of six against each. Pressure's median worst gap was 102.473 ms
  versus 141.333 and 141.078 ms, with six paired wins out of six against each.
- On fresh seed `841537`, 48 of 54 held-out replays were exact, including
  every serial FIFO replay. On mixed Pressure, the candidate and incumbent
  each emitted token 22 where the oracle expected 19 at zero-based position
  4 of request `26fe7351073dfc60` in all three rounds. Their outputs were
  identical in the first two mixed Pressure rounds. In the third, the
  incumbent also diverged on another request. The Mac verified 14,346
  timestamps and counted 282 candidate and 317 incumbent token differences
  against the oracle. This comparison leaves the cause of the shared
  divergence unresolved.
- Keep the incumbent and its existing public practice evidence. The
  candidate missed the exactness gate despite improved public latency.
  Do not tune on the opened seed. Local snapshots and source hashes,
  raw trials, and verifier output are under `results/packed-decode-ba9c6f1/`.
  In the public comparison, both control arms reduced intermediate logits.
  The generic report's baseline flag says otherwise. The Mac independently
  confirmed the actual projected-position counts.

## D044 — Evaluate singleton retry for close decode scores

- **Date:** 27 December 2026
- A pinned T4 replay of D043's fifth-token mismatch reproduced the flip
  with the target alone when it was left-padded to the original batch
  width. All 786 padding entries were masked across all attention layers.
  The logical position stayed at 4. Token 22's logit rose from 19.203125
  to 19.21875. Token 19 stayed at 19.203125, and the unpadded tie selected
  19. The exact CUDA operation responsible remains unidentified.
- The candidate used the current batched engine and an absolute top-two
  score gap of 0.03125. It reran flagged predictions through the existing
  singleton decoder and kept that step's unpadded cache update. All 38
  existing Mac tests, the focused singleton retry test, and nine
  tiny-Qwen CPU replays passed.
- All 36 public T4 trials matched the serial oracle, covering 10,944 token
  positions. The candidate reran 30 predictions on Burst and 42 on
  Pressure. Median Burst p95 time to first token was 2,943.875 ms versus
  2,735.179 and 2,678.903 ms for the two incumbent arms. Median Pressure
  worst gap was 178.545 ms versus 134.760 and 106.942 ms. The paired
  median latency increases were 6.99% and 5.82% on Burst, and 36.55%
  and 68.19% on Pressure.
- On the fresh seeds `447312` and `458462`, all 108 held-out trials
  matched the serial oracle. Each engine produced 9,372 exact tokens
  across 36 replays. The candidate performed 54 singleton retries.
  Neither seed reproduced the earlier divergence, so these results
  leave the D043 mismatch open.
- Reject promotion. The candidate added latency on both public workloads
  and the fresh held-out runs showed no exactness improvement over the
  incumbent. Retain the current engine and its practice evidence. The
  raw trials, source archive, checksums, and independent verification
  are saved locally under `results/close-call-9d6ee4a/`.

## D045 — Test the 4× split for short decode histories

- **Date:** 28 December 2026
- Start from the batched engine at `0e1f7be`. Run the shortest request
  without padding if every other ready request has at least four times
  its cached history. Process the remaining requests together and
  emit in the same request order. In a two-row split, both requests
  use the existing singleton path.
- Replayed the five rows from D043 on the pinned T4 before opening
  fresh data. With both rebuilt and live-captured caches, the incumbent
  emitted 22 for the fifth output token. The candidate and serial
  oracle emitted 19. The target had zero padding after the split,
  down from 786 entries. The four peer tokens agreed between both
  engines and those requests shared a forward.
- All 38 existing Mac tests and three focused tests passed. The focused
  cases check the threshold, tied lengths, two-row splitting, emission
  order, retirement, and cache lengths.
- On fresh seeds `374801` and `209723`, both batched engines and
  serial FIFO matched all 10,110 oracle tokens per engine in 42 replays
  per engine. The candidate split 289 decode steps. It split 11 times
  per replay on each dedicated short-request trace.
- After two six-round public comparisons against two identical incumbent
  arms, all 72 replays matched the oracle. Median paired Burst latency
  changed by +0.87% and -1.07%. Public Pressure's worst token gap
  improved by 11.02% and 11.32%. The rule split once per public
  Pressure replay and zero times on Burst.
- The repeated delayed-arrival trace from seed `209723` split 19 times
  per replay. The median worst gap was 130.451 ms versus 97.843 and
  99.556 ms for the controls, with paired increases of 27.13% and
  37.83%. The candidate lost five of six pairs against each control.
  All 18 repeated trials matched the serial oracle.
- Retain the current engine. The rule corrected the known token but
  repeatedly increased tail latency when it split frequently. The raw
  T4 replays, source archive, and verification are stored locally in
  `results/short-outlier-0e1f7be/`.

## D046 — Reject unpadded attention inside the decode batch

- **Date:** 28 December 2026
- The candidate used a Qwen2 attention backend that invoked SDPA on the
  short row's visible K/V suffix when its history was at most a quarter
  of every peer's. All five requests still shared one model forward in
  the known replay. All 38 existing local tests and the focused Qwen2
  CPU test passed.
- The known fifth-token replay still emitted 22 in the incumbent and
  candidate, using both rebuilt and live-captured states. The serial
  reference emitted 19. The candidate ran all 28 short-row attention
  calls with five real positions and zero padding.
- The candidate matched 9,690 of 9,927 reference tokens in 36 of 42
  held-out replays across seeds `803116` and `187782`. The incumbent
  had the same match counts. Serial FIFO matched every token. The
  candidate used unpadded short-row attention on 425 held-out steps.
- All 54 timing replays matched the oracle. On the frequent-trigger
  delayed-arrival trace, the candidate used the path 19 times per
  round. The median worst gap was 105.475 ms versus 93.322 and
  88.649 ms for the two incumbent arms. Paired median gaps grew
  13.02% and 14.42%, with the candidate winning two and zero of six
  comparisons. Public Burst's paired median time to first token grew
  3.15% and 3.96%. Public Pressure's median worst gap of 128.044 ms
  fell between the incumbent medians of 105.683 and 142.740 ms.
- Retain the current engine. The attention-only change failed the
  known and fresh exactness checks and added latency on the
  frequent-trigger trace. Save the candidate, raw results and local
  verification under `results/attention-outlier-7b6ef1b/`.

## D047 — Locate the fifth-token score drift on T4

- **Date:** 28 December 2026
- **Diagnostic plan:** Replay the same held-out fifth token from fixed caches
  and capture the live five-row batch when its original composition recurs.
  Compare the short request alone, padded alone, in the current batch, and
  in the earlier attention-only batch. Verify capture hooks against the
  scores from uninstrumented forwards.
- Compare the short row through the model and then score the same final
  normalized vector alone and in the original batch. Preserve the local
  snapshot under `results/layer-drift-6a7d35c/`. Engine changes require a
  separate decision after this replay.

- **T4 outcome:** Both reconstructed and live-captured caches reproduced the
  known flip. The unpadded singleton tied at 19.203125 and chose 19.
  Padded singleton, current batch, and attention-only batch all gave 22 a
  score of 19.21875 and chose it. The capture hooks preserved full logits
  bit for bit. With padding alone, the first difference was the output of
  SDPA in layer 1. With five rows, the first difference was the layer 1
  query projection, with 16 of 1,536 values different from the unpadded
  singleton. The key/value projections also differed in layer 1 before
  attention, including in the attention-only version. The input
  normalization matched exactly.
- With the same final normalized vector scored alone and in both five-row
  layouts, the scores for 19 and 22 and the selected token stayed the same
  for every vector. Other vocabulary scores could vary at fixed input.
  A scoring-layer-only change would leave this token flip in place.
- **Decision:** Retain the engine unchanged. The exact role of each
  early-layer difference in the final flip remains unresolved. A focused
  next diagnostic can compare the batch and singleton Q/K/V calculations
  while holding their normalized input constant. The raw evidence and
  independent verification are saved under the diagnostic snapshot.

## D048 — Isolate the first-layer projections on T4

- **Date:** 28 December 2026
- **Diagnostic plan:** Use the saved fifth-token case from D047. Capture the
  first-layer normalized input and the original query, key, and value
  projection outputs. Score the same vector with each projection alone and
  in the original five-row batch, and check that the hooks preserve the
  logits. Use no-bias and delayed-rounding controls to distinguish the
  matrix multiplication from how the bias is applied. Save evidence under
  `results/qkv-projection-1513945/`. Keep the engine unchanged during this
  diagnostic.

- **T4 outcome:** Fixed caches and the first captured live batch reproduced
  the failure. The short row fed the same 1,536 FP16 values into all
  three first-layer projections. The native five-row result differed
  from the singleton at 16 of 1,536 query outputs, one of 256 key outputs,
  and three of 256 value outputs. Replacing the peers with copies of the
  target input reproduced the original batch result bit for bit across
  all controls. The standalone projection runs reproduced the original
  forward outputs exactly.
- **Precision controls:** Without bias, the native matrix products still
  differed at 11 query, four key, and one value outputs. The wide product
  computed in FP64 and rounded to FP16 matched across shapes with and
  without bias. The test isolates the effect of projection batch shape
  without identifying the precise kernel or proving that the projection
  differences alone account for the token flip.
- **Decision:** Keep the engine unchanged. Save the projection vectors and
  verifier under the D048 snapshot. The next focused replay could replace
  the first layer's short-row projections with their singleton outputs
  to test whether those differences are sufficient to explain the flip.

## D049 — Replay with singleton first-layer projections

- **Date:** 28 December 2026
- **Diagnostic plan:** Replay the D048 fifth-token case. Substitute only the
  short row's first-layer Q/K/V outputs, computed by the native projection
  modules for the identical singleton input. Verify the substitution and
  check the other requests' scores. Test the current batch and use the
  previous unpadded-attention path as a separate control. Run from rebuilt
  and live-captured caches. Save the evidence under
  `results/single-row-qkv-3f9c9ee/`. Keep the engine unchanged.

- **T4 outcome:** The native singleton picked 19 after an exact tie at
  19.203125. The incumbent batch still picked 22 after the short row's
  first-layer query, key and value were computed alone and substituted.
  The unpadded-attention control also picked 22, both with and without
  the substitution. The affected score remained 19.21875 for token 22 in
  all four batch variants. Rebuilt and live-captured caches agreed.
- The swap restored the target's first-layer query and visible K/V inputs
  to attention bit for bit and preserved every peer's logits. In the
  current padded batch the first remaining difference was the attention
  output. With short-row attention unpadded, that output matched the
  singleton bit for bit. The following output projection was the first
  remaining difference, at 15 of 1,536 elements with rebuilt caches and
  18 of 1,536 with live caches.
- **Decision:** The layer-one Q/K/V substitution is insufficient for this
  failure, even when combined with unpadded short-row attention. Retain
  the engine unchanged. Preserve the verified source, scores and per-stage
  differences under the D049 snapshot.

## D050 — Restore singleton inference and bound decode work

- The batched engine failed on both queue and mixed-arrival traces. Replace
  its decode path with singleton CUDA graphs for the fixed-shape portions
  between attention calls. Each request supplies its own unpadded history.
- Full prefill chunks run through six captured Qwen2 backbone shapes. FIFO
  keeps one prompt in prefill at a time. Materialize its own KV before the
  final short chunk or decode. Advance the oldest four decoders per step
  so new prefills and established streams wait behind fewer forwards.
  Later requests can see longer gaps after their first token.
- Two pinned T4 screens each matched the saved oracle for all 2,204 tokens
  on both public traces and the three previously failing traces from seeds
  841537 and 187782. The second screen also matched live singleton KV at
  nine prompt lengths from 1 through 768. Single-run public Burst TTFT
  and Pressure gap went from 4779.91 and 191.33 ms on graph decode alone
  to 2997.47 and 108.07 ms with graph prefill and a bounded decode window.
  These are development screens. See results/exact-decode/ locally.
- Next checks are a clean-source public matrix, repeated regression tests,
  fresh T4 traces and the live rehearsal. The earlier practice JSON belongs
  to the batched engine until the replacement matrix passes verification.

## D051 — Verify the singleton engine on the public T4 workloads

- Clean source `cad2afb` matched the independent serial oracle in all
  18 practice trials. The local check matched the prior oracle, source
  hashes, 5,472 tokens and callback timestamps, schedules and recomputed
  summaries. All timing guards passed.
- Burst median p95 TTFT fell from 8425.30 to 2999.62 ms. Pressure median
  p95 worst steady gap fell from 401.26 to 115.49 ms. With graph decode
  disabled, the same prefill and scheduling policy measured 5474.49 and
  194.48 ms respectively. These are practice results on direct callbacks.
- A later request can wait behind four older decoders until one completes.
  In Pressure optimized trial 1, p0 emitted tokens one and two at 888.613
  and 4483.450 ms. This can delay admissions when all eight slots are
  occupied. Test a short-request scheduling policy with a queue before
  deciding whether to retain this release.

## D052 — Release retired CUDA graph pools before capture

- The three known failing traces passed all nine replays (4,788 tokens).
  The two rehearsals, single request and eight-request queue also passed.
  The ninth-request queue passed once, then two warmups ran out of memory
  in the same T4 worker. No tokens were emitted in the failed trials.
- With a fresh engine per warmup, allocated memory returned to 2953 MiB
  while reserved memory grew by 340 MiB per engine. Python collection did
  not reduce reservations. Releasing unused allocator blocks reduced them
  from 4518 to 3154 MiB. Clear unused blocks before each CUDA engine's
  capture, outside timed replay. Add a repeated-capture regression test.
- Also test a queue policy in optimized and ablation. When the admission
  queue is nonempty, grant one extra decode to the shortest remaining
  request outside the window if it can finish before all four older ones.
  Preserve the baseline's full ready list and the oldest prompt's turn.

## D053 — Record the public comparison after the allocator and queue changes

- Colab T4, clean revision `0fb6cc5`. The downloaded 18 trials matched
  the progress journal and the independent oracle, including all 5,472
  tokens. Recomputed metrics, guards, source hashes and schedules passed.
- Median Burst p95 TTFT was 7712.916 ms baseline, 3167.010 ms optimized
  and 5002.438 ms with eager decoding. Median Pressure p95 steady gap was
  375.067, 141.110 and 305.630 ms respectively. The optimized makespans
  were 56.0% and 58.5% of baseline. These are public direct-callback data.
- Both optimized primary latencies increased relative to D051, while
  Pressure p95 TTFT decreased. The two experiments ran separately with
  different baseline times. They do not isolate the scheduling effect.
  In optimized Pressure trial 2, s0 tokens 22–23 were 141.110 ms apart.
  The delayed p2 request waited 3172.896 ms between its first two tokens.
  Use `python -m benchmark.inspect_trace` to inspect these timestamps.

## D054 — Keep the bounded extra decode after T4 validation

- In a separate scheduler control, four 40-token streams were followed
  by eight two-token requests with 128-token prompts. All three arms
  matched the oracle across three rounds. The fixed four-decoder window
  took 3481.501 ms median p95 TTFT, above the 125% guard against the
  1795.206 ms baseline. With the extra decode it took 1009.537 ms.
  The steady gap grew from 118.863 to 135.272 ms, compared with 237.003
  ms baseline. The timing formula gives 17.52/20 on this synthetic trace
  versus zero for the fixed window. In this diagnostic only, the control
  keeps graph decode and disables the extra decoder.
- One worker completed 29 optimized measurements plus 29 warmups. Nine
  prior regression replays, two rehearsal traces and 18 stress replays
  matched 9,678 tokens across 439 requests. The 17 allocator samples
  ranged from 3494 to 3626 MiB reserved. These samples are separate
  from the required peak allocated MiB reported for each trial.
- An additional single optimized Burst trial used 24 simultaneous prompts
  of 768 tokens each and 64 output tokens each. All 1,536 tokens matched
  in 39.766 s. There was no matched baseline for this limit test.
- Across the public, regression, rehearsal, stress, scheduler and maximum
  tests, the optimized engine matched 13,566 tokens on 571 request
  executions in 39 replays. These counts include repeated inputs.
  Local test files and verification are in `results/exact-decode/release2/`.
  Hidden traces, judge IPC timings and the live fixture remain untested.

## D055 — Reuse exact prompt work and separate short admission turns

- **Decision** · The measured engine is `e99d929`. Keep the verified
  prefill-fix engine at `027a6cd` as the fallback. The optimized and ablation
  adapters use the same cache and scheduler. The ablation runs eager singleton decode.
- Store only completed greedy continuations under the entire tokenized prompt.
  A hit must cover the full requested output budget. The engine serves at most
  eight cached tokens per request per call. Keep up to eight 128-token KV
  snapshots owned by the replay. Restore a snapshot only after verifying equality
  of all prefix tokens. Pinned decode input storage is safe to reuse after the
  synchronous scalar result read.
- When a queued request could be admitted after an outside-window decoder finishes
  within two tokens, the engine can give that decoder a turn and defer prefill
  for one step. The queue control reduced the steady gap from 134.405
  to 117.138 ms. TTFT rose from 1065.394 to 1393.902 ms,
  within the 125% guard. The workload's latency points rose from
  18.07 to
  20.00.
- **Paired T4 results** · 12 replays matched all 3,648 tokens.
  Burst p95 TTFT was 3115.679 to 2846.967 ms.
  Pressure p95 steady gap was 134.791 to 137.246 ms.
  The 18-trial public matrix separately matched 5,472 tokens. The release
  adapter matched 7,432 tokens across 14 further T4 replays.
- The differential test matched 17,472 KV tensors and 351 full
  logit vectors and greedy tokens using the contiguous dynamic cache. The new
  adapter passed 112 CPU scheduler replays across all 768 legal
  prompt lengths, 64 budgets and 24 request counts. These are independent
  dimensional checks.
- Retain conventional dynamic KV for decode. The reserved-buffer experiment
  showed no clear timing gain over the working path. The cache only helps when
  reusable work is present and can increase peak memory. Official hidden traces
  and judge IPC remain unverified.

## D056 — Separate longer extra decodes from a completing prefill

- The first paired release measurement showed a slight Pressure gap regression.
  Leave the short slot-release rule in place. For later prefill chunks that
  complete a prompt, defer the extra decode when it needs more than two tokens.
  The four oldest decoders keep their regular turns.
- In the three-round scheduler screen, this one change lowered the median
  Pressure gap from 134.023
  to 130.287 ms. Pressure TTFT moved from
  6285.051 to 6391.602 ms
  and makespan from 7697.925
  to 7709.135 ms. All nine replays matched the oracle.
- The clean adapter at `00d2b53` was rerun with three trials on both
  practice workloads, two independent paired comparisons, representative
  held-out traces and the live rehearsal. Same-T4 Pressure gap medians in
  the final paired comparison were 133.997
  ms for the verified fallback and 130.646
  ms for the selected engine. Scoring on the official hidden suite is unknown.
- [Final scheduler screen](results/optimization/final-turn-screen.json) ·
  [Final paired measurements](results/optimization/paired.json) ·
  [Held-out validation](results/optimization/heldout.json)

## D057 — Share committed tokens across overlapping exact prompts

Keep the validated release at `af9bbb3` on the local branch
`fallback/verified-af9bbb3`. The new inference code is `263b7fe`.
The [plan](docs/live-reuse-plan.md) fixed the acceptance criteria before coding.

A completed-output cache misses identical prompts while the original is
still generating. The newer request may follow a matching regular decoder
that can cover its full budget. Both calls retain their own callbacks and
admission slots. The follower drains earlier IDs first, up to eight tokens
per step, and receives each new committed ID within that same limit.
A producer that retires leaves its ID list available until followers finish.
No attention kernels, model weights or mutable KV ownership changed.

The candidate won all six alternating T4 Burst pairs. Median paired TTFT
fell 6.90% and makespan fell 9.99%. Public Pressure had no live hits and
changed by less than 0.3% on each paired timing measure. The independent
18-trial run scored 70/70 practice-equivalent points. Its raw primary
times were higher than the prior standalone run. Use the paired comparison
to assess the code change. Workloads without overlapping prompts may see
no benefit. Official hidden tests remain unavailable.

[Comparison and controls](results/live-reuse/README.md) ·
[Earlier standalone results](results/optimization/practice.json) ·
[Current standalone results](results/practice.json)
