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
