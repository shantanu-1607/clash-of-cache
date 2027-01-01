# Clash of Cache

**Exact greedy streaming for Qwen2.5-1.5B on one NVIDIA T4.** Clash of Cache uses CUDA graphs for singleton inference and a queue-aware scheduler to balance time to first token with pauses between streamed tokens. Built for the IICPC **Drafts on Two Clocks** challenge.

| Public T4 result | Baseline | Optimized | Speedup |
| --- | ---: | ---: | ---: |
| Burst p95 time to first token | 8,241.34 ms | **2,796.50 ms** | **2.95×** |
| Streaming Pressure p95 worst steady-stream gap | 429.10 ms | **137.19 ms** | **3.13×** |

All **5,472 token IDs** across 18 public trials matched the serial greedy oracle. The optimized engine passed the makespan guard on both workloads and the TTFT guard on Pressure. The official score depends on eight private traces and the judge’s own timestamps.

[Read the report](report.pdf) · [Reproduce the benchmark](#reproduce-the-benchmark) · [Inspect raw results](results/practice.json) · [Run the live check](#live-check) · [Architecture](#architecture) · [Scoring rules](evaluation.md)

**Judge entry point** — [`submission.make_engine(context, variant)`](submission.py) accepts `optimized` and `ablation`. The ablation disables decode graph replay while keeping scheduling, prefill and cache reuse fixed. [Public comparison](#public-benchmark-results) · [Overlapping prompt reuse](#sharing-tokens-between-overlapping-requests) · [Correctness regression](#first-chunk-correctness-fix)

## The challenge

A burst of arrivals needs prompt processing to begin quickly. At the same time, requests that are already streaming need regular decode turns. **Burst** scores the nearest-rank p95 of scheduled arrival to first token across all requests. **Streaming Pressure** starts four steady streams, then releases delayed prompts when the first steady stream emits token four. It scores the p95 of the four steady streams’ largest inter-token gaps. Every output must match the pinned target’s greedy sequence exactly. [Participant brief](problem-statement.md)

## Architecture

The engine looks up each complete tokenized prompt within the current replay. It first tries a completed answer with enough tokens. Otherwise, a matching active decoder in the regular window can supply its committed tokens if its output budget covers the entire new request. A duplicate can catch up by eight tokens per step. Once caught up, it receives new tokens immediately after the producer emits them, within the same limit. Each request retains its own slot, token count and callbacks. The duplicate reads committed IDs without copying the producer’s KV cache.

A separate cache stores up to eight first-chunk KV snapshots from 128-token prompts. A longer prompt can reuse a snapshot only when all 128 tokens match. The engine copies the snapshot into graph scratch or request-owned cache before continuing. Decode uses a pinned host buffer for token and position inputs. The scalar result read synchronizes the replay before the buffer is overwritten.

### One scheduler step

```mermaid
flowchart TD
    A["Enqueue arrivals and fill up to eight active slots"] --> C["Serve available cached continuations"]
    C -->|"Snapshot GPU decoders"| D["Decode up to four oldest ready requests"]
    D -->|"If queued work would benefit"| E["Decode one shorter request"]
    D -->|"Otherwise"| F["Advance oldest prefill by one chunk"]
    E -->|"When prefill takes its turn"| F
    E -->|"When a short decoder uses the turn"| G["Retire finished requests"]
    D -.->|"Emit next token"| H["Driver records callbacks"]
    E -.->|"Emit next token"| H
    F -.->|"Emit first token on final chunk"| H
    F -->|"End step"| G
```

Admission stays FIFO. The extra decode turn is allowed when requests remain queued after admission and the shortest decoder outside the window has fewer tokens left than **every** decoder inside it. If the extra decoder can finish within two tokens, its turn can defer prefill once. Prefill resumes on the next step. When a later chunk completes prefill, a longer extra decode yields that turn. Decisions use only arrived requests. A new GPU decoder enters the snapshot on the next step. [Adapter](submission.py) · [Scheduler](engine/fifo.py)

### Data flow through prefill and decode

```mermaid
sequenceDiagram
    participant F as Prefill
    participant K as Request KV
    participant G as Decode graphs
    participant S as Eager SDPA
    participant O as Driver

    opt Prompt contains a full chunk
        F->>F: Replay first chunk with native causal SDPA
        loop Later full 128-token chunks
            F->>F: Replay backbone with the cache-aware mask
        end
        F->>K: Copy KV after last full chunk
    end
    opt A short chunk remains
        F->>K: Save eager prefill KV
    end
    F->>O: Emit first token
    loop Each remaining output token
        Note over G: Load token and position
        loop Each transformer layer
            G->>K: Append layer KV
            G->>S: Pass singleton query
            K->>S: Read unpadded history
            S-->>G: Return attention output
        end
        G->>O: Emit greedy token
    end
```

- **Prefill.** The graph processes full 128-token chunks at the same shapes and positions as the reference. The first chunk uses native causal SDPA, and later chunks use the cache-aware mask. The graph skips the vocabulary head on intermediate chunks. Prefill uses reusable graph buffers while one request owns the prefill turn. Before a short tail or decode, the engine materializes a request-owned dynamic key/value (KV) cache. A short final chunk runs eagerly. [Prefill graphs](engine/graph_prefill.py) · [Eager operations](engine/model_ops.py)
- **Decode.** Graphs replay the fixed-shape Qwen2 operations. Eager scaled dot-product attention (SDPA) uses each request’s actual unpadded history and position. The replay uses the reference’s FP16 weights, singleton shapes, and greedy argmax. The engine emits the lowest token ID on a score tie and continues through end-of-sequence tokens until the output budget is met. [Decode graphs](engine/graph_decode.py) · [Serial oracle](benchmark/oracle.py)
- **Replay lifetime.** The factory clears unused CUDA allocator blocks before graph capture. The queue, request KV caches, and graph buffers start fresh for every replay. Capture and warmup happen outside the latency clock. The CPU path runs eager operations for local checks. [Adapter](submission.py) · [Replay driver](benchmark/replay.py)

## Public benchmark results

| Variant | Decode per step | Prefill | Decode execution |
| --- | --- | --- | --- |
| Baseline | All ready requests in admission order | Eager 128-token chunks and full prompt projection | Eager singleton |
| Optimized | Four oldest ready decoders, with one eligible extra when queued | Full-chunk graphs, eager short tails, no projection on intermediate full chunks | Graphs around eager singleton SDPA |
| Ablation | Same policy as optimized | Same policy as optimized | Eager singleton |

The public ablation changes **decode graph replay** alone. Each cell below summarizes three runs with fresh engines and rotated variant order. Timing and peak allocated memory are medians of the three per-trial values. Exactness is the lowest exact-request fraction across the three runs.

| Workload | Variant | Exact requests | p95 TTFT (ms) | p95 steady gap (ms) | Makespan (ms) | Peak allocated (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| Burst | Baseline | 100% | 8241.344 | — | 11695.694 | 3071.021 |
| Burst | Optimized | 100% | 2796.496 | — | 5600.326 | 3165.831 |
| Burst | Ablation | 100% | 4221.539 | — | 9469.554 | 3157.481 |
| Pressure | Baseline | 100% | 12335.300 | 429.099 | 13707.382 | 3080.755 |
| Pressure | Optimized | 100% | 6703.080 | 137.190 | 8063.407 | 3224.893 |
| Pressure | Ablation | 100% | 10980.199 | 275.361 | 12933.761 | 3216.543 |

[All 18 trial records](results/practice.json) include arrival times, token IDs, callback timestamps and peak memory.

<details>
<summary>All 18 public trials</summary>

| Workload | Variant | Trial | Exact requests | p95 TTFT (ms) | p95 steady gap (ms) | Makespan (ms) | Peak allocated (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Burst | Baseline | 1 | 12/12 | 8241.344 | — | 11517.819 | 3071.021 |
| Burst | Baseline | 2 | 12/12 | 8405.316 | — | 11723.595 | 3071.021 |
| Burst | Baseline | 3 | 12/12 | 7751.164 | — | 11695.694 | 3071.021 |
| Burst | Optimized | 1 | 12/12 | 2844.681 | — | 5683.216 | 3165.831 |
| Burst | Optimized | 2 | 12/12 | 2796.496 | — | 5600.326 | 3165.831 |
| Burst | Optimized | 3 | 12/12 | 2756.737 | — | 5544.164 | 3165.831 |
| Burst | Ablation | 1 | 12/12 | 4221.539 | — | 9701.048 | 3157.481 |
| Burst | Ablation | 2 | 12/12 | 4834.075 | — | 9457.877 | 3157.481 |
| Burst | Ablation | 3 | 12/12 | 4169.024 | — | 9469.554 | 3157.481 |
| Pressure | Baseline | 1 | 12/12 | 12290.301 | 429.099 | 13668.651 | 3080.755 |
| Pressure | Baseline | 2 | 12/12 | 12371.635 | 452.495 | 13740.582 | 3080.755 |
| Pressure | Baseline | 3 | 12/12 | 12335.300 | 396.712 | 13707.382 | 3080.755 |
| Pressure | Optimized | 1 | 12/12 | 6712.109 | 145.938 | 8072.392 | 3224.893 |
| Pressure | Optimized | 2 | 12/12 | 6703.080 | 136.774 | 8063.407 | 3224.893 |
| Pressure | Optimized | 3 | 12/12 | 6688.119 | 137.190 | 8044.061 | 3224.893 |
| Pressure | Ablation | 1 | 12/12 | 10967.373 | 275.361 | 12933.761 | 3216.543 |
| Pressure | Ablation | 2 | 12/12 | 10980.199 | 272.770 | 12939.211 | 3216.543 |
| Pressure | Ablation | 3 | 12/12 | 10989.190 | 291.473 | 12920.720 | 3216.543 |

</details>

### Sharing tokens between overlapping requests

The [previous release at `af9bbb3`](https://github.com/shantanu-1607/clash-of-cache/tree/fallback/verified-af9bbb3) waited for a whole continuation to finish before reusing it. In all six paired Burst rounds, one repeated prompt arrived in time to reuse an active stream. The optimized engine served 48 tokens from prior work each round, up from 24. It skipped four full prefill chunks and 23 decode forwards. Median paired Burst p95 TTFT fell **6.9%** and makespan fell **10.0%**. Pressure had no identical prompts to share. Its median paired gap changed by less than 0.3%.

The [previous standalone practice run](results/optimization/practice.json) recorded 2,770.45 ms on Burst and 129.15 ms on Pressure. Both absolute times were lower than in the new standalone run. The six alternating pairs compare versions under the same session conditions and isolate the benefit on Burst.

[Paired timings and controls](results/live-reuse/README.md) · [Experiment plan](docs/live-reuse-plan.md) · [Previous release comparisons](results/optimization/README.md)

## First-chunk correctness fix

Transformers materialized an explicit causal mask during CUDA capture for the first 128-token chunk. The eager reference used SDPA’s native causal path for that chunk. The two paths rounded FP16 scores differently. On a valid 128-token prompt, the eager oracle favored token **291** by **0.0078125**, and the original graph emitted **83**. [Synthetic prompt and score comparison](results/submission-retest/mask-scan.json)

The first graph now passes `{"full_attention": None}` to Qwen2, which selects the reference’s native causal SDPA path. Later chunks still construct the mask for their cached history. Optimized and ablation each matched the oracle’s full 12-token sequence in three repeats of the failing prompt. [Prefill fix](engine/graph_prefill.py) · [CUDA regression test](tests/test_graph_decode.py) · [Replay records](results/submission-retest/candidate-edge-retest.json)

- **Logit comparison.** The fixed path matched the eager FP16 logits on **1,024** generated 128-token prompts. On 73 of those prompts, the gap between the oracle’s top two choices was at most 0.0625. [Differential scan](results/submission-retest/mask-scan.json)
- **Cache and callback checks.** The corrected path matched **9,016 KV tensors** and **161 sampled output tokens** across 19 prompt lengths. A separate small CUDA model forced tied argmax scores and EOS to verify that both variants chose the lowest token ID and honored the full output budget. [Tensor and EOS checks](results/submission-retest/candidate-numerical-parity.json)

## Additional validation

The live reuse build matched all **3,764 tokens** across 9 additional T4 replays. These covered mixed budgets, prefix similarities, past numerical failures and maximum Pressure. [Validation details](results/live-reuse/README.md)

The previous release at `af9bbb3` and its ablation matched **3,764 of 3,764 tokens** in nine held-out T4 replays. Cases included shared prefixes, mixed output budgets, staggered arrivals, and the first-token regression. On the largest Pressure trace, the improved engine matched all **1,536 tokens** in **38.82 s** against the **90 s** deadline, with 24 requests of 768 prompt tokens and 64 generated tokens each. [Held-out replay records](results/optimization/heldout.json)

The earlier first-chunk fix matched all **2,903 tokens** in these 14 T4 replays. Times below run from replay start to the last callback and include scheduled idle time. The regression row reports the range across both variants. [Replay records](results/submission-retest/candidate-edge-retest.json)

| Case | Exact replays | Matched tokens | Last callback (ms) |
| --- | ---: | ---: | ---: |
| 128-token first-token regression | 6 | 72 | 241.121–531.560 |
| One-token request released at 5,000 ms | 1 | 1 | 5,039.269 |
| Chunk boundaries with a 24-request queue | 1 | 228 | 6,824.039 |
| Eight and nine admissions with idle gaps | 1 | 24 | 5,287.648 |
| Shared-prefix prompts with full output budgets | 1 | 576 | 13,320.942 |
| Five-request Pressure trace with staggered prefills | 1 | 121 | 3,065.847 |
| Pressure trace with queued short outputs | 1 | 292 | 7,676.719 |
| Maximum Pressure envelope | 1 | 1,536 | 39,556.087 |
| Pressure queue drains and restarts at 5,000 ms | 1 | 53 | 5,747.605 |

The maximum Pressure trace used **24 requests**, **768 prompt tokens** and **64 generated tokens** per request. It matched all **1,536 tokens** and completed in **39.556 s** against the **90 s** deadline.

<details>
<summary>Earlier scheduler, allocator and rehearsal measurements</summary>

The following development measurements used the same pinned T4 and model before the first-chunk attention fix. The regression checks revisit three traces where an earlier batched decoder changed output tokens. The fresh synthetic traces cover prompt chunk boundaries, mixed output budgets, repeated and near-matching prefixes, small and full queues, and delayed arrivals.

| Test | Exact replays | Matched tokens | Median makespan (ms) |
| --- | --- | --- | --- |
| Regression 841537 mixed-delayed | 3 | 1,590 | 12,237.412 |
| Regression 187782 queue-24 | 3 | 1,608 | 12,267.170 |
| Regression 187782 mixed-delayed | 3 | 1,590 | 11,782.101 |
| Rehearsal burst | 1 | 32 | 721.723 |
| Rehearsal pressure | 1 | 76 | 1,982.387 |
| one token | 3 | 3 | 38.195 |
| queue 8 | 3 | 600 | 4,497.899 |
| queue 9 | 3 | 603 | 4,569.180 |
| queue 24 | 3 | 1,608 | 12,351.577 |
| one delayed | 3 | 378 | 3,352.718 |
| mixed delayed | 3 | 1,590 | 12,612.589 |

The 29 regression, rehearsal, and stress measurements used one worker across **58 engine creations**, including warmups. Across 17 samples, reserved memory stayed between **3,494 and 3,626 MiB** after allocator cleanup. The earlier build exhausted GPU memory when unused reservations grew across engine creations. Reserved memory here is a lifecycle diagnostic. The public tables report peak **allocated** memory. [Allocator investigation](decision.md#d052--release-retired-cuda-graph-pools-before-capture) · [Validation notes](decision.md#d054--keep-the-bounded-extra-decode-after-t4-validation)

### Scheduler control under queue pressure

Four 40-token streams were followed by eight requests that each needed two output tokens. All three arms matched the oracle in all nine runs, covering **1,584 tokens**. The fixed-window control kept graph decode and changed only the extra decode turn.

| Scheduler | p95 TTFT (ms) | p95 steady gap (ms) | Makespan (ms) | Peak allocated (MiB) | Timing guards |
| --- | --- | --- | --- | --- | --- |
| Baseline | 1,795.206 | 237.003 | 6,332.638 | 3,010.317 | — |
| Queue-aware | 1,009.537 | 135.272 | 3,703.472 | 3,112.674 | Pass |
| Fixed four-decoder window | 3,481.501 | 118.863 | 3,737.153 | 3,112.237 | Fail |

Giving the extra turn to a short request reduced median p95 TTFT from **3,481.50 to 1,009.54 ms**. Its steady gap rose from **118.86 to 135.27 ms**. The timing guard outcome changed from fail to pass, yielding **17.52/20** latency points on this synthetic Pressure fixture. [Scheduler decision and measurements](decision.md#d054--keep-the-bounded-extra-decode-after-t4-validation)

### Maximum workload and coverage

- **Maximum-size Burst.** One run of 24 simultaneous requests with 768 prompt tokens and 64 generated tokens each matched all **1,536 tokens**. It completed in **39.766 s** against the **90 s** deadline, with **28.622 s** p95 TTFT and **3,255.24 MiB** peak allocated. This single run measured correctness and deadline headroom.
- **Total coverage.** Across the earlier release’s public and development checks, **57 replays** matched **18,270 tokens** on **787 request executions**. Optimized accounted for **39 replays**, **13,566 tokens**, and **571 request executions**, including repeat trials. Hidden fixtures and judge IPC timings remain to be measured.
- **Earlier experiments.** Several batching and padding variants changed FP16 projections or attention outputs on targeted tests. The final engine uses unpadded singleton inference. The full experiment log records rejected variants, projection diagnostics, and earlier measurements. [Experiment log](decision.md) · [Singleton transition](decision.md#d050--restore-singleton-inference-and-bound-decode-work)

</details>

## Reproduce the benchmark

**Colab notebook.** Select a single hosted T4. From a clean checkout, run `python scripts/package_project.py` locally. Open [the project notebook](notebooks/setup-colab.ipynb) in Colab and upload `dist/drafts-on-two-clocks.zip` when prompted. The notebook rehearses the live check first. Enable `run_full_practice` in the last cell for the full experiment.

**Command line.** Use a clean Git checkout of the submitted commit in Colab. A GitHub source ZIP lacks the revision metadata the runner checks. Run the following from the repository root.

1. Install the pinned environment and prepare the fixtures.

   ```sh
   python benchmark/setup_t4.py
   python scripts/check_environment.py --gpu
   python benchmark/prepare_inputs.py --out public-inputs.json
   ```

2. Run both public workloads with all three variants and three measured replays per variant. This command writes the submission’s raw JSON and saves a separate progress journal.

   ```sh
   python -m benchmark.practice --inputs public-inputs.json --trials 3 --out results/practice.json
   ```

3. Verify the result with the same tokenized inputs. The verifier checks all three variants against the saved serial oracle and recomputes metrics and timing guards from the callbacks. To audit the committed results on CPU, install the local dependencies below, prepare the public inputs, then run just the verifier.

   ```sh
   python -m benchmark.verify_results --inputs public-inputs.json --results results/practice.json
   ```

The runner regenerates the serial greedy oracle, runs the prescribed warmup before each measurement, and resets peak memory statistics. Timings use the host monotonic clock and timestamp each synchronous callback. The saved JSON includes the environment, oracle tokens, and per-request `token_ids`, `scheduled_arrival_ms`, and `commit_ms`. The [recorded run](results/live-reuse/README.md#additional-exactness-checks) used engine commit `263b7fe`. The organizer kit was checked locally and the pinned runtime was verified in Colab. The command above checks both in Colab. Use a fresh checkout or a separate `--out` path for repeat experiments because writing new results changes the tracked file. [Benchmark runner](benchmark/practice.py) · [Verifier](benchmark/verify_results.py)

| Component | Pin for the measured run |
| --- | --- |
| GPU | One NVIDIA T4, compute capability 7.5 |
| Model | Qwen/Qwen2.5-1.5B, FP16, SDPA |
| Target revision | `8faed761d45a263340a0528343f099c05c9a4323` |
| PyTorch / CUDA | `2.12.0+cu126` / `12.6` |
| TorchVision / Transformers | `0.27.0+cu126` / `5.15.1` |

For local smoke and contract tests, use Python 3.12 and an appropriate CPU build of PyTorch. On the pinned T4, the last command below runs the graph parity and repeated-capture tests.

```sh
python -m pip install torch -r benchmark/requirements.txt -r requirements.txt
python scripts/check_environment.py
python -m unittest discover -s tests
```

```sh
python -m unittest tests.test_graph_decode
```

## Live check

Run this short rehearsal after the T4 setup. It covers four Burst requests and a Pressure sequence with four steady streams followed by two long prompts. Use the organizer’s fixture for the official live check.

```sh
python -m benchmark.rehearsal
python -m benchmark.practice --inputs results/rehearsal-inputs.json --variants optimized --trials 1 --out results/rehearsal.json
python -m benchmark.inspect_trace --inputs results/rehearsal-inputs.json --results results/rehearsal.json
```

### Trace a scheduling decision

After preparing the inputs, run `python -m benchmark.inspect_trace --variant optimized` against the checked-in [practice JSON](results/practice.json). The inspector checks every callback against the serial oracle. Token positions below are one-based.

In Pressure trial 3, [`_select_decoders`](engine/fifo.py) gives the oldest four GPU decoders a turn each step. While requests are queued, the shortest later decoder can earn an extra turn only if it has fewer tokens left than all four. At 5003.238 ms, `p1` finished. The oldest steady stream then had only four tokens left, so `p2` with 15 remaining could not take the extra turn. It resumed after `s0` and `s1` finished. The driver measures only the four steady streams for the gap metric.

| Pressure trial 3 | Tokens | Start (ms) | End (ms) | Gap (ms) |
| --- | --- | ---: | ---: | ---: |
| Worst steady gap, `s1` | 19 → 20 | 2136.220427 | 2273.410877 | 137.190 |
| Worst delayed gap, `p2` | 1 → 2 | 2347.171326 | 5522.930484 | 3175.759 |

Gaps use the unrounded timestamps. The long pause on `p2` illustrates the cost of prioritizing older streams. Pressure also checks time to first token and makespan across **all** requests, but neither guard directly limits the pause after a delayed request’s first token. [Callback inspector](benchmark/inspect_trace.py) · [Earlier rehearsal records](results/optimization/rehearsal.json)

## Submission files and credits

| Item | Purpose |
| --- | --- |
| [`submission.py`](submission.py) | Judge adapter exporting `make_engine(context, variant)` |
| [`engine/`](engine) | Scheduling, prefill graphs, decode graphs, and per-request state |
| [`requirements.txt`](requirements.txt) | Additional dependency entry point |
| [`results/practice.json`](results/practice.json) | Final 18-trial public benchmark from the pinned T4 |
| [`results/live-reuse/`](results/live-reuse/) | Live reuse comparison, controls and held-out validation |
| [`results/optimization/`](results/optimization/) | Earlier release comparisons and rehearsal callbacks |
| [`results/submission-retest/`](results/submission-retest) | Failing prompt, tensor comparison, and corrected edge replays |
| [`decision.md`](decision.md) | Experiments, regressions, and implementation decisions |
| [`report.pdf`](report.pdf) | Required 3–5 page participant report at the repository root |

The project implements scheduling, graph capture and replay, cache ownership, benchmarking, and callback inspection. IICPC supplied the fixture, adapter contract, and scoring rules. Qwen supplies the model and tokenizer, Transformers supplies Qwen2 and the dynamic KV cache, and PyTorch supplies CUDA Graphs and SDPA. [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) · [Transformers](https://github.com/huggingface/transformers) · [PyTorch](https://pytorch.org/)
