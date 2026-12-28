# Clash of Cache

**Exact greedy streaming for Qwen2.5-1.5B on one NVIDIA T4.** Clash of Cache uses CUDA graphs for singleton inference and a queue-aware scheduler to balance time to first token with pauses between streamed tokens. Built for the IICPC **Drafts on Two Clocks** challenge.

| Public T4 result | Baseline | Optimized | Speedup |
| --- | ---: | ---: | ---: |
| Burst p95 time to first token | 8,416.60 ms | **3,275.72 ms** | **2.57×** |
| Streaming Pressure p95 worst steady-stream gap | 440.40 ms | **138.81 ms** | **3.17×** |

The corrected engine and its controls matched **8,375 of 8,375 tokens across 32 T4 replays**. The 18 public replays accounted for 5,472 tokens. The optimized variant reached both public latency scoring caps. The remaining 14 replays covered a first-token regression and eight boundary cases. The eight official hidden traces and judge-driver timings remain untested. [Raw public results](results/practice.json) · [Scoring rules](evaluation.md)

[Architecture](#architecture) · [Results](#public-benchmark-results) · [Correctness fix](#first-chunk-correctness-fix) · [Stress tests](#additional-validation) · [Reproduce](#reproduce-the-benchmark) · [Live check](#live-check)

## The challenge

A burst of arrivals needs prompt processing to begin quickly. At the same time, requests that are already streaming need regular decode turns. **Burst** scores the nearest-rank p95 of scheduled arrival to first token across all requests. **Streaming Pressure** starts four steady streams, then releases delayed prompts when the first steady stream emits token four. It scores the p95 of the four steady streams’ largest inter-token gaps. Every output must match the pinned target’s greedy sequence exactly. [Participant brief](problem-statement.md)

## Architecture

### One scheduler step

```mermaid
flowchart TD
    A["Enqueue arrivals and fill up to eight active slots"] -->|"Snapshot decoders"| D["Decode up to four oldest ready requests"]
    D -->|"If queued work would benefit"| E["Decode one shorter request"]
    D -->|"Otherwise"| F["Advance oldest prefill by one chunk"]
    E -->|"Continue"| F
    D -.->|"Emit next token"| H["Driver records callbacks"]
    E -.->|"Emit next token"| H
    F -.->|"Emit first token on final chunk"| H
    F -->|"End step"| G["Retire finished requests"]
```

Admission stays FIFO. The extra decode turn is allowed when requests remain queued after admission and the shortest decoder outside the window has fewer tokens left than **every** decoder inside it. The engine uses only the state of arrived requests. A new decoder enters the snapshot on the next step. [Adapter](submission.py) · [Scheduler](engine/fifo.py)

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
| Burst | Baseline | 100% | 8,416.596 | — | 11,790.095 | 3,071.021 |
| Burst | Optimized | 100% | 3,275.720 | — | 6,679.163 | 3,162.331 |
| Burst | Ablation | 100% | 5,539.921 | — | 11,434.408 | 3,153.981 |
| Pressure | Baseline | 100% | 12,523.182 | 440.401 | 13,918.539 | 3,080.755 |
| Pressure | Optimized | 100% | 6,664.847 | 138.807 | 8,106.584 | 3,210.784 |
| Pressure | Ablation | 100% | 11,018.377 | 250.724 | 13,253.547 | 3,202.434 |

Optimized and ablation were latency-eligible on both workloads. For the submitted optimized variant, makespan was **56.7%** of baseline on Burst and **58.2%** on Pressure. Pressure p95 TTFT was **53.2%** of baseline. All are within the applicable **125%** limits. Applying the scoring formula to this public pair yields **30/30** exactness and **20/20** on each latency metric. That **70/70** is a public-practice equivalent. [Raw public results](results/practice.json) · [Scoring rules](evaluation.md)

<details>
<summary>All 18 public trials</summary>

| Workload | Variant | Trial | Exact requests | p95 TTFT (ms) | p95 steady gap (ms) | Makespan (ms) | Peak allocated (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Burst | Baseline | 1 | 12/12 | 8,396.977 | — | 11,738.084 | 3,071.021 |
| Burst | Baseline | 2 | 12/12 | 8,537.710 | — | 11,890.949 | 3,071.021 |
| Burst | Baseline | 3 | 12/12 | 8,416.596 | — | 11,790.095 | 3,071.021 |
| Burst | Optimized | 1 | 12/12 | 3,310.826 | — | 6,766.187 | 3,162.331 |
| Burst | Optimized | 2 | 12/12 | 3,275.720 | — | 6,679.163 | 3,162.331 |
| Burst | Optimized | 3 | 12/12 | 3,250.094 | — | 6,653.474 | 3,162.331 |
| Burst | Ablation | 1 | 12/12 | 5,001.049 | — | 11,434.408 | 3,153.981 |
| Burst | Ablation | 2 | 12/12 | 5,539.921 | — | 11,334.855 | 3,153.981 |
| Burst | Ablation | 3 | 12/12 | 5,642.357 | — | 11,479.195 | 3,153.981 |
| Pressure | Baseline | 1 | 12/12 | 12,456.239 | 440.401 | 13,853.007 | 3,080.755 |
| Pressure | Baseline | 2 | 12/12 | 12,685.702 | 456.225 | 14,062.702 | 3,080.755 |
| Pressure | Baseline | 3 | 12/12 | 12,523.182 | 430.135 | 13,918.539 | 3,080.755 |
| Pressure | Optimized | 1 | 12/12 | 6,680.921 | 138.807 | 8,128.087 | 3,210.784 |
| Pressure | Optimized | 2 | 12/12 | 6,658.151 | 139.793 | 8,106.584 | 3,210.784 |
| Pressure | Optimized | 3 | 12/12 | 6,664.847 | 138.093 | 8,105.447 | 3,210.784 |
| Pressure | Ablation | 1 | 12/12 | 11,106.326 | 250.724 | 13,253.547 | 3,202.434 |
| Pressure | Ablation | 2 | 12/12 | 10,610.823 | 221.878 | 13,272.813 | 3,202.434 |
| Pressure | Ablation | 3 | 12/12 | 11,018.377 | 284.663 | 13,171.818 | 3,202.434 |

</details>

### What the measurements show

- **Decode replay.** With prefill and scheduling fixed, enabling graph decode reduced median Burst p95 TTFT from **5,539.92 to 3,275.72 ms** and the Pressure steady gap from **250.72 to 138.81 ms**. The two variants recorded identical prefill counters.
- **Prompt projection.** On Burst, optimized and ablation projected **1,536** prompt positions per trial versus **3,840** in the baseline, over the same 18 intermediate chunks. On Pressure, they projected **1,536** versus **6,656** over the same 40 intermediate chunks.
- **Scheduling cost.** Pressure optimized trial 1 had a steady gap of **138.807 ms** from token 19 to token 20 on `s3`. In the same replay, delayed request `p2` waited **3,131.613 ms** between its first two tokens. The steady metric covers the four designated streams. Later streams can pause while earlier decoders occupy the window. [Inspect the callbacks](#live-check) · [Raw public results](results/practice.json)

## First-chunk correctness fix

Transformers materialized an explicit causal mask during CUDA capture for the first 128-token chunk. The eager reference used SDPA’s native causal path for that chunk. The two paths rounded FP16 scores differently. On a valid 128-token prompt, the eager oracle favored token **291** by **0.0078125**, and the original graph emitted **83**. [Synthetic prompt and score comparison](results/submission-retest/mask-scan.json)

The first graph now passes `{"full_attention": None}` to Qwen2, which selects the reference’s native causal SDPA path. Later chunks still construct the mask for their cached history. Optimized and ablation each matched the oracle’s full 12-token sequence in three repeats of the failing prompt. [Prefill fix](engine/graph_prefill.py) · [CUDA regression test](tests/test_graph_decode.py) · [Replay records](results/submission-retest/candidate-edge-retest.json)

- **Logit comparison.** The fixed path matched the eager FP16 logits on **1,024** generated 128-token prompts. On 73 of those prompts, the gap between the oracle’s top two choices was at most 0.0625. [Differential scan](results/submission-retest/mask-scan.json)
- **Cache and callback checks.** The corrected path matched **9,016 KV tensors** and **161 sampled output tokens** across 19 prompt lengths. A separate small CUDA model forced tied argmax scores and EOS to verify that both variants chose the lowest token ID and honored the full output budget. [Tensor and EOS checks](results/submission-retest/candidate-numerical-parity.json)

## Additional validation

The corrected build matched all **2,903 tokens** in these 14 T4 replays. Times below run from replay start to the last callback and include scheduled idle time. The regression row reports the range across both variants. [Replay records](results/submission-retest/candidate-edge-retest.json)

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

1. Use a clean checkout and select **T4 GPU** under **Runtime → Change runtime type** in Colab. Run from the repository root. The setup script installs and verifies the pinned text-inference environment.

   ```sh
   python benchmark/setup_t4.py
   python scripts/check_environment.py --gpu
   python benchmark/prepare_inputs.py --out public-inputs.json
   ```

2. Run both public workloads with all three variants and three measured replays per variant. This command writes the submission’s raw JSON and saves a separate progress journal.

   ```sh
   python -m benchmark.practice --inputs public-inputs.json --trials 3 --out results/practice.json
   ```

3. Verify the result with the same tokenized inputs. The verifier runs on CPU and recomputes metrics and timing guards from the callbacks.

   ```sh
   python -m benchmark.verify_results --inputs public-inputs.json --results results/practice.json
   ```

The runner regenerates the serial greedy oracle, runs the prescribed warmup before each measurement, and resets peak memory statistics. Timings use the host monotonic clock and timestamp each synchronous callback. The saved JSON includes the environment, oracle tokens, and per-request `token_ids`, `scheduled_arrival_ms`, and `commit_ms`. The corrected T4 run used an isolated snapshot of `38652de` with the first-chunk fix applied. Its raw JSON records that base and the patched state. The source hashes in `provenance` match the measured engine and benchmark files to fix commit `b79d53b`. The run verified organizer kit integrity locally and the pinned runtime in Colab. [Benchmark runner](benchmark/practice.py) · [Verifier](benchmark/verify_results.py)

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

The inspector checks the raw token IDs against the stored oracle and prints the callback pair behind the steady-stream gap. In the earlier development rehearsal, Burst matched **32 tokens** and Pressure matched **76 tokens**. Pressure stream `s0` committed tokens 10 and 11 at **831.316 ms** and **949.091 ms**, a **117.775 ms** gap. To reproduce the public callback lookup, run `python -m benchmark.inspect_trace` from the root. [Callback inspector](benchmark/inspect_trace.py)

## Submission files and credits

| Item | Purpose |
| --- | --- |
| [`submission.py`](submission.py) | Judge adapter exporting `make_engine(context, variant)` |
| [`engine/`](engine) | Scheduling, prefill graphs, decode graphs, and per-request state |
| [`requirements.txt`](requirements.txt) | Additional dependency entry point |
| [`results/practice.json`](results/practice.json) | Corrected 18-trial evidence from the pinned T4 |
| [`results/submission-retest/`](results/submission-retest) | Failing prompt, tensor comparison, and corrected edge replays |
| [`decision.md`](decision.md) | Experiments, regressions, and implementation decisions |
| `report.pdf` | Separate team-authored 3–5 page submission deliverable, pending |

The project implements scheduling, graph capture and replay, cache ownership, benchmarking, and callback inspection. IICPC supplied the fixture, adapter contract, and scoring rules. Qwen supplies the model and tokenizer, Transformers supplies Qwen2 and the dynamic KV cache, and PyTorch supplies CUDA Graphs and SDPA. [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) · [Transformers](https://github.com/huggingface/transformers) · [PyTorch](https://pytorch.org/)
