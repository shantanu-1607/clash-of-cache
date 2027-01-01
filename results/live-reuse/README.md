# Overlapping prompt reuse on a single T4

The [current engine at `263b7fe`](https://github.com/shantanu-1607/clash-of-cache/commit/263b7fe6e56aadedb4ea52b744a1f55b0f2610ec) and the [fallback at `af9bbb3`](https://github.com/shantanu-1607/clash-of-cache/tree/fallback/verified-af9bbb3) ran in the same process with separate import names. The standalone practice records are available for the [current engine](../practice.json) and the [fallback](../optimization/practice.json). Both use the same pinned Qwen2.5-1.5B weights, FP16 precision, eager singleton attention and CUDA graphs. See the [pre-implementation criteria](../../docs/live-reuse-plan.md).

## Public comparison

Each pair used fresh engines, prescribed warmups and the same serial oracle. Order alternated over six rounds. Times are medians in milliseconds. Percentages are the median of the six within-pair percentage changes, so they can differ from the ratio of column medians. Wins count lower values. Memory is peak allocated MiB. All 7,296 token IDs across 24 runs matched the oracle. [Raw comparisons](paired.json)

| Workload | Metric | Previous | Candidate | Paired change | Lower |
| --- | --- | ---: | ---: | ---: | ---: |
| burst | p95 TTFT | 2,852.13 | 2,655.46 | -6.90% | 6/6 |
| burst | makespan | 5,971.72 | 5,375.07 | -9.99% | 6/6 |
| burst | peak MiB | 3,165.83 | 3,165.83 | +0.00% | 0/6 |
| pressure | p95 TTFT | 6,699.48 | 6,706.55 | -0.25% | 4/6 |
| pressure | steady gap | 136.57 | 135.78 | -0.25% | 5/6 |
| pressure | makespan | 8,063.80 | 8,072.72 | -0.15% | 4/6 |
| pressure | peak MiB | 3,224.89 | 3,224.89 | +0.00% | 0/6 |

The earlier engine served 24 cached tokens per Burst trial. The candidate served 48. In round one the matching 512-token prompt was already generating when the duplicate took its prefill turn. The duplicate emitted its first ID at 2,558 ms, before the original finished at 2,658 ms. It skipped four prefill chunks and 23 decode forwards. Intermediate prefill chunks fell from 18 to 15 and projected positions from 1,408 to 1,280. These counters were consistent across all six pairs.

No identical prompts qualified in public Pressure. The small timing differences there do not establish a streaming speedup. No scheduler decision reads the request ID or the workload family.

## Controls

A second comparison alternated order for three rounds per fixture. Overlap includes near matches as well as exact duplicate prompts with different budgets. Queue has four 40-token streams and eight delayed two-token requests with distinct prompts. All 2,232 tokens matched. [Raw controls](controls.json)

| Fixture | Metric | Previous | Candidate | Paired change | Lower |
| --- | --- | ---: | ---: | ---: | ---: |
| overlap | p95 TTFT | 3,392.70 | 1,264.73 | -63.72% | 3/3 |
| overlap | makespan | 4,599.59 | 2,730.60 | -41.83% | 3/3 |
| overlap | peak MiB | 3,110.48 | 3,087.93 | -0.73% | 3/3 |
| queue | p95 TTFT | 1,385.74 | 1,397.64 | -0.50% | 2/3 |
| queue | steady gap | 116.10 | 117.16 | -0.03% | 2/3 |
| queue | makespan | 3,673.05 | 3,692.57 | -0.53% | 2/3 |
| queue | peak MiB | 3,127.11 | 3,127.11 | +0.00% | 0/3 |

## Additional exactness checks

Both variants ran each case except maximum Pressure, which used the optimized engine. These are development fixtures and historical regressions. [Raw validation](heldout.json)

| Fixture | Runs | Exact token IDs | Longest makespan (s) |
| --- | ---: | ---: | ---: |
| fresh-shared-prefix-pressure | 2 | 614 | 11.797 |
| fresh-mixed-burst | 2 | 530 | 9.145 |
| maximum-pressure | 1 | 1,536 | 39.696 |
| 187782-mixed-delayed | 2 | 1,060 | 20.901 |
| first-token-close-call | 2 | 24 | 0.420 |

The [18-trial public suite](../practice.json) independently compares baseline, optimized and ablation. The Mac verified the organizer kit. Colab received only the benchmark subset, so the exploratory command used `--skip-env-check` with a separate output path after `benchmark/setup_t4.py` verified the pinned GPU environment. The checked-in results retain the original source revision and raw callbacks. The [full-kit instructions](../../README.md#reproduce-the-benchmark) run the integrity check as well. The organizer's hidden workloads and IPC driver remain untested.
