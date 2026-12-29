# Exact inference optimization evidence

The optimization branch preserves the verified fallback at `027a6cd`. The current candidate engine is `e99d929`. It reuses completed greedy continuations for identical prompt IDs, restores matching 128-token KV prefixes, stages decode inputs in pinned host memory, and gives short slot releases a separate turn when prefill is waiting.

## Verified screening

| Experiment | Verified singleton engine | Screened candidate | Notes |
| --- | ---: | ---: | --- |
| Public Burst p95 first-token latency | 3,234.15 ms | 2,885.06 ms | Two complete continuation hits per replay |
| Public Burst makespan | 6,639.31 ms | 5,476.97 ms | Same T4 |
| Public Pressure p95 steady gap | 139.43 ms | 138.81 ms | Four reused first chunks per replay |
| Public Pressure makespan | 8,102.16 ms | 7,982.66 ms | Same T4 |
| Synthetic short-queue Pressure gap | 134.41 ms | 117.14 ms | Separate short release |
| Synthetic short-queue p95 first-token latency | 1,065.39 ms | 1,393.90 ms | Within the 125% scoring guard |
| Synthetic short-queue latency points | 18.07/20 | 20.00/20 | One development fixture |

The public rows describe the cache and pinned-input screening variant. The queue rows describe the subsequent scheduling experiment. Every token matched its independent serial oracle in both screens. The candidate additionally serves cached continuations outside the GPU decode window. That change passed the contract suite but needs its own full measured matrix. The root README and `results/practice.json` contain the validated fallback’s public results.

- [Public development screen](screening.json) retains the raw callbacks and paired variants.
- [Short-queue control](queue.json) includes the scoring guards and callback records.
- [Stress controls](stress-controls.json) cover mixed Pressure, chunk boundaries and the first-token regression.
- [Numerical parity](parity.json) records 351 bit-identical full logit vectors and 17,472 matching KV tensors across 39 prompts on the pinned T4.
- [CPU envelope](cpu-envelope.json) records 112 adapter replays and 69,278 exact tokens using a deterministic test target. The fixtures cover all 768 allowed prompt lengths, 64 output budgets and 24 request counts individually.

The official hidden traces and judge IPC timing remain unavailable.
