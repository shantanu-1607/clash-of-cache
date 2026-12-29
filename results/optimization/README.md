# Exact inference optimization evidence

The release builds on the verified first-chunk fix and documentation commit `027a6cd`, preserved on the [fallback branch](https://github.com/shantanu-1607/clash-of-cache/tree/fallback/verified-singleton). The release experiments run on the pinned Qwen2.5-1.5B FP16 target and a single private Colab T4.

- [Public practice results](../practice.json) contain the required three replays per variant and workload.
- [Paired comparison](paired.json) compares the selected adapter against the verified singleton engine on the same T4 with independently generated oracle outputs.
- [Short-queue experiment](queue.json) measures the scheduler's decision to separate a short extra decode from prefill.
- [Held-out validation](heldout.json) includes the workload envelope and the historical near-tie and batching regressions. These fixtures are local development cases.
- [Numerical parity](parity.json) compares full logit vectors and live KV tensors with the eager reference. It covers the inference kernels used by the release adapter.
- [CPU envelope](cpu-envelope.json) exercises all legal prompt lengths, output budgets and request counts across both adapter variants. This uses a deterministic fake target.
- [Development screen](screening.json) and [stress controls](stress-controls.json) record the intermediate candidate comparisons. The arm named `lean` uses complete output reuse, first-chunk KV reuse and pinned decode inputs. `lean-slot` adds the short extra decode policy.
- [Final-chunk scheduler screen](final-turn-screen.json) isolates the effect of deferring a longer extra decode.
- [Rehearsal](rehearsal.json) records the optimized adapter on the two [public-derived mini-traces](rehearsal-inputs.json).

The latest public, paired, held-out and rehearsal results measure engine commit `00d2b53`. The larger 14-replay validation of the preceding scheduler is preserved with commit `7591b23`.

The organizer’s hidden traces and IPC timing path were unavailable for these runs.
