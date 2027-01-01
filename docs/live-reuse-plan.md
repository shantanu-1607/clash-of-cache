# Reuse committed tokens while an identical prompt is still active

## Decision before implementation

Keep main and fallback/verified-af9bbb3 at af9bbb3b59cbb211aeeb9cdfcee9e9df81e0b463. Work on improve/live-prompt-reuse in an isolated checkout. Leave the published practice record intact. Dropping the candidate requires no reset.

## Hypothesis and scope

The current cache requires a complete answer. Two equal prompts can overlap, causing duplicate GPU work even with deterministic greedy decoding. The public Burst fixture has a repeated 512-token prompt. Pressure is a negative control with no identical full prompts. Measure the current release directly against the candidate, independently of the contest baseline.

1. At the usual prefill turn, prefer a completed hit. Otherwise consider only an earlier real decoder with an identical full prompt, a sufficient output budget and an established regular decode turn. Consume only IDs already committed in this replay. Keep per-request callbacks, the eight-token cap, FIFO admission, and independent retirement. Never share mutable KV or infer labels. Larger budgets and near matches use normal inference.
2. Test overlapping duplicates, late followers, multiple simultaneous followers, differing budgets, changed IDs, queue pressure, replay isolation and EOS. Verify exact tokens and forward counts on CPU. Run the existing suite, including CUDA tests on the T4.
3. Run on pinned Colab T4 with fresh state, serial oracle, prescribed warmups and alternating order. Compare six paired Burst and Pressure rounds. Record raw callbacks, memory, counters and hashes. Check duplicate-heavy and unique controls, old numerical failures, staggered arrivals, short queues, boundary lengths and 24 requests. Check both variants.
4. Require every token and callback to pass, all guards and deadlines, at least 5% median paired improvement in a public primary metric with at least 5 of 6 wins, and no more than 3% median paired slowdown on the other primary, makespan or Pressure TTFT. Reject substantial regressions on controls or unexplained memory growth. If inconclusive, keep main untouched.
5. Before recommending the candidate, independently verify a new 18-trial practice matrix, public numerical score, regression traces and saved evidence. Keep results separate and record limitations. No remote publication or forced updates.
