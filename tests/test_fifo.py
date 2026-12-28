from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from benchmark.oracle import greedy_oracle
from engine.fifo import FifoEngine


class FakeCache:
    """Immutable prefix cache so cross-request contamination is caught immediately."""

    def __init__(self, tokens: tuple[int, ...]) -> None:
        self.tokens = tokens

    def get_seq_length(self) -> int:
        return len(self.tokens)


class FakeTarget:
    """Deterministic single-request target that logs forward shapes and prefix continuity."""

    def __init__(self, vocab_size: int = 16) -> None:
        self.vocab_size = vocab_size
        self.calls: list[dict[str, int]] = []

    def eval(self) -> FakeTarget:
        return self

    def __call__(
        self,
        input_ids: torch.Tensor,
        past_key_values: FakeCache | None = None,
        use_cache: bool = False,
        return_dict: bool = False,
    ) -> SimpleNamespace:
        assert use_cache and return_dict
        assert input_ids.ndim == 2 and input_ids.shape[0] == 1

        seq = input_ids[0].tolist()
        prev_tokens = () if past_key_values is None else past_key_values.tokens
        prefix = prev_tokens + tuple(seq)

        logits = torch.zeros((1, len(seq), self.vocab_size), dtype=torch.float32)
        score = sum((idx + 1) * tok for idx, tok in enumerate(prefix))

        if len(prefix) % 5 == 0:
            # Tie between token IDs 2 and 7; lowest ID (2) must win.
            logits[0, -1, 2] = 10.0
            logits[0, -1, 7] = 10.0
        elif len(prefix) % 4 == 0:
            # Emit EOS (0); engine must continue until output_tokens is reached.
            logits[0, -1, 0] = 10.0
        else:
            next_tok = (score % (self.vocab_size - 1)) + 1
            logits[0, -1, next_tok] = 10.0

        self.calls.append(
            {
                "input_len": len(seq),
                "prev_len": len(prev_tokens),
                "new_len": len(prefix),
            }
        )
        return SimpleNamespace(logits=logits, past_key_values=FakeCache(prefix))


def make_context(target: FakeTarget, max_active: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        target=target,
        device="cpu",
        eos_id=0,
        max_active=max_active,
    )


def run_until_done(
    engine: FifoEngine,
    batches: list[list[dict]],
) -> tuple[dict[str, list[int]], list[tuple[str, int]]]:
    emitted_by_id: dict[str, list[int]] = {}
    emit_trace: list[tuple[str, int]] = []

    def emit(request_id: str, token_id: int) -> None:
        assert type(request_id) is str
        assert type(token_id) is int
        emitted_by_id.setdefault(request_id, []).append(token_id)
        emit_trace.append((request_id, token_id))

    for arrivals in batches:
        engine.step(arrivals, emit)
        assert len(engine.active) <= engine.context.max_active

    steps = 0
    while engine.active or engine.waiting:
        engine.step([], emit)
        assert len(engine.active) <= engine.context.max_active
        steps += 1
        assert steps < 1000, "Engine did not terminate."

    return emitted_by_id, emit_trace


class TestFifoEngine(unittest.TestCase):
    def test_complete_output_reuse_is_exact_and_local_to_replay(self) -> None:
        context = make_context(FakeTarget())
        engine = FifoEngine(context, memoize_outputs=True)
        prompt = [3, 4, 5, 6]
        def request(name, tokens, budget):
            return dict(request_id=name, prompt_ids=tokens, output_tokens=budget)

        first, _ = run_until_done(engine, [[request("first", prompt, 4)]])
        self.assertEqual(first["first"][:2], [0, 2])  # EOS and lowest-ID tie.
        calls = len(context.target.calls)
        shorter, _ = run_until_done(engine, [[request("shorter", prompt.copy(), 3)]])
        self.assertEqual(shorter["shorter"], first["first"][:3])
        self.assertEqual(len(context.target.calls), calls)
        self.assertEqual((engine.memo_hits, engine.memoized_tokens), (1, 3))

        near = [*prompt[:-1], 7]
        expected_near = greedy_oracle(context.target, "cpu", near, 4)
        longer, _ = run_until_done(engine, [[request("longer", prompt, 6), request("near", near, 4)]])
        self.assertEqual(longer["longer"][:4], first["first"])
        self.assertEqual(longer["near"], expected_near)
        self.assertEqual(engine.memo_hits, 1)
        fresh = FifoEngine(context, memoize_outputs=True)
        rerun, _ = run_until_done(fresh, [[request("fresh", prompt, 6)]])
        self.assertEqual(rerun["fresh"], longer["longer"])
        self.assertEqual(fresh.memo_hits, 0)

    def test_decode_before_prefill_and_no_same_step_decode(self) -> None:
        target = FakeTarget()
        engine = FifoEngine(make_context(target, max_active=4))

        requests = [
            {
                "request_id": "r0",
                "arrival_ms": 0.0,
                "prompt_ids": [1] * 130,
                "output_tokens": 2,
            },
            {
                "request_id": "r1",
                "arrival_ms": 0.0,
                "prompt_ids": [2, 3, 4, 5, 6],
                "output_tokens": 2,
            },
        ]

        step_emits: list[list[tuple[str, int]]] = []

        def step_and_record(arrivals: list[dict]) -> list[tuple[str, int]]:
            current: list[tuple[str, int]] = []
            engine.step(arrivals, lambda rid, tok: current.append((rid, tok)))
            step_emits.append(current)
            return current

        # Step 1: admit r0 and r1, prefill first 128 tokens of r0 (no emit yet).
        self.assertEqual(step_and_record(requests), [])
        self.assertEqual([c["input_len"] for c in target.calls], [128])

        # Step 2: finish r0 prefill (2 tokens), emit r0's 1st token, do NOT decode r0 yet.
        s2 = step_and_record([])
        self.assertEqual(len(s2), 1)
        self.assertEqual(s2[0][0], "r0")
        self.assertEqual([c["input_len"] for c in target.calls], [128, 2])

        # Step 3: decode r0 (2nd token, finishes) BEFORE prefilling r1 (5 tokens, 1st token).
        s3 = step_and_record([])
        self.assertEqual([rid for rid, _ in s3], ["r0", "r1"])
        self.assertEqual([c["input_len"] for c in target.calls], [128, 2, 1, 5])
        self.assertEqual([s.request_id for s in engine.active], ["r1"])

        # Step 4: decode r1 (2nd token, finishes).
        s4 = step_and_record([])
        self.assertEqual(len(s4), 1)
        self.assertEqual(s4[0][0], "r1")
        self.assertEqual(engine.active, [])

        # Compare complete sequences with the independent oracle.
        oracle = FakeTarget()
        actual_by_id: dict[str, list[int]] = {}
        for batch in step_emits:
            for rid, tok in batch:
                actual_by_id.setdefault(rid, []).append(tok)

        for req in requests:
            expected = greedy_oracle(
                oracle,
                "cpu",
                req["prompt_ids"],
                req["output_tokens"],
            )
            self.assertEqual(actual_by_id[req["request_id"]], expected)

    def test_waiting_queue_and_step_entry_admission(self) -> None:
        target = FakeTarget()
        engine = FifoEngine(make_context(target, max_active=2))

        requests = [
            {"request_id": "a", "arrival_ms": 0.0, "prompt_ids": [1, 2], "output_tokens": 1},
            {"request_id": "b", "arrival_ms": 0.0, "prompt_ids": [3, 4], "output_tokens": 2},
            {"request_id": "c", "arrival_ms": 0.0, "prompt_ids": [5, 6], "output_tokens": 1},
        ]

        emits: list[tuple[str, int]] = []

        def emit(rid: str, tok: int) -> None:
            emits.append((rid, tok))

        # Step 1: admits a and b; c waits with no KV state. a completes during prefill.
        engine.step(requests, emit)
        self.assertEqual([s.request_id for s in engine.active], ["b"])
        self.assertEqual([s.request_id for s in engine.waiting], ["c"])
        self.assertIsNone(engine.waiting[0].kv_cache)

        # Step 2: c is admitted at step entry; b prefills (oldest prefill before newly admitted c).
        engine.step([], emit)
        self.assertEqual([s.request_id for s in engine.active], ["b", "c"])
        self.assertEqual(len(engine.waiting), 0)

        # Finish remaining steps with empty arrivals.
        while engine.active or engine.waiting:
            engine.step([], emit)

        actual: dict[str, list[int]] = {}
        for rid, tok in emits:
            actual.setdefault(rid, []).append(tok)

        oracle = FakeTarget()
        for req in requests:
            self.assertEqual(
                actual[req["request_id"]],
                greedy_oracle(oracle, "cpu", req["prompt_ids"], req["output_tokens"]),
            )

    def test_24_requests_cap_8_matches_oracle(self) -> None:
        target = FakeTarget()
        engine = FifoEngine(make_context(target, max_active=8))

        prompt_lengths = [1, 31, 127, 128, 129, 257, 300, 15]
        output_budgets = [1, 2, 5, 8]
        all_requests = []
        for idx in range(24):
            plen = prompt_lengths[idx % len(prompt_lengths)]
            obudget = output_budgets[idx % len(output_budgets)]
            all_requests.append(
                {
                    "request_id": f"req-{idx}",
                    "arrival_ms": float(idx * 10),
                    "prompt_ids": [((idx + j) % 13) + 1 for j in range(plen)],
                    "output_tokens": obudget,
                }
            )

        # Deliver in staggered waves with empty-arrival steps in between.
        batches = [
            all_requests[:6],
            [],
            all_requests[6:14],
            [],
            all_requests[14:],
        ]
        actual, _ = run_until_done(engine, batches)

        self.assertEqual(engine.active, [])
        self.assertEqual(len(engine.waiting), 0)

        oracle = FakeTarget()
        for req in all_requests:
            rid = req["request_id"]
            expected = greedy_oracle(oracle, "cpu", req["prompt_ids"], req["output_tokens"])
            self.assertEqual(actual[rid], expected)

    def test_prompt_mutation_isolation_and_validation(self) -> None:
        target = FakeTarget()
        engine = FifoEngine(make_context(target, max_active=2))

        prompt = [4, 5, 6]
        req = {
            "request_id": "iso",
            "arrival_ms": 0.0,
            "prompt_ids": prompt,
            "output_tokens": 3,
        }
        emitted: list[int] = []
        engine.step([req], lambda _rid, tok: emitted.append(tok))
        prompt[0] = 99  # Caller mutates original list after delivery.

        while engine.active or engine.waiting:
            engine.step([], lambda _rid, tok: emitted.append(tok))

        oracle = FakeTarget()
        expected = greedy_oracle(oracle, "cpu", [4, 5, 6], 3)
        self.assertEqual(emitted, expected)

        with self.assertRaises(ValueError):
            FifoEngine(make_context(target, max_active=0))
        with self.assertRaises(ValueError):
            engine.step(
                [{"request_id": "bad1", "arrival_ms": 0.0, "prompt_ids": [], "output_tokens": 1}],
                lambda _r, _t: None,
            )
        with self.assertRaises(ValueError):
            engine.step(
                [{"request_id": "bad2", "arrival_ms": 0.0, "prompt_ids": [1], "output_tokens": 0}],
                lambda _r, _t: None,
            )


if __name__ == "__main__":
    unittest.main()
