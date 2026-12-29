import unittest

from benchmark.oracle import greedy_oracle
from submission import make_engine
from tests.test_fifo import FakeTarget, make_context, run_until_done
from tests.test_prefill_policy import ProjectionSpy


class TestSubmission(unittest.TestCase):
    def test_public_factory_matches_independent_oracle_under_queue_pressure(self):
        for size in (9, 24):
            requests = [
                {
                    "request_id": f"opaque / {(i * 37 + 17) % 101}",
                    "arrival_ms": 0.0,
                    "prompt_ids": ([7, 4] * 64 + [i % 2]) if i else [7] * 4,
                    "output_tokens": 1 if i % 3 == 0 else 5,
                }
                for i in range(size)
            ]
            expected = {
                req["request_id"]: greedy_oracle(FakeTarget(), "cpu", req["prompt_ids"], req["output_tokens"])
                for req in requests
            }
            self.assertEqual(expected[requests[0]["request_id"]], [0])

            spy = ProjectionSpy()
            context = make_context(spy)
            optimized = make_engine(context, "optimized")
            ablation = make_engine(context, "ablation")
            self.assertTrue(optimized.reduce_intermediate_logits)
            self.assertTrue(ablation.reduce_intermediate_logits)
            self.assertFalse(optimized.batch_decoders)
            self.assertIsNone(optimized.decoder)
            self.assertFalse(ablation.batch_decoders)
            # Leave optimizer state live while running the ablation on the same target.
            optimized.step(requests, lambda _rid, _token: None)
            self.assertEqual(len(optimized.waiting), size - 8)
            self.assertFalse(ablation.active)
            self.assertFalse(ablation.waiting)

            for variant, engine in (("ablation", ablation), ("optimized", make_engine(context, "optimized"))):
                with self.subTest(size=size, variant=variant):
                    spy.projections.clear()
                    self.assertIs(engine.context.target, context.target)
                    engine.step([], lambda *_: self.fail("An empty fresh engine emitted a token"))
                    actual, _ = run_until_done(engine, [requests])
                    self.assertEqual(actual, expected)
                    count = sum(bool(flags) for _, flags in spy.projections)
                    self.assertGreater(engine.memo_hits, 0)
                    computed_long_prompts = size - 1 - engine.memo_hits
                    self.assertEqual(count, computed_long_prompts)
                    self.assertEqual(engine.prefill_counts, {
                        "intermediate_chunks": computed_long_prompts,
                        "projected_prompt_positions": 4 + computed_long_prompts * 2,
                    })
                    self.assertFalse(engine.active)
                    self.assertFalse(engine.waiting)
            self.assertEqual(len(optimized.waiting), size - 8)

    def test_bounded_decode_still_prefills_and_releases_slots(self):
        requests = [
            {"request_id": str(i), "arrival_ms": 0.0, "prompt_ids": [i + 1], "output_tokens": 9}
            for i in range(10)
        ]
        engine = make_engine(make_context(ProjectionSpy()), "optimized")
        for step in range(8):
            emitted = []
            engine.step(requests if step == 0 else [], lambda rid, _: emitted.append(rid))
            self.assertEqual(emitted, [str(i) for i in range(min(step, 4))] + [str(step)])
        self.assertEqual(len(engine.waiting), 2)
        output, _ = run_until_done(engine, [])
        self.assertEqual(len(output["8"]), 9)
        self.assertEqual(len(output["9"]), 9)

    def test_short_decoder_can_free_a_slot_while_older_streams_continue(self):
        requests = [
            {"request_id": str(i), "arrival_ms": 0.0, "prompt_ids": [i + 1], "output_tokens": n}
            for i, n in enumerate([32, 32, 32, 32, 12, 2, 2, 12, 1])
        ]
        for variant in ("optimized", "ablation"):
            with self.subTest(variant=variant):
                engine = make_engine(make_context(ProjectionSpy()), variant)
                trace = []
                for step in range(10):
                    emitted = []
                    engine.step(requests if step == 0 else [], lambda rid, _: emitted.append(rid))
                    trace.append(emitted)
                    self.assertLessEqual(len(engine.active), 8)
                # A short decoder frees a slot while the older streams continue.
                # The prefill yields for that step and resumes immediately after.
                self.assertEqual(trace[5], ["0", "1", "2", "3", "4", "5"])
                self.assertEqual(trace[6], ["0", "1", "2", "3", "5"])
                self.assertEqual(trace[7], ["0", "1", "2", "3", "6"])
                self.assertEqual(trace[8], ["0", "1", "2", "3", "7"])
                self.assertEqual(trace[9], ["0", "1", "2", "3", "8"])
                remaining, _ = run_until_done(engine, [])
                for req in requests:
                    rid = req["request_id"]
                    self.assertEqual(sum(rid in row for row in trace) + len(remaining.get(rid, [])),
                                     req["output_tokens"])

    def test_cached_continuation_respects_per_step_callback_limit(self):
        context = make_context(FakeTarget())
        engine = make_engine(context, "optimized")
        prompt = [7, 4, 1, 6]
        req = {"request_id": "original", "prompt_ids": prompt, "output_tokens": 64}
        oracle, _ = run_until_done(engine, [[req]])
        target_calls = len(context.target.calls)
        cached = []
        for step in range(8):
            callbacks = []
            engine.step([{**req, "request_id": "copy"}] if step == 0 else [],
                        lambda rid, token: callbacks.append((rid, token)))
            self.assertEqual(len(callbacks), 8)
            self.assertTrue(all(rid == "copy" for rid, _ in callbacks))
            cached.extend(token for _, token in callbacks)
        self.assertEqual(cached, oracle["original"])
        self.assertEqual(len(context.target.calls), target_calls)
        self.assertFalse(engine.active)

    def test_cached_continuation_does_not_wait_for_gpu_window(self):
        engine = make_engine(make_context(FakeTarget()), "optimized")
        original = {"request_id": "original", "prompt_ids": [10], "output_tokens": 24}
        oracle, _ = run_until_done(engine, [[original]])
        busy = [
            {"request_id": str(i), "prompt_ids": [i + 1], "output_tokens": 64}
            for i in range(4)
        ]
        copied = []
        for step in range(7):
            emissions = []
            engine.step(busy + [{**original, "request_id": "copy"}] if not step else [],
                        lambda rid, token: emissions.append((rid, token)))
            cached = [token for rid, token in emissions if rid == "copy"]
            self.assertEqual(len(cached), 0 if step < 4 else 8)
            copied.extend(cached)
        self.assertEqual(copied, oracle["original"])
        self.assertEqual({state.request_id for state in engine.active}, {"0", "1", "2", "3"})

    def test_final_chunk_gets_a_turn_without_a_long_extra_decode(self):
        requests = [
            {"request_id": str(i), "arrival_ms": 0, "prompt_ids": [i + 1] * length,
             "output_tokens": budget}
            for i, (length, budget) in enumerate(
                [(1, 32)] * 4 + [(1, 8), (256, 8)] + [(1, 8)] * 4
            )
        ]
        engine = make_engine(make_context(ProjectionSpy()), "optimized")
        trace = []
        for step in range(8):
            callbacks = []
            engine.step(requests if step == 0 else [], lambda rid, _: callbacks.append(rid))
            trace.append(callbacks)
        self.assertEqual(trace[5], ["0", "1", "2", "3", "4"])
        self.assertEqual(trace[6], ["0", "1", "2", "3", "5"])
        self.assertEqual(trace[7], ["0", "1", "2", "3", "4", "6"])

    def test_rejects_unknown_variant(self):
        with self.assertRaisesRegex(ValueError, "Unsupported variant"):
            make_engine(make_context(FakeTarget()), "baseline")
