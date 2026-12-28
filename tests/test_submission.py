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
                    self.assertEqual(count, size - 1)
                    self.assertEqual(engine.prefill_counts, {
                        "intermediate_chunks": size - 1,
                        "projected_prompt_positions": 4 + (size - 1) * 2,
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

    def test_rejects_unknown_variant(self):
        with self.assertRaisesRegex(ValueError, "Unsupported variant"):
            make_engine(make_context(FakeTarget()), "baseline")
