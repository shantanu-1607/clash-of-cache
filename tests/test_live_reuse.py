from collections import Counter, defaultdict
import unittest

from benchmark.oracle import greedy_oracle
from submission import make_engine
from tests.test_fifo import FakeTarget, make_context
from tests.test_prefill_policy import ProjectionSpy


def req(name, prompt, budget):
    return dict(request_id=name, arrival_ms=0, prompt_ids=prompt, output_tokens=budget)


class LiveReuseTests(unittest.TestCase):
    def replay(self, variant, arrivals):
        target = ProjectionSpy()
        engine = make_engine(make_context(target), variant)
        expected = {
            r["request_id"]: greedy_oracle(FakeTarget(), "cpu", r["prompt_ids"], r["output_tokens"])
            for batch in arrivals.values() for r in batch
        }
        actual = defaultdict(list)
        steps = []
        for step in range(1000):
            events = []
            engine.step(arrivals.get(step, []), lambda key, token: events.append((key, token)))
            self.assertLessEqual(len(engine.active), 8)
            self.assertTrue(all(n <= 8 for n in Counter(k for k, _ in events).values()))
            for key, token in events:
                actual[key].append(token)
            steps.append([k for k, _ in events])
            if step >= max(arrivals) and not engine.active and not engine.waiting:
                break
        else:
            self.fail("Requests did not retire")
        self.assertEqual(actual, expected)
        return engine, steps, len(target.calls)

    def test_late_and_concurrent_followers_share_only_committed_tokens(self):
        p = [7, 4, 1, 6]  # EOS followed by an argmax tie
        for variant in ("optimized", "ablation"):
            engine, steps, calls = self.replay(variant, {
                0: [req("owner", p, 64), req("early", p, 40)],
                15: [req("late", p.copy(), 64)],
                62: [req("last", p, 64)],
            })
            self.assertEqual((engine.live_hits, calls), (3, 64))
            self.assertEqual(steps[1], ["owner", "early", "early"])
            self.assertEqual(steps[16].count("late"), 8)
            # Drain the backlog at entry, then forward the new token after its owner.
            self.assertEqual(steps[17], ["late", "owner", "early", "late"])
            self.assertEqual(steps[-1], ["last"] * 8)

    def test_longer_budget_and_last_id_miss_do_their_own_work(self):
        p = [3] * 129
        engine, _, calls = self.replay("optimized", {0: [
            req("short", p, 12), req("long", p, 20), req("different", p[:-1] + [5], 8),
            req("copy", p, 16),
        ]})
        self.assertEqual((engine.live_hits, calls), (1, 13 + 21 + 9))

    def test_queue_and_fresh_engine(self):
        p = [5] * 128
        for _ in range(2):
            engine, _, calls = self.replay("optimized", {0: [
                req(str(i), p.copy(), 64 if i == 0 else 1 + (i * 7) % 64) for i in range(24)
            ]})
            self.assertGreater(engine.live_hits, 0)
            self.assertEqual(calls, 64)

    def test_skip_producer_outside_regular_window(self):
        requests = [req(str(i), [i], 12) for i in range(5)]
        engine, _, _ = self.replay("optimized", {0: requests + [req("copy", [4], 8)]})
        self.assertEqual(engine.live_hits, 0)
