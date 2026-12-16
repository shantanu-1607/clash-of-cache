from __future__ import annotations

import time
import unittest

from benchmark.metrics import (
    compare_against_baseline,
    compute_trial_metrics,
    summarize_variant,
)
from benchmark.oracle import greedy_oracle
from benchmark.replay import run_measured_replay, run_replay
from engine.fifo import FifoEngine
from tests.test_fifo import FakeTarget, make_context


class FakeClock:
    """Deterministic nanosecond clock with optional sleep jitter offsets."""

    def __init__(self, *, sleep_offsets_ms: list[float] | None = None) -> None:
        self.now_ns = 0
        self.sleep_calls_s: list[float] = []
        self._offsets = list(sleep_offsets_ms or [])

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: float) -> None:
        self.now_ns += int(round(ms * 1_000_000))

    def sleep(self, seconds: float) -> None:
        self.sleep_calls_s.append(seconds)
        offset_ms = self._offsets.pop(0) if self._offsets else 0.0
        delta_ns = int(round(seconds * 1_000_000_000)) + int(round(offset_ms * 1_000_000))
        self.now_ns += max(0, delta_ns)


class TestReplayDriver(unittest.TestCase):
    def test_arrival_order_tie_break_payload_strip_and_prompt_isolation(self) -> None:
        clock = FakeClock()
        original_prompt = [10, 11]
        requests = [
            {
                "request_id": "late",
                "arrival_ms": 20.0,
                "prompt_ids": [30],
                "output_tokens": 1,
                "steady": True,
            },
            {
                "request_id": "t0-first",
                "arrival_ms": 0.0,
                "prompt_ids": original_prompt,
                "output_tokens": 1,
                "steady": False,
            },
            {
                "request_id": "mid",
                "arrival_ms": 10.0,
                "prompt_ids": [20],
                "output_tokens": 1,
            },
            {
                "request_id": "t0-second",
                "arrival_ms": 0.0,
                "prompt_ids": [12],
                "output_tokens": 1,
            },
        ]

        seen_batches: list[list[str]] = []
        seen_keys: list[set[str]] = []

        class RecordingEngine:
            def step(self, arrivals, emit) -> None:
                seen_batches.append([req["request_id"] for req in arrivals])
                for req in arrivals:
                    seen_keys.append(set(req.keys()))
                    # Mutating engine input must not corrupt the caller's prompt list.
                    req["prompt_ids"][0] = 999
                clock.advance_ms(1.0)
                for req in arrivals:
                    emit(req["request_id"], 7)

        res = run_replay(
            RecordingEngine,
            requests,
            family="burst",
            clock_ns=clock,
            sleep_fn=clock.sleep,
        )
        self.assertEqual(res.get("status", "ok"), "ok")
        self.assertEqual(seen_batches, [["t0-first", "t0-second"], ["mid"], ["late"]])
        for keys in seen_keys:
            self.assertEqual(
                keys, {"request_id", "arrival_ms", "prompt_ids", "output_tokens"}
            )
        self.assertEqual(original_prompt, [10, 11])

    def test_idle_wait_handles_early_wakeup_without_backdating(self) -> None:
        # First wakeup is 1.0 ms early (99.0 ms); second wakeup lands at 100.5 ms.
        clock = FakeClock(sleep_offsets_ms=[-1.0, 0.5])
        requests = [
            {
                "request_id": "r0",
                "arrival_ms": 100.0,
                "prompt_ids": [1, 2],
                "output_tokens": 1,
            }
        ]
        delivered_at_ms: list[float] = []

        class WaitCheckEngine:
            def step(self, arrivals, emit) -> None:
                delivered_at_ms.append(clock() / 1_000_000.0)
                clock.advance_ms(2.0)
                emit(arrivals[0]["request_id"], 4)

        res = run_replay(
            WaitCheckEngine,
            requests,
            family="burst",
            clock_ns=clock,
            sleep_fn=clock.sleep,
        )
        self.assertEqual(len(clock.sleep_calls_s), 2)
        self.assertAlmostEqual(clock.sleep_calls_s[0], 0.1)
        self.assertAlmostEqual(clock.sleep_calls_s[1], 0.001)
        self.assertEqual(delivered_at_ms, [100.5])
        self.assertAlmostEqual(res["scheduled_arrival_ms"]["r0"], 100.0)
        # Actual commit happened at 102.5 ms, never backdated to 102.0 ms.
        self.assertAlmostEqual(res["commit_ms"]["r0"][0], 102.5)

    def test_pressure_trigger_fires_once_and_delivers_offset_zero_next_step(self) -> None:
        clock = FakeClock()
        requests = [
            {
                "request_id": "s0",
                "arrival_ms": 0.0,
                "prompt_ids": [1, 2],
                "output_tokens": 5,
                "steady": True,
            },
            {
                "request_id": "s1",
                "arrival_ms": 0.0,
                "prompt_ids": [3, 4],
                "output_tokens": 5,
                "steady": True,
            },
            {
                "request_id": "p0",
                "arrival_ms": 0.0,
                "prompt_ids": [5, 6],
                "output_tokens": 1,
                "steady": False,
            },
            {
                "request_id": "p1",
                "arrival_ms": 12.5,
                "prompt_ids": [7, 8],
                "output_tokens": 1,
                "steady": False,
            },
        ]

        delivered_per_step: list[list[str]] = []

        class ScriptedPressureEngine:
            def __init__(self) -> None:
                self.remaining: dict[str, int] = {}

            def step(self, arrivals, emit) -> None:
                delivered_per_step.append([req["request_id"] for req in arrivals])
                for req in arrivals:
                    self.remaining[req["request_id"]] = req["output_tokens"]

                clock.advance_ms(1.0)
                # Finish s0 first so s0 hits token 4 at t=4.0 ms, then s1 hits token 4 later.
                for rid in list(self.remaining.keys()):
                    if self.remaining[rid] > 0:
                        self.remaining[rid] -= 1
                        emit(rid, 1)
                        break

        res = run_replay(
            ScriptedPressureEngine,
            requests,
            family="pressure",
            clock_ns=clock,
            sleep_fn=clock.sleep,
        )
        self.assertEqual(res.get("status", "ok"), "ok")
        # s0 emits tokens at 1, 2, 3, 4 ms -> trigger_ms = 4.0 ms.
        self.assertAlmostEqual(res["scheduled_arrival_ms"]["p0"], 4.0)
        self.assertAlmostEqual(res["scheduled_arrival_ms"]["p1"], 16.5)
        # Step 1..4 run only steady streams; offset-0 p0 arrives in step 5 (index 4).
        self.assertEqual(delivered_per_step[0], ["s0", "s1"])
        self.assertEqual(delivered_per_step[3], [])
        self.assertEqual(delivered_per_step[4], ["p0"])
        self.assertIn(["p1"], delivered_per_step[5:])