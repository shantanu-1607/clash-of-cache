from __future__ import annotations

import signal
import threading
import time
import unittest

from benchmark.metrics import (
    compare_against_baseline,
    compute_trial_metrics,
    summarize_variant,
)
from benchmark.oracle import greedy_oracle
from benchmark.replay import (
    MAX_COMMITS_PER_STEP, CallbackViolationError, run_measured_replay, run_replay,
)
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

    def test_callback_violations_return_error_records(self) -> None:
        base_req = [
            {
                "request_id": "r0",
                "arrival_ms": 0.0,
                "prompt_ids": [1, 2],
                "output_tokens": 2,
            }
        ]
        oracle = {"r0": [1, 2]}

        # 1. Calling saved emit() after step() returns.
        saved_emit = []

        class LeakedEmitEngine:
            def step(self, arrivals, emit) -> None:
                saved_emit.append(emit)
                emit("r0", len(saved_emit))

        with self.subTest("emit_outside_step"):
            res = run_replay(LeakedEmitEngine, base_req, family="burst", clock_ns=FakeClock())
            self.assertEqual(res.get("status", "ok"), "ok")
            with self.assertRaisesRegex(Exception, "outside engine.step"):
                saved_emit[0]("r0", 2)

        # 2. Invalid token types (bool, negative int, str) and unknown request_id.
        bad_cases = [
            ("bool_token", "r0", True, "non-negative Python int"),
            ("negative_token", "r0", -1, "non-negative Python int"),
            ("float_token", "r0", 1.5, "non-negative Python int"),
            ("unknown_id", "missing", 1, "unknown or undelivered"),
        ]
        for label, bad_rid, bad_tok, msg in bad_cases:
            with self.subTest(label):
                class BadEmitEngine:
                    def step(self, arrivals, emit) -> None:
                        emit(bad_rid, bad_tok)

                res = run_replay(BadEmitEngine, base_req, family="burst", clock_ns=FakeClock())
                self.assertEqual(res["status"], "error")
                self.assertIn(msg, res["error"])
                metrics = compute_trial_metrics(res, oracle, family="burst")
                self.assertFalse(metrics["valid"])
                self.assertEqual(metrics["exact_request_fraction"], 0.0)

        # 3. Exceeding MAX_COMMITS_PER_STEP (8) in a single step().
        with self.subTest("exceed_max_commits_per_step"):
            long_req = [
                {
                    "request_id": "r0",
                    "arrival_ms": 0.0,
                    "prompt_ids": [1, 2],
                    "output_tokens": MAX_COMMITS_PER_STEP + 2,
                }
            ]

            class BurstNineCommitsEngine:
                def step(self, arrivals, emit) -> None:
                    for idx in range(MAX_COMMITS_PER_STEP + 1):
                        emit("r0", idx)

            res = run_replay(BurstNineCommitsEngine, long_req, family="burst", clock_ns=FakeClock())
            self.assertEqual(res["status"], "error")
            self.assertIn(f"{MAX_COMMITS_PER_STEP} commits", res["error"])

        # 4. Exceeding output_tokens budget.
        with self.subTest("exceed_budget"):
            one_req = [
                {
                    "request_id": "r0",
                    "arrival_ms": 0.0,
                    "prompt_ids": [1, 2],
                    "output_tokens": 1,
                }
            ]

            class OverEmitEngine:
                def step(self, arrivals, emit) -> None:
                    emit("r0", 1)
                    emit("r0", 2)

            res = run_replay(OverEmitEngine, one_req, family="burst", clock_ns=FakeClock())
            self.assertEqual(res["status"], "error")
            self.assertIn("budget", res["error"])

    def test_caught_stale_and_off_thread_callbacks_fail_trial(self) -> None:
        requests = [{"request_id": "r", "arrival_ms": 0, "prompt_ids": [1], "output_tokens": 2}]
        for mode in ("stale", "thread", "invalid"):
            with self.subTest(mode=mode):
                callbacks = []

                class Engine:
                    def step(self, arrivals, emit):
                        if arrivals:
                            callbacks.append(emit)
                            emit("r", 1)
                            return

                        def attempt():
                            try:
                                if mode == "stale":
                                    callbacks[0]("r", 2)
                                else:
                                    emit("r", 2 if mode == "thread" else True)
                            except CallbackViolationError:
                                pass

                        if mode == "thread":
                            thread = threading.Thread(target=attempt)
                            thread.start()
                            thread.join()
                        else:
                            attempt()

                result = run_replay(Engine, requests, family="burst", clock_ns=FakeClock())
                self.assertEqual(result["status"], "error")
                self.assertIn("CallbackViolationError", result["error"])
                self.assertEqual(result["token_ids"], {"r": [1]})

    def test_step_cap_is_per_request_and_resets(self) -> None:
        requests = [
            {"request_id": rid, "arrival_ms": 0, "prompt_ids": [1], "output_tokens": 9}
            for rid in ("a", "b")
        ]

        class Engine:
            def step(self, arrivals, emit):
                for rid in ("a", "b"):
                    for _ in range(8 if arrivals else 1):
                        emit(rid, 1)

        result = run_replay(Engine, requests, family="burst", clock_ns=FakeClock())
        self.assertEqual(result["token_ids"], {"a": [1] * 9, "b": [1] * 9})

    def test_timing_boundary_excludes_factory_and_reports_final_overrun(self) -> None:
        clock = FakeClock()
        events = []
        requests = [{"request_id": "r", "arrival_ms": 0, "prompt_ids": [1], "output_tokens": 1}]

        class Engine:
            def __init__(self):
                clock.advance_ms(10)

            def step(self, arrivals, emit):
                emit("r", 1)
                clock.advance_ms(4)

        result = run_replay(
            Engine, requests, family="burst", clock_ns=clock, deadline_s=0.003,
            timing_boundary=lambda phase, timestamp: events.append((phase, timestamp)),
        )
        self.assertEqual(events, [("start", 10_000_000), ("end", 14_000_000)])
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["token_ids"], {"r": [1]})

    def test_deadline_and_real_signal_watchdog_timeouts(self) -> None:
        # 1. Fake-clock deadline exceeded on an overdue arrival.
        clock = FakeClock()
        late_req = [
            {
                "request_id": "r0",
                "arrival_ms": 150.0,
                "prompt_ids": [1, 2],
                "output_tokens": 1,
            }
        ]

        class ImmediateEngine:
            def step(self, arrivals, emit) -> None:
                emit("r0", 1)

        res = run_replay(
            ImmediateEngine,
            late_req,
            family="burst",
            deadline_s=0.1,
            clock_ns=clock,
            sleep_fn=clock.sleep,
        )
        self.assertEqual(res["status"], "timeout")
        self.assertIn("deadline", res["error"])
        metrics = compute_trial_metrics(res, {"r0": [1]}, family="burst")
        self.assertFalse(metrics["valid"])
        self.assertEqual(metrics["status"], "timeout")

        # 2. Real SIGALRM watchdog interrupts a blocking step() and restores handler.
        previous_handler = signal.getsignal(signal.SIGALRM)

        class BlockingEngine:
            def step(self, arrivals, emit) -> None:
                time.sleep(0.5)

        start = time.monotonic()
        res_watchdog = run_replay(
            BlockingEngine,
            [
                {
                    "request_id": "r0",
                    "arrival_ms": 0.0,
                    "prompt_ids": [1, 2],
                    "output_tokens": 1,
                }
            ],
            family="burst",
            deadline_s=0.05,
        )
        elapsed = time.monotonic() - start
        self.assertEqual(res_watchdog["status"], "timeout")
        self.assertIn("watchdog", res_watchdog["error"].lower())
        self.assertLess(elapsed, 0.35)
        self.assertIs(signal.getsignal(signal.SIGALRM), previous_handler)

    def test_warmup_isolation_and_fifo_metrics_integration(self) -> None:
        # Part A: Warmup uses a separate engine before peak memory reset and measured replay.
        events: list[tuple[str, object]] = []
        target = FakeTarget()
        ctx = make_context(target, max_active=8)

        class RecordingTracker:
            def reset_peak(self) -> None:
                events.append(("reset_peak", None))

            def read_peak_mib(self) -> float:
                events.append(("read_peak", None))
                return 256.5

        class SpyFifoEngine:
            def __init__(self) -> None:
                self.inner = FifoEngine(ctx)
                self.seen_ids: list[str] = []
                events.append(("make_engine", len(self.seen_ids)))

            def step(self, arrivals, emit) -> None:
                for req in arrivals:
                    self.seen_ids.append(req["request_id"])
                    events.append(("deliver", req["request_id"]))
                self.inner.step(arrivals, emit)

        small_burst = [
            {"request_id": "b0", "arrival_ms": 0.0, "prompt_ids": [1, 2], "output_tokens": 2}
        ]
        trial_iso = run_measured_replay(
            SpyFifoEngine,
            small_burst,
            family="burst",
            memory_tracker=RecordingTracker(),
        )
        self.assertEqual(trial_iso["peak_allocated_mib"], 256.5)
        self.assertEqual(set(trial_iso["token_ids"].keys()), {"b0"})
        # First engine gets warmup-0 and warmup-1; reset_peak runs before second engine.
        reset_idx = events.index(("reset_peak", None))
        make_indices = [idx for idx, ev in enumerate(events) if ev[0] == "make_engine"]
        self.assertEqual(len(make_indices), 2)
        self.assertLess(make_indices[0], reset_idx)
        self.assertLess(reset_idx, make_indices[1])
        self.assertEqual(events[-1], ("read_peak", None))
        warmup_deliveries = [ev[1] for ev in events[:reset_idx] if ev[0] == "deliver"]
        measured_deliveries = [ev[1] for ev in events[reset_idx:] if ev[0] == "deliver"]
        self.assertEqual(warmup_deliveries, ["warmup-0", "warmup-1"])
        self.assertEqual(measured_deliveries, ["b0"])

        # Part B: End-to-end 3-trial Burst and Pressure integration with oracle and metrics.
        burst_requests = [
            {"request_id": "b0", "arrival_ms": 0.0, "prompt_ids": [1], "output_tokens": 1},
            {"request_id": "b1", "arrival_ms": 0.0, "prompt_ids": [2] * 130, "output_tokens": 3},
            {"request_id": "b2", "arrival_ms": 5.0, "prompt_ids": [3, 4, 5], "output_tokens": 2},
            {"request_id": "b3", "arrival_ms": 12.0, "prompt_ids": [6] * 128, "output_tokens": 4},
        ]
        pressure_requests = [
            {"request_id": "s0", "arrival_ms": 0.0, "prompt_ids": [1, 2, 3, 4], "output_tokens": 6, "steady": True},
            {"request_id": "s1", "arrival_ms": 0.0, "prompt_ids": [2, 3, 4, 5], "output_tokens": 6, "steady": True},
            {"request_id": "s2", "arrival_ms": 0.0, "prompt_ids": [3, 4, 5, 6], "output_tokens": 6, "steady": True},
            {"request_id": "s3", "arrival_ms": 0.0, "prompt_ids": [4, 5, 6, 7], "output_tokens": 6, "steady": True},
            {"request_id": "p0", "arrival_ms": 0.0, "prompt_ids": [7] * 130, "output_tokens": 2, "steady": False},
            {"request_id": "p1", "arrival_ms": 4.0, "prompt_ids": [8] * 64, "output_tokens": 2, "steady": False},
        ]

        for family, fixture_reqs, steady_ids in (
            ("burst", burst_requests, None),
            ("pressure", pressure_requests, ["s0", "s1", "s2", "s3"]),
        ):
            oracle_map = {
                req["request_id"]: greedy_oracle(
                    FakeTarget(), "cpu", req["prompt_ids"], req["output_tokens"]
                )
                for req in fixture_reqs
            }

            trial_metrics_list = []
            for _ in range(3):
                clock = FakeClock()

                class TimedFifoEngine:
                    def __init__(self, c=clock) -> None:
                        self.inner = FifoEngine(make_context(FakeTarget(), max_active=8))
                        self.clock = c

                    def step(self, arrivals, emit) -> None:
                        self.clock.advance_ms(1.5)
                        self.inner.step(arrivals, emit)

                trial = run_measured_replay(
                    TimedFifoEngine,
                    fixture_reqs,
                    family=family,
                    clock_ns=clock,
                    sleep_fn=clock.sleep,
                    memory_tracker=RecordingTracker(),
                )
                tm = compute_trial_metrics(
                    trial, oracle_map, family=family, steady_ids=steady_ids
                )
                self.assertTrue(tm["all_exact"])
                self.assertTrue(tm["valid"])
                trial_metrics_list.append(tm)

            summary = summarize_variant(trial_metrics_list, family=family)
            self.assertTrue(summary["all_exact"])
            self.assertGreater(summary["median_primary_ms"], 0.0)
            self.assertGreater(summary["median_makespan_ms"], 0.0)

            parity = compare_against_baseline(summary, summary, family=family)
            self.assertTrue(parity["eligible"])
            self.assertTrue(parity["guards_passed"])
            self.assertAlmostEqual(parity["normalized_latency_points"], 10.0)


if __name__ == "__main__":
    unittest.main()