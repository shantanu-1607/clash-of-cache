from __future__ import annotations

import math
import unittest

from benchmark.metrics import (
    compare_against_baseline,
    compute_trial_metrics,
    nearest_rank_p95,
    summarize_variant,
)


class TestMetrics(unittest.TestCase):
    def test_nearest_rank_p95_small_and_envelope_sizes(self) -> None:
        self.assertEqual(nearest_rank_p95([42.0]), 42.0)
        # n=4 -> ceil(3.8) = 4th value (max)
        self.assertEqual(nearest_rank_p95([40.0, 10.0, 30.0, 20.0]), 40.0)
        # n=12 -> ceil(11.4) = 12th value (max)
        vals_12 = [float(i) for i in range(12, 0, -1)]
        self.assertEqual(nearest_rank_p95(vals_12), 12.0)
        # n=24 -> ceil(22.8) = 23rd value (2nd largest)
        vals_24 = [float(i) for i in range(1, 25)]
        self.assertEqual(nearest_rank_p95(vals_24), 23.0)

        with self.assertRaises(ValueError):
            nearest_rank_p95([])
        with self.assertRaises(ValueError):
            nearest_rank_p95([1.0, math.nan])

    def test_burst_trial_metrics_ttft_makespan_and_exactness(self) -> None:
        oracle = {"b0": [1, 2, 3], "b1": [4, 5]}
        trial = {
            "peak_allocated_mib": 3100.25,
            "token_ids": {"b0": [1, 2, 3], "b1": [4, 9]},  # b1 mismatches
            "scheduled_arrival_ms": {"b0": 0.0, "b1": 80.0},
            "commit_ms": {"b0": [20.0, 35.0, 50.0], "b1": [125.0, 140.0]},
        }
        m = compute_trial_metrics(trial, oracle, family="burst")
        self.assertTrue(m["valid"])
        self.assertEqual(m["exact_requests"], 1)
        self.assertAlmostEqual(m["exact_request_fraction"], 0.5)
        self.assertFalse(m["all_exact"])
        # TTFTs: b0=20.0, b1=125.0-80.0=45.0 -> p95 (n=2, ceil(1.9)=2) = 45.0
        self.assertAlmostEqual(m["p95_ttft_ms"], 45.0)
        self.assertAlmostEqual(m["primary_ms"], 45.0)
        self.assertIsNone(m["p95_worst_gap_ms"])
        # Makespan: max commit 140.0 - min arrival 0.0 = 140.0
        self.assertAlmostEqual(m["makespan_ms"], 140.0)

    def test_pressure_ignores_long_request_gaps_but_includes_long_ttft(self) -> None:
        oracle = {
            "s0": [1, 2, 3, 4],
            "s1": [1, 2, 3, 4],
            "s2": [1, 2, 3, 4],
            "s3": [1, 2, 3, 4],
            "p0": [9, 8],
        }
        trial = {
            "peak_allocated_mib": 3200.0,
            "token_ids": dict(oracle),
            "scheduled_arrival_ms": {
                "s0": 0.0,
                "s1": 0.0,
                "s2": 0.0,
                "s3": 0.0,
                "p0": 50.0,
            },
            "commit_ms": {
                # Steady gaps max out at 12, 25, 15, 18 -> p95 = 25.0
                "s0": [10.0, 22.0, 32.0, 42.0],
                "s1": [10.0, 20.0, 45.0, 55.0],
                "s2": [10.0, 25.0, 35.0, 45.0],
                "s3": [10.0, 28.0, 38.0, 48.0],
                # Long request has a huge 200ms gap and 100ms TTFT
                "p0": [150.0, 350.0],
            },
        }
        m = compute_trial_metrics(
            trial,
            oracle,
            family="pressure",
            steady_ids=["s0", "s1", "s2", "s3"],
        )
        self.assertTrue(m["all_exact"])
        # Primary uses ONLY steady streams: p95([12, 25, 15, 18]) = 25.0
        self.assertAlmostEqual(m["p95_worst_gap_ms"], 25.0)
        self.assertAlmostEqual(m["primary_ms"], 25.0)
        # Guard TTFT uses ALL requests: [10, 10, 10, 10, 100] -> p95 = 100.0
        self.assertAlmostEqual(m["p95_ttft_ms"], 100.0)
        # Makespan: 350.0 - 0.0 = 350.0
        self.assertAlmostEqual(m["makespan_ms"], 350.0)

    def test_summarize_uses_median_of_trials_and_min_exactness(self) -> None:
        oracle = {"r0": [1, 2], "r1": [3, 4]}
        t1 = compute_trial_metrics(
            {
                "peak_allocated_mib": 100.0,
                "token_ids": {"r0": [1, 2], "r1": [3, 4]},
                "scheduled_arrival_ms": {"r0": 0.0, "r1": 0.0},
                "commit_ms": {"r0": [10.0, 20.0], "r1": [15.0, 25.0]},
            },
            oracle,
            family="burst",
        )
        t2 = compute_trial_metrics(
            {
                "peak_allocated_mib": 120.0,
                "token_ids": {"r0": [1, 2], "r1": [3, 9]},  # 0.5 exact
                "scheduled_arrival_ms": {"r0": 0.0, "r1": 0.0},
                "commit_ms": {"r0": [30.0, 40.0], "r1": [50.0, 60.0]},
            },
            oracle,
            family="burst",
        )
        t3 = compute_trial_metrics(
            {
                "peak_allocated_mib": 110.0,
                "token_ids": {"r0": [1, 2], "r1": [3, 4]},
                "scheduled_arrival_ms": {"r0": 0.0, "r1": 0.0},
                "commit_ms": {"r0": [20.0, 30.0], "r1": [25.0, 35.0]},
            },
            oracle,
            family="burst",
        )
        summary = summarize_variant([t1, t2, t3], family="burst")
        # Exactness uses minimum across the 3 trials, not median!
        self.assertAlmostEqual(summary["min_exact_fraction"], 0.5)
        self.assertFalse(summary["all_exact"])
        # Medians of [15.0, 50.0, 25.0] -> 25.0
        self.assertAlmostEqual(summary["median_primary_ms"], 25.0)
        # Medians of [25.0, 60.0, 35.0] -> 35.0
        self.assertAlmostEqual(summary["median_makespan_ms"], 35.0)
        self.assertAlmostEqual(summary["median_peak_allocated_mib"], 110.0)

    def test_failed_trial_retention(self) -> None:
        oracle = {"r0": [1, 2]}
        t_ok = compute_trial_metrics(
            {
                "peak_allocated_mib": 100.0,
                "token_ids": {"r0": [1, 2]},
                "scheduled_arrival_ms": {"r0": 0.0},
                "commit_ms": {"r0": [10.0, 20.0]},
            },
            oracle,
            family="burst",
        )
        t_timeout = compute_trial_metrics(
            {"status": "timeout", "error": "Exceeded 90s deadline"},
            oracle,
            family="burst",
        )
        self.assertFalse(t_timeout["valid"])
        self.assertEqual(t_timeout["exact_request_fraction"], 0.0)
        summary = summarize_variant([t_ok, t_timeout, t_ok], family="burst")
        self.assertEqual(summary["valid_trials"], 2)
        self.assertFalse(summary["all_trials_valid"])
        self.assertFalse(summary["all_exact"])
        self.assertIsNone(summary["median_primary_ms"])

    def test_guards_at_125_boundary_and_scoring_formula(self) -> None:
        base_burst = {
            "family": "burst",
            "all_trials_valid": True,
            "all_exact": True,
            "median_primary_ms": 100.0,
            "median_p95_ttft_ms": 100.0,
            "median_makespan_ms": 200.0,
        }
        # Exactly at 1.25x makespan guard, parity primary -> 10 points
        opt_pass = {
            "family": "burst",
            "all_trials_valid": True,
            "all_exact": True,
            "median_primary_ms": 100.0,
            "median_p95_ttft_ms": 100.0,
            "median_makespan_ms": 250.0,
        }
        res_pass = compare_against_baseline(base_burst, opt_pass, family="burst")
        self.assertTrue(res_pass["eligible"])
        self.assertAlmostEqual(res_pass["normalized_latency_points"], 10.0)

        # 2x primary improvement -> capped at 20 points
        opt_fast = dict(opt_pass, median_primary_ms=40.0)
        res_fast = compare_against_baseline(base_burst, opt_fast, family="burst")
        self.assertAlmostEqual(res_fast["normalized_latency_points"], 20.0)

        # Exceeds 1.25x makespan guard -> 0 points
        opt_fail_makespan = dict(opt_fast, median_makespan_ms=250.1)
        res_fail = compare_against_baseline(base_burst, opt_fail_makespan, family="burst")
        self.assertFalse(res_fail["eligible"])
        self.assertEqual(res_fail["normalized_latency_points"], 0.0)

        # Pressure requires BOTH makespan and p95 TTFT guards <= 1.25x
        base_pressure = dict(base_burst, family="pressure")
        opt_pressure_bad_ttft = {
            "family": "pressure",
            "all_trials_valid": True,
            "all_exact": True,
            "median_primary_ms": 50.0,
            "median_p95_ttft_ms": 126.0,
            "median_makespan_ms": 200.0,
        }
        res_p_fail = compare_against_baseline(
            base_pressure, opt_pressure_bad_ttft, family="pressure"
        )
        self.assertTrue(res_p_fail["makespan_guard_passed"])
        self.assertFalse(res_p_fail["ttft_guard_passed"])
        self.assertFalse(res_p_fail["eligible"])
        self.assertEqual(res_p_fail["normalized_latency_points"], 0.0)

    def test_validation_rejects_bad_timestamps(self) -> None:
        oracle = {"r0": [1, 2]}
        with self.assertRaises(ValueError):
            compute_trial_metrics(
                {
                    "peak_allocated_mib": 100.0,
                    "token_ids": {"r0": [1, 2]},
                    "scheduled_arrival_ms": {"r0": 10.0},
                    "commit_ms": {"r0": [9.0, 20.0]},  # before scheduled arrival
                },
                oracle,
                family="burst",
            )
        with self.assertRaises(ValueError):
            compute_trial_metrics(
                {
                    "peak_allocated_mib": 100.0,
                    "token_ids": {"r0": [1, 2]},
                    "scheduled_arrival_ms": {"r0": 0.0},
                    "commit_ms": {"r0": [20.0, 15.0]},  # decreasing timestamp
                },
                oracle,
                family="burst",
            )


if __name__ == "__main__":
    unittest.main()
