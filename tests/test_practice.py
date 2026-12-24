from pathlib import Path
from tempfile import TemporaryDirectory
import os
import time
import unittest
from unittest.mock import patch

from benchmark.practice import (
    _build_engine_factory, load_json, main, run_practice_suite, supervise_practice,
    validate_workload, write_json,
)
from tests.test_fifo import FakeTarget, make_context
from tests.test_replay import FakeClock
from tests.test_prefill_policy import ProjectionSpy


def public_sample():
    return {
        "burst": [
            {"request_id": "shared", "arrival_ms": 2, "prompt_ids": [4] * 129, "output_tokens": 2},
        ],
        "pressure": [
            {
                "request_id": rid, "arrival_ms": 0, "prompt_ids": [5] * size,
                "output_tokens": 12, "steady": True,
            }
            for rid, size in (("shared", 4), ("s1", 12), ("s2", 7), ("s3", 3))
        ] + [
            {"request_id": "delayed", "arrival_ms": 0, "prompt_ids": [9] * 32, "output_tokens": 1},
        ],
    }


def practice_worker_fixture(channel, mode):
    with channel:
        for attempt in (1, 2):
            channel.send(("attempt", {"round": attempt, "variant": "baseline", "workload": "burst"}))
            channel.recv()
            if attempt == 2:
                if mode == "crash":
                    os._exit(17)
                if mode == "timeout":
                    channel.send(("start", time.perf_counter_ns()))
                    time.sleep(10)
            channel.send(("trial", {"token_ids": {"sample": [1]}}))
        channel.send(("report", {"summaries": {"burst": {"baseline": {"all_exact": True}}}}))


class TestPractice(unittest.TestCase):
    def test_clean_baseline_metrics_and_oracle_family_isolation(self):
        clock = FakeClock()
        report = run_practice_suite(
            public_sample(), make_context(FakeTarget()), variants=("baseline",),
            trials=1, clock_ns=clock, sleep_fn=clock.sleep,
        )
        oracle = report["oracle_token_ids"]
        self.assertNotEqual(oracle["burst"]["shared"], oracle["pressure"]["shared"])
        for family in ("burst", "pressure"):
            self.assertTrue(report["summaries"][family]["baseline"]["all_exact"])
            self.assertEqual(report["workloads"][family]["baseline"]["trials"][0]["token_ids"], oracle[family])

    def test_workload_validation_rejects_bad_labels_and_budgets(self):
        for key, value in (("steady", "true"), ("output_tokens", True), ("output_tokens", 65),
                           ("output_tokens", 11), ("arrival_ms", 0.1)):
            with self.subTest(key=key, value=value):
                requests = public_sample()["pressure"]
                requests[0][key] = value
                with self.assertRaises(ValueError):
                    validate_workload("pressure", requests)

        requests = public_sample()["pressure"]
        requests[-1]["arrival_ms"] = 1
        with self.assertRaisesRegex(ValueError, "offset-zero"):
            validate_workload("pressure", requests)

    def test_bad_baseline_invalidates_comparison_and_keeps_trial(self):
        context = make_context(FakeTarget())
        requests = public_sample()
        bad_baseline = {
            "peak_allocated_mib": 0,
            "token_ids": {"shared": [1]},
            "commit_ms": {"shared": [2]},
            "scheduled_arrival_ms": {"shared": 2},
        }
        good_candidate = {
            **bad_baseline,
            "token_ids": {"shared": [2, 3]},
            "commit_ms": {"shared": [2, 3]},
        }
        with patch("benchmark.practice.run_measured_replay", side_effect=(bad_baseline, good_candidate)):
            report = run_practice_suite(
                requests, context, workloads=("burst",), trials=1,
                variants=("baseline", "optimized"),
            )
        self.assertFalse(report["comparisons"]["burst"]["optimized"]["baseline_valid"])
        baseline = report["workloads"]["burst"]["baseline"]["trials"][0]
        self.assertEqual(baseline["status"], "error")
        self.assertIn("Wrong token budget", baseline["error"])

    def test_partial_run_cannot_replace_final_output(self):
        with TemporaryDirectory() as directory, patch("benchmark.practice.ROOT", Path(directory)):
            destination = Path(directory) / "results/practice.json"
            destination.parent.mkdir()
            destination.write_text("previous evidence", encoding="utf-8")
            self.assertEqual(main(["--trials", "1", "--baseline-only", "--out", str(destination)]), 1)
            self.assertEqual(destination.read_text(encoding="utf-8"), "previous evidence")

    def test_full_matrix_rotates_and_warms_up_every_attempt(self):
        clock = FakeClock()
        runs = []

        def tracked_factory(context, variant, make_engine_fn):
            factory = _build_engine_factory(context, variant, make_engine_fn)

            def build():
                inner = factory()
                calls = []
                runs.append((variant, calls))

                class Engine:
                    prefill_counts = inner.prefill_counts

                    def step(self, arrivals, emit):
                        calls.extend(req["request_id"] for req in arrivals)
                        clock.advance_ms(0.1)
                        inner.step(arrivals, emit)

                return Engine()

            return build

        with patch("benchmark.practice._build_engine_factory", side_effect=tracked_factory):
            report = run_practice_suite(
                public_sample(), make_context(ProjectionSpy()), clock_ns=clock, sleep_fn=clock.sleep,
            )
        expected_order = [
            ["baseline", "optimized", "ablation"],
            ["optimized", "ablation", "baseline"],
            ["ablation", "baseline", "optimized"],
        ]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "synthetic.json"
            write_json(output, report)
            self.assertEqual(load_json(output), report)
        self.assertEqual(len(runs), 36)
        expected_variants = [variant for row in expected_order * 2 for variant in row]
        self.assertEqual([variant for variant, _ in runs[1::2]], expected_variants)
        for (warm_variant, warmed), (trial_variant, measured) in zip(runs[::2], runs[1::2]):
            self.assertEqual(warm_variant, trial_variant)
            self.assertEqual(warmed, ["warmup-0", "warmup-1"])
            self.assertIn("shared", measured)
            self.assertNotIn("warmup-0", measured)
        for family, variants in report["workloads"].items():
            self.assertEqual(report["environment"]["run_order"][family], expected_order)
            for variant, data in variants.items():
                self.assertEqual([trial["round"] for trial in data["trials"]], [1, 2, 3])
                for trial in data["trials"]:
                    for field in ("token_ids", "scheduled_arrival_ms", "commit_ms"):
                        self.assertEqual(set(trial[field]), set(report["oracle_token_ids"][family]))
                    if family == "burst":
                        self.assertEqual(trial["prefill_counts"]["projected_prompt_positions"],
                                         2 if variant == "optimized" else 129)
                if variant != "baseline":
                    self.assertTrue(report["comparisons"][family][variant]["guards_passed"])

    def test_rejects_nonfinite_time_and_wrong_timestamp_count(self):
        base = {
            "peak_allocated_mib": 0, "token_ids": {"shared": [1, 2]},
            "scheduled_arrival_ms": {"shared": 2},
        }
        for timestamps in ([2, float("nan")], [2]):
            with self.subTest(timestamps=timestamps), patch(
                "benchmark.practice.run_measured_replay",
                return_value={**base, "commit_ms": {"shared": timestamps}},
            ):
                report = run_practice_suite(
                    public_sample(), make_context(FakeTarget()), workloads=("burst",),
                    variants=("baseline",), trials=1,
                )
                self.assertFalse(report["summaries"]["burst"]["baseline"]["all_trials_valid"])

    def test_spawn_worker_preserves_progress_on_exit_and_timeout(self):
        for mode in ("clean", "timeout", "crash"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                output = Path(directory) / "example.json"
                if mode == "clean":
                    report, progress_path = supervise_practice(practice_worker_fixture, (mode,), output, 0.1)
                    self.assertTrue(report["summaries"]["burst"]["baseline"]["all_exact"])
                else:
                    error = "hard deadline" if mode == "timeout" else "exit code 17"
                    with self.assertRaisesRegex(RuntimeError, error):
                        supervise_practice(practice_worker_fixture, (mode,), output, 0.1)
                    progress_path, = output.parent.glob("*.progress.json")
                progress = load_json(progress_path)
                statuses = {"clean": "complete", "timeout": "timeout", "crash": "error"}
                self.assertEqual(progress["status"], statuses[mode])
                first, second = progress["attempts"]
                self.assertEqual(first["trial"]["token_ids"], {"sample": [1]})
                self.assertEqual(first["status"], "ok")
                self.assertEqual(second["status"], "ok" if mode == "clean" else statuses[mode])
                self.assertFalse(output.exists())
