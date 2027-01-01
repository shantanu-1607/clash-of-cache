from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmark.practice import DEFAULT_VARIANTS, write_json
from benchmark.verify_results import main, verify_results
from scripts.check_environment import TARGET_REVISION
from tests.test_practice import public_sample


def complete_report(inputs):
    workloads = {}
    for family, requests in inputs.items():
        variants = {}
        for variant in DEFAULT_VARIANTS:
            trials = []
            for round_index in range(3):
                scale = 1 + round_index
                trigger = 4 * scale
                trial = {
                    "peak_allocated_mib": 250,
                    "scheduled_arrival_ms": {},
                    "token_ids": {},
                    "commit_ms": {},
                }
                for req in requests:
                    rid = req["request_id"]
                    scheduled = req["arrival_ms"]
                    if family == "pressure" and not req.get("steady", False):
                        scheduled += trigger
                    budget = req["output_tokens"]
                    trial["scheduled_arrival_ms"][rid] = scheduled
                    trial["token_ids"][rid] = list(range(budget))
                    trial["commit_ms"][rid] = [scheduled + scale * (i + 1) for i in range(budget)]
                trials.append(trial)
            variants[variant] = {"trials": trials}
        workloads[family] = variants
    return {
        "environment": {
            "gpu": "Tesla T4", "transformers": "5.15.1",
            "target_revision": TARGET_REVISION, "torch": "2.12.0+cu126",
        },
        "workloads": workloads,
        "summaries": {"ignored": "Verifier recomputes all metrics from raw trials."},
    }


class TestVerifyResults(unittest.TestCase):
    def setUp(self):
        self.inputs = public_sample()
        self.report = complete_report(self.inputs)

    def test_recomputes_all_18_trials(self):
        result = verify_results(self.inputs, self.report)
        self.assertEqual(result["reference"], "first baseline replay")
        self.assertEqual(result["token_count"], 9 * (2 + 4 * 12 + 1))
        self.assertEqual(result["summaries"]["burst"]["baseline"]["trial_primary_ms"], [1, 2, 3])
        self.assertEqual(result["summaries"]["pressure"]["optimized"]["median_p95_worst_gap_ms"], 2)
        self.assertEqual(result["summaries"]["pressure"]["ablation"]["median_peak_allocated_mib"], 250)
        self.assertTrue(result["comparisons"]["pressure"]["optimized"]["eligible"])

    def test_shared_error_across_all_variants_is_detected_by_serial_oracle(self):
        self.report["oracle_token_ids"] = {
            family: deepcopy(variants["baseline"]["trials"][0]["token_ids"])
            for family, variants in self.report["workloads"].items()
        }
        for variant in self.report["workloads"]["burst"].values():
            for trial in variant["trials"]:
                trial["token_ids"]["shared"][0] = 777
        result = verify_results(self.inputs, self.report)
        self.assertEqual(result["reference"], "stored serial oracle")
        for variant in DEFAULT_VARIANTS:
            self.assertFalse(result["summaries"]["burst"][variant]["all_exact"])
            self.assertTrue(result["summaries"]["pressure"][variant]["all_exact"])

    def test_malformed_oracle_cannot_fall_back_to_baseline(self):
        for ids in ([False, 1], [0], [0, -1], None):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "Invalid oracle"):
                self.report["oracle_token_ids"] = {"burst": {"shared": ids}, "pressure": {}}
                verify_results(self.inputs, self.report)

    def test_replay_deadline_includes_waiting_for_release(self):
        trial = self.report["workloads"]["burst"]["optimized"]["trials"][0]
        trial["commit_ms"]["shared"] = [89999, 90001]
        with self.assertRaisesRegex(ValueError, "after replay deadline"):
            verify_results(self.inputs, self.report)

    def test_structural_errors(self):
        for defect in ("missing", "keys", "budget", "nan", "backwards", "failure", "early", "zero_peak", "pin"):
            with self.subTest(defect=defect):
                report = deepcopy(self.report)
                trials = report["workloads"]["pressure"]["optimized"]["trials"]
                trial = trials[0]
                if defect == "missing":
                    trials.pop()
                elif defect == "keys":
                    trial["token_ids"]["unexpected"] = [1]
                elif defect == "budget":
                    trial["token_ids"]["delayed"].append(2)
                    trial["commit_ms"]["delayed"].append(10)
                elif defect == "nan":
                    trial["commit_ms"]["s1"][0] = float("nan")
                elif defect == "backwards":
                    trial["commit_ms"]["s1"][1] = 0
                elif defect == "failure":
                    trial.update(status="timeout", error="Deadline expired")
                elif defect == "early":
                    trial["commit_ms"]["delayed"][0] = 0
                elif defect == "zero_peak":
                    trial["peak_allocated_mib"] = 0
                else:
                    report["environment"]["torch"] = "2.12.0+cpu"
                with self.assertRaises(ValueError):
                    verify_results(self.inputs, report)

    def test_scheduled_is_not_actual_delivery_and_trigger_is_trial_local(self):
        trials = self.report["workloads"]["pressure"]["optimized"]["trials"]
        second = trials[1]
        self.assertEqual(second["scheduled_arrival_ms"]["delayed"], 8)
        wrong_times = [second["commit_ms"]["delayed"][0], trials[0]["scheduled_arrival_ms"]["delayed"]]
        for wrong in wrong_times:
            with self.subTest(wrong=wrong):
                second["scheduled_arrival_ms"]["delayed"] = wrong
                with self.assertRaisesRegex(ValueError, "Wrong scheduled arrival"):
                    verify_results(self.inputs, self.report)

    def test_cli_rejects_inexact_output_but_reports_a_guard_failure(self):
        with TemporaryDirectory() as directory:
            inputs = Path(directory) / "inputs.json"
            results = Path(directory) / "results.json"
            write_json(inputs, self.inputs)
            args = ["--inputs", str(inputs), "--results", str(results)]
            trials = self.report["workloads"]["burst"]["optimized"]["trials"]
            for trial in trials:
                trial["commit_ms"]["shared"] = [40, 41]
            write_json(results, self.report)
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(args), 0)
            self.assertIn("ineligible", output.getvalue())

            trials[1]["token_ids"]["shared"][0] = 999
            write_json(results, self.report)
            error = StringIO()
            with redirect_stdout(StringIO()), redirect_stderr(error):
                self.assertEqual(main(args), 1)
            self.assertIn("Inexact evidence", error.getvalue())

            results.write_text('{"environment":{"peak":NaN}}', encoding="utf-8")
            with redirect_stderr(error):
                self.assertEqual(main(args), 1)
            self.assertIn("Non-finite JSON number", error.getvalue())
