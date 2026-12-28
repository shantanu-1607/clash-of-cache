from copy import deepcopy
import unittest

from benchmark.inspect_trace import inspect_trial
from tests.test_practice import public_sample
from tests.test_verify_results import complete_report


class TestInspectTrace(unittest.TestCase):
    def setUp(self):
        inputs = public_sample()
        self.requests = inputs["pressure"]
        self.trial = complete_report(inputs)["workloads"]["pressure"]["optimized"]["trials"][0]
        self.oracle = deepcopy(self.trial["token_ids"])

    def inspect(self):
        return inspect_trial(self.requests, "pressure", self.trial, self.oracle)

    def test_separates_steady_gap_from_longer_unscored_gap(self):
        self.requests[-1]["output_tokens"] = 2
        self.trial["token_ids"]["delayed"].append(1)
        self.oracle["delayed"].append(1)
        self.trial["commit_ms"]["delayed"].append(105)
        self.trial["commit_ms"]["shared"][-1] = 16
        text = "\n".join(self.inspect())
        self.assertIn("5 exact requests, 50 verified callbacks", text)
        self.assertIn("Pressure trigger  4.000 ms", text)
        self.assertIn("steady p95 gap  shared  tokens 11–12  11.000 to 16.000 ms  gap 5.000 ms", text)
        self.assertIn("other maximum gap  delayed  tokens 1–2  5.000 to 105.000 ms  gap 100.000 ms", text)

    def test_single_token_delayed_request_and_incorrect_oracle(self):
        self.assertNotIn("other maximum", "\n".join(self.inspect()))
        self.oracle["s3"][4] = 9
        with self.assertRaisesRegex(ValueError, "s3 token 5 expected 9, got 4"):
            self.inspect()

    def test_burst_reports_nearest_rank_instead_of_maximum(self):
        requests = [dict(request_id=str(i), output_tokens=1, prompt_ids=[7], arrival_ms=0)
                    for i in range(1, 21)]
        tokens = {r["request_id"]: [9] for r in requests}
        trial = dict(token_ids=tokens, peak_allocated_mib=100,
                     scheduled_arrival_ms={k: 0 for k in tokens},
                     commit_ms={k: [int(k)] for k in tokens})
        lines = inspect_trial(requests, "burst", trial, tokens)
        self.assertIn("p95 TTFT  19  release 0.000 ms  first 19.000 ms  wait 19.000 ms", lines)

