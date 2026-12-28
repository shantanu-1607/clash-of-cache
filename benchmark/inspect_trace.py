"""Check raw callbacks against the serial oracle and locate latency in a replay."""

import argparse
from pathlib import Path
import sys

from benchmark.metrics import compute_trial_metrics
from benchmark.practice import DEFAULT_VARIANTS, DEFAULT_WORKLOADS, load_json, validate_workload
from benchmark.verify_results import _check_environment, _check_trial


def inspect_trial(requests, family, trial, oracle):
    steady = validate_workload(family, requests)
    fixture = {r["request_id"]: r for r in requests}
    actual = _check_trial(trial, fixture, family, steady)
    if set(oracle) != set(fixture):
        raise ValueError("Oracle request IDs differ from the fixture.")
    for rid, tokens in actual.items():
        expected = oracle[rid]
        if not isinstance(expected, list) or len(expected) != len(tokens):
            raise ValueError(f"{rid} has an incorrect oracle length.")
        for position, (got, want) in enumerate(zip(tokens, expected), 1):
            if type(want) is not int or got != want:
                raise ValueError(f"{rid} token {position} expected {want!r}, got {got}.")

    metrics = compute_trial_metrics(trial, oracle, family, steady)
    times = trial["commit_ms"]
    lines = [f"{len(actual)} exact requests, {sum(map(len, actual.values()))} verified callbacks"]
    ttft = metrics["p95_ttft_ms"]
    rid = next(k for k, value in metrics["ttft_by_id"].items() if value == ttft)
    arrival = trial["scheduled_arrival_ms"][rid]
    lines.append(f"p95 TTFT  {rid}  release {arrival:.3f} ms  first {times[rid][0]:.3f} ms  "
                 f"wait {ttft:.3f} ms")
    if steady:
        trigger = min(times[k][3] for k in steady)
        lines.append(f"Pressure trigger  {trigger:.3f} ms")
        # With four steady streams the nearest-rank p95 is their maximum.
        for label, ids in (("steady p95", steady), ("other maximum", set(times) - set(steady))):
            gap = max(((b - a, k, i, a, b) for k in ids
                       for i, (a, b) in enumerate(zip(times[k], times[k][1:]), 1)), default=None)
            if gap is not None:
                duration, key, index, start, end = gap
                lines.append(f"{label} gap  {key}  tokens {index}–{index+1}  "
                             f"{start:.3f} to {end:.3f} ms  gap {duration:.3f} ms")
    if "prefill_counts" in trial:
        lines.append(f"Recorded prefill counters  {trial['prefill_counts']}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--results", type=Path, default=Path("results/practice.json"))
    parser.add_argument("--variant", choices=DEFAULT_VARIANTS, default="optimized")
    args = parser.parse_args(argv)
    try:
        inputs, report = load_json(args.inputs), load_json(args.results)
        _check_environment(report["environment"])
        for family in DEFAULT_WORKLOADS:
            trials = report["workloads"][family][args.variant]["trials"]
            if not trials:
                raise ValueError(f"No {family} trials.")
            for i, trial in enumerate(trials, 1):
                print(f"{family} / {args.variant} / trial {i}")
                for line in inspect_trial(inputs[family], family, trial, report["oracle_token_ids"][family]):
                    print(" ", line)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"Invalid trace: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
