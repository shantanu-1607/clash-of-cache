"""Check the raw practice evidence on CPU and recompute the reported metrics."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import math
from pathlib import Path
import sys

from benchmark.metrics import compare_against_baseline, compute_trial_metrics, summarize_variant
from benchmark.practice import DEFAULT_VARIANTS, DEFAULT_WORKLOADS, MODEL_ID, load_json, validate_workload
from benchmark.replay import DEFAULT_DEADLINE_S
from scripts.check_environment import TARGET_REVISION


def _require_fields(value, keys, label):
    if not isinstance(value, Mapping) or set(value) != set(keys):
        raise ValueError(f"Unexpected keys for {label}.")
    return value


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and nonnegative.")
    return value


def _check_environment(environment):
    gpu = environment.get("gpu")
    if not isinstance(gpu, str) or not gpu.split() or gpu.split()[-1] != "T4":
        raise ValueError("Evidence must identify an NVIDIA T4.")
    pins = {
        "torch": "2.12.0+cu126",
        "transformers": "5.15.1",
        "target_revision": TARGET_REVISION,
    }
    additional_pins = {
        "torchvision": "0.27.0+cu126", "cuda": "12.6",
        "attention": "sdpa", "dtype": "torch.float16", "model": MODEL_ID,
    }
    pins.update({key: value for key, value in additional_pins.items() if key in environment})
    for key, expected in pins.items():
        if environment.get(key) != expected:
            raise ValueError(f"Unexpected environment pin for {key}. Expected {expected!r}.")


def _check_trial(trial, fixture, family, steady_ids):
    if not isinstance(trial, Mapping) or trial.get("status", "ok") != "ok" or trial.get("error"):
        raise ValueError("Trial failed or has no result.")
    if _number(trial["peak_allocated_mib"], "peak_allocated_mib") == 0:
        raise ValueError("A measured T4 trial must record a positive peak allocation.")
    tokens, schedules, commits = (
        _require_fields(trial[field], fixture, field)
        for field in ("token_ids", "scheduled_arrival_ms", "commit_ms")
    )
    for rid, req in fixture.items():
        ids, times = tokens[rid], commits[rid]
        budget = req["output_tokens"]
        if not isinstance(ids, list) or not isinstance(times, list) or len(ids) != budget or len(times) != budget:
            raise ValueError(f"Wrong token or timestamp count for {rid!r}.")
        if any(type(tok) is not int or tok < 0 for tok in ids):
            raise ValueError(f"Expected nonnegative integer token IDs for {rid!r}.")
        for timestamp in times:
            _number(timestamp, f"commit_ms[{rid!r}]")
            if timestamp > DEFAULT_DEADLINE_S * 1000:
                raise ValueError(f"Commit after replay deadline for {rid!r}.")
        if any(after < before for before, after in zip(times, times[1:])):
            raise ValueError(f"Commit timestamps went backwards for {rid!r}.")

    trigger = min(commits[rid][3] for rid in steady_ids) if steady_ids else None
    for rid, req in fixture.items():
        expected_ms = req["arrival_ms"]
        if family == "pressure":
            expected_ms = 0 if rid in steady_ids else trigger + expected_ms
        scheduled_ms = _number(schedules[rid], f"scheduled_arrival_ms[{rid!r}]")
        if not math.isclose(scheduled_ms, expected_ms, abs_tol=1e-6, rel_tol=0):
            raise ValueError(f"Wrong scheduled arrival for {rid!r}. Expected {expected_ms} ms.")
        if commits[rid][0] < scheduled_ms:
            raise ValueError(f"First commit is before scheduled arrival for {rid!r}.")
    return tokens


def verify_results(inputs, report):
    """Return recomputed summaries and eligibility after checking all 18 trials."""
    if not isinstance(report["environment"], Mapping):
        raise ValueError("Missing environment metadata.")
    _check_environment(report["environment"])
    workloads = _require_fields(report["workloads"], DEFAULT_WORKLOADS, "workloads")
    # The kit's minimal exchange format omits the oracle. Our runner saves it,
    # so check the baseline against it too, even when every variant agrees.
    oracle = None
    if "oracle_token_ids" in report:
        oracle = _require_fields(report["oracle_token_ids"], DEFAULT_WORKLOADS, "oracle_token_ids")
    if not isinstance(inputs, Mapping):
        raise ValueError("Expected a workload fixture object.")
    summaries = {}
    comparisons = {}
    token_count = 0
    for family in DEFAULT_WORKLOADS:
        steady_ids = validate_workload(family, inputs[family])
        fixture = {request["request_id"]: request for request in inputs[family]}
        variants = _require_fields(workloads[family], DEFAULT_VARIANTS, family)
        family_summaries = {}
        reference = None
        if oracle is not None:
            reference = _require_fields(oracle[family], fixture, f"{family} oracle")
            for rid, ids in reference.items():
                if (not isinstance(ids, list) or len(ids) != fixture[rid]["output_tokens"]
                        or any(type(token) is not int or token < 0 for token in ids)):
                    raise ValueError(f"Invalid oracle tokens for {family}/{rid}.")
        for variant in DEFAULT_VARIANTS:
            trials = variants[variant]["trials"]
            if not isinstance(trials, list) or len(trials) != 3:
                raise ValueError(f"{family}/{variant} must have exactly three trials.")
            metrics = []
            for index, trial in enumerate(trials, start=1):
                try:
                    tokens = _check_trial(trial, fixture, family, steady_ids)
                    if reference is None:
                        reference = tokens
                    metrics.append(compute_trial_metrics(trial, reference, family, steady_ids))
                    token_count += sum(len(ids) for ids in tokens.values())
                except (ValueError, KeyError, TypeError, OverflowError) as exc:
                    raise ValueError(f"{family}/{variant} trial {index}: {exc}") from exc
            family_summaries[variant] = summarize_variant(metrics, family)
        summaries[family] = family_summaries
        comparisons[family] = {
            variant: compare_against_baseline(family_summaries["baseline"], family_summaries[variant], family)
            for variant in DEFAULT_VARIANTS if variant != "baseline"
        }
    return {"summaries": summaries, "comparisons": comparisons, "token_count": token_count,
            "reference": "stored serial oracle" if oracle is not None else "first baseline replay"}


def _format_report(verification):
    def value(number):
        return f"{number:.3f}" if number is not None else "n/a"

    for family, variants in verification["summaries"].items():
        for variant, summary in variants.items():
            primary = summary["trial_primary_ms"]
            spread = max(primary) - min(primary)
            yield (
                f"{family}/{variant} exact={summary['trial_exact_fractions']} "
                f"median p95 TTFT={value(summary['median_p95_ttft_ms'])} ms "
                f"median makespan={value(summary['median_makespan_ms'])} ms "
                f"median Pressure p95 gap={value(summary['median_p95_worst_gap_ms'])} ms "
                f"median peak={value(summary['median_peak_allocated_mib'])} MiB "
                f"primary trials (ms)={[round(x, 3) for x in primary]} "
                f"spread={spread:.3f} ms"
            )
            if variant != "baseline":
                comparison = verification["comparisons"][family][variant]
                eligibility = "eligible" if comparison["eligible"] else "ineligible"
                guard_results = "pass" if comparison["guards_passed"] else "fail"
                yield (
                    f"  {eligibility} | timing guards {guard_results} | "
                    f"makespan ratio={value(comparison['makespan_ratio'])} | "
                    f"TTFT ratio={value(comparison['ttft_ratio'])}"
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        verification = verify_results(load_json(args.inputs), load_json(args.results))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        print(f"Invalid evidence: {exc}", file=sys.stderr)
        return 1
    for line in _format_report(verification):
        print(line)
    commits = verification["token_count"]
    print(f"Checked 18 trials with {commits} token IDs and {commits} timestamps "
          f"against the {verification['reference']}.")
    if any(
        not summary["all_exact"]
        for variants in verification["summaries"].values()
        for summary in variants.values()
    ):
        print(f"Inexact evidence: token lists differ from the {verification['reference']}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
