"""Generate reproducible development and reserved traces and check exactness on a T4."""

from __future__ import annotations

import argparse
from itertools import zip_longest
from pathlib import Path
import random
import subprocess
import sys

from benchmark.practice import (
    ROOT, collect_environment_metadata, load_target_context, run_practice_suite,
    validate_workload, write_json,
)

SEEDS = {"dev": 97081, "heldout": 170003}
BOUNDARIES = (1, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257, 767, 768)


def generate_traces(split: str) -> dict:
    seed = SEEDS[split]
    rng = random.Random(seed)
    # Use low ordinary vocabulary IDs, below the special-token range of Qwen.
    shared = [rng.randrange(256, 4096) for _ in range(768)]

    def make_trace(family, name, specs):
        requests = []
        for i, (length, budget, arrival, steady) in enumerate(specs):
            if i % 4 < 2:
                prompt = shared[:length]
            elif i % 4 == 2:
                prompt = shared[:length]
                prompt[-1] += 1
            else:
                prompt = [rng.randrange(256, 4096) for _ in range(length)]
            requests.append({
                "request_id": f"{rng.getrandbits(64):016x}",
                "prompt_ids": prompt,
                "output_tokens": budget,
                "arrival_ms": arrival,
                "steady": steady,
            })
        validate_workload(family, requests)
        return {"family": family, "name": name, "requests": requests}

    lengths = list(BOUNDARIES)
    rng.shuffle(lengths)
    staggered = (0, 0, 0, 0.25, 17, 17, 119.5, 250.125, 900, 1700.75, 5000)
    traces = [make_trace("burst", "one-token", [(1, 1, 0, False)])]
    for size in (8, 9, 24):
        # The simultaneous cases create identical and near-matching prompts.
        # The mixed queue retains every remaining boundary and staggered arrival.
        prompt_lengths = [129, 129, 129, 127, 128, 255, 256, 257, 768]
        if size == 24:
            prompt_lengths = lengths + [129, 129, 129, 32, 63, 31, 767, 768, 64, 1, 257]
        if split == "heldout":
            prompt_lengths = prompt_lengths[3:] + prompt_lengths[:3]
        traces.append(make_trace("burst", f"queue-{size}", [
            (length, (1, 2, 64)[(i + seed) % 3], staggered[i % len(staggered)] if size == 24 else 0, False)
            for i, length in enumerate(prompt_lengths[:size])
        ]))

    steady = [(length, budget, 0, True) for length, budget in zip(lengths[:4], (12, 17, 32, 64))]
    traces.append(make_trace("pressure", "one-delayed", steady + [(768, 1, 0, False)]))
    offsets = (0, 0, 15.125, 81.5, 625, 1234.25, 5000)
    traces.append(make_trace("pressure", "mixed-delayed", steady + [
        (length, (1, 2, 64)[i % 3], offsets[i % len(offsets)], False)
        for i, length in enumerate(lengths + [128, 129, 767, 768, 31, 32, 255])
    ]))
    return {"split": split, "seed": seed, "traces": traces}


def first_difference(expected: dict, actual: dict) -> dict | None:
    for rid in expected.keys() | actual.keys():
        if rid not in expected or rid not in actual:
            return {"request_id": rid, "token_index": 0, "reason": "missing or unexpected request"}
    for rid, want in expected.items():
        for index, (expected_id, actual_id) in enumerate(zip_longest(want, actual[rid])):
            if expected_id != actual_id:
                return {
                    "request_id": rid, "token_index": index,
                    "expected": expected_id, "actual": actual_id,
                }
    return None


def run_stress(fixtures, context, **timing):
    completed = []
    environment = collect_environment_metadata(context.target, context.device)
    for case in fixtures["traces"]:
        family = case["family"]
        report = run_practice_suite(
            {family: case["requests"]}, context, workloads=(family,), trials=1,
            environment=environment, **timing,
        )
        oracle = report["oracle_token_ids"][family]
        first_differences = {
            variant: first_difference(oracle, result["trials"][0].get("token_ids", {}))
            for variant, result in report["workloads"][family].items()
        }
        completed.append({
            "name": case["name"], "report": report, "first_differences": first_differences,
            "exact": all(summary["all_exact"] for summary in report["summaries"][family].values()),
        })
    return {**fixtures, "checks": completed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    fixtures = generate_traces(args.split)
    if args.check_only:
        if args.out:
            write_json(args.out, fixtures)
        print(f"Validated {len(fixtures['traces'])} {args.split} fixtures.")
        return 0
    if args.out is None:
        parser.error("--out is required for measured stress checks")
    subprocess.run([sys.executable, str(ROOT / "scripts/check_environment.py"), "--gpu"], check=True)
    report = run_stress(fixtures, load_target_context("cuda"))
    write_json(args.out, report)
    for case in report["checks"]:
        print(f"{case['name']}: {'exact' if case['exact'] else 'failed'}")
    return 0 if all(case["exact"] for case in report["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
