"""Build local live-check practice inputs from the tokenized public workloads."""

import argparse
from pathlib import Path

from benchmark.practice import load_json, validate_workload, write_json


def build_rehearsal(public_inputs):
    burst = []
    for request, length, arrival in zip(
        public_inputs["burst"][:4], (32, 64, 96, 128), (0, 0, 20, 20), strict=True
    ):
        burst.append({
            **request,
            "prompt_ids": request["prompt_ids"][:length],
            "arrival_ms": arrival,
            "output_tokens": 8,
        })

    steady = [
        {**request, "output_tokens": budget}
        for request, budget in zip(
            public_inputs["pressure"][:4], (12, 14, 16, 18), strict=True
        )
    ]
    delayed = [
        {**request, "arrival_ms": offset, "output_tokens": 8}
        for request, offset in zip(public_inputs["pressure"][4:6], (0, 40), strict=True)
    ]
    pressure = steady + delayed
    validate_workload("burst", burst)
    validate_workload("pressure", pressure)
    return {"burst": burst, "pressure": pressure}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--out", type=Path, default=Path("results/rehearsal-inputs.json"))
    args = parser.parse_args()
    if args.out.resolve() == args.inputs.resolve():
        parser.error("Rehearsal output must use a separate path from the public inputs.")
    write_json(args.out, build_rehearsal(load_json(args.inputs)))


if __name__ == "__main__":
    main()
