"""Run reproducible public practice evaluations across variants and workloads."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import torch

from benchmark.metrics import (
    compare_against_baseline,
    compute_trial_metrics,
    summarize_variant,
)
from benchmark.oracle import greedy_oracle
from benchmark.replay import DEFAULT_DEADLINE_S, run_measured_replay
from engine.fifo import FifoEngine
from scripts.check_environment import TARGET_REVISION

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-1.5B"
DEFAULT_VARIANTS = ("baseline", "optimized", "ablation")
DEFAULT_WORKLOADS = ("burst", "pressure")


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_metadata(root: Path) -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty_out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return {"git_commit": sha, "git_dirty": bool(dirty_out)}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def collect_environment_metadata(
    target: Any,
    device: str,
    *,
    root: Path = ROOT,
    attention: str = "sdpa",
) -> dict[str, Any]:
    """Collect hardware, pinned package, model, and source metadata."""
    gpu_name: str | None = None
    cuda_version: str | None = getattr(torch.version, "cuda", None)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)

    dtype_val = getattr(target, "dtype", None)
    info: dict[str, Any] = {
        "gpu": gpu_name or f"cpu ({platform.machine()})",
        "torch": torch.__version__,
        "torchvision": _package_version("torchvision"),
        "transformers": _package_version("transformers"),
        "cuda": cuda_version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "model": MODEL_ID,
        "target_revision": TARGET_REVISION,
        "dtype": str(dtype_val) if dtype_val is not None else None,
        "attention": attention,
    }
    info.update(_git_metadata(root))
    return info


def _resolve_eos_id(target: Any, tokenizer: Any | None = None) -> int:
    config = getattr(target, "config", None)
    raw = getattr(config, "eos_token_id", None) if config is not None else None
    if raw is None and tokenizer is not None:
        raw = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw, (list, tuple)):
        if not raw:
            raise ValueError("Target eos_token_id list is empty.")
        raw = raw[0]
    if type(raw) is not int:
        raise ValueError(f"Could not resolve integer eos_id from target: {raw!r}")
    return raw


def _build_engine_factory(
    context: Any,
    variant: str,
    make_engine_fn: Callable[[Any, str], Any] | None = None,
) -> Callable[[], Any]:
    if variant == "baseline":
        return lambda: FifoEngine(context)
    if variant in ("optimized", "ablation"):
        if make_engine_fn is None:
            from submission import make_engine as submission_make_engine

            make_engine_fn = submission_make_engine
        return lambda fn=make_engine_fn, v=variant: fn(context, v)
    raise ValueError(f"Unsupported variant: {variant!r}")

def run_practice_suite(
    inputs_data: Mapping[str, Sequence[Mapping[str, Any]]],
    context: Any,
    *,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    workloads: Sequence[str] = DEFAULT_WORKLOADS,
    trials: int = 3,
    deadline_s: float = DEFAULT_DEADLINE_S,
    environment: Mapping[str, Any] | None = None,
    make_engine_fn: Callable[[Any, str], Any] | None = None,
    clock_ns: Callable[[], int] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    use_watchdog: bool = True,
) -> dict[str, Any]:
    """Run oracle verification, rotated trials, and metric summaries across workloads."""
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}.")
    variant_list = list(dict.fromkeys(variants))
    workload_list = list(dict.fromkeys(workloads))
    if not variant_list:
        raise ValueError("At least one variant must be selected.")
    if not workload_list:
        raise ValueError("At least one workload must be selected.")

    for variant in variant_list:
        if variant not in DEFAULT_VARIANTS:
            raise ValueError(f"Unsupported variant: {variant!r}")
    for family in workload_list:
        if family not in DEFAULT_WORKLOADS:
            raise ValueError(f"Unsupported workload: {family!r}")
        if family not in inputs_data or not inputs_data[family]:
            raise ValueError(f"Missing or empty workload {family!r} in inputs.")

    # Compute independent oracle outputs once outside all timed trials.
    oracle_tokens: dict[str, dict[str, list[int]]] = {}
    steady_ids_by_family: dict[str, list[str]] = {}
    for family in workload_list:
        family_oracle: dict[str, list[int]] = {}
        steady_ids: list[str] = []
        for req in inputs_data[family]:
            rid = req["request_id"]
            if req.get("steady"):
                steady_ids.append(rid)
            family_oracle[rid] = greedy_oracle(
                context.target,
                context.device,
                list(req["prompt_ids"]),
                int(req["output_tokens"]),
            )
        oracle_tokens[family] = family_oracle
        steady_ids_by_family[family] = steady_ids

    if str(context.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    workloads_out: dict[str, dict[str, dict[str, Any]]] = {}
    summaries_out: dict[str, dict[str, Any]] = {}
    comparisons_out: dict[str, dict[str, Any]] = {}
    run_order: dict[str, list[list[str]]] = {}

    for family in workload_list:
        family_requests = inputs_data[family]
        family_oracle = oracle_tokens[family]
        steady_ids = steady_ids_by_family[family] if family == "pressure" else None

        trials_by_variant: dict[str, list[dict[str, Any]]] = {v: [] for v in variant_list}
        metrics_by_variant: dict[str, list[dict[str, Any]]] = {v: [] for v in variant_list}
        family_order: list[list[str]] = []

        for round_idx in range(trials):
            shift = round_idx % len(variant_list)
            order = variant_list[shift:] + variant_list[:shift]
            family_order.append(order)

            for variant in order:
                factory = _build_engine_factory(
                    context, variant, make_engine_fn=make_engine_fn
                )
                trial = run_measured_replay(
                    factory,
                    family_requests,
                    family=family,
                    device=context.device,
                    deadline_s=deadline_s,
                    clock_ns=clock_ns,
                    sleep_fn=sleep_fn,
                    use_watchdog=use_watchdog,
                )
                try:
                    trial_metrics = compute_trial_metrics(
                        trial,
                        family_oracle,
                        family=family,
                        steady_ids=steady_ids,
                    )
                except ValueError as exc:
                    trial = {
                        "status": "error",
                        "error": f"MetricValidationError: {exc}",
                        "peak_allocated_mib": trial.get("peak_allocated_mib"),
                    }
                    trial_metrics = compute_trial_metrics(
                        trial,
                        family_oracle,
                        family=family,
                        steady_ids=steady_ids,
                    )
                trials_by_variant[variant].append(trial)
                metrics_by_variant[variant].append(trial_metrics)

        run_order[family] = family_order
        workloads_out[family] = {
            variant: {"trials": trials_by_variant[variant]} for variant in variant_list
        }
        summaries_out[family] = {
            variant: summarize_variant(metrics_by_variant[variant], family=family)
            for variant in variant_list
        }
        if "baseline" in variant_list:
            comparisons_out[family] = {
                variant: compare_against_baseline(
                    summaries_out[family]["baseline"],
                    summaries_out[family][variant],
                    family=family,
                )
                for variant in variant_list
                if variant != "baseline"
            }

    env_record = (
        dict(environment)
        if environment is not None
        else collect_environment_metadata(context.target, context.device)
    )
    env_record.update(
        {
            "trials_per_variant": trials,
            "variants": variant_list,
            "workloads": workload_list,
            "deadline_s": float(deadline_s),
            "run_order": run_order,
        }
    )

    result: dict[str, Any] = {
        "environment": env_record,
        "workloads": workloads_out,
        "summaries": summaries_out,
        "oracle_token_ids": oracle_tokens,
    }
    if comparisons_out:
        result["comparisons"] = comparisons_out
    return result


def _fmt_ms(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "n/a"


def _format_summary_lines(report: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    summaries = report.get("summaries", {})
    comparisons = report.get("comparisons", {})
    for family, family_summaries in summaries.items():
        lines.append(f"[{family}]")
        for variant, s in family_summaries.items():
            comp = comparisons.get(family, {}).get(variant)
            comp_str = ""
            if comp is not None:
                comp_str = (
                    f" | guards={'PASS' if comp['guards_passed'] else 'FAIL'}"
                    f" | pts={comp['normalized_latency_points']}"
                )
            lines.append(
                f"  {variant:10s} exact={s['min_exact_fraction']:.3f} "
                f"primary_ms={_fmt_ms(s.get('median_primary_ms'))} "
                f"p95_ttft_ms={_fmt_ms(s.get('median_p95_ttft_ms'))} "
                f"makespan_ms={_fmt_ms(s.get('median_makespan_ms'))} "
                f"peak_mib={_fmt_ms(s.get('median_peak_allocated_mib'))}{comp_str}"
            )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results/practice.json"))
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=DEFAULT_VARIANTS,
        default=list(DEFAULT_VARIANTS),
    )
    parser.add_argument(
        "--workloads",
        nargs="+",
        choices=DEFAULT_WORKLOADS,
        default=list(DEFAULT_WORKLOADS),
    )
    parser.add_argument("--deadline-s", type=float, default=DEFAULT_DEADLINE_S)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-active", type=int, default=8)
    parser.add_argument("--skip-env-check", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_env_check:
        if not args.device.startswith("cuda"):
            raise ValueError(
                "Official practice verification requires --device cuda (or pass --skip-env-check)."
            )
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/check_environment.py"), "--gpu"],
            check=True,
        )

    inputs_data = json.loads(args.inputs.read_text(encoding="utf-8"))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=TARGET_REVISION)
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    target = (
        AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=TARGET_REVISION,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .to(args.device)
        .eval()
    )
    eos_id = _resolve_eos_id(target, tokenizer)
    context = SimpleNamespace(
        target=target,
        device=args.device,
        eos_id=eos_id,
        max_active=args.max_active,
    )
    env_info = collect_environment_metadata(target, args.device)

    report = run_practice_suite(
        inputs_data,
        context,
        variants=args.variants,
        workloads=args.workloads,
        trials=args.trials,
        deadline_s=args.deadline_s,
        environment=env_info,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    for line in _format_summary_lines(report):
        print(line)
    print(f"Saved practice results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())