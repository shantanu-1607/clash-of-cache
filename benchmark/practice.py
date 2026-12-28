"""Run reproducible public practice evaluations across variants and workloads."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import importlib.metadata
import json
import math
import multiprocessing
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

import torch

from benchmark.metrics import (
    compare_against_baseline,
    compute_trial_metrics,
    summarize_variant,
)
from benchmark.oracle import greedy_oracle
from benchmark.replay import (
    DEFAULT_DEADLINE_S,
    TimingBoundary,
    _prepare_requests,
    run_measured_replay,
)
from engine.fifo import FifoEngine
from scripts.check_environment import TARGET_REVISION
from scripts.package_project import source_revision

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-1.5B"
DEFAULT_VARIANTS = ("baseline", "optimized", "ablation")
DEFAULT_WORKLOADS = ("burst", "pressure")


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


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
    info.update(source_revision(root))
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

def validate_workload(family: str, requests: Sequence[Mapping[str, Any]]) -> list[str]:
    """Validate benchmark fixture bounds before calling the oracle."""
    if family not in DEFAULT_WORKLOADS:
        raise ValueError(f"Unsupported workload: {family!r}")
    minimum = 5 if family == "pressure" else 1
    if not isinstance(requests, list) or not minimum <= len(requests) <= 24:
        raise ValueError(f"{family} requires {minimum} to 24 requests.")
    for request in requests:
        if not isinstance(request, Mapping):
            raise ValueError("Each request must be an object.")
        if type(request.get("steady", False)) is not bool:
            raise ValueError("The steady flag must be a boolean.")
        if not isinstance(request.get("prompt_ids"), list):
            raise ValueError("prompt_ids must be a list.")
    initial, held = _prepare_requests(requests, family)
    for req in initial + held:
        if len(req.prompt_ids) > 768 or req.output_tokens > 64 or req.arrival_ms > 5000:
            raise ValueError(f"Request {req.request_id!r} exceeds a workload bound.")
    if family == "burst":
        if any(req.steady for req in initial):
            raise ValueError("Burst requests cannot be labeled steady.")
        return []
    if len(initial) != 4 or any(req.arrival_ms != 0 or req.output_tokens < 12 for req in initial):
        raise ValueError("Pressure requires four steady streams at zero with at least 12 outputs.")
    if not any(req.arrival_ms == 0 for req in held):
        raise ValueError("Pressure requires an offset-zero delayed request.")
    return [req.request_id for req in initial]


def expected_outputs(context: Any, requests: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    return {
        req["request_id"]: greedy_oracle(
            context.target, context.device, req["prompt_ids"].copy(), req["output_tokens"]
        )
        for req in requests
    }


def _attempt_metrics(trial, expected, family, steady_ids):
    if trial.get("status", "ok") == "ok" and not trial.get("error"):
        for rid, budget in expected.items():
            if len(trial["token_ids"][rid]) != len(budget):
                raise ValueError(f"Wrong token budget for {rid!r}.")
    return compute_trial_metrics(trial, expected, family=family, steady_ids=steady_ids)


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
    timing_boundary: TimingBoundary | None = None,
    attempt_started: Callable[[dict[str, Any]], None] | None = None,
    attempt_finished: Callable[[dict[str, Any]], None] | None = None,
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

    steady_ids_by_family = {
        family: validate_workload(family, inputs_data[family]) for family in workload_list
    }
    oracle_tokens = {family: expected_outputs(context, inputs_data[family]) for family in workload_list}
    env_record = (
        dict(environment) if environment is not None
        else collect_environment_metadata(context.target, context.device)
    )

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
                if attempt_started is not None:
                    attempt_started({
                        "workload": family, "variant": variant, "round": round_idx + 1,
                        "git_commit": env_record.get("git_commit"),
                        "git_dirty": env_record.get("git_dirty"),
                    })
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
                    timing_boundary=timing_boundary,
                )
                try:
                    trial_metrics = _attempt_metrics(trial, family_oracle, family, steady_ids)
                    json.dumps(trial, allow_nan=False)
                except (ValueError, TypeError, KeyError) as exc:
                    try:
                        json.dumps(trial, allow_nan=False)
                    except (ValueError, TypeError):
                        trial = {}
                    trial.update(
                        status="error", error=f"MetricValidationError: {exc}", peak_allocated_mib=None
                    )
                    trial_metrics = _attempt_metrics(trial, family_oracle, family, steady_ids)
                trial["round"] = round_idx + 1
                if attempt_finished is not None:
                    attempt_finished(trial)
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

    env_record.update(
        {
            "trials_per_variant": trials,
            "variants": variant_list,
            "workloads": workload_list,
            "deadline_s": float(deadline_s),
            "run_order": run_order,
            "variant_settings": {
                variant: {
                    "reduce_intermediate_logits": variant != "baseline",
                    "batch_decoders": False,
                    "graph_prefill": variant != "baseline" and str(context.device).startswith("cuda"),
                    "decode_window": 4 if variant != "baseline" else context.max_active,
                    "shortest_overflow_if_queued": variant != "baseline",
                    "graph_decode": variant == "optimized" and str(context.device).startswith("cuda"),
                }
                for variant in variant_list
            },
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


def load_target_context(device: str, max_active: int = 8) -> Any:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=TARGET_REVISION)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    target = (
        AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=TARGET_REVISION,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    eos_id = _resolve_eos_id(target, tokenizer)
    context = SimpleNamespace(
        target=target,
        device=device,
        eos_id=eos_id,
        max_active=max_active,
    )
    return context



def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}.")
        result[key] = value
    return result


def load_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_unique_object,
    )


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Replace the destination only after the complete strict JSON is on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def _practice_worker(channel, inputs_data, args):
    with channel:
        context = load_target_context(args.device, args.max_active)
        env_info = collect_environment_metadata(context.target, context.device)

        def attempt_started(attempt):
            channel.send(("attempt", attempt))
            # Do not start work until the supervisor persists the intent.
            channel.recv()

        report = run_practice_suite(
            inputs_data, context, variants=args.variants, workloads=args.workloads,
            trials=args.trials, deadline_s=args.deadline_s, environment=env_info,
            attempt_started=attempt_started,
            timing_boundary=lambda phase, timestamp: channel.send((phase, timestamp)),
            attempt_finished=lambda trial: channel.send(("trial", trial)),
        )
        channel.send(("report", report))


def supervise_practice(worker, worker_args, output: Path, deadline_s: float):
    """Keep a durable attempt journal and kill a worker stuck inside a measured loop."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, prefix=f"{output.stem}-", suffix=".progress.json", delete=False
    ) as stream:
        progress_path = Path(stream.name)
    progress = {"status": "running", "attempts": []}
    write_json(progress_path, progress)
    print(f"Recording progress to {progress_path}", flush=True)

    spawn = multiprocessing.get_context("spawn")
    parent, child = spawn.Pipe()
    process = spawn.Process(target=worker, args=(child, *worker_args))
    stop_at_ns = None
    report = None
    try:
        process.start()
        child.close()
        with parent:
            while report is None:
                timeout_s = None
                if stop_at_ns is not None:
                    timeout_s = max(0.0, (stop_at_ns - time.perf_counter_ns()) / 1e9)
                if not parent.poll(timeout_s):
                    raise TimeoutError(f"Measured replay exceeded {deadline_s:g}s hard deadline.")
                kind, payload = parent.recv()
                if kind == "attempt":
                    progress["attempts"].append({**payload, "status": "running"})
                    write_json(progress_path, progress)
                    parent.send(None)
                elif kind == "start":
                    stop_at_ns = payload + round(deadline_s * 1e9)
                elif kind == "end":
                    if stop_at_ns is not None and payload > stop_at_ns:
                        raise TimeoutError(f"Measured replay exceeded {deadline_s:g}s hard deadline.")
                    stop_at_ns = None
                elif kind == "trial":
                    attempt = progress["attempts"][-1]
                    attempt.update(status=payload.get("status", "ok"), trial=payload)
                    write_json(progress_path, progress)
                elif kind == "report":
                    report = payload
                else:
                    raise RuntimeError(f"Unexpected worker message: {kind!r}.")
        process.join(timeout=5)
        if process.exitcode != 0:
            raise RuntimeError(f"Practice worker did not exit successfully ({process.exitcode}).")
        progress["status"] = "complete" if _all_exact(report) else "failed"
        if progress["status"] == "failed":
            progress.update({key: value for key, value in report.items() if key != "workloads"})
        write_json(progress_path, progress)
        return report, progress_path
    except (TimeoutError, EOFError, RuntimeError, KeyboardInterrupt) as exc:
        if isinstance(exc, EOFError):
            process.join(timeout=0.2)
            message = f"Practice worker exited before completing (exit code {process.exitcode})."
        else:
            message = str(exc) or type(exc).__name__
        status = "timeout" if isinstance(exc, TimeoutError) else "error"
        progress.update(status=status, error=message)
        if progress["attempts"] and progress["attempts"][-1]["status"] == "running":
            progress["attempts"][-1].update(status=status, error=message)
        write_json(progress_path, progress)
        raise RuntimeError(f"{message} Progress saved to {progress_path}") from exc
    finally:
        parent.close()
        child.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()


def _all_exact(report: Mapping[str, Any]) -> bool:
    return all(
        summary["all_exact"]
        for variants in report["summaries"].values()
        for summary in variants.values()
    )


def _is_final_output(path: Path) -> bool:
    return path.resolve() == (ROOT / "results/practice.json").resolve()


def _validate_output_options(args) -> None:
    if args.trials < 1 or not math.isfinite(args.deadline_s) or args.deadline_s <= 0:
        raise ValueError("Trials and the finite deadline must be positive.")
    if not _is_final_output(args.out):
        return
    if (
        set(args.variants) != set(DEFAULT_VARIANTS)
        or set(args.workloads) != set(DEFAULT_WORKLOADS)
        or args.trials != 3 or args.skip_env_check or args.max_active != 8
        or args.deadline_s != DEFAULT_DEADLINE_S
    ):
        raise ValueError("Use a separate --out path for exploratory or partial runs.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results/practice.json"))
    variants_group = parser.add_mutually_exclusive_group()
    variants_group.add_argument("--variants", nargs="+", choices=DEFAULT_VARIANTS, default=DEFAULT_VARIANTS)
    variants_group.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--workloads", nargs="+", choices=DEFAULT_WORKLOADS, default=DEFAULT_WORKLOADS)
    parser.add_argument("--deadline-s", type=float, default=DEFAULT_DEADLINE_S)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-active", type=int, default=8)
    parser.add_argument("--skip-env-check", action="store_true")
    args = parser.parse_args(argv)
    if args.baseline_only:
        args.variants = ("baseline",)

    try:
        _validate_output_options(args)
        inputs_data = load_json(args.inputs)
        for family in args.workloads:
            validate_workload(family, inputs_data[family])
        if _is_final_output(args.out):
            revision = source_revision(ROOT)
            if not revision["git_commit"] or revision["git_dirty"] is not False:
                raise ValueError("Final evidence requires a known, clean source revision.")
        if not args.skip_env_check:
            if args.device not in ("cuda", "cuda:0"):
                raise ValueError("Official practice requires the single CUDA device.")
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/check_environment.py"), "--gpu"],
                check=True,
            )
        report, progress_path = supervise_practice(
            _practice_worker, (inputs_data, args), args.out, args.deadline_s
        )
        for line in _format_summary_lines(report):
            print(line)
        if not _all_exact(report):
            print(f"Practice failed exactness or trial validation. See {progress_path}.", file=sys.stderr)
            return 1
        write_json(args.out, report)
        print(f"Saved practice results to {args.out}")
        return 0
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Practice failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
