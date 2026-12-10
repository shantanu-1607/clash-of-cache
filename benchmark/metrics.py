"""Metrics, trial aggregation, and guard checks for Drafts on Two Clocks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
import statistics
from typing import Any, Literal

Family = Literal["burst", "pressure"]
DEFAULT_GUARD_LIMIT = 1.25
MIN_LATENCY_DENOM_MS = 0.001


def _validate_family(family: str) -> Family:
    if family not in ("burst", "pressure"):
        raise ValueError(f"Unsupported workload family: {family!r}")
    return family  # type: ignore[return-value]


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


def nearest_rank_p95(values: Sequence[float]) -> float:
    """Return the nearest-rank 95th percentile at 1-based index ceil(0.95 * n)."""
    if not values:
        raise ValueError("nearest_rank_p95 requires at least one value.")
    cleaned = [_as_finite_float(v, "percentile value") for v in values]
    cleaned.sort()
    index = math.ceil(0.95 * len(cleaned)) - 1
    return cleaned[index]


def _failed_trial_metrics(
    trial: Mapping[str, Any],
    family: Family,
    total_requests: int,
    status: str,
    error: str | None,
) -> dict[str, Any]:
    peak_raw = trial.get("peak_allocated_mib")
    peak_mib: float | None = None
    if peak_raw is not None:
        try:
            peak_val = _as_finite_float(peak_raw, "peak_allocated_mib")
            if peak_val >= 0.0:
                peak_mib = peak_val
        except ValueError:
            peak_mib = None

    return {
        "family": family,
        "status": status,
        "error": error,
        "valid": False,
        "total_requests": total_requests,
        "exact_requests": 0,
        "exact_request_fraction": 0.0,
        "all_exact": False,
        "peak_allocated_mib": peak_mib,
        "p95_ttft_ms": None,
        "p95_worst_gap_ms": None,
        "primary_ms": None,
        "makespan_ms": None,
        "ttft_by_id": {},
        "worst_gap_by_id": {},
    }


def compute_trial_metrics(
    trial: Mapping[str, Any],
    oracle_tokens: Mapping[str, Sequence[int]],
    family: str,
    steady_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Validate one replay trial and compute exactness, TTFT, gaps, and makespan."""
    checked_family = _validate_family(family)
    if not oracle_tokens:
        raise ValueError("oracle_tokens must not be empty.")

    steady_list = list(dict.fromkeys(steady_ids or ()))
    steady_set = set(steady_list)
    if checked_family == "pressure":
        if not steady_list:
            raise ValueError("Pressure trials require non-empty steady_ids.")
        missing_steady = [rid for rid in steady_list if rid not in oracle_tokens]
        if missing_steady:
            raise ValueError(f"steady_ids missing from oracle_tokens: {missing_steady}")
        short_steady = [rid for rid in steady_list if len(oracle_tokens[rid]) < 2]
        if short_steady:
            raise ValueError(
                f"Steady streams must expect at least 2 tokens for gap calculation: {short_steady}"
            )

    status = str(trial.get("status", "ok"))
    error = trial.get("error")
    if status != "ok" or error:
        return _failed_trial_metrics(
            trial=trial,
            family=checked_family,
            total_requests=len(oracle_tokens),
            status=status if status != "ok" else "error",
            error=str(error) if error else None,
        )

    peak_mib = _as_finite_float(trial["peak_allocated_mib"], "peak_allocated_mib")
    if peak_mib < 0.0:
        raise ValueError(f"peak_allocated_mib must be non-negative, got {peak_mib}.")

    token_ids = trial["token_ids"]
    scheduled_arrival_ms = trial["scheduled_arrival_ms"]
    commit_ms = trial["commit_ms"]

    expected_keys = set(oracle_tokens.keys())
    for field_name, mapping in (
        ("token_ids", token_ids),
        ("scheduled_arrival_ms", scheduled_arrival_ms),
        ("commit_ms", commit_ms),
    ):
        if set(mapping.keys()) != expected_keys:
            raise ValueError(
                f"{field_name} keys do not match oracle_tokens keys."
            )

    ttft_by_id: dict[str, float] = {}
    worst_gap_by_id: dict[str, float] = {}
    exact_requests = 0
    earliest_arrival_ms: float | None = None
    latest_commit_ms: float | None = None

    for rid, expected in oracle_tokens.items():
        actual_tokens = list(token_ids[rid])
        commits_raw = commit_ms[rid]
        arrival = _as_finite_float(
            scheduled_arrival_ms[rid],
            f"scheduled_arrival_ms[{rid}]",
        )
        if arrival < 0.0:
            raise ValueError(f"scheduled_arrival_ms[{rid}] must be >= 0, got {arrival}.")

        for tok in actual_tokens:
            if isinstance(tok, bool) or not isinstance(tok, int):
                raise ValueError(f"token_ids[{rid}] must contain ints, got {type(tok).__name__}.")

        if len(actual_tokens) != len(commits_raw):
            raise ValueError(
                f"Length mismatch for {rid}: {len(actual_tokens)} tokens vs {len(commits_raw)} timestamps."
            )
        if not commits_raw:
            raise ValueError(f"Request {rid} has no commit timestamps.")

        commits = [_as_finite_float(ts, f"commit_ms[{rid}]") for ts in commits_raw]
        for idx in range(len(commits) - 1):
            if commits[idx + 1] < commits[idx]:
                raise ValueError(
                    f"commit_ms[{rid}] must be non-decreasing: {commits[idx]} -> {commits[idx + 1]}."
                )

        if commits[0] < arrival:
            raise ValueError(
                f"Request {rid} committed at {commits[0]} ms before scheduled arrival {arrival} ms."
            )

        ttft_by_id[rid] = commits[0] - arrival

        if earliest_arrival_ms is None or arrival < earliest_arrival_ms:
            earliest_arrival_ms = arrival
        if latest_commit_ms is None or commits[-1] > latest_commit_ms:
            latest_commit_ms = commits[-1]

        if rid in steady_set:
            if len(commits) < 2:
                raise ValueError(
                    f"Steady stream {rid} produced {len(commits)} tokens; need >= 2 for gaps."
                )
            gaps = [commits[idx + 1] - commits[idx] for idx in range(len(commits) - 1)]
            worst_gap_by_id[rid] = max(gaps)

        if actual_tokens == list(expected):
            exact_requests += 1

    assert earliest_arrival_ms is not None and latest_commit_ms is not None
    total_requests = len(oracle_tokens)
    exact_fraction = exact_requests / total_requests
    all_exact = exact_requests == total_requests
    p95_ttft_ms = nearest_rank_p95(list(ttft_by_id.values()))
    makespan_ms = latest_commit_ms - earliest_arrival_ms

    if checked_family == "burst":
        p95_worst_gap_ms: float | None = None
        primary_ms = p95_ttft_ms
    else:
        p95_worst_gap_ms = nearest_rank_p95([worst_gap_by_id[rid] for rid in steady_list])
        primary_ms = p95_worst_gap_ms

    return {
        "family": checked_family,
        "status": "ok",
        "error": None,
        "valid": True,
        "total_requests": total_requests,
        "exact_requests": exact_requests,
        "exact_request_fraction": exact_fraction,
        "all_exact": all_exact,
        "peak_allocated_mib": peak_mib,
        "p95_ttft_ms": p95_ttft_ms,
        "p95_worst_gap_ms": p95_worst_gap_ms,
        "primary_ms": primary_ms,
        "makespan_ms": makespan_ms,
        "ttft_by_id": ttft_by_id,
        "worst_gap_by_id": worst_gap_by_id,
    }


def summarize_variant(
    trial_metrics_list: Sequence[Mapping[str, Any]],
    family: str,
) -> dict[str, Any]:
    """Aggregate per-trial metrics into medians and worst-run exactness."""
    checked_family = _validate_family(family)
    if not trial_metrics_list:
        raise ValueError("summarize_variant requires at least one trial.")

    for idx, item in enumerate(trial_metrics_list):
        if item.get("family") != checked_family:
            raise ValueError(
                f"Trial {idx} has family {item.get('family')!r}, expected {checked_family!r}."
            )

    trial_count = len(trial_metrics_list)
    valid_trials = [t for t in trial_metrics_list if t.get("valid", False)]
    exact_fractions = [float(t["exact_request_fraction"]) for t in trial_metrics_list]
    min_exact_fraction = min(exact_fractions)
    all_exact = len(valid_trials) == trial_count and all(
        bool(t["all_exact"]) for t in trial_metrics_list
    )

    available_peaks = [
        float(t["peak_allocated_mib"])
        for t in trial_metrics_list
        if t.get("peak_allocated_mib") is not None
    ]
    median_peak_mib = (
        float(statistics.median(available_peaks))
        if len(available_peaks) == trial_count
        else None
    )

    if len(valid_trials) == trial_count:
        median_primary = float(
            statistics.median(float(t["primary_ms"]) for t in valid_trials)
        )
        median_p95_ttft = float(
            statistics.median(float(t["p95_ttft_ms"]) for t in valid_trials)
        )
        median_makespan = float(
            statistics.median(float(t["makespan_ms"]) for t in valid_trials)
        )
        median_p95_worst_gap = (
            float(
                statistics.median(float(t["p95_worst_gap_ms"]) for t in valid_trials)
            )
            if checked_family == "pressure"
            else None
        )
    else:
        median_primary = None
        median_p95_ttft = None
        median_makespan = None
        median_p95_worst_gap = None

    return {
        "family": checked_family,
        "trial_count": trial_count,
        "valid_trials": len(valid_trials),
        "all_trials_valid": len(valid_trials) == trial_count,
        "min_exact_fraction": min_exact_fraction,
        "all_exact": all_exact,
        "median_primary_ms": median_primary,
        "median_p95_ttft_ms": median_p95_ttft,
        "median_p95_worst_gap_ms": median_p95_worst_gap,
        "median_makespan_ms": median_makespan,
        "median_peak_allocated_mib": median_peak_mib,
        "trial_exact_fractions": exact_fractions,
        "trial_primary_ms": [t["primary_ms"] for t in trial_metrics_list],
        "trial_makespan_ms": [t["makespan_ms"] for t in trial_metrics_list],
        "trial_p95_ttft_ms": [t["p95_ttft_ms"] for t in trial_metrics_list],
    }


def compare_against_baseline(
    baseline_summary: Mapping[str, Any],
    optimized_summary: Mapping[str, Any],
    family: str,
    *,
    guard_limit: float = DEFAULT_GUARD_LIMIT,
) -> dict[str, Any]:
    """Check exactness and 1.25x guards and compute normalized latency points (0..20)."""
    checked_family = _validate_family(family)
    if baseline_summary.get("family") != checked_family:
        raise ValueError("baseline_summary family mismatch.")
    if optimized_summary.get("family") != checked_family:
        raise ValueError("optimized_summary family mismatch.")

    baseline_valid = bool(
        baseline_summary.get("all_trials_valid")
        and baseline_summary.get("all_exact")
        and baseline_summary.get("median_primary_ms") is not None
        and baseline_summary.get("median_makespan_ms") is not None
        and baseline_summary.get("median_p95_ttft_ms") is not None
    )
    if not baseline_valid:
        return {
            "family": checked_family,
            "baseline_valid": False,
            "exact_passed": bool(optimized_summary.get("all_exact", False)),
            "makespan_ratio": None,
            "ttft_ratio": None,
            "makespan_guard_passed": False,
            "ttft_guard_passed": False,
            "guards_passed": False,
            "eligible": False,
            "normalized_latency_points": None,
        }

    exact_passed = bool(optimized_summary.get("all_exact", False))
    opt_valid = bool(
        optimized_summary.get("all_trials_valid")
        and optimized_summary.get("median_primary_ms") is not None
        and optimized_summary.get("median_makespan_ms") is not None
        and optimized_summary.get("median_p95_ttft_ms") is not None
    )
    if not opt_valid:
        return {
            "family": checked_family,
            "baseline_valid": True,
            "exact_passed": False,
            "makespan_ratio": None,
            "ttft_ratio": None,
            "makespan_guard_passed": False,
            "ttft_guard_passed": False,
            "guards_passed": False,
            "eligible": False,
            "normalized_latency_points": 0.0,
        }

    base_makespan = float(baseline_summary["median_makespan_ms"])
    opt_makespan = float(optimized_summary["median_makespan_ms"])
    makespan_ratio = opt_makespan / max(MIN_LATENCY_DENOM_MS, base_makespan)
    makespan_guard_passed = makespan_ratio <= guard_limit

    base_ttft = float(baseline_summary["median_p95_ttft_ms"])
    opt_ttft = float(optimized_summary["median_p95_ttft_ms"])
    ttft_ratio = opt_ttft / max(MIN_LATENCY_DENOM_MS, base_ttft)

    if checked_family == "pressure":
        ttft_guard_passed = ttft_ratio <= guard_limit
        guards_passed = makespan_guard_passed and ttft_guard_passed
    else:
        ttft_guard_passed = True
        guards_passed = makespan_guard_passed

    eligible = exact_passed and guards_passed
    if eligible:
        base_primary = float(baseline_summary["median_primary_ms"])
        opt_primary = float(optimized_summary["median_primary_ms"])
        points = 20.0 * min(1.0, base_primary / (2.0 * max(MIN_LATENCY_DENOM_MS, opt_primary)))
    else:
        points = 0.0

    return {
        "family": checked_family,
        "baseline_valid": True,
        "exact_passed": exact_passed,
        "makespan_ratio": makespan_ratio,
        "ttft_ratio": ttft_ratio,
        "makespan_guard_passed": makespan_guard_passed,
        "ttft_guard_passed": ttft_guard_passed,
        "guards_passed": guards_passed,
        "eligible": eligible,
        "normalized_latency_points": points,
    }
