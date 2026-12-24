from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import heapq
import math
import signal
import threading
import time
from typing import Any, Literal, Protocol

import torch

Family = Literal["burst", 'pressure']
DEFAULT_DEADLINE_S = 90.0
MAX_COMMITS_PER_STEP = 8
TimingBoundary = Callable[[Literal["start", "end"], int], None]

class ReplayError(RuntimeError):
    """Base error for invalid driver contracts or replay failures."""

class CallbackViolationError(ReplayError):
    """Raised when an engine violates the step/emit callback contract."""


class ReplayTimeoutError(ReplayError, TimeoutError):
    """Raised when a replay exceeds its configured deadline."""


class MemoryTracker(Protocol):
    """Hook for resetting and reading peak device memory around a replay."""

    def reset_peak(self) ->None: ...

    def read_peak_mib(self) ->float: ...


class _NullMemoryTracker:
     """CPU/no-CUDA memory tracker returning 0.0 MiB."""

     def reset_peak(self) ->None:
        return None

     def read_peak_mib(self) ->float:
        return 0.0

class _CudaMemoryTracker:
    """CUDA peak allocated memory tracker in MiB."""
    
    def reset_peak(self) ->None:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def read_peak_mib(self) -> float:
        torch.cuda.synchronize()
        return float(torch.cuda.max_memory_allocated() / (1024 * 1024))


def default_memory_tracker(device: str) ->MemoryTracker:
    """Select CUDA peak tracking when running on an active CUDA device."""
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return _CudaMemoryTracker()
    return _NullMemoryTracker()

def make_warmup_requests() -> list[dict[str, Any]]:
     """Return fresh copies of the prescribed two-request warmup pair."""
     return [
        {
            "request_id": "warmup-0",
            "arrival_ms": 0.0,
            "prompt_ids": [17] * 32,
            "output_tokens": 3,
        },
        {
            "request_id": "warmup-1",
            "arrival_ms": 0.0,
            "prompt_ids": [21] * 160,
            "output_tokens": 3,
        },
     ]



@dataclass(frozen= True)
class _PreparedRequest:
    request_id: str
    fixture_index: int
    arrival_ms: float
    prompt_ids: tuple[int, ...]
    output_tokens: int
    steady: bool

    def to_engine_payload(self, scheduled_arrival_ms:float) ->dict[str,Any]:
        return {
            "request_id": self.request_id,
            "arrival_ms": scheduled_arrival_ms,
            "prompt_ids": list(self.prompt_ids),
            "output_tokens": self.output_tokens,
        }

def _validate_family(family: str) ->Family:
    if family not in ("burst", "pressure"):
        raise ValueError(f"Unsupported workload family: {family!r}")
    return family 

def _as_finite_nonneg_float(value:Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}.")
    
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")
    return result


def _prepare_requests(
    requests: Sequence[Mapping[str,Any]],
    family: Family, 
) -> tuple[list[_PreparedRequest], list[_PreparedRequest]]:
    if not requests:
        raise ValueError("no requests provided")
    
    seen_ids: set[str] = set()
    initial: list[_PreparedRequest] = []
    held: list[_PreparedRequest] = []

    for idx, raw in enumerate(requests):
        rid = raw.get("request_id")
        if type(rid) is not str or not rid:
            raise ValueError(f"Request at index {idx} must have a non-empty str request_id.")
        if rid in seen_ids:
            raise ValueError(f"Duplicate request_id in replay: {rid!r}")
        seen_ids.add(rid)

        arrival_ms = _as_finite_nonneg_float(raw["arrival_ms"], f"arrival_ms[{rid}]")

        prompt_ids: list[int] = []
        for tok in raw["prompt_ids"]:
            if type(tok) is not int or tok < 0:
                raise ValueError(
                    f"prompt_ids[{rid}] must contain non-negative ints, got {tok!r}."
                )
            prompt_ids.append(tok)
        if not prompt_ids:
            raise ValueError(f"Request {rid!r} has an empty prompt_ids list.")

        output_tokens = raw["output_tokens"]
        if type(output_tokens) is not int or output_tokens < 1:
            raise ValueError(
                f"output_tokens[{rid}] must be an integer >= 1, got {output_tokens!r}."
            )

        steady = bool(raw.get("steady", False))
        prepared = _PreparedRequest(
            request_id=rid,
            fixture_index=idx,
            arrival_ms=arrival_ms,
            prompt_ids=tuple(prompt_ids),
            output_tokens=output_tokens,
            steady=steady,
        )
        if family == "pressure" and not steady:
            held.append(prepared)
        else:
            initial.append(prepared)

    if family == "pressure":
        if not initial:
            raise ValueError("Pressure replay requires at least one steady request.")
        if held and not any(req.output_tokens >= 4 for req in initial):
            raise ValueError(
                "Pressure replay with delayed requests requires a steady stream "
                "with output_tokens >= 4 to fire the trigger."
            )

    return initial, held


class _SignalWatchdog:
    """Interrupt blocking main-thread step/sleep calls after deadline_s."""

    def __init__(self, deadline_s: float, enabled: bool) -> None:
        self.deadline_s = deadline_s
        self.enabled = (
            enabled
            and hasattr(signal, "SIGALRM")
            and hasattr(signal, "setitimer")
            and threading.current_thread() is threading.main_thread()
        )
        self._old_handler: Any = None
        self._old_timer = (0.0, 0.0)
        self._armed_at = 0.0

    
    def __enter__(self) -> _SignalWatchdog:
        if not self.enabled:
            return self

        def _handle_timeout(_signum: int, _frame: Any) -> None:
            raise ReplayTimeoutError(
                f"Replay watchdog triggered after {self.deadline_s:.3f}s deadline."
            )

        self._old_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _handle_timeout)
        self._armed_at = time.monotonic()
        self._old_timer = signal.setitimer(signal.ITIMER_REAL, self.deadline_s)
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if not self.enabled:
            return
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, self._old_handler)
        delay, interval = self._old_timer
        if delay:
            remaining = max(1e-6, delay - (time.monotonic() - self._armed_at))
            signal.setitimer(signal.ITIMER_REAL, remaining, interval)


def _safe_read_peak_mib(tracker: MemoryTracker) -> float | None:
    try:
        value = float(tracker.read_peak_mib())
    except Exception:
        return None
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


def run_replay(
    engine_factory: Callable[[], Any],
    requests: Sequence[Mapping[str, Any]],
    family: str,
    *,
    deadline_s: float = DEFAULT_DEADLINE_S,
    clock_ns: Callable[[], int] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    use_watchdog: bool = True,
    memory_tracker: MemoryTracker | None = None,
    timing_boundary: TimingBoundary | None = None,
) -> dict[str, Any]:
    """Execute one timed replay of requests against a fresh engine instance."""
    checked_family = _validate_family(family)
    deadline_val = _as_finite_nonneg_float(deadline_s, "deadline_s")
    if deadline_val <= 0.0:
        raise ValueError(f"deadline_s must be > 0, got {deadline_s!r}.")
    deadline_ms = deadline_val * 1000.0

    initial, held_pressure = _prepare_requests(requests, checked_family)
    steady_ids = {req.request_id for req in initial} if checked_family == "pressure" else set()

    clock = time.perf_counter_ns if clock_ns is None else clock_ns
    sleeper = time.sleep if sleep_fn is None else sleep_fn
    tracker = _NullMemoryTracker() if memory_tracker is None else memory_tracker
    watchdog_enabled = use_watchdog and clock is time.perf_counter_ns

    scheduled_heap: list[tuple[float, int, _PreparedRequest]] = [
        (req.arrival_ms, req.fixture_index, req) for req in initial
    ]
    heapq.heapify(scheduled_heap)

    budgets: dict[str, int] = {}
    token_ids: dict[str, list[int]] = {}
    scheduled_arrival_ms: dict[str, float] = {
        req.request_id: req.arrival_ms for req in initial
    }
    commit_ms: dict[str, list[float]] = {}

    unfinished = 0
    trigger_ms: float | None = None
    active_step = None
    callback_error: CallbackViolationError | None = None
    step_thread = threading.get_ident()
    engine: Any = None
    tracker_reset = False

    def elapsed_ms(start_ns: int) -> float:
        return (clock() - start_ns) / 1_000_000.0

    def check_deadline(now_ms: float) -> None:
        if now_ms > deadline_ms:
            raise ReplayTimeoutError(
                f"Replay exceeded {deadline_ms:.3f} ms deadline (elapsed {now_ms:.3f} ms)."
            )

    def begin_step(start_ns: int, step: object) -> Callable[[str, int], None]:
        step_commits: dict[str, int] = {}

        def reject(message: str) -> None:
            nonlocal callback_error
            error = CallbackViolationError(message)
            if callback_error is None:
                callback_error = error
            raise error

        def emit(request_id: str, token_id: int) -> None:
            nonlocal trigger_ms, unfinished
            ts_ms = elapsed_ms(start_ns)
            if active_step is not step:
                reject("emit() called outside engine.step() execution or from a stale step.")
            if threading.get_ident() != step_thread:
                reject("emit() must run on the engine.step() thread.")
            if callback_error is not None:
                raise callback_error
            if type(request_id) is not str:
                reject(f"emit() request_id must be str, got {type(request_id).__name__}.")
            if type(token_id) is not int or token_id < 0:
                reject(f"emit() token_id must be a non-negative Python int, got {token_id!r}.")
            if request_id not in budgets:
                reject(f"emit() received unknown or undelivered request_id {request_id!r}.")

            step_count = step_commits.get(request_id, 0) + 1
            if step_count > MAX_COMMITS_PER_STEP:
                reject(f"Request {request_id!r} exceeded {MAX_COMMITS_PER_STEP} commits in one step.")
            emitted_list = token_ids[request_id]
            if len(emitted_list) >= budgets[request_id]:
                reject(f"Request {request_id!r} emitted more than its {budgets[request_id]} budget.")

            check_deadline(ts_ms)
            step_commits[request_id] = step_count
            emitted_list.append(token_id)
            commit_ms[request_id].append(ts_ms)
            if len(emitted_list) == budgets[request_id]:
                unfinished -= 1
            if trigger_ms is None and request_id in steady_ids and len(emitted_list) == 4:
                trigger_ms = ts_ms

        return emit

    try:
        tracker.reset_peak()
        tracker_reset = True
        engine = engine_factory()
        with _SignalWatchdog(deadline_val, enabled=watchdog_enabled):
            start_ns = clock()
            if timing_boundary is not None:
                timing_boundary("start", start_ns)
            try:
                while True:
                    now_ms = elapsed_ms(start_ns)
                    check_deadline(now_ms)

                    # Wait only when no delivered work exists and future releases are pending.
                    stalled_waits = 0
                    while unfinished == 0 and scheduled_heap and now_ms < scheduled_heap[0][0]:
                        target_ms = scheduled_heap[0][0]
                        wait_until_ms = min(target_ms, deadline_ms)
                        sleep_s = (wait_until_ms - now_ms) / 1000.0
                        if sleep_s > 0.0:
                            sleeper(sleep_s)
                        after_ms = elapsed_ms(start_ns)
                        if after_ms < now_ms:
                            raise ReplayError(
                                f"Replay clock moved backwards: {now_ms:.3f} -> {after_ms:.3f} ms."
                            )
                        if after_ms == now_ms and sleep_s > 0.0:
                            stalled_waits += 1
                            if stalled_waits > 100:
                                raise ReplayError(
                                    "Sleep function did not advance clock while waiting for release."
                                )
                        else:
                            stalled_waits = 0
                        now_ms = after_ms
                        check_deadline(now_ms)
                        if target_ms > deadline_ms and now_ms >= deadline_ms:
                            raise ReplayTimeoutError(
                                f"Next release at {target_ms:.3f} ms exceeds {deadline_ms:.3f} ms deadline."
                            )

                    due_arrivals: list[dict[str, Any]] = []
                    while scheduled_heap and scheduled_heap[0][0] <= now_ms:
                        sched_ms, _fidx, req = heapq.heappop(scheduled_heap)
                        budgets[req.request_id] = req.output_tokens
                        token_ids[req.request_id] = []
                        commit_ms[req.request_id] = []
                        unfinished += 1
                        due_arrivals.append(req.to_engine_payload(sched_ms))

                    if not due_arrivals and unfinished == 0:
                        if scheduled_heap:
                            continue
                        if held_pressure:
                            raise ReplayError(
                                "Pressure replay completed steady work without triggering delayed requests."
                            )
                        break

                    active_step = object()
                    try:
                        engine.step(due_arrivals, begin_step(start_ns, active_step))
                    finally:
                        active_step = None

                    if callback_error is not None:
                        raise callback_error
                    check_deadline(elapsed_ms(start_ns))
                    if trigger_ms is not None and held_pressure:
                        for delayed in held_pressure:
                            scheduled_ms = trigger_ms + delayed.arrival_ms
                            scheduled_arrival_ms[delayed.request_id] = scheduled_ms
                            heapq.heappush(scheduled_heap, (scheduled_ms, delayed.fixture_index, delayed))
                        held_pressure.clear()

                    if unfinished == 0 and not scheduled_heap and not held_pressure:
                        break
            finally:
                if timing_boundary is not None:
                    timing_boundary("end", clock())

        peak_mib = tracker.read_peak_mib() if tracker_reset else 0.0
        result = {
            "peak_allocated_mib": float(peak_mib),
            "token_ids": token_ids,
            "scheduled_arrival_ms": scheduled_arrival_ms,
            "commit_ms": commit_ms,
        }
        prefill_counts = getattr(engine, "prefill_counts", None)
        if prefill_counts is not None:
            result["prefill_counts"] = dict(prefill_counts)
        return result
    except ReplayTimeoutError as exc:
        return {
            "status": "timeout",
            "error": str(exc),
            "peak_allocated_mib": _safe_read_peak_mib(tracker) if tracker_reset else None,
            "token_ids": token_ids,
            "scheduled_arrival_ms": scheduled_arrival_ms,
            "commit_ms": commit_ms,
        }
    except Exception as exc:
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "peak_allocated_mib": _safe_read_peak_mib(tracker) if tracker_reset else None,
            "token_ids": token_ids,
            "scheduled_arrival_ms": scheduled_arrival_ms,
            "commit_ms": commit_ms,
        }
    finally:
        engine = None     


def run_warmup(
    engine_factory: Callable[[], Any],
    *,
    device: str = "cpu",
    deadline_s: float = DEFAULT_DEADLINE_S,
    clock_ns: Callable[[], int] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    use_watchdog: bool = True,
) -> dict[str, Any]:
    """Run the prescribed two-request warmup and ensure device work finishes."""
    result = run_replay(
        engine_factory,
        make_warmup_requests(),
        family="burst",
        deadline_s=deadline_s,
        clock_ns=clock_ns,
        sleep_fn=sleep_fn,
        use_watchdog=use_watchdog,
        memory_tracker=None,
    )
    if result.get("status", "ok") != "ok" or result.get("error"):
        raise ReplayError(f"Warmup failed: {result.get('error')}")
    if (
        len(result["token_ids"].get("warmup-0", [])) != 3
        or len(result["token_ids"].get("warmup-1", [])) != 3
    ):
        raise ReplayError("Warmup emitted an unexpected number of tokens.")

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    return result


def run_measured_replay(
    engine_factory: Callable[[], Any],
    requests: Sequence[Mapping[str, Any]],
    family: str,
    *,
    device: str = "cpu",
    deadline_s: float = DEFAULT_DEADLINE_S,
    clock_ns: Callable[[], int] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    use_watchdog: bool = True,
    memory_tracker: MemoryTracker | None = None,
    skip_warmup: bool = False,
    timing_boundary: TimingBoundary | None = None,
) -> dict[str, Any]:
    """Run prescribed warmup (unless skipped), reset peak memory, and execute replay."""
    if not skip_warmup:
        try:
            run_warmup(
                engine_factory,
                device=device,
                deadline_s=deadline_s,
                clock_ns=clock_ns,
                sleep_fn=sleep_fn,
                use_watchdog=use_watchdog,
            )
        except ReplayError as exc:
            return {"status": "error", "error": str(exc), "peak_allocated_mib": None}

    tracker = default_memory_tracker(device) if memory_tracker is None else memory_tracker
    return run_replay(
        engine_factory,
        requests,
        family=family,
        deadline_s=deadline_s,
        clock_ns=clock_ns,
        sleep_fn=sleep_fn,
        use_watchdog=use_watchdog,
        memory_tracker=tracker,
        timing_boundary=timing_boundary,
    )

