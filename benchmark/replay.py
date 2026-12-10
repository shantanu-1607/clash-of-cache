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

            prompt_ids = list[int] = []
            for tok in rae["prompt_ids"]:
                if type(tok) is not int or tok < 0:
                    raise ValueError(f"prompt_ids[{rid}] must contain non-negative ints, got {tok!r}.")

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

            