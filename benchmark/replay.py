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

class _CudaMemoryTracker(MemoryTracker):
    """CUDA peak allocated memory tracker in MiB."""
    
    def reset_peak(self) ->None:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory.stats()

    def read_peak_mib(self) -> float:
        torch.cuda.synchronize()
        return float(torch.cuda.max_memory_allocated() / (1024 * 1024))


def default_memory_tracker(device: str) ->MemoryTracker:
    """Select CUDA peak tracking when running on an active CUDA device."""
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return _CudaMemoryTracker()
    return _NullMemoryTracker()

def make_warmup_request() -> list[dict[str, Any]]:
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