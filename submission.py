from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

import torch

from engine.fifo import FifoEngine

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"Unsupported variant: {variant!r}")
    if str(context.device).startswith("cuda"):
        # Retired engines leave reservations in private CUDA graph pools.
        # Release unused blocks once, before capturing this replay's graphs.
        torch.cuda.empty_cache()
    return FifoEngine(
        context, reduce_intermediate_logits=True, graph_decode=variant == "optimized",
        graph_prefill=True, decode_window=4,
        pinned_decode_inputs=True,
        separate_slot_release=True, protect_final_chunk=True,
        memoize_outputs=True, share_live_outputs=True, memo_commit_quantum=8, reuse_first_chunk=True,
    )
