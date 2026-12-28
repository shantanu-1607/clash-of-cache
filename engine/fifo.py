from __future__ import annotations
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

from transformers.cache_utils import DynamicCache

from engine.batching import decode_batch
from engine.model_ops import PREFILL_CHUNK_SIZE, decode_one, prefill_chunk
from engine.state import RequestState

if TYPE_CHECKING:
    from submission import Context, Request


class FifoEngine:
    """Target-only FIFO reference scheduler up to context.max_active requests."""

    def __init__(
        self, context: Context, *, reduce_intermediate_logits: bool = False,
        batch_decoders: bool = False, graph_decode: bool = False,
        graph_prefill: bool = False, decode_window: int | None = None,
    ) -> None:
        if context.max_active < 1:
            raise ValueError("context.max_active must be at least 1.")
        self.context = context
        self.reduce_intermediate_logits = reduce_intermediate_logits
        self.batch_decoders = batch_decoders
        self.decode_window = decode_window or context.max_active
        self.prefiller = None
        if graph_prefill and str(context.device).startswith("cuda"):
            from engine.graph_prefill import GraphPrefill

            self.prefiller = GraphPrefill(context.target)
        self.decoder = None
        if graph_decode and str(context.device).startswith("cuda"):
            from engine.graph_decode import GraphDecoder

            self.decoder = GraphDecoder(context.target)
        self.prefill_counts = {"intermediate_chunks": 0, "projected_prompt_positions": 0}
        self.waiting: deque[RequestState] = deque()
        self.active: list[RequestState] = []

    def _select_decoders(self) -> list[RequestState]:
        ready = [state for state in self.active if state.phase == "decode"]
        selected = ready[:self.decode_window]
        if self.waiting and len(ready) > self.decode_window:
            # A short decoder can release an admission slot before any of
            # the older streams. Spend at most one extra forward per step.
            def remaining(state: RequestState) -> int:
                return state.output_budget - state.emitted_count

            shortest = min(ready[self.decode_window:], key=remaining)
            if remaining(shortest) < min(map(remaining, selected)):
                selected.append(shortest)
        return selected

    def step(
        self,
        arrivals: list[Request],
        emit: Callable[[str, int], None],
    ) -> None:
        # 1. Enqueue newly arrived requests in arrival order without allocating KV state yet.
        for arrival in arrivals:
            prompt_ids = list(arrival["prompt_ids"])
            output_budget = arrival["output_tokens"]
            if not prompt_ids:
                raise ValueError(
                    f"Request {arrival['request_id']} has an empty prompt."
                )
            if output_budget < 1:
                raise ValueError(
                    f"Request {arrival['request_id']} must request at least 1 output token."
                )
            self.waiting.append(
                RequestState(
                    request_id=arrival["request_id"],
                    prompt_ids=prompt_ids,
                    output_budget=output_budget,
                )
            )

        # 2. Admit waiting requests FIFO at step entry up to max_active.
        while self.waiting and len(self.active) < self.context.max_active:
            self.active.append(self.waiting.popleft())

        # 3. Snapshot existing decoders in admission order before running any prefill.
        decoders = self._select_decoders()
        if self.decoder is not None:
            for state in decoders:
                self.decoder.decode(state, emit)
        elif self.batch_decoders and len(decoders) > 1 and all(
            isinstance(state.kv_cache, DynamicCache) for state in decoders
        ):
            decode_batch(decoders, self.context, emit)
        else:
            for state in decoders:
                decode_one(state, self.context, emit)

        # 4. Advance at most one <=128-token prefill chunk for the oldest unfinished prefill.
        prefill_target = next(
            (state for state in self.active if state.phase == "prefill"),
            None,
        )
        if prefill_target is not None:
            remaining = len(prefill_target.prompt_ids) - prefill_target.prompt_cursor
            intermediate = remaining > PREFILL_CHUNK_SIZE
            if self.prefiller is not None and remaining >= PREFILL_CHUNK_SIZE:
                self.prefiller.advance(prefill_target, emit)
                projected = 0 if intermediate else PREFILL_CHUNK_SIZE
            else:
                prefill_chunk(
                    prefill_target, self.context, emit,
                    reduce_intermediate_logits=self.reduce_intermediate_logits,
                )
                projected = 1 if intermediate and self.reduce_intermediate_logits else min(remaining, PREFILL_CHUNK_SIZE)
            self.prefill_counts["intermediate_chunks"] += int(intermediate)
            self.prefill_counts["projected_prompt_positions"] += projected

        # 5. Retire completed requests to free slots for the next step's admission.
        self.active = [state for state in self.active if state.phase != "done"]

