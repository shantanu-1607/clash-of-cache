from __future__ import annotations
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

from engine.model_ops import decode_one, prefill_chunk
from engine.state import RequestState

if TYPE_CHECKING:
    from submission import Context, Request


class FifoEngine:
    """Target-only FIFO reference scheduler up to context.max_active requests."""

    def __init__(self, context: Context) -> None:
        if context.max_active < 1:
            raise ValueError("context.max_active must be at least 1.")
        self.context = context
        self.waiting: deque[RequestState] = deque()
        self.active: list[RequestState] = []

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
        decoders = [state for state in self.active if state.phase == "decode"]
        for state in decoders:
            decode_one(state, self.context, emit)

        # 4. Advance at most one <=128-token prefill chunk for the oldest unfinished prefill.
        prefill_target = next(
            (state for state in self.active if state.phase == "prefill"),
            None,
        )
        if prefill_target is not None:
            prefill_chunk(prefill_target, self.context, emit)

        # 5. Retire completed requests to free slots for the next step's admission.
        self.active = [state for state in self.active if state.phase != "done"]

