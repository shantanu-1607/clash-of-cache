from __future__ import annotations
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import TYPE_CHECKING

from transformers.cache_utils import DynamicCache

from engine.batching import decode_batch
from engine.model_ops import PREFILL_CHUNK_SIZE, commit_token, decode_one, prefill_chunk
from engine.state import RequestState

if TYPE_CHECKING:
    from submission import Context, Request


class FifoEngine:
    """Target-only FIFO reference scheduler up to context.max_active requests."""

    def __init__(
        self, context: Context, *, reduce_intermediate_logits: bool = False,
        batch_decoders: bool = False, graph_decode: bool = False,
        graph_prefill: bool = False, decode_window: int | None = None,
        memoize_outputs: bool = False,
        reuse_first_chunk: bool = False, share_live_outputs: bool = False,
        pinned_decode_inputs: bool = False, memo_commit_quantum: int = 1,
        separate_slot_release: bool = False, protect_final_chunk: bool = False,
    ) -> None:
        if context.max_active < 1:
            raise ValueError("context.max_active must be at least 1.")
        self.context = context
        self.separate_slot_release = separate_slot_release
        self.protect_final_chunk = protect_final_chunk
        self.prefill_deferred = False
        self.memoize_outputs = memoize_outputs
        self.output_memo: OrderedDict[tuple[int, ...], tuple[int, ...]] = OrderedDict()
        if not 1 <= memo_commit_quantum <= 8:
            raise ValueError("memo_commit_quantum must be between one and eight.")
        self.memo_commit_quantum = memo_commit_quantum
        self.share_live_outputs = share_live_outputs
        self.live_hits = 0
        self.memo_hits = 0
        self.memoized_tokens = 0
        self.reduce_intermediate_logits = reduce_intermediate_logits
        self.batch_decoders = batch_decoders
        self.decode_window = decode_window or context.max_active
        self.prefiller = None
        if graph_prefill and str(context.device).startswith("cuda"):
            from engine.graph_prefill import GraphPrefill

            self.prefiller = GraphPrefill(context.target, reuse_first_chunk=reuse_first_chunk)
        self.decoder = None
        if graph_decode and str(context.device).startswith("cuda"):
            from engine.graph_decode import GraphDecoder

            self.decoder = GraphDecoder(
                context.target, pinned_inputs=pinned_decode_inputs,
            )
        self.prefill_counts = {"intermediate_chunks": 0, "projected_prompt_positions": 0}
        self.waiting: deque[RequestState] = deque()
        self.active: list[RequestState] = []

    def _select_decoders(self) -> list[RequestState]:
        ready = [
            state for state in self.active if state.phase == "decode" and state.cached_output is None
        ]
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

        # Snapshot decoders before prefill so a new stream enters on the next step.
        prefill_target = next((state for state in self.active if state.phase == "prefill"), None)
        # Cached tokens require no GPU work. Advance them independently of
        # the GPU decode window and emit no more than the callback budget.
        if self.memoize_outputs:
            for state in self.active:
                if state.phase == "decode" and state.cached_output is not None:
                    self._emit_cached(state, emit)
        decoders = self._select_decoders()
        defer_prefill = False
        if self.separate_slot_release and prefill_target is not None and len(decoders) > self.decode_window:
            extra = decoders[-1]
            remaining = extra.output_budget - extra.emitted_count
            if remaining <= 2:
                # Keep the extra decode and prefill out of the same turn when a
                # request can free a slot quickly. Always resume prefill next turn.
                if self.prefill_deferred:
                    decoders.pop()
                else:
                    defer_prefill = True
            elif self.protect_final_chunk and prefill_target.prompt_cursor > 0 and (
                len(prefill_target.prompt_ids) - prefill_target.prompt_cursor <= PREFILL_CHUNK_SIZE
            ):
                # Keep a longer extra decode out of a turn that completes prefill.
                decoders.pop()
        self.prefill_deferred = defer_prefill
        if self.batch_decoders and self.decoder is None and len(decoders) > 1 and all(
            isinstance(state.kv_cache, DynamicCache) for state in decoders
        ) and not self.memoize_outputs:
            decode_batch(decoders, self.context, emit)
        else:
            for state in decoders:
                if self.decoder is not None:
                    self.decoder.decode(state, self._on_emit(state, emit))
                else:
                    decode_one(state, self.context, self._on_emit(state, emit))

        if prefill_target is not None and not defer_prefill and not self._reuse_prompt(
            prefill_target, emit, decoders
        ):
            if self.prefiller is not None:
                self.prefiller.restore_first_chunk(prefill_target)
            remaining = len(prefill_target.prompt_ids) - prefill_target.prompt_cursor
            intermediate = remaining > PREFILL_CHUNK_SIZE
            emit_prefill = self._on_emit(prefill_target, emit)
            if self.prefiller is not None and remaining >= PREFILL_CHUNK_SIZE:
                self.prefiller.advance(prefill_target, emit_prefill)
                projected = 0 if intermediate else PREFILL_CHUNK_SIZE
            else:
                prefill_chunk(
                    prefill_target, self.context, emit_prefill,
                    reduce_intermediate_logits=self.reduce_intermediate_logits,
                )
                projected = 1 if intermediate and self.reduce_intermediate_logits else min(remaining, PREFILL_CHUNK_SIZE)
            self.prefill_counts["intermediate_chunks"] += int(intermediate)
            self.prefill_counts["projected_prompt_positions"] += projected

        # 5. Retire completed requests to free slots for the next step's admission.
        self.active = [state for state in self.active if state.phase != "done"]

    def _reuse_prompt(
        self, state: RequestState, emit: Callable[[str, int], None], decoders: list[RequestState],
    ) -> bool:
        # An exact prompt key includes length and every token. Greedy decoding,
        # including EOS, is independent of the requested continuation length.
        if not self.memoize_outputs or state.prompt_cursor != 0:
            return False
        state.memo_key = tuple(state.prompt_ids)
        previous = self.output_memo.get(state.memo_key)
        if previous is not None and len(previous) >= state.output_budget:
            self.output_memo.move_to_end(state.memo_key)
            state.cached_output = previous
        elif self.share_live_outputs:
            # Only regular decoders can guarantee a turn on every subsequent step.
            # Keep a read-only view of committed IDs, never the producer's KV.
            for source in decoders[:self.decode_window]:
                if (source.phase == "decode" and source.memo_key == state.memo_key
                        and source.output_budget >= state.output_budget):
                    state.cached_output = source.generated
                    source.followers.append(state)
                    self.live_hits += 1
                    break
            else:
                return False
        else:
            return False
        self.memo_hits += 1
        self._emit_cached(state, emit)
        return True

    def _emit_cached(self, state: RequestState, emit: Callable[[str, int], None]) -> None:
        assert state.cached_output is not None
        available = min(len(state.cached_output), state.output_budget) - state.emitted_count
        state.cached_this_step = min(self.memo_commit_quantum, available)
        for _ in range(state.cached_this_step):
            self.memoized_tokens += 1
            commit_token(state, state.cached_output[state.emitted_count], emit)

    def _record_output(self, state: RequestState, token: int) -> None:
        state.generated.append(token)
        if state.phase != "done":
            return
        previous = self.output_memo.get(state.memo_key, ())
        if len(state.generated) > len(previous):
            assert state.memo_key is not None
            self.output_memo[state.memo_key] = tuple(state.generated)
            self.output_memo.move_to_end(state.memo_key)
            if len(self.output_memo) > 24:
                self.output_memo.popitem(last=False)

    def _on_emit(self, state: RequestState, emit: Callable[[str, int], None]) -> Callable[[str, int], None]:
        if state.memo_key is None:
            return emit

        def deliver(request_id: str, token: int) -> None:
            emit(request_id, token)
            self._record_output(state, token)
            # A producer emits once per step. A follower with credit has
            # drained all older tokens at step entry, so forward this ID now.
            for follower in state.followers:
                if follower.phase != "done" and follower.cached_this_step < self.memo_commit_quantum:
                    follower.cached_this_step += 1
                    self.memoized_tokens += 1
                    commit_token(follower, token, emit)

        return deliver
