"""Pack independent full-attention Qwen2 caches for one decode token per row."""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache

from engine.model_ops import commit_token, decode_one
from engine.state import RequestState


@dataclass(frozen=True)
class CacheRow:
    request_id: str
    history_length: int


@dataclass(frozen=True)
class PackedDecode:
    rows: tuple[CacheRow, ...]
    cache: DynamicCache
    attention_mask: torch.Tensor
    position_ids: torch.Tensor


def pack_cache_rows(states: Sequence[RequestState]) -> PackedDecode:
    """Left-pad KV states while preserving each request's logical positions."""
    rows = tuple(CacheRow(state.request_id, state.processed_length) for state in states)
    if not rows or len({row.request_id for row in rows}) != len(rows):
        raise ValueError("Expected at least one distinct request per batch row.")

    states_by_layer = []
    for state in states:
        if state.phase != "decode" or not isinstance(state.kv_cache, DynamicCache):
            raise ValueError("Expected a decoding request with a dynamic cache.")
        layers = tuple(state.kv_cache)
        if not layers or state.processed_length < 1 or any(
            sliding is not None
            or keys is None or values is None
            or keys.ndim != 4 or keys.shape != values.shape
            or keys.shape[0] != 1 or keys.shape[-2] != state.processed_length
            for keys, values, sliding in layers
        ):
            raise ValueError("Expected an initialized full-attention cache per request.")
        states_by_layer.append(layers)

    width = max(row.history_length for row in rows)
    packed_layers = []
    for layer_rows in zip(*states_by_layer, strict=True):
        first_keys, first_values, _ = layer_rows[0]
        shape = (len(rows), first_keys.shape[1], width, first_keys.shape[-1])
        keys, values = first_keys.new_zeros(shape), first_values.new_zeros(shape)
        for index, (source_keys, source_values, _) in enumerate(layer_rows):
            if (source_keys.shape[1], source_keys.shape[-1]) != (shape[1], shape[-1]):
                raise ValueError("Cache head dimensions differ within the batch.")
            start = width - rows[index].history_length
            keys[index:index + 1, :, start:, :].copy_(source_keys)
            values[index:index + 1, :, start:, :].copy_(source_values)
        packed_layers.append((keys, values))

    device = packed_layers[0][0].device
    position_ids = torch.tensor(
        [[row.history_length] for row in rows], dtype=torch.long, device=device
    )
    attention_mask = torch.arange(width + 1, device=device) >= width - position_ids
    return PackedDecode(rows, DynamicCache(packed_layers), attention_mask, position_ids)


def recover_cache_rows(
    packed: PackedDecode, updated: DynamicCache, survivors: Collection[str],
) -> dict[str, DynamicCache]:
    """Return separately owned caches for surviving rows after one token was appended."""
    if not set(survivors).issubset(row.request_id for row in packed.rows):
        raise ValueError("Cannot recover a request outside the packed batch.")

    expected_width = packed.attention_mask.shape[1]
    rows: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {
        row.request_id: [] for row in packed.rows if row.request_id in survivors
    }
    updated_layers = tuple(updated)
    if not updated_layers or len(updated_layers) != len(packed.cache):
        raise ValueError("The updated cache has a different layer count.")
    for keys, values, sliding in updated_layers:
        if (
            sliding is not None or keys is None or values is None
            or keys.shape != values.shape or keys.shape[0] != len(packed.rows)
            or keys.shape[-2] != expected_width
        ):
            raise ValueError("Expected one appended token in every packed cache row.")
        for index, row in enumerate(packed.rows):
            if row.request_id in rows:
                start = expected_width - (row.history_length + 1)
                rows[row.request_id].append((
                    keys[index:index + 1, :, start:, :].clone(memory_format=torch.contiguous_format),
                    values[index:index + 1, :, start:, :].clone(memory_format=torch.contiguous_format),
                ))
    return {request_id: DynamicCache(layers) for request_id, layers in rows.items()}



@torch.inference_mode()
def decode_batch(
    states: Sequence[RequestState], context, emit: Callable[[str, int], None],
) -> None:
    """Advance ready decoders in row order, returning independent survivor caches."""
    if len(states) == 1:
        decode_one(states[0], context, emit)
        return
    if any(state.pending_token is None for state in states):
        raise ValueError("Batched decode needs a pending token per request.")

    packed = pack_cache_rows(states)
    inputs = torch.tensor([[state.pending_token] for state in states], device=context.device)
    outputs = context.target(
        input_ids=inputs,
        attention_mask=packed.attention_mask,
        position_ids=packed.position_ids,
        past_key_values=packed.cache,
        use_cache=True,
        return_dict=True,
    )
    token_ids = outputs.logits[:, -1, :].argmax(dim=-1).tolist()
    for state, token_id in zip(states, token_ids, strict=True):
        state.processed_length += 1
        commit_token(state, token_id, emit)

    survivors = [state for state in states if state.phase != "done"]
    if survivors:
        caches = recover_cache_rows(
            packed, outputs.past_key_values, {state.request_id for state in survivors},
        )
        for state in survivors:
            state.kv_cache = caches[state.request_id]
