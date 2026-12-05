from collections.abc import Callable

import torch
from engine.state import RequestState

PREFILL_CHUNK_SIZE = 128

@torch.inference_mode()
def prefill_chunk(
    state: RequestState,
    context,
    emit: Callable[[str,int], None],
) ->None:
    if state.phase != "prefill":
        raise ValueError(f"Cannot prefill when phase is {state.phase}")

    #Select the next unprocessed part of the prompt
    start = state.prompt_cursor
    end = min(start + PREFILL_CHUNK_SIZE, len(state.prompt_ids))
    chunk = state.prompt_ids[start:end]

    # The model expects a batch dimension, even for one request.
    input_ids = torch.tensor(
        [chunk],
        dtype = torch.long,
        device = context.device,
    )

    # Consume this chunk, extending any existing cache.
    outputs = context.target(    #runs the model's forward pass
        input_ids=input_ids,
        past_key_values=state.kv_cache,
        use_cache=True,
        return_dict=True,
    )

    # Update KV cache for future decode steps.
    state.kv_cache = outputs.past_key_values
    state.prompt_cursor = end
    state.processed_length += len(chunk)

    # An incomplete prompt cannot produce our first committed token.
    if state.prompt_cursor < len(state.prompt_ids):
        return

    # The final prompt position predicts the first output token.
    token_id = int(outputs.logits[0, -1, :].argmax().item())

    state.emitted_count += 1
    

    if state.emitted_count == state.output_budget:
        state.phase = "done"
        state.kv_cache = None
        state.pending_token = None
    else:
        state.phase = "decode"
        state.pending_token = token_id

    emit(state.request_id,token_id)

    
@torch.inference_mode()
def decode_chunk(
    state: RequestState,
    context,
    emit: Callable[[str,int], None],
) -> None:
    if state.phase != "decond":
        raise ValueError(f"Cannot decode when phase is {state.phase}")
    
    if state.pending_token is None or state.kv_cache is None:
        raise ValueError("Decode called without a pending token and KV cache")

        #consume the last predicted token
        input_ids = torch.tensor(
            [[state.pending_token]],
            dtype = torch.long,
            device = context.device,
        )

        outputs = context.target(
            input_ids = input_ids,
            past_key_values = state.kv_cache,
            use_cache = True,
            return_dict = True,
        )

        state.kv_cache = outputs.past_key_values
        state.processed_length += 1

        # Predict the token that follows the one we just consumed.
    token_id = int(outputs.logits[0, -1, :].argmax().item())
    state.emitted_count += 1

    if state.emitted_count == state.output_budget:
        state.phase = "done"
        state.kv_cache = None
        state.pending_token = None
    else:
        state.pending_token = token_id

    emit(state.request_id, token_id)

