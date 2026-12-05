from types import SimpleNamespace

import torch

from engine.model_ops import prefill_chunk
from engine.state import RequestState

prompt = [1]*128 + [4]
chunks = [prompt[:128], prompt[128:]]

calls = []
emitted = []

def fake_target(input_ids, past_key_values,use_cache,return_dict):
    assert use_cache and return_dict

    index = len(calls)
    expected_chunk = chunks[index]

    assert input_ids.tolist() == [expected_chunk]

    if index == 0:
        assert past_key_values is None
    else:
        assert past_key_values.length == sum(calls)

    logits = torch.zeros(
        (1, len(expected_chunk), 8),
        dtype=torch.float32,
    )

    # The incomplete prompt predicts 3; the complete prompt predicts 5.
    predicted_token = 3 if index == 0 else 5
    logits[0, -1, predicted_token] = 10.0

    calls.append(len(expected_chunk))

    return SimpleNamespace(
        logits=logits,
        past_key_values=SimpleNamespace(length=sum(calls)),
    )


def emit(request_id, token_id):
    assert request_id == "boundary"
    emitted.append(token_id)


context = SimpleNamespace(target=fake_target, device="cpu")

state = RequestState(
    request_id="boundary",
    prompt_ids=prompt,
    output_budget=1,
)

# First chunk: the prompt is incomplete.
prefill_chunk(state, context, emit)

assert calls == [128]
assert emitted == []
assert state.phase == "prefill"
assert state.prompt_cursor == 128
assert state.processed_length == 128
assert state.kv_cache.length == 128
assert state.emitted_count == 0
assert state.pending_token is None

# Final chunk: emit the first token and finish immediately.
prefill_chunk(state, context, emit)

assert calls == [128, 1]
assert emitted == [5]
assert state.prompt_cursor == 129
assert state.processed_length == 129
assert state.emitted_count == 1
assert state.phase == "done"
assert state.kv_cache is None
assert state.pending_token is None

print("Prefill chunk lengths:", calls)
print("Emitted tokens:", emitted)
print("Prefill boundary check passed.")