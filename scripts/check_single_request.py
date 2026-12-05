import json
from pathlib import Path
from types import SimpleNamespace

import torch

from engine.model_ops import decode_one, prefill_chunk
from engine.state import RequestState


ROOT = Path(__file__).resolve().parents[1]
fixture = json.loads((ROOT / "adapter-canary.json").read_text())

request = fixture["request"]
expected = fixture["expected_token_ids"]

calls = []
emitted = []


def fake_target(input_ids, past_key_values, use_cache, return_dict):
    assert use_cache and return_dict

    call_index = len(calls)
    previous_length = sum(len(tokens) for tokens in calls)

    if call_index == 0:
        expected_input = request["prompt_ids"]
        assert past_key_values is None
    else:
        expected_input = [expected[call_index - 1]]
        assert past_key_values.length == previous_length

    actual_input = input_ids.tolist()[0]
    assert actual_input == expected_input

    row = fixture["next_token_logits"][call_index]

    # Shape: [one request, input length, vocabulary size].
    logits = torch.tensor(
        [[row] * len(actual_input)],
        dtype=torch.float32,
    )

    calls.append(actual_input)

    return SimpleNamespace(
        logits=logits,
        past_key_values=SimpleNamespace(
            length=previous_length + len(actual_input),
        ),
    )


def emit(request_id, token_id):
    assert request_id == request["request_id"]
    assert type(token_id) is int
    emitted.append(token_id)


context = SimpleNamespace(
    target=fake_target,
    device="cpu",
)

state = RequestState(
    request_id=request["request_id"],
    prompt_ids=request["prompt_ids"].copy(),
    output_budget=request["output_tokens"],
)

for index in range(state.output_budget):
    if state.phase == "prefill":
        prefill_chunk(state, context, emit)
    elif state.phase == "decode":
        decode_one(state, context, emit)
    else:
        raise AssertionError("Request finished before its output budget.")

    count = index + 1
    assert emitted == expected[:count]
    assert state.emitted_count == count
    assert state.prompt_cursor == len(state.prompt_ids)
    assert state.processed_length == len(state.prompt_ids) + count - 1

    if count < state.output_budget:
        assert state.phase == "decode"
        assert state.pending_token == emitted[-1]
        assert state.kv_cache.length == state.processed_length

assert state.phase == "done"
assert state.kv_cache is None
assert state.pending_token is None
assert len(calls) == state.output_budget

print("Emitted tokens:", emitted)
print("Single-request canary passed.")