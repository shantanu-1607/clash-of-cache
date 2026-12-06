import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch

from benchmark.oracle import greedy_oracle
from engine.model_ops import decode_one, prefill_chunk
from engine.state import RequestState
from scripts.check_environment import TARGET_REVISION

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-1.5B"

def main():
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/check_environment.py"),
            "--gpu"
        ],
        check = True
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision = TARGET_REVISION,
    )

    target = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision = TARGET_REVISION,
        torch_dtype = torch.float16,
        attn_implementation = "sdpa",
    ).to("cuda").eval()

    prompt_ids = tokenizer(
        "the capital of france is",
        add_special_tokens = False,
    )["input_ids"]

    output_budget = 4

    #reference path: its cache is local to the oracle call
    expected = greedy_oracle(
        target,
        "cuda",
        prompt_ids,
        output_budget,
    )

    #engine path: start with fresh request state and no cache
    context = SimpleNamespace(target= target, device = "cuda")

    state = RequestState(
        request_id= "qwen-check",
        prompt_ids= prompt_ids.copy(),
        output_budget= output_budget,
    )

    actual = []

    def emit(request_id, token_id):
        assert request_id == state.request_id
        assert type(token_id) is int
        actual.append(token_id)

    # Each helper call performs one prefill chunk or one decode.
    prefill_calls = (len(prompt_ids) + 127) // 128
    total_calls = prefill_calls + output_budget - 1

    for _ in range(total_calls):
        if state.phase == "prefill":
            prefill_chunk(state, context, emit)
        elif state.phase == "decode":
            decode_one(state, context, emit)
        else:
            raise AssertionError("Request finished earlier than expected.")

        if state.kv_cache is not None:
            assert (
                state.kv_cache.get_seq_length()
                == state.processed_length
            )

    evidence = {
        "model": MODEL_ID,
        "revision": TARGET_REVISION,
        "dtype": str(target.dtype),
        "attention": "sdpa",
        "prompt_ids": prompt_ids,
        "output_budget": output_budget,
        "expected_token_ids": expected,
        "actual_token_ids": actual,
        "exact_match": (
            actual == expected
            and len(actual) == output_budget
        ),
    }

    # Preserve both lists even if the equality check fails.
    destination = ROOT / "results/qwen-single-request.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(evidence, indent=2) + "\n")

    print("Oracle tokens:", expected)
    print("Engine tokens:", actual)
    print("Evidence saved to:", destination)

    assert evidence["exact_match"], "Engine and oracle outputs differ."
    assert state.phase == "done"
    assert state.emitted_count == output_budget
    assert state.processed_length == len(prompt_ids) + output_budget - 1
    assert state.kv_cache is None
    assert state.pending_token is None

    print("Real-Qwen single-request comparison passed.")


if __name__ == "__main__":
    main()