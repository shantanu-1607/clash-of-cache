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

def compare_case(context,prompt_ids, output_budget, request_id):
    expected = greedy_oracle(
        context.target,
        context.device,
        prompt_ids,
        output_budget,
    )

    state = RequestState(
        request_id = request_id,
        prompt_ids = prompt_ids.copy(),
        output_budget= output_budget,
    )

    actual = []
    cache_length_ok = True

    def emit(emitted_request_id,token_id):
        assert emitted_request_id == request_id
        assert type(token_id) is int
        actual.append(token_id)

    prefill_calls = (len(prompt_ids) + 127) //128
    total_calls = prefill_calls + output_budget -1

    for _ in range(total_calls):
        if state.phase == "prefill":
            prefill_chunk(state,context, emit)
        elif state.phase == "decode":
            decode_one(state,context, emit)
        else:
            raise AssertionError("request finished earlier than expected")
        
        if state.kv_cache is not None:
            if state.kv_cache.get_seq_length() != state.processed_length:
                cache_length_ok = False
    
    state_valid = (
        cache_length_ok
        and state.phase == "done"
        and state.emitted_count == output_budget
        and state.processed_length == len(prompt_ids) + output_budget - 1
        and state.kv_cache is None
        and state.pending_token is None
    )

    return {
        "request_id": request_id,
        "prompt_ids": prompt_ids,
        "output_budget": output_budget,
        "expected_token_ids": expected,
        "actual_token_ids": actual,
        "exact_match": (
            actual == expected
            and len(actual) == output_budget
        ),
        "state_valid": state_valid,
    }

def main():
    #running the gpu env check
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/check_environment.py"),
            "--gpu",
        ],
        check = True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision = TARGET_REVISION,
    )

    target = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision = TARGET_REVISION,
        dtype = torch.float16,
        attn_implementation = "sdpa",
    ).to("cuda").eval()

    context = SimpleNamespace(target=target, device="cuda")

    base_ids = tokenizer(
        "A careful test checks every generated token.",
        add_special_tokens=False,
    )["input_ids"]

    assert base_ids, "The base sentence must produce some tokens."

    prompt_lengths = (1, 127, 128, 129, 768)
    output_budgets = (1, 2, 64)

    evidence = {
        "model": MODEL_ID,
        "revision": TARGET_REVISION,
        "dtype": str(target.dtype),
        "attention": "sdpa",
        "gpu": torch.cuda.get_device_name(0),
        "planned_cases": len(prompt_lengths) * len(output_budgets),
        "cases": [],
    }

    destination = ROOT / "results/qwen-cases.json"
    destination.parent.mkdir(parents=True, exist_ok=True)

    for prompt_length in prompt_lengths:
        repeat_count = (
            prompt_length + len(base_ids) - 1
        ) // len(base_ids)

        prompt_ids = (base_ids * repeat_count)[:prompt_length]

        for output_budget in output_budgets:
            case_number = len(evidence["cases"]) + 1

            result = compare_case(
                context,
                prompt_ids,
                output_budget,
                request_id=f"case-{case_number}",
            )

            result["passed"] = (
                result["exact_match"] and result["state_valid"]
            )

            evidence["cases"].append(result)

            # Save each completed case before checking its outcome.
            destination.write_text(
                json.dumps(evidence, indent=2) + "\n"
            )

            status = "PASS" if result["passed"] else "FAIL"

            print(
                f"{status}: prompt={prompt_length}, "
                f"output={output_budget}",
                flush=True,
            )

            assert result["passed"], (
                f"Case {case_number} failed. Inspect {destination}"
            )

    print(f"All {len(evidence['cases'])} real-Qwen cases passed.")
    print("Evidence saved to:", destination)


if __name__ == "__main__":
    main()