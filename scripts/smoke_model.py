"""Load the pinned model on T4 and exercise prefill plus one cached decode."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    subprocess.run([sys.executable, str(ROOT / "scripts/check_environment.py"),
                    "--gpu", "--out", str(ROOT / "results/environment-t4.json")], check=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "Qwen/Qwen2.5-1.5B"
    revision = "8faed761d45a263340a0528343f099c05c9a4323"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                               torch_dtype=torch.float16).to("cuda").eval()
    ids = tokenizer("The capital of France is", add_special_tokens=False,
                    return_tensors="pt")["input_ids"].to("cuda")
    with torch.inference_mode():
        prefill = model(input_ids=ids, use_cache=True)
        assert torch.isfinite(prefill.logits).all().item()
        first = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        decode = model(input_ids=first, past_key_values=prefill.past_key_values,
                       use_cache=True)
        assert torch.isfinite(decode.logits).all().item()
        second = decode.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens = [first.item(), second.item()]
    result = {"model": model_id, "target_revision": revision, "dtype": str(model.dtype),
              "prompt_tokens": ids.shape[1], "generated_token_ids": tokens,
              "generated_text": tokenizer.decode(tokens), "cached_decode": "passed",
              "note": "Setup smoke test only; no oracle comparison or benchmark timing."}
    path = ROOT / "results/smoke-t4.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
