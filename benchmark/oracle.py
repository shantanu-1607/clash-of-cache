import torch

@torch.inference_mode()
def greedy_oracle(
    target,
    device: str,
    prompt_ids: list[int],
    output_budget: int,
) -> list[int]:
    if not prompt_ids:
        raise ValueError("the prompt should contain atleast 1 token")

    if output_budget < 1:
        raise ValueError("the budget must be atleast 1")

    target.eval()
    cache = None

    #Read the complete prompt in chunks of up to 128 tokens
    for start in range(0, len(prompt_ids), 128):
        chunk = prompt_ids[start:start + 128]

        input_ids = torch.tensor(
            [chunk],
            dtype = torch.long,
            device = device,
        )

        outputs = target(
            input_ids = input_ids,
            past_key_values = cache,
            use_cache = True,
            return_dict = True,
        )

        cache = outputs.past_key_values

    # Read the complete prompt in chunks of up to 128 tokens
    first_token = int(outputs.logits[0,-1, :].argmax().item())
    generated = [first_token]

    # Produce exactly the remaining number of output tokens.
    for _ in range(output_budget - 1):
        input_ids = torch.tensor(
            [[generated[-1]]],
            dtype=torch.long,
            device=device,
        )

        outputs = target(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )

        cache = outputs.past_key_values

        token_id = int(outputs.logits[0, -1, :].argmax().item())
        generated.append(token_id)

    return generated

