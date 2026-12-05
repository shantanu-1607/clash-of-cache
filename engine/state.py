from dataclasses import dataclass
from typing import Literal

Phase = Literal["prefill", "decode", "done"]

@dataclass
class RequestState:
    request_id: str
    prompt_ids: list[int]
    output_budget: int

    phase: Phase = "prefill"
    prompt_cursor: int = 0
    emitted_count: int = 0

    kv_cache: object | None = None
    processed_length: int = 0
    pending_token: int | None = None

    