from dataclasses import dataclass, field
from typing import Literal, Sequence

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

    memo_key: tuple[int, ...] | None = None
    cached_output: Sequence[int] | None = None
    followers: list["RequestState"] = field(default_factory=list)
    cached_this_step: int = 0
    generated: list[int] = field(default_factory=list)
