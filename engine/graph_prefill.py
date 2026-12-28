"""Capture the six full chunk shapes used by the pinned Qwen2 target."""

import torch
from transformers.cache_utils import DynamicCache

from engine.model_ops import PREFILL_CHUNK_SIZE, commit_token


class GraphPrefill:
    """The FIFO scheduler advances a single prompt until its prefill completes."""

    @torch.inference_mode()
    def __init__(self, target):
        self.target = target
        self.input_ids = torch.zeros((1, PREFILL_CHUNK_SIZE), device=target.device, dtype=torch.long)
        self.chunks = []
        stream = torch.cuda.Stream(device=target.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Each full chunk reads its predecessor's KV at fixed addresses.
            # Retain all the intermediate tensors for the lifetime of these graphs.
            cache = DynamicCache(config=target.config)
            warm = target.model(input_ids=self.input_ids, use_cache=True)
            target.model(input_ids=self.input_ids, past_key_values=warm.past_key_values, use_cache=True)
            for _ in range(768 // PREFILL_CHUNK_SIZE):
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                try:
                    # Eager SDPA uses its native causal path on the first chunk.
                    # Capture would otherwise materialize a mask and change FP16 results.
                    outputs = target.model(
                        input_ids=self.input_ids, past_key_values=cache, use_cache=True,
                        attention_mask={"full_attention": None} if not self.chunks else None,
                    )
                finally:
                    graph.capture_end()
                self.chunks.append((graph, outputs.last_hidden_state, tuple(cache)))
        torch.cuda.current_stream().wait_stream(stream)

    @torch.inference_mode()
    def advance(self, state, emit):
        start = state.prompt_cursor
        end = start + PREFILL_CHUNK_SIZE
        graph, hidden, layers = self.chunks[start // PREFILL_CHUNK_SIZE]
        self.input_ids.copy_(torch.tensor([state.prompt_ids[start:end]]))
        graph.replay()
        state.processed_length = state.prompt_cursor = end
        # Detach from graph storage before a partial final chunk or decoding.
        if len(state.prompt_ids) - end < PREFILL_CHUNK_SIZE:
            state.kv_cache = DynamicCache(layers)
        if end == len(state.prompt_ids):
            logits = self.target.lm_head(hidden)
            commit_token(state, int(logits[0, -1].argmax().item()), emit)
