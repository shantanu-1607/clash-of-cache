"""Replay Qwen2's fixed-shape singleton operations around variable-length SDPA."""

from contextlib import contextmanager

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from engine.model_ops import commit_token


def _project(layer, hidden, rotation):
    attention = layer.self_attn
    norm = layer.input_layernorm(hidden)
    shape = (1, 1, -1, attention.head_dim)
    query = attention.q_proj(norm).view(shape).transpose(1, 2)
    key = attention.k_proj(norm).view(shape).transpose(1, 2)
    value = attention.v_proj(norm).view(shape).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, *rotation)
    return query, key, value


def _finish(layer, hidden, attended):
    hidden = hidden + layer.self_attn.o_proj(attended)
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


class ReservedDecodeCache:
    """Request-owned KV capacity with views limited to the unpadded history."""

    def __init__(self, cache, capacity):
        self.layers = []
        for keys, values, _ in cache:
            key_storage = keys.new_empty((*keys.shape[:-2], capacity, keys.shape[-1]))
            value_storage = values.new_empty((*values.shape[:-2], capacity, values.shape[-1]))
            length = keys.shape[-2]
            key_storage[..., :length, :].copy_(keys)
            value_storage[..., :length, :].copy_(values)
            self.layers.append((key_storage, value_storage, length))

    def update(self, key, value, index):
        keys, values, length = self.layers[index]
        end = length + 1
        keys[..., length:end, :].copy_(key)
        values[..., length:end, :].copy_(value)
        self.layers[index] = (keys, values, end)
        return keys[..., :end, :], values[..., :end, :]

    def __iter__(self):
        for keys, values, length in self.layers:
            yield keys[..., :length, :], values[..., :length, :], None


class GraphDecoder:
    """One engine owns the graphs and their scratch tensors. KV stays per request."""

    @torch.inference_mode()
    def __init__(self, target, *, reserve_kv=False, pinned_inputs=False):
        self.reserve_kv = reserve_kv
        model = target.model
        self.layers = model.layers
        self.inputs = torch.zeros((2, 1, 1), dtype=torch.long, device=target.device)
        self.host_inputs = torch.empty((2, 1, 1), dtype=torch.long, pin_memory=True) if pinned_inputs else None
        self.host_input_values = self.host_inputs.numpy().reshape(-1) if self.host_inputs is not None else None
        self.attended = model.embed_tokens.weight.new_zeros((1, 1, model.config.hidden_size))
        self.graphs = []
        self.projections = []
        # Graphs capture addresses. Keep each cross-graph residual alive.
        self.residuals = []
        stream = torch.cuda.Stream(device=target.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            token, position = self.inputs.unbind()
            # Warm the CUDA libraries on the capture stream using dummy data.
            target(input_ids=token, use_cache=False)
            with self._capture():
                hidden = model.embed_tokens(token)
                self.rotation = model.rotary_emb(hidden, position)
                self.projections.append(_project(self.layers[0], hidden, self.rotation))
            for index, layer in enumerate(self.layers):
                self.residuals.append(hidden)
                with self._capture():
                    hidden = _finish(layer, hidden, self.attended)
                    if index + 1 < len(self.layers):
                        self.projections.append(_project(self.layers[index + 1], hidden, self.rotation))
                    else:
                        self.result = target.lm_head(model.norm(hidden))[0, -1].argmax()
        torch.cuda.current_stream().wait_stream(stream)

    @contextmanager
    def _capture(self):
        graph = torch.cuda.CUDAGraph()
        self.graphs.append(graph)
        graph.capture_begin()
        try:
            yield
        finally:
            graph.capture_end()

    @torch.inference_mode()
    def decode(self, state, emit):
        # Keep the same unpadded, causal-mask-free singleton SDPA as Qwen2.
        if self.host_input_values is None:
            self.inputs.copy_(torch.tensor([state.pending_token, state.processed_length]).view(2, 1, 1))
        else:
            # The previous result.item() waited for replay before this buffer is reused.
            self.host_input_values[0] = state.pending_token
            self.host_input_values[1] = state.processed_length
            self.inputs.copy_(self.host_inputs, non_blocking=True)
        if self.reserve_kv and not isinstance(state.kv_cache, ReservedDecodeCache):
            capacity = state.processed_length + state.output_budget - state.emitted_count
            state.kv_cache = ReservedDecodeCache(state.kv_cache, capacity)
        for index, (query, key, value) in enumerate(self.projections):
            self.graphs[index].replay()
            keys, values = state.kv_cache.update(key, value, index)
            attention = self.layers[index].self_attn
            output = torch.nn.functional.scaled_dot_product_attention(
                query, keys, values, scale=attention.scaling,
                enable_gqa=attention.num_key_value_groups > 1,
            )
            self.attended.copy_(output.transpose(1, 2).reshape_as(self.attended))
        self.graphs[-1].replay()
        state.processed_length += 1
        commit_token(state, int(self.result.item()), emit)
