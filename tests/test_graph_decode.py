import unittest
from types import SimpleNamespace

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from engine.graph_decode import GraphDecoder, _finish, _project
from engine.graph_prefill import GraphPrefill
from engine.model_ops import decode_one, prefill_chunk
from engine.state import RequestState
from submission import make_engine


def tiny_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        return Qwen2ForCausalLM(Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa",
        )).eval()


class SingletonDecodeTest(unittest.TestCase):
    @torch.inference_mode()
    def test_split_layer_matches_qwen_with_nonempty_cache(self):
        model = tiny_model().model
        layer = model.layers[0]
        ids = torch.tensor([[3, 5, 7, 13]])
        cache = model(input_ids=ids, use_cache=True).past_key_values
        hidden = model.embed_tokens(torch.tensor([[17]]))
        rotation = model.rotary_emb(hidden, torch.tensor([[4]]))
        query, key, value = _project(layer, hidden, rotation)
        keys, values, _ = next(iter(cache))
        attended = torch.nn.functional.scaled_dot_product_attention(
            query, torch.cat([keys, key], dim=-2), torch.cat([values, value], dim=-2),
            scale=layer.self_attn.scaling, enable_gqa=True,
        )
        actual = _finish(layer, hidden, attended.transpose(1, 2).reshape_as(hidden))
        expected = layer(hidden, position_embeddings=rotation, past_key_values=cache)
        self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires a GPU")
    def test_first_prefill_graph_preserves_eager_causal_attention(self):
        target = tiny_model().half().cuda()
        attention = target.model.layers[0].self_attn
        observed = []

        def record_attention_mask(_module, _args, kwargs):
            observed.append((torch.cuda.is_current_stream_capturing(), kwargs["attention_mask"] is None))

        with attention.register_forward_pre_hook(record_attention_mask, with_kwargs=True):
            GraphPrefill(target)

        eager = [uses_native_causal for captured, uses_native_causal in observed if not captured]
        graphs = [uses_native_causal for captured, uses_native_causal in observed if captured]
        self.assertEqual(eager, [True, False])
        self.assertEqual(graphs, [True, False, False, False, False, False])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires a GPU")
    def test_prefix_restore_matches_eager_for_graph_and_short_tail(self):
        context = SimpleNamespace(device="cuda", target=tiny_model().half().cuda(), max_active=8)
        prefiller = GraphPrefill(context.target, reuse_first_chunk=True)
        prefix = [14] * 128
        original = RequestState("original", prefix, 3)
        prefiller.advance(original, lambda *_: None)
        decoder = GraphDecoder(context.target, pinned_inputs=True)
        decoder.decode(original, lambda *_: None)

        for tokens in (prefix + [9], prefix + [11] * 128, prefix + [10] * 640):
            reference = RequestState("reference", tokens, 4)
            candidate = RequestState("candidate", tokens, 4)
            prefiller.restore_first_chunk(candidate)
            self.assertEqual(candidate.prompt_cursor, 128)
            while reference.phase == "prefill":
                prefill_chunk(reference, context, lambda *_: None)
            while candidate.phase == "prefill":
                if len(tokens) - candidate.prompt_cursor >= 128:
                    prefiller.advance(candidate, lambda *_: None)
                else:
                    prefill_chunk(candidate, context, lambda *_: None)
            for _ in range(4):
                self.assertEqual(candidate.pending_token, reference.pending_token)
                if reference.phase == "done":
                    break
                for left, right in zip(reference.kv_cache, candidate.kv_cache, strict=True):
                    for x, y in zip(left[:2], right[:2], strict=True):
                        self.assertTrue(torch.equal(x, y))
                decode_one(reference, context, lambda *_: None)
                decoder.decode(candidate, lambda *_: None)
        self.assertEqual(prefiller.prefix_hits, 3)
        near = RequestState("near", [13, *prefix[1:], 9], 2)
        prefiller.restore_first_chunk(near)
        self.assertEqual(near.prompt_cursor, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires a GPU")
    def test_repeated_capture_releases_old_pools(self):
        context = SimpleNamespace(device="cuda", target=tiny_model().half().cuda(), max_active=8)
        reserved = []
        for _ in range(6):
            engine = make_engine(context, "optimized")
            engine.step([dict(request_id="a", prompt_ids=[14] * 128, output_tokens=2)], lambda *_: None)
            engine.step([], lambda *_: None)
            torch.cuda.synchronize()
            reserved.append(torch.cuda.memory_reserved())
            del engine
        self.assertLessEqual(max(reserved[2:]), max(reserved[:2]) + 16 * 2**20, reserved)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires a GPU")
    def test_graph_reuse_preserves_each_requests_tokens_and_cache(self):
        context = SimpleNamespace(device="cuda", target=tiny_model().half().cuda(), max_active=8)
        engine = make_engine(context, "optimized")
        decoder = engine.decoder
        pairs = []
        for length in (1, 128, 129, 768):
            pair = [RequestState(str(length), [14] * length, 7) for _ in range(2)]
            reference, candidate = pair
            while reference.phase == "prefill":
                prefill_chunk(reference, context, lambda *_: None)
                if length - candidate.prompt_cursor >= 128:
                    engine.prefiller.advance(candidate, lambda *_: None)
                else:
                    prefill_chunk(candidate, context, lambda *_: None)
            self.assertEqual(reference.pending_token, candidate.pending_token)
            pairs.append(pair)

        for _ in range(6):
            for reference, actual in pairs:
                expected_ids, actual_ids = [], []
                decode_one(reference, context, lambda _, token: expected_ids.append(token))
                decoder.decode(actual, lambda _, token: actual_ids.append(token))
                self.assertEqual(actual_ids, expected_ids)
                self.assertEqual(actual.processed_length, reference.processed_length)
                if reference.phase == "done":
                    self.assertIsNone(actual.kv_cache)
                else:
                    for left, right in zip(reference.kv_cache, actual.kv_cache, strict=True):
                        for x, y in zip(left[:2], right[:2], strict=True):
                            self.assertTrue(torch.equal(x, y))
