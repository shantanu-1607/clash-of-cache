import unittest

import torch
from transformers.cache_utils import DynamicCache

from engine.batching import pack_cache_rows, recover_cache_rows
from engine.state import RequestState


def make_state(request_id, length, offset):
    layers = []
    for layer in range(2):
        keys = torch.arange(6 * length).reshape(1, 2, length, 3) + offset + layer * 100
        layers.append((keys, -keys - 1))
    return RequestState(
        request_id, [7] * length, 4, phase="decode", processed_length=length,
        pending_token=9, kv_cache=DynamicCache(layers),
    )


def append_tokens(cache, batch_size):
    appended = []
    for layer in range(len(cache)):
        keys = torch.arange(batch_size * 6).reshape(batch_size, 2, 1, 3) + 900 + layer * 100
        values = -keys - 1
        cache.update(keys, values, layer)
        appended.append((keys, values))
    return appended


class CacheRowsTest(unittest.TestCase):
    def assert_recovered(self, state, recovered, appended, row):
        self.assertEqual(recovered.get_seq_length(), state.processed_length + 1)
        for source, destination, new in zip(state.kv_cache, recovered, appended, strict=True):
            for index in (0, 1):
                expected = torch.cat((source[index], new[index][row:row + 1]), dim=-2)
                torch.testing.assert_close(destination[index], expected)

    def test_unequal_rows_and_explicit_mapping(self):
        short, long = make_state("short", 3, 20), make_state("long", 5, 200)
        for states in ((short, long), (long, short)):
            with self.subTest(order=[state.request_id for state in states]):
                packed = pack_cache_rows(states)
                self.assertEqual([row.request_id for row in packed.rows], [s.request_id for s in states])
                self.assertEqual(packed.position_ids.tolist(), [[s.processed_length] for s in states])
                self.assertEqual(packed.attention_mask.int().tolist(), [
                    [0, 0, 1, 1, 1, 1] if s is short else [1, 1, 1, 1, 1, 1] for s in states
                ])
                for layer in packed.cache:
                    self.assertTrue(all(tensor[states.index(short), :, :2].count_nonzero() == 0
                                        for tensor in layer[:2]))
                appended = append_tokens(packed.cache, len(states))
                recovered = recover_cache_rows(packed, packed.cache, {"short", "long"})
                for row, state in enumerate(states):
                    self.assert_recovered(state, recovered[state.request_id], appended, row)

    def test_finishing_row_regroup_and_singleton(self):
        retired, survivor = make_state("retired", 5, 200), make_state("survivor", 3, 20)
        packed = pack_cache_rows((retired, survivor))
        appended = append_tokens(packed.cache, 2)
        recovered = recover_cache_rows(packed, packed.cache, {"survivor"})
        self.assertEqual(list(recovered), ["survivor"])
        self.assert_recovered(survivor, recovered["survivor"], appended, 1)
        survivor.kv_cache = recovered["survivor"]
        survivor.processed_length += 1
        singleton = pack_cache_rows((survivor,))
        self.assertEqual(singleton.attention_mask.int().tolist(), [[1] * 5])
        self.assertEqual(singleton.position_ids.tolist(), [[4]])
        new = make_state("new", 6, 400)
        regrouped = pack_cache_rows((survivor, new))
        self.assertEqual(regrouped.position_ids.tolist(), [[4], [6]])

    def test_cache_storage_is_independent(self):
        first, second = make_state("first", 3, 20), make_state("second", 5, 200)
        packed = pack_cache_rows((first, second))
        append_tokens(packed.cache, 2)
        recovered = recover_cache_rows(packed, packed.cache, {"first", "second"})
        for source, combined, target, sibling in zip(
            first.kv_cache, packed.cache, recovered["first"], recovered["second"], strict=True
        ):
            for index in (0, 1):
                before = [x[index].clone() for x in (source, combined, sibling)]
                target[index].zero_()
                for layer, original in zip((source, combined, sibling), before, strict=True):
                    torch.testing.assert_close(layer[index], original)


class BatchedForwardTest(unittest.TestCase):
    def test_matches_independent_qwen2_decode_and_retires_finished_row(self):
        from types import SimpleNamespace

        from transformers import Qwen2Config, Qwen2ForCausalLM

        from engine.batching import decode_batch
        from engine.model_ops import decode_one, prefill_chunk

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(43)
            target = Qwen2ForCausalLM(Qwen2Config(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa",
            )).eval()
        context = SimpleNamespace(device="cpu", target=target)

        def initial_states():
            states = [RequestState("a", [3, 5, 7], 2), RequestState("b", [1, 4, 8, 9, 10], 3)]
            for state in states:
                prefill_chunk(state, context, lambda *_: None)
            return states

        reference, batched = initial_states(), initial_states()
        expected, actual = [], []
        for state in reference:
            decode_one(state, context, lambda rid, token: expected.append((rid, token)))
        decode_batch(batched, context, lambda rid, token: actual.append((rid, token)))
        self.assertEqual(actual, expected)
        self.assertEqual(batched[0].phase, "done")
        self.assertIsNone(batched[0].kv_cache)
        self.assertIsNone(batched[0].pending_token)
        self.assertEqual(batched[1].processed_length, 6)
        for single, grouped in zip(reference[1].kv_cache, batched[1].kv_cache, strict=True):
            for tensor, packed in zip(single[:2], grouped[:2], strict=True):
                torch.testing.assert_close(tensor, packed, atol=1e-5, rtol=1e-4)
        decode_one(reference[1], context, lambda rid, token: expected.append((rid, token)))
        decode_batch(batched[1:], context, lambda rid, token: actual.append((rid, token)))
        self.assertEqual(actual, expected)
        self.assertEqual(batched[1].phase, "done")
