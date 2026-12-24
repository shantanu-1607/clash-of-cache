from __future__ import annotations

import unittest

from benchmark.oracle import greedy_oracle
from engine.model_ops import decode_one, prefill_chunk
from engine.state import RequestState
from tests.test_fifo import FakeTarget, make_context


class ProjectionSpy(FakeTarget):
    def __init__(self):
        super().__init__()
        self.projections = []

    def __call__(self, input_ids, past_key_values=None, use_cache=False, return_dict=False, **kwargs):
        result = super().__call__(input_ids, past_key_values, use_cache, return_dict)
        self.projections.append((input_ids.shape[1], kwargs.copy()))
        if kwargs:
            assert kwargs == {"logits_to_keep": 1}
            result.logits = result.logits[:, -1:, :]
        return result


class TestPrefillPolicy(unittest.TestCase):
    def test_uses_reduced_logits_only_for_nonfinal_chunks(self):
        for length in (1, 127, 128, 129, 256, 257, 768):
            prompt = [i % 15 for i in range(length)]
            chunks = [min(128, length - i) for i in range(0, length, 128)]
            for budget in (1, 3):
                with self.subTest(length=length, budget=budget):
                    expected = greedy_oracle(FakeTarget(), "cpu", prompt, budget)
                    for reduced in (False, True):
                        spy = ProjectionSpy()
                        context = make_context(spy)
                        state = RequestState(request_id="r", prompt_ids=prompt, output_budget=budget)
                        observed = []

                        def emit(_rid, token):
                            observed.append(token)

                        for index, size in enumerate(chunks):
                            prefill_chunk(state, context, emit, reduce_intermediate_logits=reduced)
                            kwargs = {"logits_to_keep": 1} if reduced and index < len(chunks) - 1 else {}
                            self.assertEqual(spy.projections[-1], (size, kwargs))
                            if index < len(chunks) - 1:
                                self.assertEqual(observed, [])
                                self.assertEqual(state.kv_cache.get_seq_length(), state.prompt_cursor)
                        while state.phase == "decode":
                            self.assertEqual(state.pending_token, observed[-1])
                            self.assertEqual(state.kv_cache.get_seq_length(), length + len(observed) - 1)
                            decode_one(state, context, emit)
                            self.assertEqual(spy.projections[-1], (1, {}))
                        self.assertEqual(observed, expected)
                        self.assertEqual(state.phase, "done")
                        self.assertIsNone(state.kv_cache)
                        self.assertIsNone(state.pending_token)
