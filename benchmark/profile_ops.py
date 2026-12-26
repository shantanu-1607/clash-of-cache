"""Profile Pressure operations in a separate, synchronized diagnostic replay."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import torch

from benchmark.practice import (
    collect_environment_metadata, expected_outputs, load_json, load_target_context,
    validate_workload, write_json,
)
from benchmark.replay import run_measured_replay, run_warmup
from engine import fifo

NS_PER_MS = 1_000_000


def profile(context, requests, oracle, *, optimized):
    def factory():
        return fifo.FifoEngine(context, reduce_intermediate_logits=optimized)

    run_warmup(factory, device=context.device)
    target = context.target
    original_item = torch.Tensor.item
    steps, commits = [], {}
    operation = None
    in_forward = False

    def forward(**kwargs):
        nonlocal in_forward
        in_forward = True
        started = perf_counter_ns()
        try:
            outputs = target(**kwargs)
            torch.cuda.synchronize()
            operation["forward_ms"] = (perf_counter_ns() - started) / NS_PER_MS
            return outputs
        finally:
            in_forward = False

    def item(tensor, *args):
        if operation is None or in_forward or not tensor.is_cuda:
            return original_item(tensor, *args)
        started = perf_counter_ns()
        value = original_item(tensor, *args)
        operation["scalar_read_ms"] += (perf_counter_ns() - started) / NS_PER_MS
        return value

    def record(kind, original):
        def wrapped(state, context, emit, **kwargs):
            nonlocal operation
            cache = state.kv_cache
            chunk = min(fifo.PREFILL_CHUNK_SIZE, len(state.prompt_ids) - state.prompt_cursor)
            row = {
                "kind": kind, "request_id": state.request_id,
                "cache_tokens": int(cache.get_seq_length()) if cache is not None else 0,
                "input_tokens": chunk if kind == "prefill" else 1,
                "scalar_read_ms": 0.0,
            }
            if kind == "prefill":
                row["intermediate"] = state.prompt_cursor + chunk < len(state.prompt_ids)
            assert row["cache_tokens"] == state.processed_length
            row["start_ns"] = perf_counter_ns()
            operation = row
            try:
                original(state, context, emit, **kwargs)
                torch.cuda.synchronize()
            finally:
                operation = None
            row["end_ns"] = perf_counter_ns()
            steps[-1]["operations"].append(row)
        return wrapped

    class ProfiledEngine(fifo.FifoEngine):
        def step(self, arrivals, emit):
            def timed_emit(request_id, token_id):
                commits.setdefault(request_id, []).append(perf_counter_ns())
                emit(request_id, token_id)

            step = {"operations": [], "start_ns": perf_counter_ns()}
            steps.append(step)
            super().step(arrivals, timed_emit)
            step["end_ns"] = perf_counter_ns()
            step["ready_decoders"] = sum(op["kind"] == "decode" for op in step["operations"])

    context.target = forward
    try:
        with (
            patch.object(fifo, "decode_one", record("decode", fifo.decode_one)),
            patch.object(fifo, "prefill_chunk", record("prefill", fifo.prefill_chunk)),
            patch.object(torch.Tensor, "item", item),
        ):
            replay = run_measured_replay(
                lambda: ProfiledEngine(context, reduce_intermediate_logits=optimized),
                requests, "pressure", device=context.device, skip_warmup=True,
            )
    finally:
        context.target = target
    if replay.get("status", "ok") != "ok" or replay["token_ids"] != oracle:
        raise RuntimeError(f"Profile replay failed exactness or execution: {replay.get('error')}")
    operations = [op for step in steps for op in step["operations"]]
    counts = Counter(op["kind"] for op in operations)
    assert counts["decode"] == sum(len(ids) - 1 for ids in oracle.values())
    prefill = [op for op in operations if op["kind"] == "prefill"]
    assert counts["prefill"] == sum(
        (len(req["prompt_ids"]) + fifo.PREFILL_CHUNK_SIZE - 1) // fifo.PREFILL_CHUNK_SIZE
        for req in requests
    )
    assert sum(op["intermediate"] for op in prefill) == replay["prefill_counts"]["intermediate_chunks"]
    assert sum(1 if optimized and op["intermediate"] else op["input_tokens"] for op in prefill) == (
        replay["prefill_counts"]["projected_prompt_positions"]
    )
    largest_gap, request_id, first, last = max(
        (end - start, req["request_id"], start, end)
        for req in requests if req["steady"]
        for start, end in zip(commits[req["request_id"]], commits[req["request_id"]][1:])
    )
    between = [
        (op, max(0, min(last, op["end_ns"]) - max(first, op["start_ns"])) / NS_PER_MS)
        for op in operations
    ]
    operation_ms = {
        kind: sum(ms for op, ms in between if op["kind"] == kind)
        for kind in ("decode", "prefill")
    }
    overlap = Counter(step["ready_decoders"] for step in steps)
    serial_upper_ms = 0.0
    for step in steps:
        decode = [
            max(0, min(last, op["end_ns"]) - max(first, op["start_ns"])) / NS_PER_MS
            for op in step["operations"] if op["kind"] == "decode"
        ]
        if decode:
            serial_upper_ms += sum(decode) - max(decode)
    summary = {
        "operation_counts": dict(counts), "ready_decoder_steps": dict(overlap),
        "worst_gap": {
            "request_id": request_id, "ms": largest_gap / NS_PER_MS,
            "bounds_ns": [first, last], "operation_ms": operation_ms,
            "optimistic_decode_overlap_ms": serial_upper_ms,
        },
    }
    return {"summary": summary, "steps": steps, "replay": replay}


def time_decode_group(context, requests, lengths, *, batched):
    from engine.batching import decode_batch
    from engine.model_ops import decode_one, prefill_chunk
    from engine.state import RequestState

    def ignore_token(_request_id, _token_id):
        pass

    states = []
    for index, (request, length) in enumerate(zip(requests, lengths)):
        prompt = request["prompt_ids"]
        prompt = (prompt * ((length + len(prompt) - 1) // len(prompt)))[:length]
        state = RequestState(request["request_id"], prompt, 2 if index == 0 else 4)
        while state.phase == "prefill":
            prefill_chunk(state, context, ignore_token)
        states.append(state)

    steps = []
    for iteration in range(3):
        ready = [state for state in states if state.phase == "decode"]
        if iteration % 2:
            ready.reverse()
        entries = {state.request_id: state.processed_length for state in ready}
        tokens = {}

        def emit(request_id, token_id):
            tokens[request_id] = token_id

        torch.cuda.synchronize()
        start = perf_counter_ns()
        if batched:
            decode_batch(ready, context, emit)
        else:
            for state in ready:
                decode_one(state, context, emit)
        torch.cuda.synchronize()
        elapsed_ms = (perf_counter_ns() - start) / NS_PER_MS
        assert list(entries) == list(tokens)
        assert all(
            (state.phase == "done" and state.kv_cache is None)
            or state.kv_cache.get_seq_length() == state.processed_length
            for state in ready
        )
        steps.append({"histories": entries, "tokens": tokens, "ms": elapsed_ms})
    return steps


def profile_batching(context, requests, environment, out):
    shapes = (
        (3, 5),
        (31, 64, 127, 129),
        (63, 129, 257, 384, 511, 640, 767, 768),
    )
    report = {"environment": environment, "cases": []}
    for lengths in shapes:
        case = {"prompt_lengths": lengths, "rounds": []}
        report["cases"].append(case)
        for index in range(3):
            order = ("serial", "batched") if index % 2 == 0 else ("batched", "serial")
            runs = {
                name: time_decode_group(context, requests, lengths, batched=name == "batched")
                for name in order
            }
            case["rounds"].append(runs)
            for step, (serial, batched) in enumerate(zip(runs["serial"], runs["batched"], strict=True)):
                assert serial["histories"] == batched["histories"]
                for request_id, expected in serial["tokens"].items():
                    actual = batched["tokens"][request_id]
                    if actual != expected:
                        case["first_difference"] = {
                            "request_id": request_id, "round": index + 1, "decode_step": step + 1,
                            "expected": expected, "actual": actual, "histories": serial["histories"],
                        }
                        write_json(out, report)
                        print(f"Token mismatch: {case['first_difference']}", flush=True)
                        return 1
            write_json(out, report)

        timings = {
            name: median(sum(step["ms"] for step in run[name]) for run in case["rounds"])
            for name in ("serial", "batched")
        }
        print(f"{len(lengths)} rows: all tokens exact; median total ms {timings}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--decode-batching", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must name a new diagnostic file")
    requests = load_json(args.inputs)["pressure"]
    validate_workload("pressure", requests)
    context = load_target_context("cuda")
    environment = collect_environment_metadata(context.target, context.device)
    if environment["gpu"].split()[-1] != "T4":
        parser.error("Run the pinned setup on a single hosted T4 first")
    if args.decode_batching:
        return profile_batching(context, requests, environment, args.out)
    oracle = expected_outputs(context, requests)
    result = {"environment": environment, "oracle_token_ids": oracle, "profiles": {}}
    for name, optimized in (("baseline", False), ("optimized", True)):
        measurements = profile(context, requests, oracle, optimized=optimized)
        result["profiles"][name] = measurements
        print(name, measurements["summary"], flush=True)
    write_json(args.out, result)


if __name__ == "__main__":
    raise SystemExit(main())
