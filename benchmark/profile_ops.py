"""Profile engine operations in a separate, synchronized diagnostic replay."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import torch

from benchmark.metrics import nearest_rank_p95
from benchmark.practice import (
    collect_environment_metadata, expected_outputs, load_json, load_target_context,
    validate_workload, write_json,
)
from benchmark.replay import run_measured_replay, run_warmup
from engine import batching, fifo

NS_PER_MS = 1_000_000


def profile(context, requests, oracle, *, optimized, batched=False, family="pressure"):
    engine_options = {"reduce_intermediate_logits": optimized, "batch_decoders": batched}
    run_warmup(lambda: fifo.FifoEngine(context, **engine_options), device=context.device)
    target = context.target
    original_item = torch.Tensor.item
    original_tolist = torch.Tensor.tolist
    steps, commits = [], {}
    operation = None
    in_forward = False
    origin_ns = 0

    def synchronize():
        if str(context.device).startswith("cuda"):
            torch.cuda.synchronize()

    def timed_phase(name, action, *args, **kwargs):
        # Isolate GPU work in diagnostic runs so intervals do not double-count.
        synchronize()
        started = perf_counter_ns()
        result = action(*args, **kwargs)
        synchronize()
        operation["phase_spans_ns"][name] = [started, perf_counter_ns()]
        return result

    def forward(**kwargs):
        nonlocal in_forward
        in_forward = True
        started = perf_counter_ns()
        try:
            if batched:
                outputs = timed_phase("forward", target, **kwargs)
                first, last = operation["phase_spans_ns"]["forward"]
            else:
                outputs = target(**kwargs)
                synchronize()
                first, last = started, perf_counter_ns()
            operation["forward_ms"] = (last - first) / NS_PER_MS
            return outputs
        finally:
            in_forward = False

    def item(tensor, *args):
        if operation is None or in_forward or (not batched and not tensor.is_cuda):
            return original_item(tensor, *args)
        if batched:
            value = timed_phase("transfer", original_item, tensor, *args)
            first, last = operation["phase_spans_ns"]["transfer"]
        else:
            first = perf_counter_ns()
            value = original_item(tensor, *args)
            last = perf_counter_ns()
        operation["scalar_read_ms"] += (last - first) / NS_PER_MS
        return value

    def tolist(tensor):
        if operation is not None and not in_forward and operation["kind"] == "decode_batch":
            return timed_phase("transfer", original_tolist, tensor)
        return original_tolist(tensor)

    def record_span(name, action):
        def wrapped(*args, **kwargs):
            return timed_phase(name, action, *args, **kwargs)
        return wrapped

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
            if batched:
                row["phase_spans_ns"] = {}
            if kind == "prefill":
                row["intermediate"] = state.prompt_cursor + chunk < len(state.prompt_ids)
            assert row["cache_tokens"] == state.processed_length
            row["start_ns"] = perf_counter_ns()
            operation = row
            try:
                original(state, context, emit, **kwargs)
                synchronize()
            finally:
                operation = None
            row["end_ns"] = perf_counter_ns()
            steps[-1]["operations"].append(row)
        return wrapped

    def record_batch(states, context, emit):
        nonlocal operation
        row = {
            "kind": "decode_batch",
            "request_ids": [state.request_id for state in states],
            "cache_lengths": [state.processed_length for state in states],
            "phase_spans_ns": {},
            "start_ns": perf_counter_ns(),
        }
        operation = row
        try:
            decode_batch(states, context, emit)
            synchronize()
        finally:
            operation = None
        row["end_ns"] = perf_counter_ns()
        steps[-1]["operations"].append(row)

    def timing_boundary(event, timestamp_ns):
        nonlocal origin_ns
        if event == "start":
            origin_ns = timestamp_ns

    class ProfiledEngine(fifo.FifoEngine):
        def step(self, arrivals, emit):
            def timed_emit(request_id, token_id):
                commits.setdefault(request_id, []).append(perf_counter_ns())
                emit(request_id, token_id)

            step = {"operations": [], "start_ns": perf_counter_ns()}
            steps.append(step)
            super().step(arrivals, emit if batched else timed_emit)
            step["end_ns"] = perf_counter_ns()
            step["ready_decoders"] = sum(
                len(op.get("request_ids", ())) if op["kind"] == "decode_batch"
                else int(op["kind"] == "decode") for op in step["operations"]
            )

    decode_batch = fifo.decode_batch
    hooks = [
        patch.object(fifo, "decode_one", record("decode", fifo.decode_one)),
        patch.object(fifo, "prefill_chunk", record("prefill", fifo.prefill_chunk)),
        patch.object(torch.Tensor, "item", item),
    ]
    if batched:
        hooks.extend([
            patch.object(fifo, "decode_batch", record_batch),
            patch.object(batching, "pack_cache_rows", record_span("pack", batching.pack_cache_rows)),
            patch.object(batching, "recover_cache_rows", record_span("recover", batching.recover_cache_rows)),
            patch.object(torch.Tensor, "tolist", tolist),
        ])
    context.target = forward
    try:
        with ExitStack() as stack:
            for hook in hooks:
                stack.enter_context(hook)
            replay = run_measured_replay(
                lambda: ProfiledEngine(context, **engine_options),
                requests, family, device=context.device, skip_warmup=True,
                timing_boundary=timing_boundary,
            )
    finally:
        context.target = target
    if replay.get("status", "ok") != "ok" or replay["token_ids"] != oracle:
        raise RuntimeError(f"Profile replay failed exactness or execution: {replay.get('error')}")
    operations = [op for step in steps for op in step["operations"]]
    counts = Counter(op["kind"] for op in operations)
    assert sum(step["ready_decoders"] for step in steps) == sum(len(ids) - 1 for ids in oracle.values())
    prefill = [op for op in operations if op["kind"] == "prefill"]
    assert counts["prefill"] == sum(
        (len(req["prompt_ids"]) + fifo.PREFILL_CHUNK_SIZE - 1) // fifo.PREFILL_CHUNK_SIZE
        for req in requests
    )
    assert sum(op["intermediate"] for op in prefill) == replay["prefill_counts"]["intermediate_chunks"]
    assert sum(1 if optimized and op["intermediate"] else op["input_tokens"] for op in prefill) == (
        replay["prefill_counts"]["projected_prompt_positions"]
    )
    if batched:
        summary = summarize_current(replay, requests, family, origin_ns, steps, operations, counts)
        return {"summary": summary, "steps": steps, "replay": replay}
    largest_gap, request_id, first, last = max(
        (end - start, req["request_id"], start, end)
        for req in requests if req.get("steady", False)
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


def summarize_current(replay, requests, family, origin_ns, steps, operations, counts):
    commits = replay["commit_ms"]
    arrivals = replay["scheduled_arrival_ms"]
    if family == "pressure":
        primary = "worst_gap"
        steady_ids = [request["request_id"] for request in requests if request.get("steady", False)]
        _, request_id, first_ms, last_ms = max(
            (end - start, request_id, start, end)
            for request_id in steady_ids
            for start, end in zip(commits[request_id], commits[request_id][1:])
        )
    else:
        primary = "p95_ttft"
        ttft = {request_id: times[0] - arrivals[request_id] for request_id, times in commits.items()}
        p95 = nearest_rank_p95(list(ttft.values()))
        request_id = min(request_id for request_id, latency in ttft.items() if latency == p95)
        first_ms, last_ms = arrivals[request_id], commits[request_id][0]
    first, last = (origin_ns + round(ms * NS_PER_MS) for ms in (first_ms, last_ms))

    def intersection_ms(start, end):
        return max(0, min(last, end) - max(first, start)) / NS_PER_MS

    operation_ms = dict.fromkeys(("decode", "decode_batch", "prefill"), 0.0)
    phase_ms = dict.fromkeys(("pack", "forward", "transfer", "recover", "prefill"), 0.0)
    for op in operations:
        span = intersection_ms(op["start_ns"], op["end_ns"])
        operation_ms[op["kind"]] += span
        if op["kind"] == "prefill":
            phase_ms["prefill"] += span
        else:
            for phase, bounds in op["phase_spans_ns"].items():
                phase_ms[phase] += intersection_ms(*bounds)

    return {
        "operation_counts": dict(counts),
        "ready_decoder_steps": dict(Counter(step["ready_decoders"] for step in steps)),
        primary: {
            "request_id": request_id, "ms": last_ms - first_ms, "bounds_ns": [first, last],
            "operation_ms": operation_ms, "phase_ms": phase_ms,
        },
    }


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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--decode-batching", action="store_true")
    modes.add_argument("--current", action="store_true", help="Profile the current batched engine")
    parser.add_argument("--family", choices=("burst", "pressure"), default="pressure")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must name a new diagnostic file")
    if args.family != "pressure" and not args.current:
        parser.error("--family burst requires --current")
    requests = load_json(args.inputs)[args.family]
    validate_workload(args.family, requests)
    context = load_target_context("cuda")
    environment = collect_environment_metadata(context.target, context.device)
    if environment["gpu"].split()[-1] != "T4":
        parser.error("Run the pinned setup on a single hosted T4 first")
    if args.decode_batching:
        return profile_batching(context, requests, environment, args.out)
    oracle = expected_outputs(context, requests)
    result = {"environment": environment, "oracle_token_ids": oracle, "profiles": {}}
    variants = (("optimized", True),) if args.current else (("baseline", False), ("optimized", True))
    for name, optimized in variants:
        measurements = profile(
            context, requests, oracle, optimized=optimized, batched=args.current, family=args.family,
        )
        result["profiles"][name] = measurements
        print(name, measurements["summary"], flush=True)
    write_json(args.out, result)


if __name__ == "__main__":
    raise SystemExit(main())
