# Clash of Cache

A FIFO scheduler for Qwen2.5-1.5B on one NVIDIA T4. The engine uses CUDA
graphs to reduce launch overhead while preserving single-request tensor
shapes and the actual length of each attention history.

## Reproduce the public practice

Use a clean checkout and the complete organizer kit in an authorized Google
Colab runtime. Select **Runtime → Change runtime type → T4 GPU**. From the
project root, install the pinned runtime and prepare the public requests:

```sh
python benchmark/setup_t4.py
python scripts/check_environment.py --gpu
python benchmark/prepare_inputs.py --out public-inputs.json
```

Run all three variants over both public workloads, with three measured
replays per variant:

```sh
python -m benchmark.practice --inputs public-inputs.json --trials 3 --out results/practice.json
```

The runner writes a separate progress journal and checks each emitted token
against a request-by-request greedy oracle. Download the raw evidence before
releasing the runtime. To verify it on the Mac, use the same generated inputs:

```sh
.venv/bin/python -B -m benchmark.verify_results --inputs public-inputs.json --results results/practice.json
```

The checked-in [raw evidence](results/practice.json) comes from clean
revision `0fb6cc5ecccc0084b249e6ebceb1202fc55a85af`. The run verified
the organizer kit and synthetic canary on the Mac, then verified the pinned
runtime in Colab and used the practice supervisor and worker from that
revision. The JSON records the two preflight checks and source hashes.
The verifier checks the schedules, token counts and timing guards. The
practice runner generates an independent serial oracle before measurement.

## Runtime pins

| Component | Required version |
| --- | --- |
| GPU | One NVIDIA T4, CUDA capability 7.5 |
| Target | Qwen/Qwen2.5-1.5B, FP16, SDPA |
| Target revision | `8faed761d45a263340a0528343f099c05c9a4323` |
| PyTorch | `2.12.0+cu126` |
| TorchVision | `0.27.0+cu126` |
| Transformers | `5.15.1` |

## Engine and measurement

- [Adapter](submission.py) creates a fresh engine and fresh graph buffers
  per replay. Before CUDA capture it releases unused allocator blocks from
  retired graph pools. The baseline advances every ready request by one token
  with eager forwards and uses full prompt logits. The other two variants share
  the same prefill policy and decode window. The ablation replaces graph
  decoding with ordinary eager decoding.
- [Scheduler](engine/fifo.py) admits up to eight requests in arrival order.
  Optimized and ablation advance up to four oldest ready decoders. If work
  is queued, one more decoder gets a turn when it has fewer tokens left
  than any of those four. This can free a slot sooner. The oldest unfinished
  prompt then advances by one chunk. Slots refill at the next step.
  Newer streams can still wait longer for their second token.
- [Prefill](engine/graph_prefill.py) processes full 128-token chunks in
  order, skipping the vocabulary projection on intermediate chunks. Only
  the oldest unfinished prompt uses the graph scratch space. Its KV tensors
  are copied into a request-owned DynamicCache before a partial final chunk
  or decoding. The last chunk uses the original full-width projection.
- [Decode](engine/graph_decode.py) replays the projections, rotary embedding,
  normalization and MLP at the original singleton shapes. Each layer appends
  one key and value to that request’s cache. SDPA runs eagerly on the exact
  history length. The final graph takes the greedy argmax. Each token is
  emitted synchronously and EOS counts toward the full output budget.
  CPU checks use the eager path. Run the GPU parity tests with
  `python -m unittest tests.test_graph_decode` on the pinned T4.
- [Replay](benchmark/replay.py) gives each measured attempt a separate warmup,
  resets peak GPU allocation, and records the scheduled arrival and each
  synchronous token callback relative to replay start. The raw entry for each
  workload, variant, and trial contains the request-keyed token and timing
  maps plus peak allocated MiB. These are public practice measurements.

## Live-check rehearsal

After setting up the pinned T4 and generating the public inputs, run one
optimized replay per workload on a short practice fixture:

```sh
python -m benchmark.rehearsal
python -m benchmark.practice --inputs results/rehearsal-inputs.json --variants optimized --trials 1 --out results/rehearsal.json
python -m benchmark.inspect_trace --inputs results/rehearsal-inputs.json --results results/rehearsal.json
```

The last command checks every token against the stored oracle, validates the
arrival schedule and reports the callbacks behind p95 TTFT and the steady
gap. Token numbers start at one. The largest gap on the other requests is
shown separately. To inspect the public comparison, run
`python -m benchmark.inspect_trace` and repeat with `--variant ablation`.

Inspect `workloads.<family>.optimized.trials[0]` for emitted token IDs,
scheduled arrivals and callback timestamps. Compare with
`oracle_token_ids.<family>`. The fixture uses four short Burst requests and
four Pressure streams that trigger two long prompts. Use the organizers'
fixture when it is supplied for the live check.

## Local checks

Use Python 3.12 with the benchmark requirements in a local virtual environment:

```sh
python -m pip install torch -r benchmark/requirements.txt -r requirements.txt
python scripts/check_environment.py
python -m unittest discover -s tests
```

The unit tests use PyTorch. Use the appropriate local build on the Mac and
the pinned CUDA build from the setup script on Colab.

## Models and libraries

- [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) supplies the target model and tokenizer.
- [Transformers](https://github.com/huggingface/transformers) supplies the Qwen2 model implementation and DynamicCache.
- [PyTorch](https://pytorch.org/) supplies tensor operations, CUDA execution and scaled dot-product attention.
- IICPC supplied the practice workload fixtures and adapter specification.
