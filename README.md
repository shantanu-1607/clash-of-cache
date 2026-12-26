# Clash of Cache

A FIFO scheduler for Qwen2.5-1.5B with batched decoding on one NVIDIA T4.
The optimized engine batches only requests that are already ready to decode.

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
revision `61d4e9af2c43ec67167333a5d9306f17a77d86f8`. The run verified
the organizer kit and synthetic canary on the Mac, then verified the pinned
runtime in Colab and used the practice supervisor and worker from that
revision. The JSON records the two preflight checks and source hashes.
A second clean extraction reproduced all token sequences and passed the
same timing guards.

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

- [Adapter](submission.py) creates a fresh engine for each run. The baseline
  uses serial decoding and full prompt logits. Optimized and ablation both
  project only one position on intermediate prompt chunks. Only optimized
  batches ready decoders.
- [FIFO](engine/fifo.py) admits up to eight requests in arrival order and
  snapshots ready decoders. Each gets one token in that step before the
  oldest prefill advances by up to 128 tokens. Finished slots refill on the
  next step.
- [Cache packing](engine/batching.py) left-pads histories, masks the padding, and
  supplies per-request logical positions. It emits tokens in the original ready
  order and recovers separately owned cache suffixes for surviving requests.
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
```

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
