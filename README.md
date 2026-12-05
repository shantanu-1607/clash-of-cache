# Drafts on Two Clocks

Single-T4 inference scheduling challenge using the pinned Qwen2.5-1.5B base model.
Current stage: environment setup. `submission.py` is the unchanged organizer stub;
the engine, replay driver, ablation and measured practice results are not implemented.

## Local development

Use Python 3.12. The existing `.venv` is local and excluded from Git.

```sh
source .venv/bin/activate
python scripts/check_environment.py
python -m pip install -r benchmark/requirements.txt
HF_HOME=.cache/huggingface python benchmark/prepare_inputs.py --out public-inputs.json
python scripts/package_project.py
```

CPU tokenization downloads the pinned tokenizer. The official CUDA dependencies
belong on Colab, not on this Mac. If a prescribed dependency or model revision
is unavailable, preserve the pins and ask the organizers for a corrected kit.
`docs/local-requirements.lock.txt` records the installed Mac tokenizer environment;
it is not a replacement for the organizer's Colab CUDA requirements.

## Colab setup

1. Open `notebooks/setup-colab.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** before uploading files.
3. Run the notebook cells in order. Upload `dist/drafts-on-two-clocks.zip`
   when prompted. The archive expands into `/content/drafts-on-two-clocks`.
4. The notebook checks the device, runs the original dependency installer,
   prepares public inputs, and runs a pinned-model smoke test in fresh processes.
5. Keep `environment-t4.json` and `smoke-t4.json` from the downloaded setup evidence
   archive. The smoke test checks loading and cached decode, not oracle correctness.

The model weights require roughly 3 GB plus download/runtime overhead. Colab
storage and variables are temporary; download evidence before disconnecting.
Rerun setup after a new runtime. No GPU benchmark has been measured yet.

## Required runtime

| Component | Organizer requirement |
| --- | --- |
| GPU | One NVIDIA T4, CUDA capability 7.5 |
| Target | Qwen/Qwen2.5-1.5B, FP16 |
| Target revision | `8faed761d45a263340a0528343f099c05c9a4323` |
| PyTorch | `2.12.0+cu126` |
| TorchVision | `0.27.0+cu126` |
| Transformers | `5.15.1` |

## Source material and implementation boundaries

- `problem-statement.md` and `evaluation.md`: full authoritative rules.
- `docs/participant-README.md`: original kit instructions.
- `docs/kit-provenance.json`: source URL and original file hashes.
- `benchmark/`, `submission.py`, workload and canary files: original kit files.
- `notebooks/participant-colab.ipynb`: original notebook, preserved as a reference;
  it assumes the kit is already uploaded, unlike our setup notebook.
- `scripts/` and `notebooks/setup-colab.ipynb`: project setup helpers.
- `results/`: future measured evidence; no fabricated benchmark records.

The environment check verifies the original kit hashes. Intentional changes to
the adapter or organizer-supplied files will require updating that integrity policy
when implementation begins; do not silently rewrite the provenance record.

## First implementation milestone

Implement and verify a single-request greedy loop, then the prescribed FIFO
baseline: up to eight active requests, one token per decoding request in admission
order, then one 128-token chunk for the oldest unfinished prefill, one request per
forward. Preserve exact token budgets, including EOS, and emit host-ready tokens.

Next build the public replay driver and record actual baseline measurements before
optimizing. The eventual submission needs `submission.py`, `requirements.txt`,
`report.pdf`, and `results/practice.json`, plus one reproducible practice command.
The required report's narrative and interpretation must be written by the team.

This setup creates no GitHub repository, commit, or public submission.
