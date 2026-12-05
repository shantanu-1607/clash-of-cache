"""Check kit integrity and the synthetic fixture; optionally enforce the T4 runtime."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
EDITABLE_ORGANIZER_FILES = {"submission.py"}


def verify_kit(root: Path) -> dict:
    """Check fixed artifacts; retain original hashes for the editable adapter."""
    provenance = json.loads((root / "docs/kit-provenance.json").read_text())
    changed = []
    editable = {}
    for name, original_sha in provenance["files"].items():
        path = root / name
        if not path.is_file():
            changed.append(name)
            continue
        current_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if name in EDITABLE_ORGANIZER_FILES:
            editable[name] = {
                "status": "unchanged" if current_sha == original_sha else "modified",
                "original_sha256": original_sha,
                "current_sha256": current_sha,
            }
        elif current_sha != original_sha:
            changed.append(name)
    if changed:
        raise RuntimeError(f"Organizer files changed or missing: {changed}")
    return {"kit_integrity": "passed",
            "integrity_scope": "fixed organizer artifacts; editable files must exist",
            "editable_organizer_files": editable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    integrity = verify_kit(ROOT)
    fixture = json.loads((ROOT / "adapter-canary.json").read_text())
    actual = [max(range(len(row)), key=row.__getitem__)
              for row in fixture["next_token_logits"]]
    assert actual == fixture["expected_token_ids"]
    assert len(actual) == fixture["request"]["output_tokens"]
    assert fixture["eos_id"] in actual[:-1]
    info = {"python": platform.python_version(), "platform": platform.platform(),
            **integrity, "synthetic_fixture": "passed",
            "target_revision": TARGET_REVISION, "gpu_verified": False}
    try:
        info["transformers"] = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        info["transformers"] = None
    if args.gpu:
        import torch
        import torchvision
        import transformers
        from transformers import Qwen2ForCausalLM
        assert torch.__version__ == "2.12.0+cu126", torch.__version__
        assert torchvision.__version__ == "0.27.0+cu126", torchvision.__version__
        assert transformers.__version__ == "5.15.1", transformers.__version__
        assert torch.version.cuda == "12.6", torch.version.cuda
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert torch.cuda.get_device_name(0).split()[-1] == "T4"
        assert torch.cuda.get_device_capability(0) == (7, 5)
        assert (torch.tensor([1], device="cuda") + 1).item() == 2
        info.update(gpu_verified=True, gpu=torch.cuda.get_device_name(0),
                    torch=torch.__version__, torchvision=torchvision.__version__,
                    cuda=torch.version.cuda)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print("Environment checks passed. This does not test an inference engine.")


if __name__ == "__main__":
    main()
