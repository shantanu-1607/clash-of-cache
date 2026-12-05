"""Bundle only project source and supplied fixtures for upload to Colab."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ROOT = {"README.md", "requirements.txt", "submission.py", ".python-version",
                ".gitignore", "problem-statement.md", "problem-statement.pdf",
                "evaluation.md", "evaluation.pdf", "public-workloads.json",
                "adapter-canary.json"}


def main():
    destination = ROOT / "dist/drafts-on-two-clocks.zip"
    destination.parent.mkdir(exist_ok=True)
    files = [ROOT / name for name in sorted(ALLOWED_ROOT)]
    for folder in ("benchmark", "scripts", "docs", "notebooks"):
        files += sorted(p for p in (ROOT / folder).rglob("*")
                        if p.is_file() and "__pycache__" not in p.parts
                        and ".ipynb_checkpoints" not in p.parts
                        and p.suffix in {".py", ".json", ".md", ".txt", ".ipynb", ".pdf"})
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path("drafts-on-two-clocks") / path.relative_to(ROOT))
        archive.writestr("drafts-on-two-clocks/results/.gitkeep", "")
    print(destination)
    print(f"Packaged {len(files)} source and fixture files.")


if __name__ == "__main__":
    main()
