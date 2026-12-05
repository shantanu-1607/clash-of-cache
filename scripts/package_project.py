"""Bundle only project source and supplied fixtures for upload to Colab."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ROOT = {"README.md", "requirements.txt", "submission.py", ".python-version",
                ".gitignore", "problem-statement.md", "problem-statement.pdf",
                "evaluation.md", "evaluation.pdf", "public-workloads.json",
                "adapter-canary.json", "decision.md"}
SOURCE_FOLDERS = ("benchmark", "scripts", "docs", "notebooks", "engine", "tests")


def package_project(root: Path, destination: Path) -> int:
    """Create a source bundle independently of the caller's working directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = [root / name for name in sorted(ALLOWED_ROOT)]
    for folder in SOURCE_FOLDERS:
        files += sorted(p for p in (root / folder).rglob("*")
                        if p.is_file() and "__pycache__" not in p.parts
                        and ".ipynb_checkpoints" not in p.parts
                        and p.suffix in {".py", ".json", ".md", ".txt", ".ipynb", ".pdf"})
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path("drafts-on-two-clocks") / path.relative_to(root))
        archive.writestr("drafts-on-two-clocks/results/.gitkeep", "")
    return len(files)


def main():
    destination = ROOT / "dist/drafts-on-two-clocks.zip"
    count = package_project(ROOT, destination)
    print(destination)
    print(f"Packaged {count} source and fixture files.")


if __name__ == "__main__":
    main()
