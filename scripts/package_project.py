"""Bundle only project source and supplied fixtures for upload to Colab."""
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ROOT = {"README.md", "requirements.txt", "submission.py", ".python-version",
                ".gitignore", "problem-statement.md", "problem-statement.pdf",
                "evaluation.md", "evaluation.pdf", "public-workloads.json",
                "adapter-canary.json", "decision.md"}
SOURCE_FOLDERS = ("benchmark", "scripts", "docs", "notebooks", "engine", "tests")


SOURCE_REVISION_FILE = "source-revision.json"


def source_revision(root: Path) -> dict[str, str | bool | None]:
    """Identify the source checkout, or reuse metadata from an extracted archive."""
    git_dir = root / ".git"
    if git_dir.exists():
        try:
            def git(*args: str) -> str:
                return subprocess.run(
                    ["git", *args], cwd=root, capture_output=True, check=True, text=True
                ).stdout.strip()

            return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}
        except (OSError, subprocess.CalledProcessError):
            pass
    else:
        try:
            data = json.loads((root / SOURCE_REVISION_FILE).read_text(encoding="utf-8"))
            commit = data["git_commit"]
            if (
                isinstance(commit, str) and len(commit) == 40
                and all(char in "0123456789abcdef" for char in commit)
                and type(data["git_dirty"]) is bool
            ):
                return {"git_commit": commit, "git_dirty": data["git_dirty"]}
        except (OSError, KeyError, TypeError, ValueError):
            pass
    return {"git_commit": None, "git_dirty": None}


def package_project(root: Path, destination: Path) -> int:
    """Create a source bundle independently of the caller's working directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = [root / name for name in sorted(ALLOWED_ROOT)]
    for folder in SOURCE_FOLDERS:
        files += sorted(p for p in (root / folder).rglob("*")
                        if p.is_file() and "__pycache__" not in p.parts
                        and ".ipynb_checkpoints" not in p.parts
                        and p.suffix in {".py", ".json", ".md", ".txt", ".ipynb", ".pdf"})
    revision = source_revision(root)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path("drafts-on-two-clocks") / path.relative_to(root))
        archive.writestr("drafts-on-two-clocks/results/.gitkeep", "")
        archive.writestr(
            f"drafts-on-two-clocks/{SOURCE_REVISION_FILE}", json.dumps(revision) + "\n"
        )
    return len(files)


def main():
    destination = ROOT / "dist/drafts-on-two-clocks.zip"
    count = package_project(ROOT, destination)
    print(destination)
    print(f"Packaged {count} source and fixture files.")


if __name__ == "__main__":
    main()
