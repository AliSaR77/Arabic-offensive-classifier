"""Fast structural and safety checks for the public research repository."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 95 * 1024 * 1024
TEXT_SUFFIXES = {".md", ".py", ".ps1", ".sh", ".txt", ".yml", ".yaml", ".json", ".csv"}
SECRET_PATTERNS = {
    "OpenAI key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "GitHub token": re.compile(r"\b(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}

def publishable_files():
    """Files Git would publish: tracked or untracked-but-not-ignored.

    Local-only items such as ``.venv`` are ignored by Git, so they are not
    scanned. Falls back to a full walk without Git.
    """
    try:
        listing = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT, check=True, capture_output=True,
        ).stdout
        paths = [ROOT / name.decode("utf-8") for name in listing.split(b"\0") if name]
        return [path for path in paths if path.is_file()]
    except (OSError, subprocess.CalledProcessError):
        return [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]


def is_lfs_tracked(relative):
    """Return True when Git attributes route the file through Git LFS."""
    try:
        result = subprocess.run(
            ["git", "check-attr", "filter", "--", relative.as_posix()],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout.strip()
        return result.endswith(": lfs")
    except (OSError, subprocess.CalledProcessError):
        return False


def main():
    failures = []
    def fail(message):
        failures.append(message)
        print(f"FAIL: {message}")

    required = [
        "README.md", "LICENSE", "CITATION.cff", "CONTRIBUTORS.md",
        "project_information/README.md",
        "project_information/MODEL_CARD.md",
        "project_information/REPRODUCIBILITY.md",
        "project_information/ETHICS_AND_RESPONSIBLE_USE.md",
        "data/manifests/dataset_catalog.csv", "application/website/README.md",
    ]
    for relative in required:
        if not (ROOT / relative).is_file():
            fail(f"missing required file: {relative}")

    experiments = sorted(path for path in (ROOT / "experiments").iterdir() if path.is_dir())
    if len(experiments) != 10:
        fail(f"expected 10 experiment folders, found {len(experiments)}")
    for experiment in experiments:
        if not (experiment / "README.md").is_file():
            fail(f"missing experiment README: {experiment.relative_to(ROOT)}")

    for path in publishable_files():
        relative = path.relative_to(ROOT)
        if path.stat().st_size > MAX_BYTES and not is_lfs_tracked(relative):
            fail(f"file exceeds safe GitHub size: {relative}")
        if path.suffix.lower() == ".ipynb":
            try:
                notebook = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(notebook.get("cells"), list):
                    raise ValueError("missing cells list")
            except Exception as exc:
                fail(f"invalid notebook {relative}: {exc}")
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig", errors="strict")
        except UnicodeDecodeError:
            continue
        if re.search(r"(?i)C:\\Users\\[^\\\s]+", text):
            fail(f"personal absolute path in {relative}")
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                fail(f"possible {label} in {relative}")

    if failures:
        print(f"\nRepository validation failed with {len(failures)} issue(s).")
        return 1
    print(f"Repository validation passed: {len(experiments)} experiment folders checked.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
