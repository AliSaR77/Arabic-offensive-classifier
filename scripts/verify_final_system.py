"""Run the public checks that support the final-system rubric evidence."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(label: str, command: list[str]) -> None:
    print(f"\n== {label} ==")
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    run(
        "Repository structure and safety",
        [sys.executable, "scripts/validate_repository.py"],
    )
    run(
        "Release integrity manifest",
        [sys.executable, "scripts/release_manifest.py", "--check"],
    )
    run(
        "Python source compilation",
        [
            sys.executable,
            "-m",
            "compileall",
            "-q",
            "scripts",
            "application/website",
            "experiments",
        ],
    )
    run(
        "Website regression suite",
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "application/website/tests",
            "--basetemp",
            ".pytest-tmp",
        ],
    )
    print("\nFinal-system public verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
