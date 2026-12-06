"""Write or verify SHA-256 hashes for every tracked public release file."""

from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "project_information" / "MANIFEST.sha256"
MANIFEST_RELATIVE = MANIFEST.relative_to(ROOT).as_posix()


def tracked_files() -> list[tuple[str, str]]:
    result = subprocess.run(
        ["git", "ls-files", "-s", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    entries: list[tuple[str, str]] = []
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        metadata, encoded_path = raw.split(b"\t", 1)
        _, encoded_oid, _ = metadata.split()
        relative = encoded_path.decode("utf-8")
        if relative != MANIFEST_RELATIVE:
            entries.append(
                (PurePosixPath(relative).as_posix(), encoded_oid.decode("ascii"))
            )
    return sorted(entries)


def staged_blobs(entries: list[tuple[str, str]]) -> dict[str, bytes]:
    """Read staged Git blobs in one batch, independent of working-tree endings."""
    request = b"".join(oid.encode("ascii") + b"\n" for _, oid in entries)
    result = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        input=request,
        capture_output=True,
        check=True,
    )
    output = io.BytesIO(result.stdout)

    blobs: dict[str, bytes] = {}
    for relative, oid in entries:
        header = output.readline().decode("ascii").strip().split()
        if len(header) != 3 or header[1] != "blob":
            raise RuntimeError(f"Unable to read staged blob for {relative}: {header}")
        size = int(header[2])
        blobs[relative] = output.read(size)
        if output.read(1) != b"\n":
            raise RuntimeError(f"Malformed git cat-file response for {relative}")
    return blobs


def expected_manifest() -> str:
    entries = tracked_files()
    blobs = staged_blobs(entries)
    return "".join(
        f"{hashlib.sha256(blobs[relative]).hexdigest()}  {relative}\n"
        for relative, _ in entries
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Rewrite the manifest")
    mode.add_argument("--check", action="store_true", help="Verify the current manifest")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    expected = expected_manifest()
    if args.write:
        MANIFEST.write_text(expected, encoding="utf-8", newline="\n")
        print(f"Wrote {MANIFEST.relative_to(ROOT)} with {len(tracked_files())} entries.")
        return 0

    current = MANIFEST.read_text(encoding="utf-8") if MANIFEST.exists() else ""
    if current != expected:
        print("Release manifest is stale. Run: python scripts/release_manifest.py --write")
        return 1
    print(f"Release manifest verified: {len(tracked_files())} tracked files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
