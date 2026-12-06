"""Fetch or copy the authorized model bundle and verify it before use.

Examples (run from the repository root):

    python scripts/download_model.py --from-dir D:\\MARBERTv2_Experiment5_Final
    python scripts/download_model.py --url https://<approved-host>/bundle.zip

The bundle is installed only if ``model.safetensors`` matches the expected
SHA-256 recorded in ``RELEASE.md``.  Nothing is executed from the archive.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = ROOT / "application" / "website" / "models" / "marbertv2_experiment5"
EXPECTED_SHA256 = "E39E6368957AA3F7471110192AAFC667C1BC2AA9F6F6934E419C1ED37909DC24"
REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "model_metadata.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "training_args.bin",
)


class DownloadError(RuntimeError):
    """Raised when the bundle is missing, unsafe or fails verification."""


def sha256_of(path: Path) -> str:
    """Return the upper-case SHA-256 of a file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def safe_extract(archive: Path, destination: Path) -> None:
    """Extract a zip file while refusing any path that escapes ``destination``."""
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (destination / member.filename).resolve()
            if root != target and root not in target.parents:
                raise DownloadError("The archive contains an unsafe path.")
        bundle.extractall(destination)


def locate_bundle(folder: Path) -> Path:
    """Find the folder that holds ``model.safetensors`` (at most two levels deep)."""
    for candidate in [folder, *sorted(p for p in folder.glob("*") if p.is_dir())]:
        if (candidate / "model.safetensors").is_file():
            return candidate
    raise DownloadError("model.safetensors was not found in the bundle.")


def verify_and_install(source: Path, target: Path, expected: str = EXPECTED_SHA256) -> Path:
    """Verify ``source`` and copy its required files into ``target``."""
    bundle = locate_bundle(source)
    missing = [name for name in REQUIRED_FILES if not (bundle / name).is_file()]
    if missing:
        raise DownloadError("The bundle is missing: " + ", ".join(missing))
    actual = sha256_of(bundle / "model.safetensors")
    if actual != expected.upper():
        raise DownloadError(
            "Checksum mismatch for model.safetensors: expected %s, found %s." % (expected.upper(), actual)
        )
    target.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_FILES:
        shutil.copy2(bundle / name, target / name)
    return target


def download(url: str, destination: Path) -> None:
    """Download an HTTPS URL to ``destination``."""
    if urllib.parse.urlparse(url).scheme != "https":
        raise DownloadError("Only HTTPS download links are accepted.")
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as handle:  # noqa: S310
        shutil.copyfileobj(response, handle)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-dir", type=Path, help="Folder that already contains the authorized bundle.")
    source.add_argument("--url", help="HTTPS link to a .zip of the authorized bundle.")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET, help="Install folder.")
    parser.add_argument("--sha256", default=EXPECTED_SHA256, help="Expected SHA-256 of model.safetensors.")
    args = parser.parse_args(argv)
    try:
        if args.from_dir:
            installed = verify_and_install(args.from_dir, args.target, args.sha256)
        else:
            with tempfile.TemporaryDirectory() as scratch:
                archive = Path(scratch) / "bundle.zip"
                download(args.url, archive)
                extracted = Path(scratch) / "bundle"
                extracted.mkdir()
                safe_extract(archive, extracted)
                installed = verify_and_install(extracted, args.target, args.sha256)
    except (DownloadError, OSError, zipfile.BadZipFile) as error:
        print("Model installation failed: %s" % error, file=sys.stderr)
        return 1
    print("Model bundle verified and installed in %s" % installed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
