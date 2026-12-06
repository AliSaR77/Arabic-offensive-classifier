"""Guards for files a fresh clone needs and for the model download helper."""

import hashlib
import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "application" / "website"
sys.path.insert(0, str(WEBSITE))

from config import Settings  # noqa: E402


def _load_downloader():
    spec = importlib.util.spec_from_file_location(
        "download_model", ROOT / "scripts" / "download_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_preprocessing_module_is_tracked_and_importable():
    # The file was once git-ignored, which made the model unloadable after cloning.
    assert (WEBSITE / "training_preprocessing.py").is_file()
    module = __import__(Settings().preprocessing_module)
    assert module.PREPROCESSING_VERSION == "sdp2-unified-tweet-model-v1"
    assert module.preprocess_text("  @user  أهلاً\u0640  ") == "USER اهلا"


def _make_bundle(folder: Path, weights: bytes) -> str:
    folder.mkdir(parents=True)
    downloader = _load_downloader()
    for name in downloader.REQUIRED_FILES:
        (folder / name).write_bytes(weights if name == "model.safetensors" else b"{}")
    return hashlib.sha256(weights).hexdigest().upper()


def test_verified_bundle_is_installed(tmp_path):
    downloader = _load_downloader()
    digest = _make_bundle(tmp_path / "src", b"weights")
    target = downloader.verify_and_install(tmp_path / "src", tmp_path / "out", digest)
    assert (target / "model.safetensors").read_bytes() == b"weights"


def test_checksum_mismatch_is_rejected(tmp_path):
    downloader = _load_downloader()
    _make_bundle(tmp_path / "src", b"weights")
    with pytest.raises(downloader.DownloadError):
        downloader.verify_and_install(tmp_path / "src", tmp_path / "out", "0" * 64)
    assert not (tmp_path / "out").exists()


def test_zip_path_traversal_is_rejected(tmp_path):
    downloader = _load_downloader()
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape.txt", "x")
    with pytest.raises(downloader.DownloadError):
        downloader.safe_extract(archive, tmp_path / "dest")


def test_non_https_links_are_rejected(tmp_path):
    downloader = _load_downloader()
    with pytest.raises(downloader.DownloadError):
        downloader.download("http://example.com/x.zip", tmp_path / "x.zip")
