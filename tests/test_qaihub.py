"""Tests for core.qaihub that need no network and no real model."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from core import qaihub


def make_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return path


def test_release_url_and_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONFORGE_WEIGHTS_DIR", str(tmp_path))
    url = qaihub.release_url("ddcolor", "v1")
    assert url.endswith("/ddcolor/releases/v1/ddcolor-onnx-float.zip")
    assert qaihub.model_dir("ddcolor", "v1") == tmp_path / "qaihub" / "ddcolor-v1"


def test_safe_extract_refuses_paths_outside(tmp_path):
    archive = make_zip(tmp_path / "bad.zip", {"../evil.txt": b"x"})
    with pytest.raises(ValueError):
        qaihub.safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_fetch_downloads_checks_and_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONFORGE_WEIGHTS_DIR", str(tmp_path / "w"))
    source = make_zip(tmp_path / "src.zip", {"m-onnx-float/m_onnx/m.onnx": b"net",
                                             "m-onnx-float/labels.txt": b"a\nb\n"})
    calls = []

    def fake_download(url, target):
        calls.append(url)
        target.write_bytes(source.read_bytes())

    monkeypatch.setattr(qaihub, "_download", fake_download)
    folder = qaihub.fetch("m", "v9", expected_sha256=qaihub.sha256_of(source))
    assert (folder / qaihub.COMPLETE_MARKER).exists()
    assert qaihub.find_part(folder, "m").read_bytes() == b"net"
    assert qaihub.find_file(folder, "labels.txt").read_bytes() == b"a\nb\n"
    assert qaihub.fetch("m", "v9") == folder
    assert len(calls) == 1


def test_fetch_rejects_checksum_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONFORGE_WEIGHTS_DIR", str(tmp_path / "w"))
    source = make_zip(tmp_path / "src.zip", {"m.onnx": b"net"})
    monkeypatch.setattr(qaihub, "_download",
                        lambda url, target: target.write_bytes(source.read_bytes()))
    with pytest.raises(ValueError):
        qaihub.fetch("m", "v9", expected_sha256="0" * 64)
    assert not qaihub.model_dir("m", "v9").exists()


def test_find_part_needs_exactly_one(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "x.onnx").write_bytes(b"")
    (tmp_path / "b" / "x.onnx").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        qaihub.find_part(tmp_path, "x")
    with pytest.raises(FileNotFoundError):
        qaihub.find_part(tmp_path, "y")


def test_cpu_provider_by_default():
    assert qaihub.onnx_providers("cpu") == ["CPUExecutionProvider"]
