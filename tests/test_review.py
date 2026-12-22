"""A sample clock must not follow a filename onto a different recording."""

import hashlib

import cv2
import numpy as np
import pytest

from core.review import matches_sample, save_image
from core.video import LiveSource


def test_exact_copy_only(tmp_path):
    source = tmp_path / "renamed.mp4"
    source.write_bytes(b"real")
    digest = hashlib.sha256(b"real").hexdigest()
    assert matches_sample(source, digest)
    assert matches_sample(source, digest, size=4)
    assert not matches_sample(source, digest, size=3)
    source.write_bytes(b"fake")
    assert not matches_sample(source, digest, size=4)
    assert not matches_sample(LiveSource(0), digest)
    assert not matches_sample(tmp_path / "missing.mp4", digest)
    assert not matches_sample(tmp_path, digest)


@pytest.mark.parametrize("suffix", [".png", ".jpg"])
def test_save_still(tmp_path, suffix):
    target = tmp_path / "Ảnh kiểm tra" / ("frame" + suffix)
    bgr = np.full((50, 60, 3), (20, 100, 180), dtype=np.uint8)
    assert save_image(target, bgr) == target
    actual = cv2.imdecode(np.frombuffer(target.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_allclose(actual, bgr, atol=2 if suffix == ".jpg" else 0)


def test_bad_image_cannot_overwrite_existing_evidence(tmp_path):
    target = tmp_path / "proof.png"
    target.write_bytes(b"old")
    with pytest.raises(OSError, match="proof.png"):
        save_image(target, np.zeros((0, 0, 3), np.uint8))
    assert target.read_bytes() == b"old"


def test_rejected_encoding_never_creates_a_file(tmp_path, monkeypatch):
    target = tmp_path / "proof.jpg"
    monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    with pytest.raises(OSError, match="proof.jpg"):
        save_image(target, np.zeros((2, 2, 3), np.uint8))
    assert not target.exists()
