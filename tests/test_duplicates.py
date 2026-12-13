import sys
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

from leakguard_split import NearDuplicateGuard as Guard
from leakguard_split import audit_split


def test_sha256_streaming_and_path_rename(tmp_path):
    data = b"sensor" * 20000
    path = tmp_path / "renamed"
    path.write_bytes(data)
    guard = Guard().fit([path, data, b"no", data, b"other"])
    matches = guard.find([0, 2], [4, 1, 3])
    assert matches.count == 2
    assert matches.examples == ((0, 1), (0, 3))
    assert guard.find([1, 3], [4]).count == 0
    assert audit_split([0], [1], guard=guard).status == "FAIL"


def png(pixels):
    with BytesIO() as buf:
        Image.fromarray(pixels).save(buf, "PNG")
        return buf.getvalue()


def test_perceptual_image_hash_hamming_boundary(tmp_path):
    pixels = np.tile(np.arange(9, dtype=np.uint8), (8, 1)) * 20
    original = tmp_path / "a.png"
    original.write_bytes(png(pixels))
    changed = pixels.copy()
    changed[0, 0] = 30
    samples = [original, png(changed), png(255 - pixels)]
    guard = Guard("dhash", threshold=1).fit(samples)
    assert guard.find([0], [1, 2]).examples == ((0, 1),)
    assert Guard("dhash", threshold=0).fit(samples).find([0], [1]).count == 0


def test_cosine_boundary_and_scale():
    features = [[1e300, 1e300], [1e-300, 1e-300], [-1, -1], [1, 0]]
    guard = Guard("cosine", threshold=1).fit(features)
    assert guard.find([0], [1, 2, 3]).examples == ((0, 1),)
    assert Guard("cosine", threshold=-1).fit(features).find([0], [1, 2, 3]).count == 3


@pytest.mark.parametrize("method", ["content", "cosine"])
def test_bounded_pair_evidence_including_later_blocks(method):
    data = [b"a"] * 521 if method == "content" else np.ones((521, 3))
    scan = Guard(method).fit(data).find(np.arange(257), np.arange(257, 521))
    assert scan.count == 257 * 264
    assert len(scan.examples) == 10


@pytest.mark.parametrize(
    ("method", "threshold"),
    [
        ("unknown", None),
        ("content", 1),
        ("cosine", np.nan),
        ("cosine", -1.1),
        ("dhash", 2.5),
        ("dhash", 65),
        ("dhash", -1),
    ],
)
def test_invalid_thresholds(method, threshold):
    with pytest.raises(ValueError):
        Guard(method, threshold=threshold)


@pytest.mark.parametrize("samples", [[], [1, 2], [[0, 0]], [[1, np.inf]], [[np.nan]]])
def test_bad_features(samples):
    with pytest.raises(ValueError):
        Guard("cosine").fit(samples)


@pytest.mark.parametrize("samples", [[], b"abc", "filename"])
def test_bad_collection(samples):
    with pytest.raises(ValueError):
        Guard().fit(samples)


def test_failed_refit_does_not_use_stale_state(tmp_path):
    guard = Guard().fit([b"x", b"x"])
    with pytest.raises(FileNotFoundError):
        guard.fit([tmp_path / "missing"])
    with pytest.raises(ValueError, match="fit"):
        guard.find([0], [1])
    with pytest.raises(UnidentifiedImageError):
        Guard("dhash").fit([b"not a png"])


def test_missing_image_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(ImportError, match="image"):
        Guard("dhash").fit([b"abcd"])
