"""Cross-boundary duplicate detection without retaining raw media."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from ._validation import indices, scalar


@dataclass(frozen=True)
class DuplicateScan:
    """All matching pair count and at most ten (train, validation) row pairs."""

    method: str
    threshold: float | int
    count: int
    examples: tuple[tuple[int, int], ...]


def _digest(item):
    if isinstance(item, bytes):
        return sha256(item).digest()
    digest = sha256()
    with Path(item).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.digest()


def _dhash(item):
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise ImportError("install leakguard-split[image] for dhash") from exc
    with Image.open(BytesIO(item) if isinstance(item, bytes) else item) as image:
        gray = (
            ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        )
        pixels = np.asarray(gray)
        return np.packbits(pixels[:, 1:] > pixels[:, :-1])


_BITS = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


class NearDuplicateGuard:
    """Fit once in dataset order and scan arbitrary row-index splits.

    content: SHA-256 equality on file paths or bytes.
    dhash: 64-bit image difference hash, Hamming distance <= threshold (4).
    cosine: finite nonzero feature rows, similarity >= threshold (0.995).
    """

    def __init__(self, method="content", *, threshold=None):
        if method not in ("content", "dhash", "cosine"):
            raise ValueError("method must be content, dhash or cosine")
        if method == "content":
            if threshold is not None:
                raise ValueError("content uses exact matches only")
            threshold = 0
        elif method == "cosine":
            threshold = scalar(
                0.995 if threshold is None else threshold, "threshold", lo=-1, hi=1
            )
        else:
            threshold = scalar(4 if threshold is None else threshold, "threshold", hi=64)
            if not isinstance(threshold, int):
                raise ValueError("dhash threshold must be an integer")
        self.method = method
        self.threshold = threshold
        self._data = None

    def fit(self, samples):
        """Index paths/bytes or normalize a dense feature matrix. Return self."""
        self._data = None
        if self.method == "cosine":
            data = np.asarray(samples, dtype=float)
            if data.ndim != 2 or not data.size or not np.isfinite(data).all():
                raise ValueError("expected a nonempty, finite feature matrix")
            # Scale first so even very large finite features cannot overflow.
            scale = np.max(np.abs(data), axis=1, keepdims=True)
            if (scale == 0).any():
                raise ValueError("cosine similarity is undefined for zero vectors")
            data = data / scale
            data /= np.linalg.norm(data, axis=1, keepdims=True)
        else:
            if isinstance(samples, (str, bytes)):
                raise ValueError("pass a sequence of paths or byte strings")
            encode = _digest if self.method == "content" else _dhash
            encoded = [encode(item) for item in samples]
            if not encoded:
                raise ValueError("samples cannot be empty")
            data = encoded if self.method == "content" else np.stack(encoded)
        self._data = data
        return self

    @property
    def n_samples(self):
        if self._data is None:
            raise ValueError("call fit before scanning")
        return len(self._data)

    def find(self, train_idx, val_idx):
        """Count all cross-fold hits. Storage for approximate scans is bounded."""
        train = indices(train_idx, "train_idx", self.n_samples)
        val = indices(val_idx, "val_idx", self.n_samples)
        count, examples = 0, []
        if self.method == "content":
            by_hash = defaultdict(list)
            for j in val:
                by_hash[self._data[j]].append(int(j))
            for i in train:
                hits = by_hash.get(self._data[i], ())
                count += len(hits)
                examples.extend((int(i), j) for j in hits[: 10 - len(examples)])
        else:
            for a in range(0, len(train), 256):
                left = train[a : a + 256]
                for b in range(0, len(val), 256):
                    right = val[b : b + 256]
                    mask = self._compare(self._data[left], self._data[right])
                    count += int(mask.sum())
                    if len(examples) < 10:
                        for i, j in np.argwhere(mask)[: 10 - len(examples)]:
                            examples.append((int(left[i]), int(right[j])))
        return DuplicateScan(self.method, self.threshold, count, tuple(examples))

    def _compare(self, left, right):
        if self.method == "cosine":
            # Absorb roundoff for identical unit vectors at a cutoff of 1.
            return left @ right.T >= self.threshold - 1e-12
        xor = left[:, None, :] ^ right[None, :, :]
        return _BITS[xor].sum(axis=2) <= self.threshold
