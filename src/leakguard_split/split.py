"""Deterministic group and time cross-validation."""

from numbers import Integral

import numpy as np
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils.validation import check_consistent_length

from ._validation import before, labels, locations, nearest_km, timeline


def _fold_ids(codes, k):
    """Greedily assign whole groups, largest first, ties by first appearance."""
    counts = np.bincount(codes)
    if counts.size < k:
        raise ValueError("need at least n_splits distinct groups")
    loads = np.zeros(k, dtype=np.intp)
    assigned = np.empty(len(counts), dtype=np.intp)
    for group in np.argsort(-counts, kind="stable"):
        fold = loads.argmin()
        assigned[group] = fold
        loads[fold] += counts[group]
    return assigned[codes]


class GroupTemporalPurgedSplit(BaseCrossValidator):
    """Split row-aligned metadata into group-disjoint folds.

    Without timestamps, hold out each group once. With timestamps, use the
    first of n_splits + 1 successive blocks of unique starts as warm-up.
    Train only where end_times + gap < first validation start and remove
    validation groups. panel=True reserves one group fold per time block
    and only scores those groups in that block. No randomization.

    Parameters
    ----------
    n_splits : int, default=5
        Number of validation folds (at least two).
    timestamps, end_times : 1D array-like, optional
        Numeric or numpy datetime64 window boundaries. Ends default to starts.
    gap : number or timedelta, default=0
        Strict pre-validation embargo in time units, or duration for datetimes.
    coords : array-like of shape (n_samples, 2), optional
        Latitude, longitude in degrees.
    min_spatial_km : float, default=0
        Drop training samples closer than this to any validation sample.
    panel : bool, default=False
        For synchronized observations from persistent groups. Requires time.
    """

    __metadata_request__split = {"groups": True}

    def __init__(
        self,
        n_splits=5,
        *,
        timestamps=None,
        end_times=None,
        gap=0,
        coords=None,
        min_spatial_km=0,
        panel=False,
    ):
        if not isinstance(n_splits, Integral) or n_splits < 2:
            raise ValueError("n_splits must be an integer >= 2")
        if not isinstance(panel, bool) or (panel and timestamps is None):
            raise ValueError("panel must be boolean and requires timestamps if enabled")
        self.n_splits = int(n_splits)
        self.timestamps = timestamps
        self.end_times = end_times
        self.gap = gap
        self.coords = coords
        self.min_spatial_km = min_spatial_km
        self.panel = panel

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return the number of validation folds."""
        return self.n_splits

    def split(self, X, y=None, groups=None):
        """Yield train and validation indices in original row order."""
        if groups is None:
            raise ValueError("groups are required")
        check_consistent_length(X, y, groups)
        n = len(groups)
        codes = labels(groups, n, "groups")
        times = timeline(self.timestamps, self.end_times, self.gap, n)
        points = locations(self.coords, self.min_spatial_km, n)
        if times is None or self.panel:
            folds = _fold_ids(codes, self.n_splits)
        if times is not None:
            starts, ends, gap = times
            unique = np.unique(starts)
            if unique.size <= self.n_splits:
                raise ValueError("need at least n_splits + 1 distinct timestamps")
            blocks = np.array_split(unique, self.n_splits + 1)[1:]

        for i in range(self.n_splits):
            if times is None:
                val = np.flatnonzero(folds == i)
                train = np.flatnonzero(folds != i)
            else:
                block = blocks[i]
                held = (starts >= block[0]) & (starts <= block[-1])
                if self.panel:
                    held &= folds == i
                val = np.flatnonzero(held)
                if not val.size:
                    raise ValueError(f"fold {i}: empty validation panel")
                past = before(ends, starts[val].min(), gap)
                train = np.flatnonzero(past & ~np.isin(codes, codes[val]))
            if train.size and self.min_spatial_km:
                distances = nearest_km(points[train], points[val])
                train = train[distances >= self.min_spatial_km]
            if not train.size:
                raise ValueError(
                    f"fold {i}: empty training set after filtering; "
                    "check groups, panel mode, gap and spatial buffer"
                )
            yield train, val
