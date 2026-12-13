"""Shared definitions of time, distance and row identity."""

from datetime import timedelta
from math import floor
from numbers import Real

import numpy as np
from sklearn.neighbors import BallTree

EARTH_KM = 6371.0088


def scalar(value, name, *, lo=0, hi=np.inf):
    if (
        isinstance(value, (bool, np.timedelta64))
        or not isinstance(value, Real)
        or not lo <= value <= hi
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite and in [{lo}, {hi}]")
    return value.item() if isinstance(value, np.generic) else value


def indices(values, name, size=None):
    a = np.asarray(values)
    if a.ndim != 1 or not a.size or a.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a nonempty 1D integer index array")
    if a.min() < 0 or int(a.max()) >= (size if size is not None else np.iinfo(np.intp).max):
        raise ValueError(f"{name} out of bounds")
    if np.unique(a).size != a.size:
        raise ValueError(f"repeated indices in {name}")
    return a.astype(np.intp, copy=False)


def labels(values, n, name):
    # Preserve mixed types: np.asarray([1, "1"]) would merge two identifiers.
    a = np.asarray(values, dtype=object)
    if a.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},)")
    table = {}
    codes = np.empty(n, dtype=np.intp)
    for i, item in enumerate(a):
        try:
            if item is None or item != item or (isinstance(item, str) and not item.strip()):
                raise ValueError(f"missing value in {name}")
            if isinstance(item, (float, np.floating)) and not np.isfinite(item):
                raise ValueError(f"non-finite value in {name}")
            codes[i] = table.setdefault(item, len(table))
        except TypeError as exc:
            raise ValueError(f"{name} requires nonmissing hashable labels") from exc
    return codes


def _nanoseconds(a, kind):
    if np.datetime_data(a.dtype)[0] in {"Y", "M"} and kind == "m":
        raise ValueError("use a fixed duration, not months or years")
    message = "times must be nonmissing and representable at ns resolution"
    try:
        out = a.astype("datetime64[ns]" if kind == "M" else "timedelta64[ns]")
        if np.isnat(out).any() or not np.array_equal(out.astype(a.dtype), a):
            raise ValueError(message)
    except OverflowError as exc:
        raise ValueError(message) from exc
    return out.astype(np.int64)


def timeline(timestamps, end_times, gap, n):
    if timestamps is None:
        if end_times is not None or scalar(gap, "gap") != 0:
            raise ValueError("timestamps required with end_times or gap")
        return None
    starts = np.asarray(timestamps)
    ends = starts if end_times is None else np.asarray(end_times)
    if starts.shape != (n,) or ends.shape != (n,):
        raise ValueError(f"timestamps and end_times must have shape ({n},)")
    if starts.dtype.kind == ends.dtype.kind == "M":
        starts, ends = _nanoseconds(starts, "M"), _nanoseconds(ends, "M")
        if isinstance(gap, (timedelta, np.timedelta64)):
            gap = int(_nanoseconds(np.asarray(np.timedelta64(gap)), "m"))
            if gap < 0:
                raise ValueError("gap cannot be negative")
        elif scalar(gap, "gap") != 0:
            raise ValueError("datetime64 requires a timedelta gap")
    else:
        for a in (starts, ends):
            if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
                raise ValueError("use finite numeric times or numpy datetime64 arrays")
        gap = scalar(gap, "gap")
    if np.any(ends < starts):
        raise ValueError("end_times precede timestamps")
    return starts, ends, gap


def before(ends, first_start, gap):
    # Closed windows: even sharing the boundary instant is a violation.
    # Integer separations exceed a real gap iff they exceed floor(gap).
    # Converting nanosecond timestamps to float would lose adjacent instants.
    if first_start.dtype.kind in "iu" and ends.dtype.kind in "iu":
        cutoff = first_start.item() - floor(gap)
        if cutoff <= np.iinfo(ends.dtype).min:
            return np.zeros_like(ends, dtype=bool)
        return ends < cutoff
    if gap == 0:
        return ends < first_start
    # Be conservative when addition lands one float below the boundary
    # (e.g. 0.6 + 0.3). Preserve source precision for single-precision inputs.
    dtype = np.result_type(ends.dtype, first_start.dtype)
    with np.errstate(over="ignore"):
        boundary = np.nextafter(dtype.type(first_start), dtype.type(-np.inf))
        return ends.astype(dtype, copy=False) + dtype.type(gap) < boundary


def locations(coords, radius, n):
    scalar(radius, "min_spatial_km")
    if coords is None:
        if radius:
            raise ValueError("coords required with min_spatial_km")
        return None
    a = np.asarray(coords, dtype=float)
    if a.shape != (n, 2) or not np.isfinite(a).all() or (np.abs(a) > [90, 180]).any():
        raise ValueError("coords must be finite (latitude, longitude) in degrees")
    # Canonicalize equivalent coordinates before measuring tiny separations.
    points = np.deg2rad(a)
    points[a[:, 1] == 180, 1] = -np.pi
    points[np.abs(a[:, 0]) == 90, 1] = 0
    return points


def nearest_km(train_coords, val_coords):
    tree = BallTree(val_coords, metric="haversine")
    return tree.query(train_coords, k=1)[0][:, 0] * EARTH_KM
