"""Strict, row-aligned metadata for the command line."""

import csv
import re
from datetime import datetime, timedelta, timezone

import numpy as np

COLUMNS = ("group", "time", "end", "lat", "lon", "label", "split")
DEMO = """group,time,lat,lon,label,split
A,1,48.01,2.0,a,train
A,2,48.01,2.0,b,train
B,3,48.12,2.0,a,train
B,4,48.12,2.0,b,train
C,7,48.25,2.0,a,val
C,8,48.25,2.0,b,val
D,9,48.26,2.0,a,val
D,10,48.26,2.0,b,val
"""


def _times(values, gap):
    # Preserve integral ticks (e.g. adjacent Unix nanoseconds).
    try:
        return [int(v) for v in values], gap
    except ValueError:
        pass
    try:
        return [float(v) for v in values], gap
    except ValueError:
        pass
    if gap < 0 or any(re.search(r"[.,]\d{7}", v) for v in values):
        raise ValueError(
            "ISO times require a nonnegative gap and at most six fractional digits"
        )
    dates = [
        datetime.fromisoformat(v.removesuffix("Z") + ("+00:00" if v.endswith("Z") else ""))
        for v in values
    ]
    if len({d.tzinfo is None for d in dates}) != 1:
        raise ValueError("cannot mix local and offset-aware timestamps")
    if dates[0].tzinfo:
        dates = [d.astimezone(timezone.utc).replace(tzinfo=None) for d in dates]
    return np.array(dates, dtype="datetime64[us]"), timedelta(seconds=gap)


def read_csv(args):
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = [s.strip() for s in next(reader, [])]
        if not header or not all(header) or len(set(header)) != len(header):
            raise ValueError("expected distinct, nonempty CSV headers")
        rows = list(reader)
    if not rows or any(len(row) != len(header) for row in rows):
        raise ValueError("expected data rows with the same width as the header")

    columns = {}
    used = set()
    for field in COLUMNS:
        key = getattr(args, field)
        if key is None and field not in header:
            continue
        if key is None:
            key = field
        if field == "split" and args.command == "split" and key and key not in header:
            continue
        if key not in header:
            raise ValueError(f"column {key!r} not found")
        if key in used:
            raise ValueError(f"column {key!r} was mapped twice")
        used.add(key)
        index = header.index(key)
        values = [row[index].strip() for row in rows]
        if field == "split" and args.command == "split":
            continue  # existing assignments will be replaced in the new file
        if not all(values):
            raise ValueError(f"missing value in {key!r}")
        columns[field] = values

    if args.command == "audit" and not set(columns).difference({"split"}):
        raise ValueError("CSV audit needs metadata in addition to split")
    if ("lat" in columns) != ("lon" in columns):
        raise ValueError("latitude and longitude must be provided together")
    coords = (
        list(zip(columns["lat"], columns["lon"], strict=True)) if "lat" in columns else None
    )
    if "end" in columns and "time" not in columns:
        raise ValueError("end requires time")
    starts = ends = None
    gap = args.gap
    if "time" in columns:
        values, gap = _times(columns["time"] + columns.get("end", []), gap)
        starts = values[: len(rows)]
        if "end" in columns:
            ends = values[len(rows) :]

    metadata = dict(
        groups=columns.get("group"),
        timestamps=starts,
        end_times=ends,
        gap=gap,
        coords=coords,
        min_spatial_km=args.min_spatial_km,
        y=columns.get("label"),
        max_prior_shift=args.max_prior_shift,
    )
    return header, rows, columns.get("split"), metadata


def partition(values):
    if values is None:
        raise ValueError("audit requires a split column")
    sides = np.array([v.lower() for v in values])
    if not np.isin(sides, ["train", "val", "validation", "excluded"]).all():
        raise ValueError("split must be train, val, validation or excluded")
    train = np.flatnonzero(sides == "train")
    val = np.flatnonzero(np.isin(sides, ["val", "validation"]))
    if not train.size or not val.size:
        raise ValueError("need both train and validation rows")
    return train, val


def write_assignments(path, header, rows, key, train, val):
    sides = np.full(len(rows), "excluded", dtype="U8")
    sides[train], sides[val] = "train", "val"
    if key not in header:
        header.append(key)
        for row in rows:
            row.append("")
    index = header.index(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for row, side in zip(rows, sides, strict=True):
            row[index] = side
            writer.writerow(row)
