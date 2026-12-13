"""Independent split checks. Findings never include group or class names."""

from collections import Counter

import numpy as np
from sklearn.utils.validation import check_consistent_length

from ._validation import before, indices, labels, locations, nearest_km, scalar, timeline
from .report import AuditReport, Check


def audit_split(
    train_idx,
    val_idx,
    *,
    groups=None,
    timestamps=None,
    end_times=None,
    gap=0,
    coords=None,
    min_spatial_km=0,
    guard=None,
    y=None,
    max_prior_shift=0.1,
    output_dir=None,
):
    """Check an arbitrary pair of positional index arrays against full-length metadata.

    A shared row/group, temporal or spatial violation, or duplicate pair fails.
    Total variation of class proportions above max_prior_shift warns. Omitted
    dimensions are explicitly skipped. Invalid input raises ValueError.
    With output_dir, write audit.html, audit.md and audit.json.
    """
    check_consistent_length(groups, timestamps, end_times, coords, y)
    n = next(
        (len(a) for a in (groups, timestamps, end_times, coords, y) if a is not None), None
    )
    if guard is not None:
        if n is not None and n != guard.n_samples:
            raise ValueError("guard and metadata lengths differ")
        n = guard.n_samples
    train = indices(train_idx, "train_idx", n)
    val = indices(val_idx, "val_idx", n)
    shared = np.intersect1d(train, val)
    checks = [
        Check(
            "Rows",
            "FAIL" if shared.size else "PASS",
            f"{shared.size} indices on both sides",
            {"overlap": int(shared.size), "examples": shared[:10].tolist()},
        )
    ]
    if groups is None:
        checks.append(Check("Groups"))
    else:
        codes = labels(groups, n, "groups")
        common = np.intersect1d(codes[train], codes[val])
        exposed_rows = val[np.isin(codes[val], common)]
        exposed = len(exposed_rows)
        checks.append(
            Check(
                "Groups",
                "FAIL" if common.size else "PASS",
                f"{common.size} shared groups, {exposed} validation rows affected",
                {
                    "shared_groups": int(common.size),
                    "exposed_rows": exposed,
                    "examples": exposed_rows[:10].tolist(),
                },
            )
        )

    times = timeline(timestamps, end_times, gap, n)
    if times is None:
        checks.append(Check("Time"))
    else:
        starts, ends, duration = times
        first = starts[val].min()
        late = ~before(ends[train], first, duration)
        reversed_rows = int((starts[train] >= first).sum())
        unit = "ns" if np.asarray(timestamps).dtype.kind == "M" else "input units"
        checks.append(
            Check(
                "Time",
                "FAIL" if late.any() else "PASS",
                f"{late.sum()} train windows violate gap {duration} {unit}, "
                f"{reversed_rows} start at/after validation",
                {
                    "violations": int(late.sum()),
                    "nonpast_starts": reversed_rows,
                    "gap": duration,
                    "unit": unit,
                    "examples": train[late][:10].tolist(),
                },
            )
        )

    points = locations(coords, min_spatial_km, n)
    if points is None or not min_spatial_km:
        checks.append(Check("Space", detail="Requires coordinates and a positive radius"))
    else:
        km = nearest_km(points[train], points[val])
        close = km < min_spatial_km
        checks.append(
            Check(
                "Space",
                "FAIL" if close.any() else "PASS",
                f"{close.sum()} train rows inside {min_spatial_km:g} km, "
                f"nearest {km.min():.4g} km",
                {
                    "violations": int(close.sum()),
                    "nearest_km": float(km.min()),
                    "min_spatial_km": float(min_spatial_km),
                    "examples": train[close][:10].tolist(),
                },
            )
        )

    if guard is None:
        checks.append(Check("Duplicates"))
    else:
        scan = guard.find(train, val)
        checks.append(
            Check(
                "Duplicates",
                "FAIL" if scan.count else "PASS",
                f"{scan.count} matching pairs ({scan.method}, cutoff {scan.threshold})",
                {
                    "pairs": scan.count,
                    "method": scan.method,
                    "threshold": scan.threshold,
                    "examples": list(map(list, scan.examples)),
                },
            )
        )

    limit = scalar(max_prior_shift, "max_prior_shift", hi=1)
    if y is None:
        checks.append(Check("Class balance"))
    else:
        classes = labels(y, n, "y")
        a, b = Counter(classes[train]), Counter(classes[val])
        # Keep counts integral until the final division, including at the limit.
        diff = sum(abs(a[c] * len(val) - b[c] * len(train)) for c in a.keys() | b.keys())
        tv = diff / (2 * len(train) * len(val))
        checks.append(
            Check(
                "Class balance",
                "WARN" if tv > limit else "PASS",
                f"Total variation {tv:.2%}, limit {limit:.2%}",
                {"total_variation": tv, "max_prior_shift": limit},
            )
        )

    report = AuditReport(len(train), len(val), tuple(checks))
    if output_dir is not None:
        report.write(output_dir)
    return report
