"""Synchronized stations, two neighboring sites, closed windows in hours."""

from pathlib import Path

import numpy as np

from leakguard_split import GroupTemporalPurgedSplit, audit_split


def main():
    starts = np.repeat(np.arange(12) * 6, 4)
    stations = np.tile(["A", "B", "C", "D"], 12)
    coords = np.tile([[35, 100], [35, 100.001], [36, 100], [37, 100]], (12, 1))
    metadata = dict(
        timestamps=starts, end_times=starts + 4, gap=2, coords=coords, min_spatial_km=1
    )
    cv = GroupTemporalPurgedSplit(2, panel=True, **metadata)
    X = starts.reshape(-1, 1)
    for fold, (train, val) in enumerate(cv.split(X, groups=stations)):
        result = audit_split(
            train,
            val,
            groups=stations,
            **metadata,
            output_dir=Path("audit-out") / f"fold-{fold}",
        )
        print(f"Fold {fold}: {result.status} ({len(train)} train, {len(val)} validation)")
        if result.exit_code:
            raise SystemExit(result.exit_code)


if __name__ == "__main__":
    main()
