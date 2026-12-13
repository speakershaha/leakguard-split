"""Offline five-fold exposure benchmark. See README.md for the protocol.

Voice: UCI Parkinsons, M. Little (2007), DOI 10.24432/C59C74, CC BY 4.0.
Stations: local fresh_seed_20261212/split.csv (station_id, lat, lon).
Bursts: local LILA lila_crossloc_probe_20261212/manifest.csv (seq_id).
Neither local CSV states its redistribution license. Use authorized local
copies only. No local records, identifiers, paths or images are exported.
Bundled synthetic station and burst examples below are MIT like the code.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

from leakguard_split import GroupTemporalPurgedSplit, audit_split

HERE = Path(__file__).resolve().parent


def _rows(path, keys):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = csv.DictReader(stream, strict=True)
        return [tuple(row[key] for key in keys) for row in records]


def _exposure(folds, groups, coords):
    hits = removed = 0
    seen = np.zeros(len(groups), dtype=int)
    for train, val in folds:
        seen[val] += 1
        removed += len(groups) - len(train) - len(val)
        if coords is None:
            check = audit_split(train, val, groups=groups).checks[1]
            hits += check.metrics["exposed_rows"]
        else:
            # Space counts the FIRST argument. Count exposed validation rows.
            check = audit_split(val, train, coords=coords, min_spatial_km=10).checks[3]
            hits += check.metrics["violations"]
    if not np.all(seen == 1):
        raise RuntimeError("expected exactly one validation visit per row")
    return {"exposed": hits, "removed_train_assignments": removed}


def compare(groups, coords=None):
    if coords is None:
        random = KFold(5, shuffle=True, random_state=42).split(groups)
    else:
        # A single shuffled station order keeps validation fixed across both arms.
        if len(set(groups)) != len(groups):
            raise ValueError("expected one row per station")
        order = np.random.default_rng(42).permutation(len(groups))
        groups = [groups[i] for i in order]
        coords = [coords[i] for i in order]
        random = GroupTemporalPurgedSplit(5).split(groups, groups=groups)
    isolated = GroupTemporalPurgedSplit(
        5, coords=coords, min_spatial_km=10 if coords is not None else 0
    )
    return {
        "rows": len(groups),
        "groups": len(set(groups)),
        "random": _exposure(random, groups, coords),
        "isolated": _exposure(isolated.split(groups, groups=groups), groups, coords),
    }


def benchmark(stations=None, bursts=None):
    voice = [name.rsplit("_", 1)[0] for (name,) in _rows(HERE / "parkinsons.data", ["name"])]
    local = all(path and path.is_file() for path in (stations, bursts))
    if local:
        points = _rows(stations, ["station_id", "lat", "lon"])
        sequences = [key for (key,) in _rows(bursts, ["seq_id"])]
    else:
        # Ten close pairs, spaced well apart. Each mock burst has three frames.
        points = [(i, 46 + i // 2, -90 + i % 2 * 0.02) for i in range(20)]
        sequences = [i // 3 for i in range(36)]
    return {
        "mode": "local" if local else "sample",
        "voice": compare(voice),
        "stations": compare([p[0] for p in points], [p[1:] for p in points]),
        "bursts": compare(sequences),
    }


def chart(data):
    subtitle = (
        "UCI voice recordings  /  Canadian stations  /  LILA camera frames"
        if data["mode"] == "local"
        else "UCI voice recordings  /  Synthetic stations and bursts  /  Sample run"
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 488" role="img" '
        'aria-labelledby="title desc" font-family="system-ui, sans-serif" fill="#18394a">',
        '<title id="title">Validation rows exposed to training data</title>',
        f'<desc id="desc">{subtitle}. Random rows versus isolation. Lower is better.</desc>',
        '<rect width="860" height="488" rx="16" fill="#f4f8fa"/>',
        '<text x="30" y="43" font-size="26" font-weight="700">How often is validation exposed?</text>',
        f'<text x="30" y="71" font-size="16">{subtitle}</text>',
    ]
    for i, (key, name, method) in enumerate(
        [
            ("voice", "01   Shared recording ID prefix", "Group by ID"),
            ("stations", "02   Training station closer than 10 km", "10 km buffer"),
            ("bursts", "03   Another frame from the same burst", "Group by burst"),
        ]
    ):
        result = data[key]
        y = 114 + i * 112
        parts.append(f'<text x="30" y="{y}" font-weight="700" font-size="18">{name}</text>')
        for j, (kind, label, color) in enumerate(
            [("random", "Random rows", "#b94a23"), ("isolated", method, "#057465")]
        ):
            hits = result[kind]["exposed"]
            n = result["rows"]
            top = y + 13 + 31 * j
            parts.extend(
                [
                    f'<text x="30" y="{top + 16}" font-size="15">{label}</text>',
                    f'<rect x="176" y="{top}" width="450" height="20" rx="4" fill="#e0e9ee"/>',
                    f'<rect x="176" y="{top}" width="{450 * hits / n:.2f}" height="20" rx="4" fill="{color}"/>',
                    f'<text x="827" y="{top + 16}" text-anchor="end" fill="{color}" font-weight="700">'
                    f"{hits:,} / {n:,}   ({hits / n:.1%})</text>",
                ]
            )
    parts.append(
        '<text x="30" y="464" font-size="15">Five folds · one validation visit per row · lower is better · no model scores</text></svg>'
    )
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=Path)
    parser.add_argument("--bursts", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    result = benchmark(args.stations, args.bursts)
    stem = "multi_domain_leakage"
    if result["mode"] == "sample":
        print("Local pair unavailable. Using UCI plus synthetic station and burst examples.")
        stem += "_sample"
    args.out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2) + "\n"
    for ext, content in [(".json", payload), (".svg", chart(result))]:
        path = args.out / (stem + ext)
        path.write_text(content, encoding="utf-8", newline="\n")
        print(path)
    print(payload)


if __name__ == "__main__":
    main()
