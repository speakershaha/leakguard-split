"""Offline comparison using the original UCI Parkinsons voice feature CSV."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from leakguard_split import GroupTemporalPurgedSplit, audit_split

HERE = Path(__file__).resolve().parent
DIGEST = "a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5"


def load(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the unchanged UCI parkinsons.data, including CRLF")
    with path.open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    columns = [k for k in rows[0] if k not in ("name", "status")]
    X = np.array([[float(r[k]) for k in columns] for r in rows])
    y = np.array([int(r["status"]) for r in rows])
    groups = np.array([r["name"].rsplit("_", 1)[0] for r in rows])
    return X, y, groups


def evaluate(X, y, groups, splits):
    predictions = np.full_like(y, -1)
    coverage = np.zeros(len(y), dtype=int)
    folds = []
    for train, val in splits:
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(1, algorithm="brute"))
        model.fit(X[train], y[train])
        predictions[val] = model.predict(X[val])
        coverage[val] += 1
        report = audit_split(train, val, groups=groups)
        overlap = next(c.metrics for c in report.checks if c.name == "Groups")
        folds.append(
            {
                "train": len(train),
                "validation": len(val),
                "correct": int((predictions[val] == y[val]).sum()),
                "shared_groups": overlap["shared_groups"],
                "exposed_rows": overlap["exposed_rows"],
            }
        )
    if not np.all(coverage == 1):
        raise RuntimeError("Every row must be scored exactly once")
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "exposed_rows": sum(fold["exposed_rows"] for fold in folds),
        "folds": folds,
    }


def benchmark():
    X, y, groups = load(HERE / "parkinsons.data")
    random = KFold(5, shuffle=True, random_state=42)
    grouped = GroupTemporalPurgedSplit(5)
    return {
        "source": "https://doi.org/10.24432/C59C74",
        "sha256": DIGEST,
        "rows": len(X),
        "features": X.shape[1],
        "id_prefixes": len(np.unique(groups)),
        "classes": np.bincount(y).tolist(),
        "random": evaluate(X, y, groups, random.split(X)),
        "grouped": evaluate(X, y, groups, grouped.split(X, y, groups)),
    }


def chart(results):
    bars = []
    for i, (metric, title) in enumerate(
        [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy")]
    ):
        y = 110 + i * 136
        delta = (results["random"][metric] - results["grouped"][metric]) * 100
        bars.append(
            f'<text x="30" y="{y}" font-weight="bold">{title}</text>'
            f'<text x="686" y="{y}" text-anchor="end">Gap {delta:+.2f} pp</text>'
        )
        for j, (name, label, color) in enumerate(
            [("random", "Random rows", "#b85327"), ("grouped", "Held-out IDs", "#08776e")]
        ):
            top = y + 16 + j * 36
            score = results[name][metric]
            bars.append(
                f'<text x="30" y="{top + 18}">{label}</text>'
                f'<rect x="166" y="{top}" width="432" height="22" fill="#e7edf2"/>'
                f'<rect x="166" y="{top}" width="{432 * score:.2f}" height="22" fill="{color}"/>'
                f'<text x="686" y="{top + 18}" text-anchor="end">{score:.2%}</text>'
            )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 392" role="img">
<title>Random versus ID-disjoint five-fold validation on UCI Parkinsons</title>
<rect width="720" height="392" rx="12" fill="#fafcfe"/>
<g font-family="Arial, sans-serif" font-size="17" fill="#18364d">
<text x="30" y="41" font-size="24" font-weight="bold">Does the same voice appear in training?</text>
<text x="30" y="70" font-size="16">UCI Parkinsons · 195 recordings · 32 ID prefixes · 5 folds · scaled 1-NN</text>
{chr(10).join(bars)}
<text x="30" y="369" font-size="15">Pooled out-of-fold predictions · Bars span 0–100% · pp = percentage points</text>
</g></svg>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    results = benchmark()
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, content in [
        ("results.json", json.dumps(results, indent=2) + "\n"),
        ("random_vs_grouped.svg", chart(results)),
    ]:
        (args.out / filename).write_text(content, encoding="utf-8", newline="\n")
    for name in ["random", "grouped"]:
        row = results[name]
        print(
            f"{name:8} accuracy {row['accuracy']:.2%}  "
            f"balanced {row['balanced_accuracy']:.2%}  "
            f"seen ID {row['exposed_rows']}/{results['rows']}"
        )


if __name__ == "__main__":
    main()
