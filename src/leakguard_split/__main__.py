"""Audit a split, export one cross-validation fold, or generate an offline demo."""

import argparse
import csv
import json
import sys
from itertools import islice
from pathlib import Path

from ._csv import COLUMNS, DEMO, partition, read_csv, write_assignments
from .audit import audit_split
from .duplicates import NearDuplicateGuard
from .split import GroupTemporalPurgedSplit


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(3, f"{self.prog}: {message}\n")


def _parser():
    parser = Parser(prog="leakguard", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("audit", "check a split in CSV or JSON"),
        ("split", "export and audit one zero-based fold from CSV"),
        ("demo", "write a small passing CSV and its reports"),
    ):
        cmd = commands.add_parser(name, help=help_text, allow_abbrev=False)
        cmd.add_argument("--out", type=Path, default=Path("audit-out"), help="output directory")
        if name == "demo":
            continue
        cmd.add_argument("input", type=Path)
        for field in COLUMNS:
            cmd.add_argument(
                f"--{field}", metavar="COLUMN", help=f"CSV column (default {field})"
            )
        cmd.add_argument("--gap", type=float, help="input time units or seconds for ISO dates")
        cmd.add_argument("--min-spatial-km", "--radius-km", type=float, help="buffer in km")
        cmd.add_argument("--max-prior-shift", type=float, help="class balance limit (0.1)")
        if name == "split":
            cmd.add_argument("--n-splits", type=int, default=2)
            cmd.add_argument("--fold", type=int, default=0)
            cmd.add_argument(
                "--panel", action="store_true", help="hold out sites by time block"
            )
    return parser


def _json(args):
    if any(getattr(args, key) is not None for key in COLUMNS):
        raise ValueError("column options require CSV")
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not {"train_idx", "val_idx"} <= data.keys():
        raise ValueError("expected a JSON object with train_idx and val_idx")
    unknown = set(data) - {
        "train_idx",
        "val_idx",
        "groups",
        "timestamps",
        "end_times",
        "gap",
        "coords",
        "min_spatial_km",
        "y",
        "max_prior_shift",
        "features",
        "cosine_threshold",
    }
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    for key in ("gap", "min_spatial_km", "max_prior_shift"):
        if getattr(args, key) is not None:
            data[key] = getattr(args, key)
    guard = None
    if "features" in data:
        guard = NearDuplicateGuard("cosine", threshold=data.pop("cosine_threshold", None))
        guard.fit(data.pop("features"))
    elif "cosine_threshold" in data:
        raise ValueError("cosine_threshold requires features")
    return audit_split(**data, guard=guard)


def _csv(args):
    for key, default in (("gap", 0), ("min_spatial_km", 0), ("max_prior_shift", 0.1)):
        if getattr(args, key) is None:
            setattr(args, key, default)
    header, rows, sides, metadata = read_csv(args)
    if args.command == "audit":
        return audit_split(*partition(sides), **metadata)

    if not 0 <= args.fold < args.n_splits:
        raise ValueError("fold must be in [0, n_splits)")
    params = {
        k: metadata[k] for k in ("timestamps", "end_times", "gap", "coords", "min_spatial_km")
    }
    cv = GroupTemporalPurgedSplit(args.n_splits, panel=args.panel, **params)
    folds = cv.split(rows, groups=metadata["groups"])
    train, val = next(islice(folds, args.fold, None))
    report = audit_split(train, val, **metadata)
    args.out.mkdir(parents=True, exist_ok=True)
    write_assignments(args.out / "split.csv", header, rows, args.split or "split", train, val)
    return report


def _run(args):
    if args.command == "demo":
        args.out.mkdir(parents=True, exist_ok=True)
        sample = args.out / "demo.csv"
        sample.write_text(DEMO, encoding="utf-8", newline="\n")
        args = _parser().parse_args(
            ["audit", str(sample), "--gap", "1", "--radius-km", "10", "--out", str(args.out)]
        )
    targets = ["audit.json", "audit.md", "audit.html"]
    if args.command == "split":
        targets.append("split.csv")
    if any(args.input.resolve() == (args.out / name).resolve() for name in targets):
        raise ValueError("choose a separate output directory to avoid overwriting the input")
    if args.command == "audit" and args.input.suffix.lower() != ".csv":
        return _json(args)
    return _csv(args)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in ("audit", "split", "demo", "-h", "--help"):
        argv.insert(0, "audit")  # v0.1 positional JSON
    args = _parser().parse_args(argv)
    try:
        report = _run(args)
        report.write(args.out)
    except (OSError, ValueError, TypeError, OverflowError, csv.Error) as exc:
        print(f"Invalid audit input or output: {exc}", file=sys.stderr)
        return 3
    print(
        f"{report.status}  train={report.n_train}  validation={report.n_val}  exit={report.exit_code}"
    )
    for check in report.checks:
        print(f"  {check.status:4}  {check.name:14}  {check.detail}")
    print(f"Reports: {args.out / 'audit.json'} | audit.md | audit.html")
    if args.command == "split":
        print(f"Fold {args.fold}: {args.out / 'split.csv'}")
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
