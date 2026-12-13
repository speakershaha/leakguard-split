# leakguard-split · v0.2.0

Split by group, time and distance with a scikit-learn cross-validator, or audit an existing split for leakage.

In a [five-fold UCI voice benchmark](benchmarks/README.md), **195/195** validation recordings shared an ID prefix with training data under random row splitting. Grouping by prefix cut that to **0/195**. The same 1-NN pipeline scored **94.36%** and **74.36%**, respectively. These numbers are specific to this dataset. Checks cannot detect relationships missing from the metadata.

[中文](README_CN.md) · [Offline audit example](examples/report/audit.md) · [Benchmark protocol](benchmarks/README.md) · [Changelog](CHANGELOG.md) · [Offline playground](docs/leakguard_playground.html) · [Cite](CITATION.cff)

## 30-second quick start

Run from the checkout with Python 3.10+. Allow extra time for the initial install of NumPy and scikit-learn. The demo runs offline.

```bash
python -m pip install .
leakguard demo --out audit-out/demo
leakguard audit audit-out/demo/demo.csv --gap 1 --radius-km 10 --out audit-out/check
leakguard split audit-out/demo/demo.csv --n-splits 2 --fold 1 --gap 1 --radius-km 10 --out audit-out/fold1
```

Expect `PASS` with exit code `0` three times. Each run prints the checks and writes `audit.json`, `audit.md` and a standalone `audit.html`.
Download and open the [offline playground](docs/leakguard_playground.html) or host it on GitHub Pages.
Switch between four strategies on 24 synthetic frames and adjust the gap and radius. The controls are in Chinese.

The initial random split intentionally fails. Select strategy 4 with the default thresholds to clear all three conflicts.

![The random split shares three sites across training and validation.](docs/leakguard_playground.png)

For perceptual image hashes, install `python -m pip install ".[image]"`.

- CSV audit recognizes UTF-8 headers `group,time,end,lat,lon,label,split`. Supply `split` and at least one metadata dimension.
  Remap any header with options such as `--group site_id --time captured --end stop --lat latitude --lon longitude --label species --split side`.
  Use `train`, `val` or `validation`, and `excluded` for unused rows. Blank mapped values, unknown partitions and missing requested columns are errors.
- Use numeric time and gap in one unit, or ISO dates/timestamps with up to six fractional digits and a gap in seconds.
  Offset-aware times are converted to UTC. Keep them separate from naive times. Window ends are optional.
  Space requires both coordinates and a positive `--radius-km` (alias `--min-spatial-km`). Zero, the default, skips this check.
- Split requires groups. It exports one fold (default 0 of 2). Time triggers forward validation. Use `--panel` for persistent sites.
  The output `split.csv` preserves row order, replaces or adds assignments, and marks unused rows `excluded`.
  **It contains the original data columns.** Keep it private. Re-audit with the same thresholds.

## Five-line quickstart

```python
from leakguard_split import GroupTemporalPurgedSplit, audit_split
X, sites = [[1], [2], [3], [4], [5], [6]], ["A", "A", "B", "B", "C", "C"]
train, val = next(GroupTemporalPurgedSplit(3).split(X, groups=sites))
report = audit_split(train, val, groups=sites, output_dir="audit-out")
print(report.status, report.exit_code)
```

Expect `PASS` with exit code `0` for row and site separation. Open `audit-out/audit.html` locally.
Use a different directory per fold to keep all reports. Without metadata, only row
overlap is checked. Skipped checks are explicitly marked.

## Choose the validation target

| Target | Configuration | Validation coverage |
| --- | --- | --- |
| Unseen entities | `GroupTemporalPurgedSplit(5)` | Each group once. Largest groups assigned first to the lightest fold, ties by input order. |
| Future cohorts | `GroupTemporalPurgedSplit(5, timestamps=t, end_times=end, gap=24)` | Sorted unique start times split into six consecutive blocks. First block warms up training, all later rows are scored once. |
| Future observations at held-out sites | Add `panel=True` with timestamps | Only the matching group fold in each time block is scored. Useful when all sites log continuously. |

Pass `groups` to `split(X, y, groups)`, `GridSearchCV.fit` or `cross_val_score`.
With scikit-learn metadata routing enabled, pass `params={"groups": sites}` to
`cross_val_score`. Metadata must follow the exact row order of X. Rebuild the
splitter after subsetting X. Time modes do not partition every row into validation,
so avoid `cross_val_predict` there.

- All modes exclude every validation group from training within that fold. Groups
  are required. Use one stable key for the entity to generalize to. If device and
  site must each be disjoint, use connected components of their links as keys.
- Time uses closed windows. Keep a training row only if
  **train end + gap < earliest validation start**. Ends default to starts.
  Supply numbers in one unit or NumPy `datetime64` arrays with a `timedelta` or
  `np.timedelta64` gap. Convert time zones to UTC first. Include feature and label
  look-ahead in window ends. For a positive gap, floating-point sums one representable
  step below the validation boundary are conservatively excluded. Use integer ticks
  when timing precision matters. No future training rows are used in time modes.
- Add `coords=lat_lon, min_spatial_km=2` to any mode. Coordinates are per-row
  [latitude, longitude] in degrees. A haversine BallTree drops train rows strictly
  closer than the radius to any validation row. This is a spherical approximation.
- Empty folds raise an error. Inspect sample counts after filtering. There is no
  stratification or automatic relaxation. Run `python examples/stations.py` for a
  complete synchronized-station example.

## Audit a split you already have

```python
from leakguard_split import NearDuplicateGuard, audit_split

guard = NearDuplicateGuard("cosine", threshold=0.999).fit(features)
report = audit_split(train, val, groups=sites, timestamps=t, end_times=end, gap=24,
                     coords=lat_lon, min_spatial_km=2, y=classes, guard=guard,
                     output_dir="audit-out")
raise SystemExit(report.exit_code)
```

Here `features`, `sites`, `t`, `end`, `lat_lon` and `classes` are full-dataset arrays.
Use zero-based integer indices. Fit the guard once in dataset order, then reuse it
with `guard.find(train, val)` or in each audit. Pick one method per guard.

| Method | Input | A cross-fold pair is flagged when |
| --- | --- | --- |
| `content` (default) | Paths or byte strings | SHA-256 digests match |
| `dhash` | Image paths or encoded bytes, requires Pillow | 64-bit difference hashes differ in at most 4 bits by default |
| `cosine` | Dense, finite, nonzero vectors | Similarity ≥ 0.995 by default, with 1e-12 numerical tolerance |

Approximate scans compare all train–validation pairs in blocks of 256 rows per side.
Cost grows with the product of the two fold sizes. Results include the total count
and up to ten row pairs. Calibrate thresholds on your data. Similar backgrounds or
flat images can collide. Review hits before removing data. No files are deleted.

### A CI check you can run now

```bash
leakguard audit examples/contaminated.json --out audit-out
```

The [deliberately contaminated example](examples/contaminated.json) exits **1**.
It shares one camera, violates two window boundaries and flags a similar pair
(1 → 4). Inspect [Markdown](examples/report/audit.md),
[HTML source](examples/report/audit.html) or [JSON](examples/report/audit.json).
JSON accepts numeric time and optional `features` / `cosine_threshold`.
Use Python for byte streams, paths and datetime arrays.

For a warning-only example, run `leakguard audit examples/holdout.csv --group site_id --radius-km 10`.
The [six-row CSV](examples/holdout.csv) passes group, time and distance checks. Its class proportions differ by 50 percentage points, so the command returns **2**.

| Result | Exit | Meaning |
| --- | ---: | --- |
| PASS | 0 | All enabled checks passed |
| WARN | 2 | Class prior total variation exceeds `max_prior_shift` (default 0.10) |
| FAIL | 1 | Shared rows/groups, time or spatial violation, or duplicate hit |
| Input/output error | 3 | CLI could not read, validate or write the audit |

FAIL takes precedence. Class prior shift is half the sum of absolute differences
between train and validation class proportions. Supply classification labels only.
Treat a shift as a reason to investigate. Reports omit raw labels and paths.
These checks cannot detect every leak. Fit learned preprocessing inside each fold
and check feature provenance separately.

**Migrating from 0.1? Swap your WARN and FAIL code checks.** Python reports, CLI and JSON schema 2 use the same mapping.
The old `python -m leakguard_split examples/contaminated.json` still works.
After installation, add this GitHub Actions step with your own CSV path. Any nonzero exit fails the step by default.

```yaml
- name: Audit holdout
  run: leakguard audit data/split.csv --group site_id --radius-km 10 --out audit-out
```

## Three ways validation rows can be exposed

![Validation exposure across recording IDs, spatial buffers and camera bursts](benchmarks/multi_domain_leakage.svg)

Across five random folds, 195/195 recordings shared an ID prefix with training,
509/1,371 validation stations had a training neighbor within 10 km, and 768/816 frames had a training sibling from the same burst.
Grouping by prefix, buffering by distance and grouping by burst respectively brought each count to zero.
With validation stations fixed, the buffer removed 801 training assignments across folds.
These results measure specific exposures under new splits. They say nothing about the source partitions or downstream accuracy.

Run `python benchmarks/multi_domain_leakage.py` for UCI data plus synthetic station and burst examples, saved separately as `*_sample`.
The chart above uses two additional local metadata files. [Protocol and provenance](benchmarks/README.md) · [Counts](benchmarks/multi_domain_leakage.json)

## Real recordings, two evaluation targets

![Accuracy and balanced accuracy for random and group-disjoint folds](benchmarks/random_vs_grouped.svg)

On the [UCI Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons) voice
features, shuffled five-fold validation scored **94.36%** accuracy (184/195).
Holding out recording ID prefixes scored **74.36%** (145/195). All 195 random-fold
predictions had a matching training prefix, versus zero with grouped folds.
Both use the same fold-fitted scaler and 1-nearest neighbor. The 20.00 percentage
point gap is specific to these folds and data. The CSV yields 32 prefixes despite
the catalog narrative describing 31 people. Treat these as ID groups.

```bash
python benchmarks/random_vs_grouped.py
python -m pip install ".[test]"
python -m pytest -q --cov=leakguard_split --cov-branch --cov-report=term-missing
```

[Protocol, data credit and limitations](benchmarks/README.md) · [Fold counts](benchmarks/results.json).
Code under [MIT](LICENSE). Unmodified benchmark CSV by M. Little (2007),
[DOI 10.24432/C59C74](https://doi.org/10.24432/C59C74), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
