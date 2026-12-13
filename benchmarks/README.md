# Voice recording benchmark

Run `python benchmarks/random_vs_grouped.py` after installing the checkout. No network,
GPU or extra data is required. Use `--out DIR` to write the SVG and JSON elsewhere.

**Credit and licensing.** Little, M. (2007). [Parkinsons](https://doi.org/10.24432/C59C74)
[Dataset]. UCI Machine Learning Repository. The 40,697-byte `parkinsons.data` is
unchanged from the [UCI archive](https://archive.ics.uci.edu/static/public/174/parkinsons.zip),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), separate from the MIT code.
The chart and aggregates are derived from it. See also Little, McSharry, Hunter and
Ramig, *Suitability of dysphonia measurements for telemonitoring of Parkinson's disease*.

**Data caveat.** The [catalog](https://archive.ics.uci.edu/dataset/174/parkinsons)
header lists 197 instances and its narrative describes 195 recordings from 31 people.
The checked CSV contains 195 rows and 32 distinct prefixes after stripping only the
last recording suffix from `name`. We use these prefixes as observable group keys.
We cannot verify that each maps to a unique person.

**Protocol.** Predict the binary `status` from all 22 numeric voice features. Exclude
`name` and `status` from X. Fit StandardScaler and a brute-force Euclidean 1-nearest
neighbor classifier inside each fold. Compare shuffled five-fold KFold (seed 42)
with deterministic five-fold whole-prefix assignment. No hyperparameter search.
Pool one prediction per recording and compute accuracy and macro recall (balanced
accuracy). Exposed rows count validation recordings with the same ID prefix in train.
Fold sizes, correct counts and overlap counts are in [results.json](results.json).

This small benchmark illustrates a change of evaluation target. Fold composition,
class imbalance and sampling noise can also affect the gap. No time, spatial or image
guard was used here. It is neither a clinical evaluation nor a universal estimate
of leakage bias.

## Multi-domain exposure benchmark

```bash
python benchmarks/multi_domain_leakage.py
python benchmarks/multi_domain_leakage.py --stations path/to/split.csv --bursts path/to/manifest.csv --out audit-out/bench
```

With both inputs, the script writes [multi_domain_leakage.svg](multi_domain_leakage.svg)
and [multi_domain_leakage.json](multi_domain_leakage.json). If either file is absent,
it announces sample mode, uses the same UCI recording IDs and MIT-licensed synthetic
examples (20 stations and 36 frames), and appends `_sample` to avoid replacing the
real outputs. Existing malformed files cause an error when both inputs are present.

The local run uses metadata only. It **repartitions** the rows, ignoring any supplied
split labels. No images, features, station IDs or sequence IDs are distributed here.
The source CSVs do not declare redistribution terms. Their licenses remain unverified.
Use your own authorized copies to reproduce the exact numbers in the same row order.

| Source and selected fields | Five-fold protocol | Exposed validation rows before → after |
| --- | --- | ---: |
| UCI Parkinsons (credit and CC BY 4.0 above), `name` | Shuffled KFold vs whole-prefix grouping | 195 → 0 of 195 |
| Canadian station metadata, `fresh_seed_20261212/split.csv`, `station_id,lat,lon` | One row per station. Shuffle once with NumPy default_rng(42), then assign round-robin via the same splitter twice. Only the second run removes training stations at haversine distance < 10 km from validation. | 509 → 0 of 1,371 |
| LILA camera subset, `lila_crossloc_probe_20261212/manifest.csv`, `seq_id` | Shuffled KFold vs keeping all frames in each of the 272 sequences together | 768 → 0 of 816 |

KFold uses seed 42. Each row is validated once per method. For groups we count a
validation row if its key is also in training. For stations the audit arguments
are reversed solely to count validation rows with any training neighbor inside
the buffer. Training lost 801 of 5,484 row assignments across the five folds.
One station may be removed from multiple folds. The chosen radius is illustrative.
Holding out bursts does not guarantee distinct cameras or sites.
