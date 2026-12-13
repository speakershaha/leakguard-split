# Changelog

## Unreleased

- Add software citation metadata, bilingual quick starts and explicit Python 3.12 and 3.13 CI coverage.

## 0.2.0 · 2026-12-12

- **Breaking change for CI** — FAIL now exits 1 and WARN exits 2. PASS stays 0. Invalid arguments, inputs and output errors exit 3. Update scripts matching v0.1 codes. The Python report and JSON schema v2 follow the same mapping. FAIL takes precedence over WARN.
- Install the `leakguard` console command with `audit`, `split` and `demo`. The original positional JSON command still works. CSV accepts named columns, numeric ticks or ISO timestamps, optional window ends and excluded rows.
- Export one fold to CSV in input order. Re-audit it with the original thresholds. See per-check findings in the terminal and in JSON, Markdown and offline HTML.
- Add a five-fold exposure benchmark for voice IDs, stations within 10 km and camera bursts. The portable run uses UCI voice data and synthetic station and burst examples. Local manifests stay outside the repository.
- Add a self-contained playground with four strategies and live time and distance controls.
- Normalize equivalent longitudes at the antimeridian and poles. Expand CI and regression tests for CSV, geography, scikit-learn pipelines and the playground.

## 0.1.0 · 2026-12-12

Initial local implementation of group-disjoint and forward-time splits, geographic buffering, duplicate checks, offline reports and the UCI recording benchmark.
