import json
import runpy
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from sklearn import config_context
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from leakguard_split import GroupTemporalPurgedSplit, audit_split

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
SCRIPT = BENCH / "multi_domain_leakage.py"


@pytest.mark.parametrize(
    ("a", "b", "km"),
    [
        ((90, 179), (90, 0), 0),
        ((-90, -179), (-90, 15), 0),
        ((10, -180), (10, 180), 0),
        ((0, -180), (0, 0), np.pi * 6371.0088),
        ((90, 0), (-90, 180), np.pi * 6371.0088),
        ((0, 179.999), (0, -179.999), 0.22239016),
        ((0, 0), (0, 90), np.pi * 6371.0088 / 2),
    ],
)
def test_extreme_geography(a, b, km):
    coords = np.array([a, b], dtype=float)
    coords.setflags(write=False)
    for pair in (coords, coords[::-1]):
        check = audit_split([0], [1], coords=pair, min_spatial_km=1e-13).checks[3]
        assert check.metrics["nearest_km"] == pytest.approx(km, abs=1e-14 if km == 0 else 1e-8)
        assert check.status == ("FAIL" if km == 0 else "PASS")


@pytest.mark.parametrize("routing", [True, False])
@pytest.mark.parametrize("panel", [True, False])
def test_cross_val_pipeline_gap_space_and_groups(routing, panel):
    t = np.repeat(np.arange(12), 6)
    sites = np.tile(np.arange(6), 12)
    groups = sites if panel else t
    X = (3 * t + sites).reshape(-1, 1)
    y = 1.5 * X[:, 0] + 7
    lon = np.array([0.0, 0.01, 1.0, 2.0, 3.0, 4.0])[sites] if panel else t
    coords = np.column_stack([np.zeros(len(t)), lon])
    params = dict(timestamps=t, gap=1, coords=coords, min_spatial_km=10)
    cv = GroupTemporalPurgedSplit(3, panel=panel, **params)
    for train, val in cv.split(X, y, groups):
        assert audit_split(train, val, groups=groups, **params).status == "PASS"
    with config_context(enable_metadata_routing=routing):
        options = {"params": {"groups": groups}} if routing else {"groups": groups}
        scores = cross_val_score(
            make_pipeline(StandardScaler(), LinearRegression()),
            X,
            y,
            cv=cv,
            error_score="raise",
            **options,
        )
    np.testing.assert_allclose(scores, [1, 1, 1])


def test_offline_fallback_and_no_overwrite(tmp_path, monkeypatch, capsys):
    stem = "multi_domain_leakage"
    target = tmp_path / (stem + ".svg")
    target.write_text("local", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--out", str(tmp_path), "--stations", "absent"]
    )
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert "synthetic" in capsys.readouterr().out
    assert target.read_text(encoding="utf8") == "local"
    result = json.loads((tmp_path / f"{stem}_sample.json").read_text(encoding="utf8"))
    assert result["mode"] == "sample"
    for k in ("voice", "stations", "bursts"):
        assert result[k]["random"]["exposed"] > result[k]["isolated"]["exposed"] == 0
    assert result["stations"]["isolated"]["removed_train_assignments"] > 0
    ElementTree.parse(tmp_path / f"{stem}_sample.svg")


def test_local_metadata_mode_and_chart(tmp_path):
    bench = runpy.run_path(str(SCRIPT))
    stations = tmp_path / "stations.csv"
    frames = tmp_path / "frames.csv"
    stations.write_text(
        "station_id,lat,lon\n" + "".join(f"SITE{i},0,{i}\n" for i in range(10)), encoding="utf8"
    )
    frames.write_text(
        "seq_id\n" + "".join(f"BURST{i}\n" * 3 for i in range(10)), encoding="utf8"
    )
    result = bench["benchmark"](stations, frames)
    assert result["mode"] == "local"
    assert result["stations"]["random"]["exposed"] == 0
    assert result["bursts"]["random"]["exposed"] > 0
    assert result["bursts"]["isolated"]["exposed"] == 0
    for name in ("BURST0", "SITE0"):
        assert name not in json.dumps(result) + bench["chart"](result)
    with pytest.raises(ValueError, match="one row"):
        bench["compare"]([0, 0], [[1, 2], [3, 4]])


def test_committed_figure_matches_counts():
    bench = runpy.run_path(str(SCRIPT))
    data = json.loads((BENCH / "multi_domain_leakage.json").read_text(encoding="utf8"))
    svg = BENCH / "multi_domain_leakage.svg"
    ElementTree.parse(svg)
    assert data["mode"] == "local"
    assert bench["chart"](data) == svg.read_text(encoding="utf8")
    assert [data[k]["random"]["exposed"] for k in ("voice", "stations", "bursts")] == [
        195,
        509,
        768,
    ]
    assert all(data[k]["isolated"]["exposed"] == 0 for k in ("voice", "stations", "bursts"))


def test_playground_is_self_contained():
    html = (ROOT / "docs" / "leakguard_playground.html").read_text(encoding="utf8")
    assert "http" not in html and "fetch(" not in html and " src=" not in html
    assert html.count('type="range"') == 2
    assert html.count("<button aria-pressed") == 4
