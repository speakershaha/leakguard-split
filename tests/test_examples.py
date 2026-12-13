import json
import runpy
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_reproduces_offline(tmp_path, monkeypatch):
    bench = ROOT / "benchmarks"
    script = bench / "random_vs_grouped.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--out", str(tmp_path)])
    module = runpy.run_path(str(script), run_name="__main__")
    actual = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    expected = json.loads((bench / "results.json").read_text(encoding="utf-8"))
    assert actual == expected
    assert actual["random"]["exposed_rows"] == 195
    assert actual["grouped"]["exposed_rows"] == 0
    assert sum(f["correct"] for f in actual["grouped"]["folds"]) == 145
    svg = "random_vs_grouped.svg"
    ElementTree.parse(tmp_path / svg)
    assert (tmp_path / svg).read_text(encoding="utf-8") == (bench / svg).read_text(
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unchanged"):
        module["load"](tmp_path / "results.json")


def test_station_example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(ROOT / "examples" / "stations.py"), run_name="__main__")
    files = sorted(tmp_path.glob("audit-out/*/audit.json"))
    assert len(files) == 2
    for file in files:
        report = json.loads(file.read_text(encoding="utf-8"))
        assert report["status"] == "PASS"
        assert report["checks"][3]["metrics"]["nearest_km"] >= 1


@pytest.mark.parametrize("readme", ["README.md", "README_CN.md"])
def test_quickstart(readme, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = (
        (ROOT / readme)
        .read_text(encoding="utf-8")
        .split("```python\n", 1)[1]
        .split("```", 1)[0]
    )
    assert len(code.splitlines()) == 5
    context = {}
    exec(code, context)
    assert context["report"].status == "PASS"
