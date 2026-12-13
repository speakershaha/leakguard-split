import json
import runpy
import sys
from pathlib import Path

import pytest

from leakguard_split.__main__ import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_contaminated_example_is_reproducible(tmp_path):
    assert main([str(EXAMPLES / "contaminated.json"), "--out", str(tmp_path)]) == 1
    for suffix in ("html", "md", "json"):
        name = f"audit.{suffix}"
        assert (tmp_path / name).read_text(encoding="utf-8") == (
            EXAMPLES / "report" / name
        ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("metadata", "code"), [({}, 0), ({"y": [1, 2]}, 2), ({"groups": [1, 1]}, 1)]
)
def test_module_exit(tmp_path, metadata, code, monkeypatch):
    source = tmp_path / "input.json"
    source.write_text(
        json.dumps(dict(train_idx=[0], val_idx=[1], **metadata)), encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", ["leakguard_split", str(source), "--out", str(tmp_path)])
    monkeypatch.delitem(sys.modules, "leakguard_split.__main__", raising=False)
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("leakguard_split", run_name="__main__")
    assert exc.value.code == code
    assert (
        json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))["exit_code"] == code
    )


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[]",
        '{"val_idx":[1],"train_idx":[0],"groupsx":[]}',
        '{"val_idx":[1],"train_idx":[0],"cosine_threshold":0.8}',
    ],
)
def test_invalid_cli_fails_before_writing(tmp_path, raw, capsys):
    source = tmp_path / "bad.json"
    source.write_text(raw, encoding="utf-8")
    assert main([str(source), "--out", str(tmp_path)]) == 3
    assert "Invalid audit" in capsys.readouterr().err
    assert not (tmp_path / "audit.json").exists()
