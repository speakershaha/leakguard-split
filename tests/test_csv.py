import csv
import json
from pathlib import Path

import pytest

from leakguard_split.__main__ import main


def run_csv(folder, data, *args, command="audit"):
    path = folder / "source.csv"
    path.write_text(data, encoding="utf-8", newline="")
    return main([command, str(path), *args, "--out", str(folder / "out")])


def report(folder):
    return json.loads((folder / "out" / "audit.json").read_text(encoding="utf8"))


@pytest.mark.parametrize(
    ("group", "label", "expected", "code"),
    [
        ("B", "x", "PASS", 0),
        ("B", "y", "WARN", 2),
        ("A", "x", "FAIL", 1),
        ("A", "y", "FAIL", 1),
    ],
)
def test_csv_exit_files_and_summary(tmp_path, capsys, group, label, expected, code):
    data = f"group,label,split\nA,x,train\n{group},{label},val\n"
    assert run_csv(tmp_path, data) == code
    summary = capsys.readouterr().out
    assert summary.startswith(expected) and "train=1" in summary and "Groups" in summary
    result = report(tmp_path)
    assert result["status"] == expected and result["exit_code"] == code
    assert result["schema_version"] == 2
    for ext in ("html", "md"):
        assert expected in (tmp_path / "out" / f"audit.{ext}").read_text(encoding="utf8")


@pytest.mark.parametrize(
    "data",
    [
        "",
        "\n",
        "group,split\n",
        ",split\na,train\nb,val",
        "group,split, group\na,train,a\nb,val,b",
        "split\ntrain\nval",
        "group\na\nb",
        "group,split\na,train\nb",
        "group,split\na,train\nb,val,c",
        "group,split\na,train\n\nb,val",
        'group,split\na,train\n"broken,val',
        "group,split\n ,train\nb,val",
        "group,split\na,train\nb,",
        "group,split\na,train\nb,test",
        "group,split\na,train\nb,train",
        "group,split\na,val\nb,excluded",
        "time,split\n0,train\nbad,val",
        "time,split\n2020-01-01T00:00:00.0000001,train\n2020-01-02,val",
        "time,split\nINF,train\n4,val",
        "time,split\n2022-01-01,train\n2022-01-01T12:00:00Z,val",
        "end,split\n3,train\n4,val",
        "time,end,split\n2,1,train\n3,4,val",
        "lat,split\n90,train\n0,val",
        "lon,split\n90,train\n0,val",
        "lat,lon,split\n90,0,train\n91,0,val",
        "lat,lon,split\n0,-181,train\n0,1,val",
        "lat,lon,split\n0,0,train\nNaN,0,val",
        "label,split\na,train\n ,val",
    ],
)
def test_malformed_csv(tmp_path, data, capsys):
    assert run_csv(tmp_path, data) == 3
    assert "Invalid audit" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--group", "missing"],
        ["--group", "split"],
        ["--min-spatial-km", "1"],
        ["--gap", "1"],
        ["--max-prior-shift", "-1"],
    ],
)
def test_invalid_csv_flags(tmp_path, args):
    assert run_csv(tmp_path, "group,split\na,train\nb,val", *args) == 3


def test_aliases_bom_quoting_and_exclusions(tmp_path):
    data = (
        '\ufeffsite,when,stop,north,east,class,side\r\n"site,1",1,2,0,0,x, Train \r\n'
        '"site,1",3,6,0,0,y,excluded\r\nsite2,4,5,0,1,x,VALIDATION\r\n'
    )
    args = (
        "--group site --time when --end stop --lat north --lon east --label class "
        "--split side --gap 1 --min-spatial-km 10"
    )
    assert run_csv(tmp_path, data, *args.split()) == 0
    result = report(tmp_path)
    assert result["n_train"] == result["n_val"] == 1
    assert result["checks"][3]["metrics"]["nearest_km"] == pytest.approx(111.195, abs=0.001)
    assert result["checks"][4]["status"] == "SKIP"


@pytest.mark.parametrize(
    ("start", "first", "gap", "code"),
    [
        ("0.6", "0.9", "0.3", 1),
        ("1152921504606846976", "1152921504606846977", "0", 0),
        ("2026-01-01", "2026-01-02", "86400", 1),
        ("2026-01-01T00:00:00Z", "2026-01-01T08:00:02+08:00", "1", 0),
        ("2026-01-01T00:00:00Z", "2026-01-01T08:00:02+08:00", "2", 1),
    ],
)
def test_csv_time_boundaries(tmp_path, start, first, gap, code):
    assert run_csv(tmp_path, f"time,split\n{start},train\n{first},val", "--gap", gap) == code


def test_demo_and_split_round_trip(tmp_path):
    demo = tmp_path / "demo"
    assert main(["demo", "--out", str(demo)]) == 0
    data = (demo / "demo.csv").read_text(encoding="utf8")
    args = ["--gap", "1", "--radius-km", "10", "--max-prior-shift", "0.2"]
    assert run_csv(tmp_path, data, *args, "--fold", "1", command="split") == 0
    out = tmp_path / "out"
    csv_file = out / "split.csv"
    with csv_file.open(encoding="utf8", newline="") as f:
        expected = ["train"] * 4 + ["excluded"] * 2 + ["val"] * 2
        assert [r["split"] for r in csv.DictReader(f)] == expected
    assert main(["audit", str(csv_file), *args, "--out", str(demo)]) == 0
    assert (demo / "audit.json").read_bytes() == (out / "audit.json").read_bytes()
    assert (tmp_path / "source.csv").read_text(encoding="utf8") == data


def test_split_no_prior_assignments(tmp_path):
    data = "group,note\na,001\na,002\nb,003\nb,004"
    assert run_csv(tmp_path, data, "--split", "side", command="split") == 0
    assert (tmp_path / "out/split.csv").read_text(encoding="utf8").splitlines() == [
        "group,note,side",
        "a,001,val",
        "a,002,val",
        "b,003,train",
        "b,004,train",
    ]


def test_split_panel(tmp_path):
    data = "group,time\n" + "".join(f"{g},{i}\n" for i in range(6) for g in "abcd")
    assert run_csv(tmp_path, data, "--panel", command="split") == 0
    assert report(tmp_path)["n_train"] == report(tmp_path)["n_val"] == 4


@pytest.mark.parametrize(
    "args", [["--fold", "-1"], ["--fold", "2"], ["--panel"], ["--n-splits", "1"]]
)
def test_split_rejects_invalid_fold(tmp_path, args):
    assert run_csv(tmp_path, "group\na\nb", *args, command="split") == 3


def test_preserve_source_on_output_collision(tmp_path):
    source = tmp_path / "split.csv"
    source.write_text("group\na\nb", encoding="utf8")
    assert main(["split", str(source), "--out", str(tmp_path)]) == 3
    assert source.read_text(encoding="utf8") == "group\na\nb"


def test_json_explicit_command(tmp_path):
    source = tmp_path / "input.json"
    source.write_text('{"train_idx":[0],"val_idx":[1],"y":[1,2]}', encoding="utf8")
    args = ["audit", str(source), "--out", str(tmp_path)]
    assert main([*args, "--max-prior-shift", "1"]) == 0
    assert main([*args, "--group", "name"]) == 3


def test_parser_error_is_not_warning():
    with pytest.raises(SystemExit) as error:
        main(["audit", "example.csv", "--gap", "bad"])
    assert error.value.code == 3


def test_csv_wrong_encoding(tmp_path):
    path = tmp_path / "wrong.csv"
    path.write_bytes(b"\xff\xff")
    assert main(["audit", str(path), "--out", str(tmp_path)]) == 3
    assert not (tmp_path / "audit.json").exists()


def test_missing_input(tmp_path):
    assert main(["audit", str(Path(tmp_path, "missing.csv"))]) == 3


def test_documented_class_shift_example(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples" / "holdout.csv"
    args = ["audit", str(example), "--group", "site_id", "--radius-km", "10"]
    assert main([*args, "--out", str(tmp_path / "out")]) == 2
    result = report(tmp_path)
    assert [c["status"] for c in result["checks"]] == ["PASS"] * 4 + ["SKIP", "WARN"]
    assert result["checks"][-1]["metrics"]["total_variation"] == 0.5
