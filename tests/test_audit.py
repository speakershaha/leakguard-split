import json

import numpy as np
import pytest

from leakguard_split import NearDuplicateGuard, audit_split


def test_omitted_checks_and_no_fixed_upper_bound():
    report = audit_split([500, 10], [12])
    assert report.status == "PASS" and report.exit_code == 0
    assert [c.status for c in report.checks] == ["PASS"] + ["SKIP"] * 5
    assert "1 of 6 checks run" in report.markdown()


def test_duplicate_row_and_shared_entities():
    report = audit_split([0, 1], [1, 2, 3], groups=["x", "y", "x", "z"])
    assert report.exit_code == 1 and report.status == "FAIL"
    assert report.checks[0].metrics == {"overlap": 1, "examples": [1]}
    assert report.checks[1].metrics == {
        "shared_groups": 2,
        "exposed_rows": 2,
        "examples": [1, 2],
    }
    assert audit_split([0], [1], groups=[1, "1"]).status == "PASS"


def test_full_report_evidence_and_no_user_labels(tmp_path):
    private = "<script>alert(0)</script>"
    result = audit_split(
        [0, 1, 2],
        [3, 4],
        groups=["a", private, "c", private, "d"],
        timestamps=[0, 1, 9, 7, 8],
        end_times=[0, 6, 9, 8, 9],
        gap=1,
        coords=[[0, 0], [1, 1], [2, 2], [1, 1], [3, 3]],
        min_spatial_km=0.1,
        guard=NearDuplicateGuard().fit([b"a", b"b", b"c", b"b", b"d"]),
        y=[0, 0, 0, 1, 1],
        output_dir=tmp_path,
    )
    assert [c.status for c in result.checks] == ["PASS", "FAIL", "FAIL", "FAIL", "FAIL", "WARN"]
    assert result.checks[2].metrics["violations"] == 2
    assert result.checks[2].metrics["nonpast_starts"] == 1
    assert result.checks[3].metrics["examples"] == [1]
    assert result.checks[4].metrics["examples"] == [[1, 3]]
    assert result.exit_code == 1
    data = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert data == result.to_dict()
    html = (tmp_path / "audit.html").read_text(encoding="utf-8")
    assert "<script" not in html and "http" not in html and "1 → 3" in html
    assert result.markdown() == (tmp_path / "audit.md").read_text(encoding="utf-8")
    assert all(private not in p.read_text(encoding="utf-8") for p in tmp_path.iterdir())


def test_multiclass_shift_equal_to_limit_is_ok():
    kwargs = dict(train_idx=[0, 1, 2, 3], val_idx=[4, 5, 6, 7], y=list("aaabbacc"))
    result = audit_split(**kwargs)
    assert result.exit_code == 2 and result.status == "WARN"
    assert result.checks[-1].metrics["total_variation"] == 0.5
    assert audit_split(**kwargs, max_prior_shift=0.5).status == "PASS"


def test_decimal_prior_limit_is_inclusive():
    labels = [0] * 8 + [1] * 2 + [0] * 7 + [1] * 3
    assert audit_split(range(10), range(10, 20), y=labels).exit_code == 0


def test_uint_and_float_boundaries():
    assert (
        audit_split([0], [1], timestamps=np.array([0, 1], dtype="uint64"), gap=2).status
        == "FAIL"
    )
    assert audit_split([0], [1], timestamps=[1.5, 2.5], gap=1).status == "FAIL"
    assert (
        audit_split(
            [0], [1], timestamps=[0, 260], end_times=np.array([5, 260], dtype=np.int16)
        ).status
        == "PASS"
    )
    assert (
        audit_split([0], [1], timestamps=np.array([1, 2], dtype=np.int64) + 2**60).status
        == "PASS"
    )


@pytest.mark.parametrize("bad", [[], [1.0], [False], [-1], [0, 0], [3], [[1]]])
def test_reject_bad_indices(bad):
    with pytest.raises(ValueError):
        audit_split(bad, [1], groups=[0, 1, 2])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"groups": ["a", None]},
        {"groups": [np.inf, 1]},
        {"groups": [{}, 1]},
        {"y": [0, np.nan]},
        {"groups": [[1], [2]]},
        {"groups": [" ", "b"]},
        {"groups": [1, 2], "y": [0]},
        {"timestamps": [0, np.inf]},
        {"timestamps": [1, 2], "gap": -1},
        {"timestamps": [0, 1], "end_times": [1, 0]},
        {"timestamps": ["0", "1"]},
        {"gap": 1},
        {"end_times": [0, 1]},
        {"timestamps": [0, 1], "gap": np.timedelta64(1, "h")},
        {"coords": [[0, 0], [91, 0]]},
        {"coords": [[0, 0], [0, 181]]},
        {"coords": [[0, np.nan], [1, 2]]},
        {"coords": [0, 0]},
        {"min_spatial_km": 1},
        {"min_spatial_km": -0.1},
        {"max_prior_shift": 1.01},
        {"max_prior_shift": False},
        {"guard": NearDuplicateGuard().fit([b"x"]), "groups": [0, 1]},
    ],
)
def test_bad_metadata(kwargs):
    with pytest.raises(ValueError):
        audit_split([0], [1], **kwargs)


@pytest.mark.parametrize(
    "gap", [1, np.timedelta64(-1, "h"), np.timedelta64(2, "M"), np.timedelta64("NaT", "s")]
)
def test_bad_duration(gap):
    with pytest.raises(ValueError):
        audit_split(
            [0], [1], timestamps=np.array(["2020", "2021"], dtype="datetime64[Y]"), gap=gap
        )


@pytest.mark.parametrize("date", ["2800-01-01", "NaT"])
def test_nat_and_overflow(date):
    with pytest.raises(ValueError, match="ns resolution"):
        audit_split([0], [1], timestamps=np.array(["2000-01-01", date], dtype="datetime64[D]"))


def test_adjacent_nanoseconds_and_fractional_gaps():
    ticks = np.array([1, 2], dtype=np.int64) + 2**60
    assert audit_split([0], [1], timestamps=ticks, gap=0.5).status == "PASS"
    assert audit_split([0], [1], timestamps=ticks.astype("datetime64[ns]")).status == "PASS"


@pytest.mark.parametrize(("start", "gap", "first"), [(0.3, 0.1, 0.4), (0.6, 0.3, 0.9)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_windows_touching_at_boundary(start, gap, first, dtype):
    times = np.array([start, start - 0.001, first], dtype=dtype)
    assert audit_split([0], [2], timestamps=times, gap=gap).status == "FAIL"
    assert audit_split([1], [2], timestamps=times, gap=gap).status == "PASS"
    assert audit_split([0], [2], timestamps=times).status == "PASS"
