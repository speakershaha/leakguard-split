from datetime import timedelta

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn import config_context
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import BaseCrossValidator, GridSearchCV, cross_val_score

from leakguard_split import GroupTemporalPurgedSplit as Split
from leakguard_split import audit_split


def test_balanced_disjoint_partition_and_stable_ties():
    groups = np.array(list("aaabbccdde"))
    cv = Split(3)
    assert isinstance(cv, BaseCrossValidator)
    assert cv.get_n_splits(None, None, groups) == 3
    splits = list(cv.split(np.zeros((10, 1)), groups=groups))
    assert [v.tolist() for _, v in splits] == [[0, 1, 2], [3, 4, 7, 8], [5, 6, 9]]
    assert sorted(np.concatenate([v for _, v in splits])) == list(range(10))
    for train, val in splits:
        assert not set(groups[train]) & set(groups[val])
        assert len(train) + len(val) == len(groups)


def test_sklearn_model_selection_and_routing():
    X = csr_matrix(np.arange(24).reshape(12, 2))
    groups = np.repeat(np.arange(6), 2)
    y = np.tile([0, 1], 6)
    cv = Split(3)
    search = GridSearchCV(DummyClassifier(), {"strategy": ["prior", "most_frequent"]}, cv=cv)
    search.fit(X, y, groups=groups)
    assert search.best_score_ == 0.5
    with config_context(enable_metadata_routing=True):
        scores = cross_val_score(DummyClassifier(), X, y, params={"groups": groups}, cv=cv)
    np.testing.assert_equal(scores, [0.5] * 3)


def test_unsorted_tied_times_windows_groups_and_spatial_purge():
    # Warm-up times 0,1,2,3. Validate 4..6 then 7..9.
    t = np.array([4, 0, 1, 2, 3, 5, 6, 7, 8, 9, 4, 0, 0])
    end = t.copy()
    end[2] = 3
    groups = np.arange(len(t))
    groups[11] = groups[5]
    coords = np.column_stack([np.zeros(len(t)), np.arange(len(t), dtype=float)])
    coords[12, 1] = 0.001
    params = dict(timestamps=t, end_times=end, gap=1, coords=coords, min_spatial_km=1)
    splits = list(Split(2, **params).split(t[:, None], groups=groups))
    train, val = splits[0]
    np.testing.assert_equal(val, [0, 5, 6, 10])
    np.testing.assert_equal(train, [1, 3])
    for a, b in splits:
        assert audit_split(a, b, groups=groups, **params).status == "PASS"
        assert end[a].max() + 1 < t[b].min()


def test_panel_for_repeating_sites_and_cold_start():
    t = np.repeat(np.arange(6), 4)
    g = np.tile(np.arange(4), 6)
    with pytest.raises(ValueError, match="empty training"):
        list(Split(2, timestamps=t).split(t, groups=g))
    cv = Split(2, panel=True, timestamps=t)
    pairs = list(cv.split(t, groups=g))
    assert [len(v) for _, v in pairs] == [4, 4]
    assert [len(a) for a, _ in pairs] == [4, 8]
    for a, v in pairs:
        assert t[a].max() < t[v].min()
        assert not set(g[a]) & set(g[v])


@pytest.mark.parametrize("gap", [timedelta(hours=12), np.timedelta64(12, "h")])
def test_datetimes(gap):
    t = np.arange("2025-01-01", "2025-01-07", dtype="datetime64[D]")
    ends = t + np.timedelta64(12, "h")
    cv = Split(2, timestamps=t, end_times=ends, gap=gap)
    a, b = next(cv.split(t, groups=range(6)))
    np.testing.assert_equal(a, [0])
    np.testing.assert_equal(b, [2, 3])
    assert audit_split(a, b, timestamps=t, end_times=ends, gap=gap).status == "PASS"


def test_dateline_and_distance_threshold():
    coords = [[0, 179.999], [0, -179.999], [50, 20], [0, 40]]
    cv = Split(2, coords=coords, min_spatial_km=1)
    a, b = next(cv.split(np.arange(4), groups=range(4)))
    np.testing.assert_equal(a, [3])
    np.testing.assert_equal(b, [0, 2])
    result = audit_split([0], [1], coords=coords, min_spatial_km=1)
    distance = result.checks[3].metrics["nearest_km"]
    assert distance == pytest.approx(0.22239, abs=1e-5)
    assert audit_split([0], [1], coords=coords, min_spatial_km=distance).status == "PASS"


@pytest.mark.parametrize(
    "kwargs", [{"n_splits": 1}, {"n_splits": 2.1}, {"panel": True}, {"panel": 1}]
)
def test_invalid_constructor(kwargs):
    with pytest.raises(ValueError):
        Split(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "groups", "message"),
    [
        ({}, None, "groups are required"),
        ({}, [1, 2], "inconsistent"),
        ({}, [1, 1, 1], "distinct groups"),
        ({"timestamps": [0, 1]}, [1, 2, 3], "shape"),
        ({"timestamps": [0, 1, 1]}, [1, 2, 3], "distinct timestamps"),
        ({"timestamps": [0, 1, 2], "panel": True}, [0, 1, 2], "empty validation"),
        ({"coords": [[1, 1]] * 3, "min_spatial_km": 1}, [1, 2, 3], "empty training"),
    ],
)
def test_impossible_fold_rejected(kwargs, groups, message):
    with pytest.raises(ValueError, match=message):
        list(Split(2, **kwargs).split(np.zeros((3, 2)), groups=groups))


def test_many_small_uneven_groups():
    rng = np.random.default_rng(246)
    for k in range(2, 7):
        groups = rng.permutation(np.repeat(np.arange(14), rng.integers(1, 12, 14)))
        cv = Split(k)
        visits = np.zeros(len(groups))
        for train, val in cv.split(groups[:, None], groups=groups):
            visits[val] += 1
            assert audit_split(train, val, groups=groups).exit_code == 0
        assert np.all(visits == 1)
