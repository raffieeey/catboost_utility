"""Regression tests for input alignment and elimination results."""

import warnings

import numpy as np
import pandas as pd
import pytest

from catboost_utility.boruta_catboost import BorutaCatBoost
from catboost_utility.rfe_catboost import CatBoostRFE
from catboost_utility.vif_catboost import CatBoostVIF


@pytest.fixture(params=[BorutaCatBoost, CatBoostRFE], ids=["boruta", "rfe"])
def selector(request):
    params = {"iterations": 20, "depth": 2, "thread_count": 1}
    if request.param is BorutaCatBoost:
        return BorutaCatBoost(max_iter=3, catboost_params=params)
    return CatBoostRFE(n_features_to_select=1, catboost_params=params)


@pytest.fixture
def supervised_data():
    rng = np.random.RandomState(42)
    index = pd.Index([f"row-{i}" for i in range(100)], name="row")
    X = pd.DataFrame(
        {"signal": rng.normal(size=100), "noise": rng.normal(size=100)},
        index=index,
    )
    y = (X["signal"] > 0).astype(float).rename("target")
    return X, y


@pytest.mark.parametrize("with_null", [False, True], ids=["complete", "null-target"])
@pytest.mark.parametrize("index_case", ["shuffled", "different-labels"])
def test_fit_rejects_misaligned_target(selector, supervised_data, index_case, with_null):
    X, y = supervised_data
    if with_null:
        y.iloc[0] = np.nan
    if index_case == "shuffled":
        y = y.sample(frac=1, random_state=42)
    else:
        y.index = [f"other-{i}" for i in range(len(y))]

    with pytest.raises(ValueError, match="index.*same order"):
        selector.fit(X, y)


def test_fit_accepts_explicitly_realigned_target(selector, supervised_data):
    X, y = supervised_data
    y = y.sample(frac=1, random_state=42).reindex(X.index)

    assert selector.fit(X, y) is selector
    assert selector.transform(X).index.equals(X.index)


def test_fit_accepts_aligned_null_targets(selector, supervised_data):
    X, y = supervised_data
    y.iloc[0] = np.nan

    with pytest.warns(UserWarning, match="null targets"):
        assert selector.fit(X, y) is selector
    assert selector.transform(X).index.equals(X.index)


@pytest.mark.parametrize("categorical", [False, True], ids=["numeric", "categorical"])
def test_two_duplicate_columns_leave_one_consistent_survivor(categorical):
    rng = np.random.RandomState(42)
    values = rng.choice(["a", "b", "c"], size=200) if categorical else rng.normal(size=200)
    X = pd.DataFrame({"first": values, "second": values})
    vif = CatBoostVIF(
        threshold=5.0,
        cv_folds=3,
        catboost_params={"iterations": 100, "thread_count": 1},
    )

    with pytest.warns(UserWarning, match="Only 1 feature remaining"):
        result = vif.fit_eliminate(X)

    assert len(result.selected_features) == 1
    assert len(result.rejected_features) == 1
    assert set(result.selected_features).isdisjoint(result.rejected_features)
    assert set(result.selected_features) | set(result.rejected_features) == set(X.columns)
    assert vif.get_retained_features() == result.selected_features
    assert result.metrics["feature"].tolist() == result.selected_features
    assert result.metrics["vif"].tolist() == [1.0]
    assert result.metrics["r_squared"].tolist() == [0.0]
    assert result.config["elimination_history"][-1]["remaining_features"] == 1


@pytest.mark.parametrize("method", ["fit", "fit_eliminate"])
@pytest.mark.parametrize("categorical", [False, True], ids=["numeric", "categorical"])
def test_single_column_has_no_redundancy(method, categorical):
    values = [f"value-{i}" for i in range(100)] if categorical else np.arange(100)
    X = pd.DataFrame({"only": values})
    vif = CatBoostVIF(catboost_params={"iterations": 20, "thread_count": 1})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = getattr(vif, method)(X)

    metrics = result if method == "fit" else result.metrics
    assert not caught
    assert metrics["feature"].tolist() == ["only"]
    assert metrics["vif"].tolist() == [1.0]
    assert metrics["r_squared"].tolist() == [0.0]
    assert metrics["is_categorical"].tolist() == [categorical]
    if method == "fit_eliminate":
        assert result.selected_features == ["only"]
        assert result.rejected_features == []
        assert vif.get_retained_features() == ["only"]


@pytest.mark.parametrize("categorical", [False, True], ids=["numeric", "categorical"])
def test_elimination_never_drops_the_last_column(categorical):
    values = ["a", "b"] * 30 if categorical else np.arange(60)
    X = pd.DataFrame({"only": values})
    vif = CatBoostVIF(threshold=0.5)

    result = vif.fit_eliminate(X)

    assert result.selected_features == ["only"]
    assert result.rejected_features == []
    assert result.metrics["feature"].tolist() == ["only"]
    assert result.metrics["vif"].tolist() == [1.0]
    assert result.config["elimination_history"] == []
    assert vif.get_retained_features() == ["only"]
