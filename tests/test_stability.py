"""Compare selection decisions without silently treating missing evidence as rejection."""

import numpy as np
import pandas as pd
import pytest

from catboost_utility.common import SelectionResult


def compare(runs):
    from catboost_utility.stability import compare_selections

    return compare_selections(runs)


def test_feature_counts_keep_tentative_and_use_all_runs_as_denominator():
    runs = {
        "first": SelectionResult(["a", "b"], ["d"], ["c"]),
        "second": SelectionResult(["c", "a"], ["b", "d"]),
        "third": SelectionResult(["a"], ["d", "c"], ["b"]),
    }
    report = compare(runs)
    summary = report.summary
    assert summary.columns.tolist() == ["selected", "tentative", "rejected", "selection_rate"]
    assert summary.loc["a"].tolist() == [3, 0, 0, 1.0]
    assert summary.loc["b"].tolist() == pytest.approx([1, 1, 1, 1 / 3])
    assert summary.loc["c"].tolist() == pytest.approx([1, 1, 1, 1 / 3])
    assert summary.loc["d"].tolist() == [0, 0, 3, 0.0]
    assert report.decisions.columns.tolist() == list(runs)
    assert report.decisions.loc["b"].tolist() == ["selected", "rejected", "tentative"]
    # The comparison is a snapshot, not a view into the fitting objects.
    runs["first"].selected_features.clear()
    assert report.summary.equals(summary)


def test_pairwise_overlap_uses_only_selected_sets():
    report = compare({
        "one": SelectionResult(["a", "b"], ["c"]),
        "two": SelectionResult(["a", "c"], [], ["b"]),
        "three": SelectionResult([], ["a", "b", "c"]),
    })
    pairs = report.pairwise_overlap().set_index(["run_a", "run_b"])
    assert pairs.columns.tolist() == ["shared", "union", "jaccard"]
    assert pairs.index.tolist() == [("one", "two"), ("one", "three"), ("two", "three")]
    assert pairs.loc[("one", "two")].tolist() == pytest.approx([1, 3, 1 / 3])
    assert pairs.loc[("two", "three")].tolist() == [0, 2, 0.0]


def test_no_selections_in_either_run_means_undefined_overlap():
    report = compare({"one": SelectionResult([], [], ["a"]), "two": SelectionResult([], ["a"])})
    pair = report.pairwise_overlap().iloc[0]
    assert pair.shared == pair.union == 0
    assert pd.isna(pair.jaccard)


@pytest.mark.parametrize("runs, error, match", [
    ({}, ValueError, "at least two"),
    ({"one": SelectionResult(["a"])}, ValueError, "at least two"),
    ({"one": SelectionResult(), "two": SelectionResult()}, ValueError, "no features"),
    ({"one": SelectionResult(["x"]), "two": SelectionResult(["y"])}, ValueError, "two.*missing.*x.*extra.*y"),
    ({"one": SelectionResult(["a"]), "two": SelectionResult(["a", "a"])}, ValueError, "two.*duplicate.*a"),
    ({"one": SelectionResult(["a"]), "two": SelectionResult(["a"], [], ["a"])}, ValueError, "two.*duplicate.*a"),
    ({"one": SelectionResult(["a"]), "two": None}, TypeError, "two.*SelectionResult"),
    ({"one": SelectionResult(["a"]), "two": SelectionResult("abc")}, TypeError, "two.*selected_features"),
])
def test_rejects_incomparable_runs(runs, error, match):
    with pytest.raises(error, match=match):
        compare(runs)


def test_rfe_with_default_integer_column_labels():
    from catboost_utility.rfe_catboost import CatBoostRFE

    X = pd.DataFrame(np.random.RandomState(5).normal(size=(30, 3)))
    y = (X[0] > 0).astype(int)
    selector = CatBoostRFE(n_features_to_select=1, catboost_params={"iterations": 5, "thread_count": 1})
    result = selector.fit(X, y).get_selection_result()
    report = compare({"first": result, "second": result})
    assert set(report.decisions.index) == set(X.columns)
    assert report.summary.loc[result.selected_features[0], "selected"] == 2
    assert report.pairwise_overlap().iloc[0].jaccard == 1.0


def test_integer_and_string_labels_stay_distinct():
    first = SelectionResult([np.int64(0)], ["0"])
    second = SelectionResult(["0"], [0])
    report = compare({"first": first, "second": second})
    assert report.decisions.loc[0].tolist() == ["selected", "rejected"]
    assert report.decisions.loc["0"].tolist() == ["rejected", "selected"]
    assert report.pairwise_overlap().iloc[0].jaccard == 0.0
    with pytest.raises(ValueError, match="different candidates"):
        compare({"first": first, "second": SelectionResult(["other"])})


def test_dispositions_from_all_three_public_selectors():
    from catboost_utility.boruta_catboost import BorutaCatBoost
    from catboost_utility.rfe_catboost import CatBoostRFE
    from catboost_utility.vif_catboost import CatBoostVIF

    rng = np.random.RandomState(42)
    X = pd.DataFrame({"x": rng.normal(size=80), "kind": rng.choice(["a", "b"], size=80)})
    y = X["x"].gt(0).astype(int)
    params = {"iterations": 8, "thread_count": 1}
    results = {
        "rfe": CatBoostRFE(n_features_to_select=1, catboost_params=params).fit(X, y).get_selection_result(),
        "boruta": BorutaCatBoost(max_iter=1, catboost_params=params).fit(X, y).get_selection_result(),
        "vif": CatBoostVIF(scoring_method="holdout", catboost_params=params).fit_eliminate(X),
    }
    report = compare(results)
    for run, result in results.items():
        for status in ("selected", "tentative", "rejected"):
            assert set(report.decisions.index[report.decisions[run] == status]) == set(getattr(result, status + "_features"))
    assert (report.summary[["selected", "tentative", "rejected"]].sum(axis=1) == len(results)).all()
