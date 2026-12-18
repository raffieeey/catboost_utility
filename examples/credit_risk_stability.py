"""See which five credit-risk predictors survive RFE across training folds."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from catboost_utility.rfe_catboost import CatBoostRFE
from catboost_utility.stability import compare_selections


def main():
    path = Path(__file__).parent / "credit_risk_data" / "credit_risk.csv"
    X = pd.read_csv(path)
    y = X.pop("credit_risk")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    runs = {}
    for fold, (train, _) in enumerate(folds.split(X, y), start=1):
        # Keep model settings fixed so only the training rows change.
        selector = CatBoostRFE(n_features_to_select=5, step=3, random_state=42,
                               catboost_params={"iterations": 60, "thread_count": 1})
        selector.fit(X.iloc[train], y.iloc[train])
        runs[f"fold {fold}"] = selector.get_selection_result()

    report = compare_selections(runs)
    print(f"{len(X)} rows, {X.shape[1]} candidates; RFE kept 5 per training fold.\n")
    print(report.summary.to_string())
    print("\nSelected features by fold:")
    for run in report.decisions:
        print(f"{run}: {', '.join(report.decisions.index[report.decisions[run] == 'selected'])}")
    print("\nSelected-set overlap:")
    print(report.pairwise_overlap().to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
