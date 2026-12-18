"""Descriptive stability of feature decisions across named selection runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .common.result import SelectionResult

_STATUSES = ("selected", "tentative", "rejected")


@dataclass
class SelectionStability:
    """One decision per candidate feature (row) and named run (column)."""

    decisions: pd.DataFrame

    @property
    def summary(self) -> pd.DataFrame:
        """Counts and selected fraction of all runs, most often selected first."""
        counts = pd.DataFrame({
            status: self.decisions.eq(status).sum(axis=1) for status in _STATUSES
        })
        counts["selection_rate"] = counts["selected"] / self.decisions.shape[1]
        return counts.sort_values("selected", ascending=False, kind="stable")

    def pairwise_overlap(self) -> pd.DataFrame:
        """Selected-set intersection / union for each pair; NaN for an empty union."""
        selected = {
            run: set(column.index[column == "selected"])
            for run, column in self.decisions.items()
        }
        rows = []
        for a, b in combinations(selected, 2):
            shared = len(selected[a] & selected[b])
            union = len(selected[a] | selected[b])
            rows.append((a, b, shared, union, shared / union if union else float("nan")))
        return pd.DataFrame(rows, columns=["run_a", "run_b", "shared", "union", "jaccard"])


def compare_selections(runs: Mapping[str, SelectionResult]) -> SelectionStability:
    """Compare at least two completed runs over the same nonempty set of features.

    Each feature must appear exactly once per run, as selected, tentative or
    rejected. A missing candidate is not a rejection. Decisions are matched by
    column label, not by position. Integer labels stay distinct from strings.
    No fitting or resampling is performed here.
    """
    if not isinstance(runs, Mapping):
        raise TypeError("Pass a mapping of run names to SelectionResult objects.")
    if len(runs) < 2:
        raise ValueError("Comparing selections requires at least two named runs.")

    by_run = {}
    candidates = None
    for run, result in runs.items():
        if not isinstance(run, str) or not run.strip():
            raise ValueError("Each run needs a nonempty string name.")
        if not isinstance(result, SelectionResult):
            raise TypeError(f"Run {run!r}: expected a SelectionResult.")
        decisions = {}
        for status in _STATUSES:
            features = getattr(result, status + "_features")
            if not isinstance(features, (list, tuple)):
                raise TypeError(f"Run {run!r}: {status}_features must be a list or tuple of names.")
            for feature in features:
                if isinstance(feature, bool) or not isinstance(feature, (str, int, np.integer)):
                    raise TypeError(f"Run {run!r}: expected a string or integer label, got {feature!r}.")
                if feature in decisions:
                    raise ValueError(f"Run {run!r}: duplicate decision for feature {feature!r}.")
                decisions[feature] = status
        if candidates is None:
            if not decisions:
                raise ValueError(f"Run {run!r} has no features to compare.")
            candidates = decisions.keys()
        elif decisions.keys() != candidates:
            missing = [name for name in candidates if name not in decisions]
            extra = [name for name in decisions if name not in candidates]
            raise ValueError(f"Run {run!r} has different candidates: missing {missing}; extra {extra}.")
        by_run[run] = decisions

    table = pd.DataFrame(by_run, index=pd.Index(candidates, name="feature"))
    return SelectionStability(table)
