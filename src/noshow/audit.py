"""Checks on the test result.  Run: python -m noshow.audit

1. Is the score stable, or was one test week lucky?
2. Does it hold when two bookings of one patient on one day count as one call?
3. Does it hold when the clinic splits its calls by day?
4. How wide is the error when we respect that patients repeat?
5. Does the model need sex and health conditions?
"""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import ROOT, load
from .features import FEATURES, TARGET, build
from .train import TEST_FROM, at_capacity, boosting, logistic, split

PERSONAL = ["is_female", "hypertension", "diabetes", "disability"]
WINDOWS = ["2016-05-13", "2016-05-18", "2016-05-25", "2016-06-02", "2016-06-09"]


def predict(make, past: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    return make().fit(past[FEATURES], past[TARGET]).predict_proba(future[FEATURES])[:, 1]


def over_time(df: pd.DataFrame) -> list[dict]:
    """Train on everything before each date and predict the days that follow."""
    rows = []
    for start, end in pairwise(WINDOWS):
        past, future = df[df["day"] < start], df[(df["day"] >= start) & (df["day"] < end)]
        y = future[TARGET]
        p = predict(logistic, past, future)
        model, rule = (at_capacity(y, order)["no_shows_reached"] for order in (p, future["past_rate"]))
        rows.append(
            {
                "from": start,
                "appointments": len(future),
                "logistic regression": roc_auc_score(y, p),
                "lightgbm": roc_auc_score(y, predict(boosting, past, future)),
                "longest wait first (rule)": roc_auc_score(y, future["lead_days"]),
                "found by the model": model,
                "found by past no-shows (rule)": rule,
                "gain over the rule": model / rule - 1,
            }
        )
    return rows


def by_call(test: pd.DataFrame) -> dict:
    """One row for each patient and day, because one phone call covers all bookings of that day."""
    calls = test.groupby(["patient_id", "day"]).agg(
        y=(TARGET, "max"), p=("p", "max"), wait=("lead_days", "max")
    )
    return {
        "model": at_capacity(calls["y"], calls["p"]),
        "longest wait first (rule)": at_capacity(calls["y"], calls["wait"]),
    }


def by_day(test: pd.DataFrame) -> dict:
    """The same 20% of calls, but shared between days as a clinic would do."""
    days = [at_capacity(d[TARGET], d["p"]) for _, d in test.groupby("day")]
    called, reached = (sum(d[k] for d in days) for k in ("called", "no_shows_reached"))
    return {"called": called, "no_shows_reached": reached, "precision": reached / called}


def patient_interval(test: pd.DataFrame, rounds: int = 300) -> dict:
    """Draw patients, not rows: visits of the same person are not independent."""
    rng = np.random.default_rng(0)
    rows = list(pd.Series(range(len(test))).groupby(test["patient_id"].to_numpy()).apply(np.asarray))
    y, p = test[TARGET].to_numpy(), test["p"].to_numpy()
    auc, precision = [], []
    for _ in range(rounds):
        i = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        auc.append(roc_auc_score(y[i], p[i]))
        precision.append(at_capacity(y[i], p[i])["precision"])
    return {
        k: [float(q) for q in np.quantile(v, [0.025, 0.975])]
        for k, v in (("roc_auc", auc), ("precision", precision))
    }


def without_personal_data(df: pd.DataFrame) -> dict:
    """No-shows found on validation with and without sex and health conditions."""
    train, valid, _ = split(df)
    fewer = [c for c in FEATURES if c not in PERSONAL]
    return {
        name: at_capacity(
            valid[TARGET], logistic().fit(train[cols], train[TARGET]).predict_proba(valid[cols])[:, 1]
        )
        for name, cols in (("all features", FEATURES), ("without sex and health", fewer))
    }


def main() -> None:
    df = build(load())
    past, test = df[df["day"] < TEST_FROM], df[df["day"] >= TEST_FROM]
    test = test.assign(p=predict(logistic, past, test))
    report = {
        "over_time": over_time(df),
        "one_call_per_patient_and_day": by_call(test),
        "calls_split_by_day": by_day(test),
        "interval_by_patient": patient_interval(test),
        "personal_data": without_personal_data(df),
        "patients_without_history": {
            "before_test": float((past["past_visits"] == 0).mean()),
            "test": float((test["past_visits"] == 0).mean()),
        },
    }
    (ROOT / "reports" / "audit.json").write_text(json.dumps(report, indent=2))
    print(pd.DataFrame(report["over_time"]).round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in report.items() if k != "over_time"}, indent=2))


if __name__ == "__main__":
    main()
