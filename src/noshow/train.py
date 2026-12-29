"""Train, compare and save the models.

Run:  python -m noshow.train --db --track     features from PostgreSQL, run recorded in MLflow
      python -m noshow.train                  features from pandas, nothing recorded
      python -m noshow.train --db --track --c 0.1      try another regularisation strength
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .data import ROOT, load
from .features import FEATURES, SENSITIVE, TARGET, build

VALID_FROM = pd.Timestamp("2016-05-24")
TEST_FROM = pd.Timestamp("2016-06-01")
CAPACITY = 0.20  # share of patients the clinic has time to call


def split(df: pd.DataFrame):
    """Split by date: learn from the past, choose on the next week, test on the last."""
    return (
        df[df["day"] < VALID_FROM],
        df[(df["day"] >= VALID_FROM) & (df["day"] < TEST_FROM)],
        df[df["day"] >= TEST_FROM],
    )


def logistic(c: float = 0.001):
    return make_pipeline(
        SplineTransformer(n_knots=5, degree=3, knots="quantile"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def boosting():
    return LGBMClassifier(
        n_estimators=250,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )


def at_capacity(y, score, share: float = CAPACITY) -> dict:
    """If we call the riskiest `share` of patients, how many no-shows do we reach?"""
    y = np.asarray(y)
    n = int(round(len(y) * share))
    called = np.argsort(-np.asarray(score), kind="stable")[:n]
    hits = int(y[called].sum())
    return {
        "called": n,
        "no_shows_reached": hits,
        "precision": hits / n,
        "recall": hits / int(y.sum()),
        "lift": hits / n / y.mean(),
    }


def score(y, p) -> dict:
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        **at_capacity(y, p),
    }


def auc_interval(y, p, rounds: int = 500, seed: int = 0) -> list[float]:
    """95% bootstrap interval for ROC AUC."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    aucs = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(rounds))]
    return [float(q) for q in np.quantile(aucs, [0.025, 0.975])]


def get_table(use_db: bool) -> pd.DataFrame:
    if not use_db:
        return build(load())
    from .db import connect, read_features

    with connect() as conn:
        return read_features(conn)


def simple_rules(df) -> dict:
    """Baselines a clinic could use without a model."""
    rules = {
        "longest wait first (rule)": df["lead_days"] / 200,
        "most past no-shows first (rule)": df["past_rate"],
    }
    results = {name: score(df[TARGET], order) for name, order in rules.items()}
    for result in results.values():
        result.pop("brier")  # a rule gives an order, not a probability
    return results


def compare(train, valid, c: float) -> dict:
    """Score every candidate on validation data."""
    y = valid[TARGET]
    results = simple_rules(valid)
    for name, model, columns in (
        ("logistic regression", logistic(c), FEATURES),
        ("lightgbm", boosting(), FEATURES),
        ("lightgbm + sensitive columns", boosting(), FEATURES + SENSITIVE),
    ):
        p = model.fit(train[columns], train[TARGET]).predict_proba(valid[columns])[:, 1]
        results[name] = score(y, p)
    return results


def by_group(test, p) -> dict:
    """Scores by sex, age and welfare status."""
    groups = {
        "women": test["sex"] == "F",
        "men": test["sex"] == "M",
        "age 0-17": test["age"] < 18,
        "age 18-59": test["age"].between(18, 59),
        "age 60+": test["age"] >= 60,
        "on welfare": test["welfare"] == 1,
        "not on welfare": test["welfare"] == 0,
    }
    return {
        name: {
            "rows": int(m.sum()),
            "no_show_rate": float(test.loc[m, TARGET].mean()),
            "mean_prediction": float(p[m.to_numpy()].mean()),
            "roc_auc": float(roc_auc_score(test.loc[m, TARGET], p[m.to_numpy()])),
        }
        for name, m in groups.items()
    }


def show(title: str, results: dict) -> None:
    print(f"\n{title}\n{'':32} {'ROC AUC':>8} {'PR AUC':>8} {'reached':>8}")
    for name, s in results.items():
        if "roc_auc" in s:
            print(f"{name:32} {s['roc_auc']:8.3f} {s['pr_auc']:8.3f} {s['no_shows_reached']:8}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", action="store_true", help="read the features from PostgreSQL")
    parser.add_argument("--track", action="store_true", help="record the run in MLflow")
    parser.add_argument("--c", type=float, default=0.001, help="logistic regression: smaller means simpler")
    args = parser.parse_args()

    df = get_table(args.db)
    train, valid, test = split(df)
    parts = {"train": train, "valid": valid, "test": test}

    # choose on validation
    results = compare(train, valid, args.c)
    best = max(("logistic regression", "lightgbm"), key=lambda m: results[m]["pr_auc"])

    # refit on everything before June, then score the test week
    past = pd.concat([train, valid])
    model = (logistic(args.c) if best == "logistic regression" else boosting()).fit(
        past[FEATURES], past[TARGET]
    )
    p = model.predict_proba(test[FEATURES])[:, 1]
    report = {
        "rows": {k: len(v) for k, v in parts.items()},
        "no_show_rate": {k: float(v[TARGET].mean()) for k, v in parts.items()},
        "validation": results,
        "chosen_model": best,
        "test": {
            best: {
                **score(test[TARGET], p),
                "roc_auc_95ci": auc_interval(test[TARGET], p),
                "mean_prediction": float(p.mean()),
            },
            **simple_rules(test),
            "random calls": {"precision": float(test[TARGET].mean()), "recall": CAPACITY},
        },
        "groups": by_group(test, p),
    }
    show("Validation (used to choose)", results)
    show("Test week (never used to choose)", report["test"])

    promoted = True
    if args.track:
        from . import tracking

        tracking.start()
        tags = {"data": "postgresql" if args.db else "csv"}
        params = {**{name: {} for name in results if "(rule)" in name}, "logistic regression": {"C": args.c}}
        for name, scores in results.items():
            tracking.log_candidate(name, params.get(name, boosting().get_params()), scores, tags)
        chosen = params.get(best, boosting().get_params())
        version, promoted = tracking.log_final(
            best, model, past[FEATURES].head(5), chosen, results[best], report["test"][best], tags
        )
        print(
            f"\nMLflow: saved as version {version}.",
            "It is the new champion." if promoted else "The champion did not change.",
        )

    if promoted:
        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump(model, ROOT / "models" / "model.joblib", compress=3)
        (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2))
        # demo data for the dashboard, without patient or appointment ids
        demo = test[["day", *FEATURES, TARGET]].assign(risk=p.round(4))
        demo.to_csv(ROOT / "data" / "demo" / "test_week.csv", index=False)


if __name__ == "__main__":
    main()
