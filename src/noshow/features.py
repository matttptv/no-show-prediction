"""Feature engineering. Everything here is known the evening before the visit."""
from __future__ import annotations

import pandas as pd

TARGET = "no_show"
FEATURES = [
    "lead_days",
    "age",
    "is_female",
    "hypertension",
    "diabetes",
    "disability",
    "sms",
    "weekday",
    "booked_hour",
    "visits_same_day",
    "past_visits",
    "past_no_shows",
    "past_rate",
]
# Kept out of the model on purpose; see "Responsible use" in the README.
SENSITIVE = ["welfare", "alcoholism"]

PRIOR_RATE = 0.20  # overall no-show rate, used to shrink short histories
PRIOR_WEIGHT = 3


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Count each patient's visits and no-shows on *earlier days only*."""
    daily = (
        df.groupby(["patient_id", "day"], as_index=False)
        .agg(visits_same_day=("no_show", "size"), missed=("no_show", "sum"))
        .sort_values(["patient_id", "day"])
    )
    by_patient = daily.groupby("patient_id")
    daily["past_visits"] = by_patient["visits_same_day"].cumsum() - daily["visits_same_day"]
    daily["past_no_shows"] = by_patient["missed"].cumsum() - daily["missed"]
    daily["past_rate"] = (daily["past_no_shows"] + PRIOR_RATE * PRIOR_WEIGHT) / (
        daily["past_visits"] + PRIOR_WEIGHT
    )
    return df.merge(daily.drop(columns="missed"), on=["patient_id", "day"], how="left")


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Return the modelling table: visits booked at least one day ahead."""
    out = add_history(df)
    out["is_female"] = (out["sex"] == "F").astype(int)
    out["weekday"] = out["day"].dt.day_of_week
    out["booked_hour"] = out["booked_at"].dt.hour
    # A same-day booking leaves no time to call the patient, so it is not a target.
    return out[out["lead_days"] >= 1].reset_index(drop=True)
