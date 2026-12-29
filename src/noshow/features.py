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


def from_booking(df: pd.DataFrame) -> pd.DataFrame:
    """Turn a list of bookings that already carry the patient's history into model features.

    Used by the dashboard and the API. Columns that are not sent get a typical value.
    """
    booked, day = (
        pd.to_datetime(df["booked_on"], errors="coerce"),
        pd.to_datetime(df["appointment_on"], errors="coerce"),
    )
    out = pd.DataFrame(0.0, index=df.index, columns=FEATURES)
    out["booked_hour"], out["visits_same_day"] = 10, 1
    for column in ("age", "sms", "past_visits", "past_no_shows", "hypertension", "diabetes", "disability"):
        if column in df:
            out[column] = pd.to_numeric(df[column], errors="coerce")
    out["lead_days"] = (day - booked).dt.days
    out["weekday"] = day.dt.day_of_week
    out["is_female"] = (df["sex"].astype(str).str.upper().str[0] == "F").astype(int)
    out["past_rate"] = (out["past_no_shows"] + PRIOR_RATE * PRIOR_WEIGHT) / (
        out["past_visits"] + PRIOR_WEIGHT
    )
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Return the modelling table: visits booked at least one day ahead."""
    out = add_history(df)
    out["is_female"] = (out["sex"] == "F").astype(int)
    out["weekday"] = out["day"].dt.day_of_week
    out["booked_hour"] = out["booked_at"].dt.hour
    # A same-day booking leaves no time to call the patient, so it is not a target.
    return out[out["lead_days"] >= 1].reset_index(drop=True)
