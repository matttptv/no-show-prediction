import numpy as np
import pandas as pd
import pytest

from noshow.data import RENAME, clean
from noshow.features import FEATURES, SENSITIVE, TARGET, build
from noshow.train import at_capacity, split


def raw(rows):
    """Build a tiny raw file from (patient, booked, day, age, no-show)."""
    base = dict.fromkeys(RENAME, 0) | {"Gender": "F", "Neighbourhood": "CENTRO"}
    return pd.DataFrame(
        [
            base
            | {
                "PatientId": p,
                "AppointmentID": i,
                "ScheduledDay": f"{b}T10:00:00Z",
                "AppointmentDay": f"{d}T00:00:00Z",
                "Age": a,
                "No-show": n,
            }
            for i, (p, b, d, a, n) in enumerate(rows)
        ]
    )


def test_clean_drops_impossible_rows():
    df = clean(
        raw(
            [
                (1, "2016-05-02", "2016-05-01", 30, "No"),
                (2, "2016-05-01", "2016-05-02", -1, "No"),
                (3, "2016-05-01", "2016-05-04", 30, "Yes"),
            ]
        )
    )
    assert len(df) == 1
    assert df.loc[0, "lead_days"] == 3 and df.loc[0, "no_show"] == 1


def test_history_only_uses_earlier_days():
    df = build(
        clean(
            raw(
                [
                    (1, "2016-05-01", "2016-05-02", 30, "Yes"),
                    (1, "2016-05-01", "2016-05-03", 30, "No"),
                    (1, "2016-05-01", "2016-05-03", 30, "Yes"),
                    (1, "2016-05-01", "2016-05-04", 30, "No"),
                    (2, "2016-05-01", "2016-05-05", 30, "No"),
                ]
            )
        )
    )
    assert df["past_visits"].tolist() == [0, 1, 1, 3, 0]
    assert df["past_no_shows"].tolist() == [0, 1, 1, 2, 0]


def test_outcome_never_leaks_into_its_own_features():
    a, b = (build(clean(raw([(1, "2016-05-01", "2016-05-03", 30, y)])))[FEATURES] for y in ("Yes", "No"))
    pd.testing.assert_frame_equal(a, b)


def test_same_day_bookings_are_not_targets():
    assert build(clean(raw([(1, "2016-05-02", "2016-05-02", 30, "No")]))).empty


def test_sensitive_columns_stay_out():
    assert not set(SENSITIVE + [TARGET, "neighbourhood"]) & set(FEATURES)


def test_split_is_ordered_in_time():
    train, valid, test = split(pd.DataFrame({"day": pd.date_range("2016-04-29", "2016-06-08")}))
    assert train["day"].max() < valid["day"].min() <= valid["day"].max() < test["day"].min()


def test_capacity_metric():
    result = at_capacity(np.array([1, 0, 0, 0, 1]), np.array([0.9, 0.1, 0.2, 0.3, 0.4]), share=0.4)
    assert result["precision"] == 1 and result["recall"] == 1
    assert result["lift"] == pytest.approx(2.5)
