import pandas as pd

from noshow.audit import by_call


def test_two_bookings_on_one_day_are_one_call():
    test = pd.DataFrame(
        {
            "patient_id": ["a", "a", "b", "c", "d", "e"],
            "day": ["1"] * 6,
            "no_show": [1, 1, 0, 0, 0, 0],
            "p": [0.9, 0.8, 0.1, 0.1, 0.1, 0.1],
            "lead_days": [1, 1, 9, 2, 2, 2],
        }
    )
    result = by_call(test)
    assert result["model"]["called"] == 1 and result["model"]["no_shows_reached"] == 1
    assert result["longest wait first (rule)"]["no_shows_reached"] == 0
