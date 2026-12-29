import pytest
from fastapi.testclient import TestClient

from noshow.api import app
from noshow.data import load
from noshow.features import FEATURES, build, from_booking

client = TestClient(app)
A = {
    "id": "A",
    "booked_on": "2016-05-30",
    "appointment_on": "2016-06-01",
    "age": 60,
    "sex": "F",
    "sms": False,
    "past_visits": 1,
    "past_no_shows": 1,
}
B = {**A, "id": "B", "booked_on": "2016-04-20", "age": 25, "past_visits": 0, "past_no_shows": 0}


def test_riskiest_patient_comes_first():
    answer = client.post("/call-list", json={"calls": 1, "appointments": [A, B]})
    assert answer.status_code == 200
    assert [c["id"] for c in answer.json()["call_list"]] == ["B"]


@pytest.mark.parametrize(
    "wrong", [{"age": -1}, {"past_no_shows": 5}, {"appointment_on": "2016-05-30"}, {"sex": "X"}]
)
def test_impossible_data_is_refused(wrong):
    assert client.post("/call-list", json={"calls": 1, "appointments": [{**A, **wrong}]}).status_code == 422


def test_api_builds_the_same_features_as_training():
    trained = build(load()).tail(500).reset_index(drop=True)
    sent = trained.assign(booked_on=trained["booked_at"].dt.date, appointment_on=trained["day"].dt.date)
    # The API does not ask for these two, so it uses a typical value.
    columns = [c for c in FEATURES if c not in ("booked_hour", "visits_same_day")]
    assert (from_booking(sent)[columns] - trained[columns]).abs().to_numpy().max() < 1e-9
