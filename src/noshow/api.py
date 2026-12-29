"""The model as a service.  Run: python -m uvicorn noshow.api:app   Docs: localhost:8000/docs

A booking system sends tomorrow's appointments and gets back who to call first.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from .data import ROOT
from .features import FEATURES, from_booking

app = FastAPI(
    title="Medical no-show prediction",
    version="1.0.0",
    description="Send booked appointments, get the call list. Never use the score to refuse a patient.",
)


class Appointment(BaseModel):
    id: str = Field(description="Your own reference. Do not send names or patient numbers.", max_length=64)
    booked_on: date
    appointment_on: date
    age: int = Field(ge=0, le=115)
    sex: Literal["F", "M"]
    sms: bool = Field(description="Was an SMS reminder sent?")
    past_visits: int = Field(ge=0, description="Appointments on earlier days")
    past_no_shows: int = Field(ge=0, description="How many of those were missed")
    hypertension: bool = False
    diabetes: bool = False
    disability: bool = False

    @model_validator(mode="after")
    def possible(self):
        if self.appointment_on <= self.booked_on:
            raise ValueError("appointment_on must be after booked_on")
        if self.past_no_shows > self.past_visits:
            raise ValueError("past_no_shows cannot be greater than past_visits")
        return self


class Request(BaseModel):
    calls: int = Field(ge=1, description="How many calls the team can make")
    appointments: list[Appointment] = Field(min_length=1, max_length=20_000)
    model_config = {
        "json_schema_extra": {
            "example": {
                "calls": 1,
                "appointments": [
                    {
                        "id": "A",
                        "booked_on": "2016-05-30",
                        "appointment_on": "2016-06-01",
                        "age": 60,
                        "sex": "F",
                        "sms": False,
                        "past_visits": 1,
                        "past_no_shows": 1,
                    },
                    {
                        "id": "B",
                        "booked_on": "2016-04-20",
                        "appointment_on": "2016-06-01",
                        "age": 25,
                        "sex": "F",
                        "sms": True,
                        "past_visits": 0,
                        "past_no_shows": 0,
                    },
                ],
            }
        }
    }


class Call(BaseModel):
    position: int
    id: str
    risk: float


class CallList(BaseModel):
    received: int
    call_list: list[Call]


@lru_cache
def get_model():
    return joblib.load(ROOT / "models" / "model.joblib")


@app.get("/health")
def health() -> dict:
    get_model()
    return {"status": "ok"}


@app.post("/call-list")
def call_list(request: Request) -> CallList:
    """Order the appointments by risk and return the ones to call."""
    bookings = pd.DataFrame([a.model_dump() for a in request.appointments])
    bookings["risk"] = get_model().predict_proba(from_booking(bookings)[FEATURES])[:, 1]
    top = bookings.sort_values("risk", ascending=False, kind="stable").head(request.calls)
    return CallList(
        received=len(bookings),
        call_list=[
            Call(position=i, id=a.id, risk=round(a.risk, 4)) for i, a in enumerate(top.itertuples(), 1)
        ],
    )
