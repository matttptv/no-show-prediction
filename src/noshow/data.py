"""Download, validate and clean the raw appointments file."""
from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "appointments.csv"
MD5 = "cc55525de6e2b615aeba50095e8aaa95"
# Public mirror of the Kaggle file, checked against the hash above.
URL = (
    "https://raw.githubusercontent.com/polejowska/mappshow-ml-xai/"
    "HEAD/data/KaggleV2-May-2016.csv"
)

RENAME = {
    "PatientId": "patient_id",
    "AppointmentID": "appointment_id",
    "Gender": "sex",
    "ScheduledDay": "booked_at",
    "AppointmentDay": "day",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "welfare",
    "Hipertension": "hypertension",
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "disability",
    "SMS_received": "sms",
    "No-show": "no_show",
}


def download(path: Path = RAW) -> Path:
    """Fetch the raw file once and refuse it if the content is not the expected one."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, path)
    if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"{path} does not match the expected dataset")
    return path


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename, parse dates and drop impossible rows."""
    df = raw.rename(columns=RENAME)[list(RENAME.values())].copy()
    df["patient_id"] = df["patient_id"].astype(str)
    for col in ("booked_at", "day"):
        df[col] = pd.to_datetime(df[col]).dt.tz_localize(None)
    df["no_show"] = (df["no_show"] == "Yes").astype(int)
    df["lead_days"] = (df["day"] - df["booked_at"].dt.normalize()).dt.days

    # 5 rows are booked after the visit happened and 1 patient has age -1.
    ok = (df["lead_days"] >= 0) & (df["age"] >= 0)
    return df[ok].sort_values(["day", "booked_at"]).reset_index(drop=True)


def load() -> pd.DataFrame:
    return clean(pd.read_csv(download()))
