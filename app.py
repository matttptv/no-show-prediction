"""Dashboard for a clinic: who should we call tomorrow?  Run: streamlit run app.py"""
from pathlib import Path
import sys

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from noshow.features import FEATURES, PRIOR_RATE, PRIOR_WEIGHT  # noqa: E402

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
BLUE, LIGHT = "#1f78c4", "#a5d5f8"

st.set_page_config(page_title="No-show prediction", layout="wide")


@st.cache_resource
def get_model():
    return joblib.load(ROOT / "models" / "model.joblib")


@st.cache_data
def get_visits() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "demo" / "test_week.csv", parse_dates=["day"])


visits = get_visits()
st.title("Who should the clinic call tomorrow?")
st.write(
    "A model ranks booked patients by the risk of missing their visit. "
    "These are real, anonymous visits from June 2016 in Vitória, Brazil, "
    "and the model never saw them during training."
)

plan, single = st.tabs(["Plan the calls", "Check one patient"])

with plan:
    left, right = st.columns([1, 2], gap="large")
    with left:
        day = st.selectbox("Day of the visits", sorted(visits["day"].unique()), format_func=lambda d: pd.Timestamp(d).strftime("%A, %d %B %Y"))
        today = visits[visits["day"] == day].sort_values("risk", ascending=False)
        calls = st.slider("Calls the team can make", 10, len(today), round(len(today) * 0.2), 10)
        cost = st.number_input("Cost of one call (€)", 0.0, 50.0, 1.0, 0.5)
        value = st.number_input("Value of one recovered visit (€)", 0.0, 500.0, 40.0, 5.0)
        saved = st.slider("Called no-shows who then attend", 0, 100, 25, 5, format="%d%%") / 100
        st.caption("Costs and recovery rate are your assumptions. They do not come from the data.")

    called = today.head(calls)
    hits, base = int(called["no_show"].sum()), today["no_show"].mean()
    with right:
        a, b, c = st.columns(3)
        a.metric("No-shows reached", hits, f"{hits - calls * base:+.0f} vs random calls")
        b.metric("Calls that reach a no-show", f"{hits / calls:.0%}", f"random: {base:.0%}", delta_color="off")
        c.metric("Estimated result", f"€{hits * saved * value - calls * cost:,.0f}")
        curve = pd.DataFrame({"Calls": range(1, len(today) + 1), "Model": today["no_show"].cumsum().to_numpy()})
        curve["Random"] = curve["Calls"] * base
        fig = px.line(curve, x="Calls", y=["Model", "Random"], color_discrete_sequence=[BLUE, LIGHT], labels={"value": "No-shows reached", "variable": ""})
        fig.add_vline(x=calls, line_dash="dot")
        st.plotly_chart(fig, width="stretch")
    st.subheader("Call list")
    st.dataframe(
        called[["risk", "lead_days", "age", "past_visits", "past_no_shows", "sms"]].reset_index(drop=True),
        width="stretch",
        column_config={
            "risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1, format="percent"),
            "lead_days": "Days waiting", "age": "Age", "past_visits": "Past visits",
            "past_no_shows": "Past no-shows", "sms": st.column_config.CheckboxColumn("SMS sent"),
        },
    )

with single:
    a, b = st.columns(2, gap="large")
    with a:
        lead = st.slider("Days between booking and visit", 1, 90, 14)
        age = st.slider("Age", 0, 100, 35)
        past = st.number_input("Past visits", 0, 50, 2)
        missed = st.number_input("Past no-shows", 0, int(past), 0)
        weekday = st.selectbox("Weekday of the visit", DAYS)
        sms = st.checkbox("SMS reminder sent", True)
        female = st.checkbox("Female", True)
        conditions = st.multiselect("Conditions", ["hypertension", "diabetes", "disability"])
    row = {
        "lead_days": lead, "age": age, "is_female": int(female), "sms": int(sms), "weekday": DAYS.index(weekday),
        "booked_hour": 10, "visits_same_day": 1, "past_visits": past, "past_no_shows": missed,
        "past_rate": (missed + PRIOR_RATE * PRIOR_WEIGHT) / (past + PRIOR_WEIGHT),
        **{c: int(c in conditions) for c in ("hypertension", "diabetes", "disability")},
    }
    risk = get_model().predict_proba(pd.DataFrame([row])[FEATURES])[0, 1]
    with b:
        st.metric("Risk of missing the visit", f"{risk:.0%}")
        st.progress(float(risk))
        st.write(f"In the test week, {(visits['risk'] < risk).mean():.0%} of booked visits had a lower risk.")
        st.info("Use this to offer help, such as a call or a new time. Never use it to refuse or overbook a patient.")
