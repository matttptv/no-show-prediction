"""Streamlit dashboard.  Run: streamlit run app.py"""

import json
import sys
from base64 import b64encode
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
import plotly.graph_objects as graph
import streamlit as st

from dashboard.texts import TEXT

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from noshow.features import FEATURES, from_booking  # noqa: E402

DEMO = ROOT / "data" / "demo" / "test_week.csv"
METRICS = ROOT / "reports" / "metrics.json"
REPO = "https://github.com/matttptv/no-show-prediction"
DATASET = "https://www.kaggle.com/datasets/joniarroba/noshowappointments"
FILE_COLUMNS = ["booked_on", "appointment_on", "age", "sex", "sms", "past_visits", "past_no_shows"]
DARK, BLUE, LIGHT = "#21384e", "#1f78c4", "#b9defa"
PERSON = '<circle cx="12" cy="7" r="6"/><path d="M2 34V24a10 9 0 0 1 20 0v10z"/>'
PHONE = (
    '<path d="M6.6 10.8a15 15 0 0 0 6.6 6.6l2.2-2.2q.5-.5 1.1-.2 1.7.5 3.5.5 1 0 1 1V20q0 1-1 1'
    'A17 17 0 0 1 3 4q0-1 1-1h3.5q1 0 1 1 0 1.8.5 3.5.2.7-.2 1.1z"/>'
)


def picture(size: str, shape: str, color: str) -> str:
    # st.html strips inline SVG, so the drawing goes in as an image
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size}" fill="{color}">{shape}</svg>'
    return f'<img alt="" src="data:image/svg+xml;base64,{b64encode(svg.encode()).decode()}">'


def person(color: str) -> str:
    return picture("24 34", PERSON, color)


def phone(color: str) -> str:
    return picture("24 24", PHONE, color)


def section(*parts: str) -> None:
    st.html(f'<div class="s">{"".join(parts)}</div>')


st.set_page_config(page_title="Who should the clinic call?", page_icon="📞", layout="wide")


@st.cache_resource
def get_model():
    model = joblib.load(ROOT / "models" / "model.joblib")
    model.predict_proba(pd.DataFrame(0.0, index=[0], columns=FEATURES))  # warm up
    return model


@st.cache_data
def read_data(changed_at):  # changed_at is only there to refresh the cache
    visits = pd.read_csv(DEMO, parse_dates=["day"])
    results = json.loads(METRICS.read_text())["test"]
    first_day = visits[visits["day"] == visits["day"].min()]
    return visits, results, first_day.sort_values("risk", ascending=False, ignore_index=True)


def get_data():
    return read_data((DEMO.stat().st_mtime, METRICS.stat().st_mtime))


def history(t, p) -> str:
    if p.past_visits == 0:
        return t["new"]
    if p.past_visits == 1:
        return t["one_bad" if p.past_no_shows else "one"]
    return t["history" if p.past_no_shows else "clean"].format(m=p.past_no_shows, v=p.past_visits)


def waiting(t, p) -> str:
    return t["wait_1"] if p.lead_days == 1 else t["wait"].format(v=p.lead_days)


def found_by(results) -> tuple:
    """Return the number of calls and the no-shows found by the model, the rule and chance."""
    model = next(v for v in results.values() if "roc_auc_95ci" in v)
    calls = model["called"]
    rule = results["most past no-shows first (rule)"]["no_shows_reached"]
    return calls, model["no_shows_reached"], rule, calls * results["random calls"]["precision"]


def number(t, value) -> str:
    text = f"{value:,.0f}"
    return text.replace(",", ".") if t is TEXT["Português"] else text


def truth(t, p) -> str:
    return f'<em class="{"m" if p.no_show else ""}">{t["missed"] if p.no_show else t["came"]}</em>'


def features_from_file(t, file) -> pd.DataFrame:
    df = pd.read_csv(file, nrows=20_000)
    lost = [c for c in FILE_COLUMNS if c not in df]
    if lost:
        raise ValueError(t["missing_cols"].format(c=", ".join(lost)))
    out = from_booking(df[FILE_COLUMNS])
    valid_history = out["past_no_shows"].between(0, out["past_visits"])
    good = (out["lead_days"] >= 1) & out["age"].between(0, 115) & valid_history
    out = out[good & out.notna().all(axis=1)]
    if out.empty:
        raise ValueError(t["empty"])
    return out


def template(day: pd.DataFrame) -> str:
    d = day.iloc[:: max(1, len(day) // 20)].head(20)
    return pd.DataFrame(
        {
            "booked_on": (d["day"] - pd.to_timedelta(d["lead_days"], unit="D")).dt.date,
            "appointment_on": d["day"].dt.date,
            "age": d["age"],
            "sex": d["is_female"].map({1: "F", 0: "M"}),
            "sms": d["sms"],
            "past_visits": d["past_visits"],
            "past_no_shows": d["past_no_shows"],
        }
    )[FILE_COLUMNS].to_csv(index=False)


def go(step: int) -> None:
    st.session_state.step = step
    st.session_state.pop("pick", None)


def pick(letter: str | None) -> None:
    st.session_state.pick = letter


def problem(t, visits, results, day):
    calls, by_model, by_rule, chance = found_by(results)
    missing = round(visits["no_show"].mean() * 100)
    away = {int(i * 100 / missing + 1.5) for i in range(missing)}
    people = "".join(person(DARK if i in away else LIGHT) for i in range(100))
    summary = t["sum"].format(
        calls=number(t, calls), a=number(t, by_model), r=number(t, by_rule), b=number(t, chance)
    )
    week = t["week"].format(total=number(t, len(visits)), gone=number(t, visits["no_show"].sum()))
    section(
        f'<p class="name">{t["name"]}</p><h1>{t["h1"]}</h1><p>{t["p1"]}</p><p>{summary}</p>',
        f'<h2>{week}</h2><div class="people">{people}</div>',
        f'<div class="key"><span><i style="background:{DARK}"></i>{missing}% {t["l2"]}</span>',
        f'<span><i style="background:{LIGHT}"></i>{100 - missing}% {t["l1"]}</span></div>',
        f'<p class="src">{t["each"].format(v=round(len(visits) / 100))} {t["source"]} ',
        f'<a href="{DATASET}">Kaggle</a>.</p>',
    )


def three_patients(day) -> dict:
    """A case where the rule and the model disagree, plus a patient who never missed."""
    once = day.query(
        "past_visits == 1 and past_no_shows == 1 and lead_days <= 2 and age >= 60 and no_show == 0"
    )
    new = day.query("past_visits == 0 and lead_days >= 40 and 18 <= age <= 30 and no_show == 1")
    never = day.query("past_visits >= 4 and past_no_shows == 0 and lead_days <= 7")
    return {"A": once.iloc[0], "B": new.iloc[0], "C": never.iloc[-1]}


def disagreement(visits, calls: int) -> tuple:
    """No-show outcomes of the patients that only the model, or only the rule, would call."""
    model, rule = (
        set(visits[column].sort_values(ascending=False, kind="stable").index[:calls])
        for column in ("risk", "past_rate")
    )
    return visits.loc[list(model - rule), "no_show"], visits.loc[list(rule - model), "no_show"]


def idea(t, visits, results, day):
    section(f"<h1>{t['h2']}</h1><p>{t['p2']}</p>")
    trio = three_patients(day)
    rule = max(trio, key=lambda x: trio[x]["past_rate"])
    best = max(trio, key=lambda x: trio[x]["risk"])
    choice = st.session_state.get("pick")
    for column, (x, p) in zip(st.columns(3), trio.items(), strict=True):
        with column, st.container(border=True):
            card = [
                person(BLUE if choice and x == best else LIGHT),
                f"<h3>{t['patient'].format(i=x)}</h3><p>{t['years'].format(v=p.age)}</p>",
                f"<p>{history(t, p)}</p><p>{waiting(t, p)}</p>",
            ]
            if choice:
                card.append(f"<strong>{p.risk:.0%}</strong><p>{t['risk']}</p>")
                card.append(f"<p style='margin-top:12px'>{t['really']}: {truth(t, p)}</p>")
            section('<div class="card">', *card, "</div>")
            if not choice:
                st.button(t["choose"].format(x=x), on_click=pick, args=(x,), width="stretch", key=f"pick-{x}")
    if choice:
        verdict = t["right"] if choice == best else t["wrong"].format(x=best)
        why = t["why"].format(rule=rule, best=best, days=trio[best]["lead_days"])
        only_model, only_rule = disagreement(visits, found_by(results)[0])
        fair = t["fair"].format(
            n=number(t, len(only_model)), a=f"{only_model.mean():.0%}", b=f"{only_rule.mean():.0%}"
        )
        section(f"<p><b>{verdict}</b> {why}</p><p>{fair}</p>")
        st.button(t["again"], on_click=pick, args=(None,), type="tertiary")


def result(t, visits, results, day):
    calls, by_model, by_rule, chance = found_by(results)
    rows = []
    for name, found in ((t["random"], chance), (t["rule"], by_rule), (t["model"], by_model)):
        dark = round(found / calls * 20)
        count = t["of"].format(n=number(t, round(found)))
        phones = phone(DARK) * dark + phone(LIGHT) * (20 - dark)
        rows.append(f'<div class="way"><div><span>{name}</span><b>{count}</b></div>')
        rows.append(f'<section class="phones">{phones}</section></div>')
    section(
        f"<h1>{t['h3'].format(n=by_model - by_rule)}</h1><p>{t['p3'].format(calls=number(t, calls))}</p>",
        *rows,
        f'<p class="src">{t["scale"].format(v=round(calls / 20))}</p><p>{t["proof"]}</p>',
        f"<h2>{t['h_value']}</h2>",
    )
    share = st.slider(t["share"], 0, 100, 30, 5)
    saved, saved_rule = (round(x * share / 100) for x in (by_model, by_rule))
    value = t["value"].format(p=share, a=number(t, saved), d=number(t, saved - saved_rule))
    section(f'<p style="margin:0">{value}</p><p class="src">{t["guess"]}</p>')


def chart(t, visits, results, day):
    section(f"<h1>{t['hc']}</h1><p>{t['pc']}</p>")
    week = visits.sort_values("risk", ascending=False)["no_show"].cumsum().to_numpy()
    simple = visits.sort_values("past_rate", ascending=False, kind="stable")["no_show"].cumsum().to_numpy()
    size, total = len(week), int(week[-1])
    calls = st.slider(t["calls"], 500, 17_000, 3_500, 500)
    found, by_rule, chance = int(week[calls - 1]), int(simple[calls - 1]), calls * total / size
    line = t["line"].format(
        calls=number(t, calls), a=number(t, found), r=number(t, by_rule), b=number(t, chance)
    )
    section(f'<p style="margin:0;font-size:23px">{line}</p>')

    x = [0, *range(50, size, 50), size]
    fig = graph.Figure()
    fig.add_scatter(
        x=x,
        y=[i * total / size for i in x],
        name=t["short"][0],
        line=dict(color="#93a9bb", width=3, dash="dot"),
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=x,
        y=[0, *(int(simple[i - 1]) for i in x[1:])],
        name=t["short"][1],
        line=dict(color="#7fbdeb", width=4),
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=x,
        y=[0, *(int(week[i - 1]) for i in x[1:])],
        name=t["short"][2],
        line=dict(color=BLUE, width=4),
        fill="tonexty",
        fillcolor="rgba(31,120,196,.16)",
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=[calls, calls],
        y=[by_rule, found],
        mode="lines+markers",
        showlegend=False,
        line=dict(color=DARK, width=3),
        marker=dict(size=11),
        hoverinfo="skip",
    )
    room = calls > 3_000  # near the axis the label goes above the point, not to its left
    fig.add_annotation(
        x=calls,
        y=found,
        text=f"<b>{t['gap'].format(n=number(t, found - by_rule))}</b>",
        showarrow=False,
        xanchor="right" if room else "center",
        yanchor="bottom",
        xshift=-8 if room else 24,
        yshift=8 if room else 34,
        font=dict(size=21, color=DARK),
    )
    fig.update_layout(
        height=430,
        legend=dict(
            orientation="h",
            x=0,
            y=1.02,
            yanchor="bottom",
            traceorder="reversed",
            itemclick=False,
            itemdoubleclick=False,
            font=dict(size=17),
        ),
        margin=dict(l=0, r=10, t=30, b=0),
        separators=",." if t is TEXT["Português"] else ".,",
        font=dict(size=16, color=DARK),
    )
    fig.update_xaxes(title=t["x"], range=[0, size * 1.01], showgrid=False, tickformat=",d", fixedrange=True)
    fig.update_yaxes(title=t["y"], range=[0, total * 1.12], tickformat=",d", fixedrange=True)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    section(f'<p class="src" style="margin:0">{t["rule_is"]} {t["end"]}</p>')


def run(t, visits, results, day):
    section(f"<h1>{t['h4']}</h1><p>{t['p4']}</p>")
    source = st.segmented_control(
        "Source",
        [0, 1],
        default=0,
        required=True,
        format_func=lambda i: t["from"][i],
        label_visibility="collapsed",
    )
    a, b = st.columns(2, gap="large")
    if source == 0:
        chosen = a.selectbox(
            t["day"],
            sorted(visits["day"].unique()),
            format_func=lambda d: t["date"].format(d=pd.Timestamp(d).day),
        )
        table = visits[visits["day"] == chosen].drop(columns="risk")
    else:
        a.download_button(
            t["template"], template(day), "example_appointments.csv", "text/csv", width="stretch"
        )
        file = a.file_uploader(t["upload"], type="csv")
        a.caption(t["privacy"])
        if file is None:
            return
        try:
            table = features_from_file(t, file)
        except Exception as error:
            a.error(t["bad"].format(e=error))
            return

    start = perf_counter()
    table["risk"] = get_model().predict_proba(table[FEATURES])[:, 1]
    table = table.sort_values("risk", ascending=False)
    ms = max(1, round((perf_counter() - start) * 1000))
    size = len(table)
    calls = b.slider(t["calls"], 10, min(500, size), min(100, size), 10) if size > 20 else size
    called = table.head(calls)
    section(f"<p>{t['ran'].format(n=number(t, size), ms=ms, calls=calls)}</p>")
    reveal = source == 0 and st.toggle(t["reveal"])
    if reveal:
        line = t["score_day"].format(
            calls=calls, n=int(called["no_show"].sum()), base=round(calls * table["no_show"].mean())
        )
        section(f'<p style="margin:0"><b>{line}</b></p>')
    first = called.head(10).astype({"past_visits": int, "past_no_shows": int, "lead_days": int, "age": int})
    rows = []
    for i, p in enumerate(first.itertuples(), 1):
        about = f"{history(t, p)}, {waiting(t, p)}, {t['years'].format(v=p.age)}"
        rows.append(f'<div class="row"><span>{i}</span><b>{p.risk:.0%}</b><div>{about}</div>')
        rows.append(f"{truth(t, p) if reveal else ''}</div>")
    st.html(f"<div>{''.join(rows)}</div>")
    export = called[["risk", "lead_days", "age", "past_visits", "past_no_shows", "sms"]].round({"risk": 3})
    st.download_button(t["save"], export.to_csv(index=False), "call_list.csv", "text/csv")


def built(t, visits, results, day):
    report = json.loads(METRICS.read_text())
    fill = {"raw": number(t, 110_527), "feat": number(t, sum(report["rows"].values()))}
    flow = "".join(
        f"<div><b>{a}</b><strong>{b.format(**fill)}</strong><span>{c}</span></div>" for a, b, c in t["flow"]
    )
    section(f'<h1>{t["h5"]}</h1><p>{t["p5"]}</p><div class="flow">{flow}</div>')
    sql, models, runs, tests = st.tabs(t["tabs"])
    with sql:
        st.markdown(f"{t['sql']} [03_features.sql]({REPO}/blob/main/sql/03_features.sql)")
        text = (ROOT / "sql" / "03_features.sql").read_text(encoding="utf-8")
        st.code(
            text[text.index("history AS (") : text.index("SELECT\n    a.appointment_id")].strip(),
            language="sql",
        )
    with models:
        st.markdown(f"{t['models']} [train.py]({REPO}/blob/main/src/noshow/train.py)")
        table = pd.DataFrame(
            [[k, v["roc_auc"], v["pr_auc"], v["no_shows_reached"]] for k, v in report["validation"].items()],
            columns=t["cols"],
        )
        st.table(table.set_index(t["cols"][0]).style.format({t["cols"][1]: "{:.3f}", t["cols"][2]: "{:.3f}"}))
    with runs:
        st.markdown(f"{t['mlflow']} [tracking.py]({REPO}/blob/main/src/noshow/tracking.py)")
        st.image(ROOT / "reports" / "figures" / "mlflow.png")
    with tests:
        items = "".join(f"<li>{x}</li>" for x in t["tests"])
        st.html(f'<ul class="checks">{items}</ul>')
        st.markdown(f"[tests/]({REPO}/tree/main/tests)")


st.html(f"<style>{(ROOT / 'dashboard' / 'style.css').read_text()}</style>")
data = get_data()
step = st.session_state.setdefault("step", 0)
left, right = st.columns([4.6, 1.4], vertical_alignment="center")
with right:
    mine = "Português" if (st.context.locale or "").lower().startswith("pt") else "English"
    t = TEXT[
        st.segmented_control(
            "Language", list(TEXT), default=mine, required=True, label_visibility="collapsed", width="stretch"
        )
    ]
with left, st.container(horizontal=True):
    for i, name in enumerate(t["steps"]):
        st.button(name, on_click=go, args=(i,), type="primary" if i == step else "tertiary", key=f"step-{i}")

(problem, idea, result, chart, run, built)[step](t, *data)

st.space("small")
with st.container(horizontal=True):
    if step:
        st.button(t["back"], on_click=go, args=(step - 1,))
    if step < 5:
        st.button(t["next"][step], on_click=go, args=(step + 1,), type="primary", key="next")
st.html(f'<div class="foot">{t["foot"]} <a href="{REPO}">{t["code"]}</a></div>')
