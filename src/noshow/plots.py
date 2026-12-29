"""Create the figures used in the README.  Run: python -m noshow.plots"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ROOT, load

OUT = ROOT / "reports" / "figures"
BLUE, LIGHT, INK = "#1f78c4", "#a5d5f8", "#21384e"
WAITS = [2, 7, 14, 30, 10_000]
WAIT_NAMES = ["3-7 days", "8-14 days", "15-30 days", "over 30 days"]


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontweight="bold", color=INK, fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")


def bars(ax, x, values, **kw):
    drawn = ax.bar(x, values, **kw)
    ax.bar_label(drawn, labels=[f"{v:.0%}" for v in values], padding=3, color=INK)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()

    wait = pd.cut(
        df["lead_days"], [-1, 0, 2, 7, 14, 30, 10_000], labels=["same day", "1-2 days", *WAIT_NAMES]
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    rate = df.groupby(wait, observed=True)["no_show"].mean()
    bars(ax, rate.index, rate.values, color=BLUE)
    style(ax, "The longer the wait, the more patients miss the visit")
    ax.set_ylabel("No-show rate")
    fig.savefig(OUT / "wait.png", dpi=150, bbox_inches="tight")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1, 2.4], sharey=True)
    raw = df.groupby("sms")["no_show"].mean()
    bars(a, ["No SMS", "SMS"], raw.values, color=[LIGHT, BLUE])
    style(a, "All visits: SMS looks harmful")
    late = df[df["lead_days"] > 2]
    table = (
        late.groupby([pd.cut(late["lead_days"], WAITS, labels=WAIT_NAMES), "sms"], observed=True)["no_show"]
        .mean()
        .unstack()
    )
    x = np.arange(len(table))
    bars(b, x - 0.2, table[0].values, width=0.38, color=LIGHT, label="No SMS")
    bars(b, x + 0.2, table[1].values, width=0.38, color=BLUE, label="SMS")
    b.set_xticks(x, table.index)
    b.legend(frameon=False, loc="upper left", ncols=2)
    b.set_ylim(0, 0.47)
    style(b, "Same waiting time: SMS goes with fewer no-shows")
    a.set_ylabel("No-show rate")
    fig.savefig(OUT / "sms.png", dpi=150, bbox_inches="tight")

    demo = pd.read_csv(ROOT / "data" / "demo" / "test_week.csv")
    test = json.loads((ROOT / "reports" / "metrics.json").read_text())["test"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    groups = demo.groupby(pd.qcut(demo["risk"], 10))[["risk", "no_show"]].mean()
    a.plot([0, 0.5], [0, 0.5], color=LIGHT, lw=2)
    a.plot(groups["risk"], groups["no_show"], "o-", color=BLUE)
    a.set(xlabel="Predicted risk", ylabel="Observed no-show rate")
    a.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    style(a, "Calibration on the test week")
    names = {
        "random calls": "Random",
        "longest wait first (rule)": "Longest\nwait",
        "most past no-shows first (rule)": "Past\nno-shows",
    }
    rows = [(names.get(k, "Model"), v["precision"]) for k, v in test.items()][::-1]
    bars(b, [r[0] for r in rows], [r[1] for r in rows], color=[LIGHT] * (len(rows) - 1) + [BLUE])
    b.set_ylim(0, 0.43)
    style(b, "Share of calls that reach a real no-show")
    fig.savefig(OUT / "results.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
