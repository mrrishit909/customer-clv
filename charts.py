"""Step 4: charts and the "who to win back" list from the test snapshot (results/test_customers.csv.gz).

    ./venv/bin/python charts.py

charts/01_fit.png, 02_churn.png, 03_value.png, results/targets.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

import clv

HERE = Path(__file__).parent
INK, DIM, GRID, BG, BLUE, ORANGE = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
    "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 14,
    "axes.titlelocation": "left", "axes.titlepad": 14,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / "charts" / name, dpi=150)
    plt.close(fig)


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    t = pd.read_csv(HERE / "results" / "test_customers.csv.gz", index_col=0)
    scores = json.loads((HERE / "results" / "scores.json").read_text())
    p = pd.read_csv(HERE / "data" / "purchases.csv.gz", parse_dates=["date"])
    s = clv.summarize(p, end=pd.Timestamp("2011-06-09")).reindex(t.index)

    # 01: does BG/NBD get the number of purchases right, customer group by customer group?
    grp = s["x"].clip(upper=10)
    f = pd.DataFrame({"actual": t["future_purchases"], "predicted": t["bgnbd_purchases"], "g": grp}).groupby("g").mean()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    xs = np.arange(len(f))
    ax.bar(xs, f["actual"], color=BLUE, width=0.62, label="actual purchases, Jun-Dec 2011")
    ax.plot(xs, f["predicted"], color=ORANGE, marker="o", markersize=8, linewidth=2, label="BG/NBD prediction")
    ax.set_xticks(xs, [str(int(i)) if i < 10 else "10+" for i in f.index])
    ax.set_xlabel("repeat purchases before 9 Jun 2011")
    ax.set_ylabel("purchases per customer")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title("Average purchases in the next 6 months, by how often customers had bought before")
    save(fig, "01_fit.png")

    # 02: how well each method ranks who will stop buying
    ch = scores["churn"]
    names = list(ch)[::-1]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    vals = [ch[n]["auc"] for n in names]
    ax.barh(names, vals, color=BLUE, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", color=INK, fontsize=10)
    ax.set_xlim(0.5, 0.82)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("AUC on the test half-year (0.5 = coin toss)")
    ax.set_title("Who stops buying? Ranking quality on Jun-Dec 2011")
    save(fig, "02_churn.png")

    # 03: where next half-year's revenue comes from, by predicted-value group
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, (col, color, label) in enumerate([("last6m_revenue", DIM, "ranked by last 6 months' spend"),
                                              ("bgnbd_clv_6m", BLUE, "ranked by BG/NBD x Gamma-Gamma")]):
        g = pd.qcut(t[col].rank(method="first", ascending=False), 10, labels=False) + 1
        share = t.groupby(g)["future_revenue"].sum() / t["future_revenue"].sum()
        ax.bar(share.index + (k - 0.5) * 0.38, share.values, width=0.36, color=color, label=label)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("customer group (1 = the 10% predicted to be worth most)")
    ax.legend(frameon=False, labelcolor=INK)
    ax.set_title("Share of Jun-Dec 2011 revenue from each tenth of customers")
    save(fig, "03_value.png")

    # who to win back: valuable last year, but the model thinks they are slipping away
    top_value = t["monetary_12m"] >= t["monetary_12m"].quantile(0.8)
    slipping = top_value & (t["p_alive"] < 0.5)
    targets = {
        "top20_customers": int(top_value.sum()),
        "slipping": int(slipping.sum()),
        "slipping_revenue_last_12m": float(t.loc[slipping, "monetary_12m"].sum()),
        "slipping_actually_churned": float(t.loc[slipping, "churned"].mean()),
        "other_top20_actually_churned": float(t.loc[top_value & ~slipping, "churned"].mean()),
    }
    (HERE / "results" / "targets.json").write_text(json.dumps(targets, indent=2) + "\n")
    print(f.round(3).to_string())
    print(json.dumps(targets, indent=2))


if __name__ == "__main__":
    main()
