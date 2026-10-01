"""Step 3: predict, from 9 Jun 2011, which customers buy in the next 6 months and how much they spend; then check.

    ./venv/bin/python model.py

Out-of-time test: everything is decided with data up to the cutoff, and scored on the 6 months after it.
    train snapshot  cutoff 2010-12-09, outcome window 2010-12-10 .. 2011-06-09   (only the ML models need it)
    test snapshot   cutoff 2011-06-09, outcome window 2011-06-10 .. 2011-12-09   (every method is scored here)
Customers in a snapshot: anyone who bought in the 12 months before the cutoff. "Churned" = no purchase in the window.

Who will buy:   recency rule | BG/NBD (no labels needed) | logistic regression | gradient boosting
How much:       "same as the last 6 months" | BG/NBD x Gamma-Gamma
Writes results/scores.json and results/test_customers.csv.gz.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import clv

HERE = Path(__file__).parent
TRAIN_CUTOFF, TEST_CUTOFF, DATA_END = pd.Timestamp("2010-12-09"), pd.Timestamp("2011-06-09"), pd.Timestamp("2011-12-09")
FEATURES = ["recency_days", "frequency_12m", "monetary_12m", "aov_12m", "tenure_days", "gap_last", "uk"]


def load():
    p = pd.read_csv(HERE / "data" / "purchases.csv.gz", parse_dates=["date"]).rename(columns={})
    c = pd.read_csv(HERE / "data" / "customers.csv").set_index("customer")
    return p, c


def snapshot(p, c, cutoff, window_end):
    """Features as of the cutoff (only data on or before it) + what happened in (cutoff, window_end]."""
    past, future = p[p["date"] <= cutoff], p[(p["date"] > cutoff) & (p["date"] <= window_end)]
    last12 = past[past["date"] > cutoff - pd.Timedelta(days=365)]
    g, g12 = past.groupby("customer"), last12.groupby("customer")
    f = pd.DataFrame({"frequency_12m": g12.size(), "monetary_12m": g12["amount"].sum()})
    f["aov_12m"] = f["monetary_12m"] / f["frequency_12m"]
    f["recency_days"] = (cutoff - g["date"].max()).dt.days.reindex(f.index)
    # data starts 1 Dec 2009, so tenure is capped at a year to mean the same thing in both snapshots
    f["tenure_days"] = (cutoff - g["date"].min()).dt.days.reindex(f.index).clip(upper=365)
    two = past.sort_values("date").groupby("customer")["date"].apply(lambda s: (s.iloc[-1] - s.iloc[-2]).days if len(s) > 1 else np.nan)
    f["gap_last"] = two.reindex(f.index)
    f["uk"] = (c["country"].reindex(f.index) == "United Kingdom").astype(int)
    f["last6m_revenue"] = past[past["date"] > cutoff - pd.Timedelta(days=182)].groupby("customer")["amount"].sum().reindex(f.index).fillna(0)
    fut = future.groupby("customer")["amount"].agg(["size", "sum"]).reindex(f.index).fillna(0)
    f["future_purchases"], f["future_revenue"] = fut["size"].astype(int), fut["sum"]
    f["churned"] = (f["future_purchases"] == 0).astype(int)
    return f


def top_tenth(score, seed=0):
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), -np.asarray(score)))
    top = np.zeros(len(score), bool)
    top[order[: len(score) // 10]] = True
    return top


def main():
    p, c = load()
    train = snapshot(p, c, TRAIN_CUTOFF, TEST_CUTOFF)
    test = snapshot(p, c, TEST_CUTOFF, DATA_END)
    horizon_weeks = (DATA_END - TEST_CUTOFF).days / 7

    # BG/NBD + Gamma-Gamma: fitted on every purchase up to the test cutoff; no outcome labels used
    s = clv.summarize(p, end=TEST_CUTOFF)
    bg, gg = clv.fit_bgnbd(s), clv.fit_gamma_gamma(s)
    s = s.reindex(test.index)
    test["bgnbd_purchases"] = clv.expected_purchases(bg, s, horizon_weeks)
    test["p_alive"] = clv.p_alive(bg, s)
    pop_mean = s.loc[s["x"] > 0, "m_x"].mean()
    test["bgnbd_order_value"] = clv.expected_order_value(gg, s, pop_mean)
    test["bgnbd_clv_6m"] = test["bgnbd_purchases"] * test["bgnbd_order_value"]

    # supervised churn models: learn on the 2010 snapshot, predict the 2011 one
    X = lambda f: f[FEATURES].assign(monetary_12m=np.log1p(f["monetary_12m"]), aov_12m=np.log1p(f["aov_12m"]))
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X(train).fillna(-1), train["churned"])
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X(train), train["churned"])
    test["logit_churn"] = logit.predict_proba(X(test).fillna(-1))[:, 1]
    test["gb_churn"] = gb.predict_proba(X(test))[:, 1]

    y = test["churned"].values
    churn_scores = {"Recency rule (longest since last purchase)": test["recency_days"],
                    "BG/NBD (fewest expected purchases)": -test["bgnbd_purchases"],
                    "Logistic regression": test["logit_churn"], "Gradient boosting": test["gb_churn"]}
    churn = {name: {"auc": roc_auc_score(y, sc), "top10_churn_rate": float(y[top_tenth(sc)].mean())} for name, sc in churn_scores.items()}

    actual = test["future_revenue"].values
    value = {}
    for name, pred in {"Same as last 6 months": test["last6m_revenue"], "BG/NBD x Gamma-Gamma": test["bgnbd_clv_6m"]}.items():
        pred = pred.values
        value[name] = {"spearman": spearmanr(pred, actual).statistic, "mae": float(np.abs(pred - actual).mean()),
                       "predicted_total": float(pred.sum()), "top10_revenue_share": float(actual[top_tenth(pred)].sum() / actual.sum())}

    out = {
        "train": {"customers": len(train), "churn_rate": float(train["churned"].mean())},
        "test": {"customers": len(test), "churn_rate": float(y.mean()), "actual_revenue": float(actual.sum()),
                 "actual_purchases": int(test["future_purchases"].sum()), "bgnbd_predicted_purchases": float(test["bgnbd_purchases"].sum())},
        "bgnbd": bg, "gamma_gamma": gg, "horizon_weeks": horizon_weeks, "churn": churn, "value": value,
    }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "scores.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    test.round(4).to_csv(HERE / "results" / "test_customers.csv.gz")
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
