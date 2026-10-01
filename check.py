"""The project's check.

    ./venv/bin/python check.py

1. The models reproduce the published CDNOW parameters.
2. The BG/NBD formula agrees with a simulation: 200,000 made-up customers drawn from the fitted model.
3. No peeking: test-snapshot features are identical when every purchase after the cutoff is deleted.
4. The reported scores recompute from the saved per-customer predictions.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import clv
import model

HERE = Path(__file__).parent


def simulate_new_customers(p, t, n=200_000, seed=0):
    """Draw each customer's buying rate and dropout chance, then play the purchase process forward to time t."""
    rng = np.random.default_rng(seed)
    lam = rng.gamma(p["r"], 1 / p["alpha"], n)
    drop = rng.beta(p["a"], p["b"], n)
    clock, count, alive = np.zeros(n), np.zeros(n), np.ones(n, bool)
    while alive.any():
        clock[alive] += rng.exponential(1 / lam[alive])
        bought = alive & (clock <= t)
        count[bought] += 1
        alive = bought & (rng.random(n) >= drop)
    return count.mean()


def main():
    rep = json.loads((HERE / "results" / "replication.json").read_text())
    pub, ours = rep["published"], rep["ours"]
    for k in ["r", "alpha", "a", "b"]:
        assert abs(ours[k] - pub[k]) < 0.001, k
    for k in ["p", "q", "gamma"]:
        assert abs(ours[k] - pub[k]) < 0.01, k
    assert abs(ours["log_likelihood"] - pub["log_likelihood"]) < 0.1 and ours["gg_customers"] == pub["gg_customers"]

    scores = json.loads((HERE / "results" / "scores.json").read_text())
    bg = scores["bgnbd"]
    t = 26.0
    sim, formula = simulate_new_customers(bg, t), clv.expected_purchases_new(bg, t)
    assert abs(sim - formula) / formula < 0.02, (sim, formula)
    fresh = pd.DataFrame({"x": [0], "t_x": [0.0], "T": [0.0]})
    assert np.isclose(clv.expected_purchases(bg, fresh, t)[0], formula), "the two BG/NBD formulas disagree for a new customer"

    p, c = model.load()
    full = model.snapshot(p, c, model.TEST_CUTOFF, model.DATA_END)
    cut = model.snapshot(p[p["date"] <= model.TEST_CUTOFF], c, model.TEST_CUTOFF, model.DATA_END)
    assert full[model.FEATURES].equals(cut[model.FEATURES]), "a feature uses data after the cutoff"

    saved = pd.read_csv(HERE / "results" / "test_customers.csv.gz", index_col=0)
    y = saved["churned"].values
    for name, col, sign in [("BG/NBD (fewest expected purchases)", "bgnbd_purchases", -1),
                            ("Recency rule (longest since last purchase)", "recency_days", 1), ("Gradient boosting", "gb_churn", 1)]:
        assert abs(roc_auc_score(y, sign * saved[col]) - scores["churn"][name]["auc"]) < 1e-3, name
    assert abs(saved["future_revenue"].sum() - scores["test"]["actual_revenue"]) < 1
    pred, act = scores["test"]["bgnbd_predicted_purchases"], scores["test"]["actual_purchases"]
    print(f"OK: CDNOW parameters reproduced; formula {formula:.3f} vs simulation {sim:.3f} purchases in {t:.0f} weeks; "
          f"no feature sees past the cutoff; scores recompute (BG/NBD predicted {pred:,.0f} purchases, actual {act:,})")


if __name__ == "__main__":
    main()
