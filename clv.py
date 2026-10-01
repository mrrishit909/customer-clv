"""BG/NBD and Gamma-Gamma customer-lifetime-value models, written from the papers (scipy only).

BG/NBD (Fader, Hardie & Lee 2005, "Counting Your Customers the Easy Way"): while "alive", a customer buys at
a steady rate (rates vary across customers: gamma(r, alpha)); after each purchase they may drop out for good
(dropout chance varies: beta(a, b)). It only needs, per customer:
    x    repeat purchases (distinct purchase days after the first)
    t_x  time from first to last purchase
    T    time from first purchase to the end of the observed period
Gamma-Gamma (Fader & Hardie 2013): a customer's average order value varies around their own mean; it is
fitted on customers with at least one repeat purchase, using the mean of their repeat orders.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, hyp2f1


def summarize(tx, end, start=None, unit_days=7.0):
    """Purchases (customer, date, amount) -> one row per customer with x, t_x, T and the mean repeat order value.
    Same-day purchases count as one; only purchases in [start, end] are used."""
    tx = tx[(tx["date"] <= end) & ((tx["date"] >= start) if start is not None else True)]
    days = tx.groupby(["customer", "date"], as_index=False)["amount"].sum().sort_values(["customer", "date"])
    first = days.groupby("customer")["date"].transform("min")
    days["repeat"] = days["date"] > first
    g = days.groupby("customer")
    out = pd.DataFrame({
        "x": g["repeat"].sum().astype(int),
        "t_x": (g["date"].max() - g["date"].min()).dt.days / unit_days,
        "T": (pd.Timestamp(end) - g["date"].min()).dt.days / unit_days,
        "first_purchase": g["date"].min(),
    })
    rep = days[days["repeat"]].groupby("customer")["amount"].mean()
    out["m_x"] = rep.reindex(out.index)
    return out


def bgnbd_ll(params, x, t_x, T):
    r, alpha, a, b = params
    a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    a3 = -(r + x) * np.log(alpha + T)
    with np.errstate(divide="ignore", invalid="ignore"):
        a4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + t_x), -np.inf)
    return a1 + a2 + np.logaddexp(a3, a4)


def fit_bgnbd(s):
    x, t_x, T = s["x"].values, s["t_x"].values, s["T"].values
    res = _best_fit(lambda p: -bgnbd_ll(np.exp(p), x, t_x, T).sum(),
                    [[0.5, 5.0, 0.8, 2.5], [1, 1, 1, 1], [0.2, 20, 0.3, 5], [2, 10, 2, 10]])
    r, alpha, a, b = np.exp(res.x)
    return {"r": r, "alpha": alpha, "a": a, "b": b, "log_likelihood": -res.fun}


def _best_fit(nll, starts):
    """Maximum likelihood from several starting points (in log space); keeps the best finite answer.
    One start on the retail data wandered to a far worse corner (log-likelihood -23,059 vs -22,493)."""
    best = None
    for start in starts:
        for method in ("Nelder-Mead", "L-BFGS-B"):
            with np.errstate(all="ignore"):
                res = minimize(nll, np.log(start), method=method, options={"maxiter": 20000})
            if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
                best = res
    return best


def p_alive(p, s):
    x, t_x, T = s["x"].values, s["t_x"].values, s["T"].values
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = np.where(x > 0, p["a"] / (p["b"] + x - 1) * ((p["alpha"] + T) / (p["alpha"] + t_x)) ** (p["r"] + x), 0.0)
    return 1 / (1 + odds)


def expected_purchases(p, s, t):
    """Expected number of purchases in the next t time units, given each customer's history (eq. 10 in the paper)."""
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    x, t_x, T = s["x"].values, s["t_x"].values, s["T"].values
    z = t / (alpha + T + t)
    num = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, z))
    return num * p_alive(p, s)


def expected_purchases_new(p, t):
    """Expected purchases in (0, t] for a customer just acquired (used to check the fit on the whole population)."""
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    return (a + b - 1) / (a - 1) * (1 - (alpha / (alpha + t)) ** r * hyp2f1(r, b, a + b - 1, t / (alpha + t)))


def gg_ll(params, m_x, x):
    p, q, g = params
    return (gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(g) + (p * x - 1) * np.log(m_x)
            + p * x * np.log(x) - (p * x + q) * np.log(g + m_x * x))


def fit_gamma_gamma(s):
    s = s[(s["x"] > 0) & (s["m_x"] > 0)]
    res = _best_fit(lambda v: -gg_ll(np.exp(v), s["m_x"].values, s["x"].values).sum(),
                    [[1, 1, 1], [1, 1, 5], [2, 3, 50], [5, 3, 15], [2, 4, 400]])
    p, q, g = np.exp(res.x)
    return {"p": p, "q": q, "gamma": g, "customers": len(s), "log_likelihood": -res.fun}


def expected_order_value(gg, s, population_mean):
    """Shrinks each repeat customer's observed mean toward the population; one-time buyers get the population mean."""
    p, q, g = gg["p"], gg["q"], gg["gamma"]
    x, m = s["x"].values, s["m_x"].fillna(0).values
    est = (g + m * x) * p / (p * x + q - 1)
    return np.where((x > 0) & (m > 0), est, population_mean)
