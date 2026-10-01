# Who will buy again? Customer churn and lifetime value

For a real online gift retailer's customers, predict from 9 June 2011 who will stop buying over the next
six months and how much each will spend, then check against what actually happened. Two approaches go
head to head:

- the classic **BG/NBD + Gamma-Gamma** lifetime-value models, written from the papers with SciPy, which need no
  churn labels at all;
- **supervised machine learning**: logistic regression and gradient boosting trained on an earlier snapshot.

Build log: https://mrrishit909.github.io/projects/customer-clv/

## Steps

| Step | File | What it does |
|---|---|---|
| 1 | `clv.py`, `replicate.py` | both models from their papers; reproduces the published CDNOW parameters before touching new data |
| 2 | `prepare.py` → `data/` | purchase days per customer from the [retail-dbt](https://github.com/mrrishit909/retail-dbt) tables, net of same-day cancellations |
| 3 | `model.py` → `results/` | out-of-time test: features as of a cutoff, scored on the 6 months after it |
| 4 | `charts.py` → `charts/` | fit by customer group, churn ranking, revenue by predicted-value tenth, win-back list |
| 5 | `check.py` | published parameters, formula vs simulation, no peeking past the cutoff, scores recompute |

## Run it

```
python3 -m venv venv && ./venv/bin/pip install pandas scipy scikit-learn matplotlib duckdb
./venv/bin/python replicate.py      # downloads the 52 KB CDNOW sample
./venv/bin/python prepare.py        # only if rebuilding data/ (needs retail-dbt built); data/ is committed
./venv/bin/python model.py && ./venv/bin/python charts.py && ./venv/bin/python check.py
```

## First, reproduce the papers

| CDNOW sample (2,357 customers, 39-week calibration) | r | α | a | b | log-lik. | p | q | γ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Published (Fader, Hardie & Lee 2005; Fader & Hardie 2013) | 0.243 | 4.414 | 0.793 | 2.426 | −9582.4 | 6.25 | 3.74 | 15.44 |
| `clv.py` | 0.243 | 4.414 | 0.793 | 2.426 | −9582.4 | 6.25 | 3.74 | 15.44 |

`check.py` also simulates 200,000 customers from the fitted retail model. They average 1.730 purchases in
26 weeks, where the closed-form formula says 1.728.

## The test

- Customers who bought in the 12 months before the cutoff.
- The ML models learn on a snapshot at 9 Dec 2010, labelled by Dec 2010 – Jun 2011. Everything is scored on a
  snapshot at **9 Jun 2011**, against what happened from **10 Jun to 9 Dec 2011**: 4,321 customers, of whom 42.6% churned
  (no purchase).
- BG/NBD and Gamma-Gamma are fitted on purchases up to 9 Jun 2011 only.

## Results

| Who stops buying? | AUC | Churn rate among the 10% flagged first |
|---|---:|---:|
| Recency rule (longest since last purchase) | 0.731 | 75.9% |
| **BG/NBD (fewest expected purchases; no labels)** | **0.782** | 75.0% |
| Logistic regression | 0.777 | 74.1% |
| Gradient boosting | 0.760 | 72.7% |

| How much in the next 6 months? | Rank correlation | Mean abs. error | Predicted total | Top 10% capture |
|---|---:|---:|---:|---:|
| Same as last 6 months | 0.550 | £620 | £3.04M | 60.2% |
| BG/NBD × Gamma-Gamma | **0.612** | £622 | £3.54M | **61.9%** |
| *Actual* | | | *£4.26M* | |

- **The no-label model ranks churn best.** The supervised models learned on a December–June window (53% churn).
  The test window, June–December, has Christmas in it (43% churn), and that shift costs them more than it costs BG/NBD.
- **Purchase counts are right; order sizes aren't.** BG/NBD predicted 7,428 purchases and 7,583 happened (−2%). But the
  revenue total is 17% low: the average order in the run-up to Christmas was bigger than the customers' history
  suggested. The models assume steady behaviour; the season isn't steady.
- **Win-back list:** of the top 20% of customers by last year's spend (865), 21 had a BG/NBD chance of still being active
  under 50%. 62% of those 21 did stop buying, vs 8.6% of the other top customers. That's £163,633 of last year's revenue
  worth a call. It's a small group, so treat the 62% as a signal, not a precise rate.

## Honest notes

- One optimiser start stuck Gamma-Gamma in a far worse corner (p ≈ 36 million, log-likelihood −23,059 vs −22,493).
  Fits now try several starting points and keep the best.
- Gamma-Gamma assumes order size doesn't depend on how often someone buys. Here they are mildly related
  (Spearman 0.25 among repeat buyers), so its value estimates lean on a rough assumption.
- The data starts on 1 Dec 2009, so "first purchase" is the first one seen. Customer age is capped at a year in
  the features so it means the same thing in both snapshots.

## Data

- Daqing Chen, *Online Retail II*, UCI (2019), CC BY 4.0, via the retail-dbt project's tested tables
  (`data/` holds anonymous customer IDs, dates and amounts only).
- CDNOW sample, Fader & Hardie, https://www.brucehardie.com/datasets/ (fetched, not committed).

## Not done

- No seasonality in the models (e.g. a covariate for Q4), which is the main source of error above.
- No margin or cost data, so "value" is revenue, not profit.
- A single test cutoff; several rolling cutoffs would give error bars on the comparison.
