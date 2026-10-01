"""Step 1: before trusting clv.py on new data, reproduce the published results on the papers' own data.

    ./venv/bin/python replicate.py

CDNOW sample (Fader & Hardie): 2,357 customers who first bought in Q1 1997; the first 39 weeks are calibration.
Published: BG/NBD r=0.243, alpha=4.414, a=0.793, b=2.426, log-likelihood -9582.4 (Fader, Hardie & Lee 2005);
Gamma-Gamma p=6.25, q=3.74, gamma=15.44 on 946 repeat buyers (Fader & Hardie 2013).
The data (52 KB) is fetched from brucehardie.com/datasets and not committed.
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

import clv

HERE = Path(__file__).parent
URL = "https://www.brucehardie.com/datasets/CDNOW_sample.zip"
PUBLISHED = {"r": 0.243, "alpha": 4.414, "a": 0.793, "b": 2.426, "log_likelihood": -9582.4,
             "p": 6.25, "q": 3.74, "gamma": 15.44, "gg_customers": 946}


def load():
    raw = HERE / "data" / "raw" / "CDNOW_sample.txt"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL, timeout=60).read())).extractall(raw.parent)
    d = pd.read_csv(raw, sep=r"\s+", header=None, names=["master", "customer", "date", "cds", "amount"])
    d["date"] = pd.to_datetime(d["date"].astype(str), format="%Y%m%d")
    return d


def main():
    s = clv.summarize(load(), end=pd.Timestamp("1997-09-30"))
    bg = clv.fit_bgnbd(s)
    gg = clv.fit_gamma_gamma(s)
    got = {**{k: bg[k] for k in ["r", "alpha", "a", "b", "log_likelihood"]},
           "p": gg["p"], "q": gg["q"], "gamma": gg["gamma"], "gg_customers": gg["customers"]}
    rows = [(k, PUBLISHED[k], round(got[k], 3)) for k in PUBLISHED]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "replication.json").write_text(json.dumps({"customers": len(s), "published": PUBLISHED,
                                                                    "ours": {k: v for _, k, v in [(0, k, round(got[k], 4)) for k in got]}}, indent=2) + "\n")
    print(f"{len(s):,} customers")
    print(pd.DataFrame(rows, columns=["parameter", "published", "ours"]).to_string(index=False))


if __name__ == "__main__":
    main()
