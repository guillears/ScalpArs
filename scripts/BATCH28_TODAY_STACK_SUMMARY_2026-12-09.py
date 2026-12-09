#!/usr/bin/env python3
"""Summary of reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv (built by BATCH28_TODAY_STACK_2026-12-09.py): per sleeve AS TRADED →
TODAY's exit → + TODAY's filters (+ admitted HT refusals), one size per sleeve, DCR over every calendar day 11-18 → 12-09, max DD, worst
day, profit factor, leave-one-out range; then the BTC-phase table (BTC_MACRO_2026-12-09) on the today's-stack fills. Research only."""
import os

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "today_stack.csv"))
for _c in ("op", "cl0", "cl"):
    P[_c] = pd.to_datetime(P[_c], format="mixed")
DAYS = pd.date_range("2026-11-18", "2026-12-09")
ORDER = ["FLATBASE_SHORT", "FRENZY_WILLY_HT", "EXHAUSTION_SHORT", "ENCORE_LONG", "DISTRIBUTION_SHORT", "FRENZY_WILLY"]


def path(net, cl, X):
    r = (pd.Series(np.asarray(net, float) * np.asarray(X, float) / 100)).groupby(pd.to_datetime(pd.Series(np.asarray(cl))).dt.normalize().values).sum()
    r = r.reindex(DAYS).fillna(0.0)
    e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(DAYS)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def pf(x):
    L = -x[x <= 0].sum()
    return x[x > 0].sum() / L if L > 0 else np.inf


def st(net, cl, X):
    net = np.asarray(net, float)
    if not len(net):
        return dict(N=0)
    a, dd, w = path(net, cl, X)
    loo = [(net.sum() - z) / (len(net) - 1) for z in net] if len(net) > 1 else [np.nan]
    return dict(N=len(net), WR=f"{(net > 0).mean():.0%}", avg=round(net.mean(), 2), LOO=f"{min(loo):+.2f}…{max(loo):+.2f}",
                PF=round(pf(net), 2), sum_pct=round(net.sum(), 1), DCR=round(a, 3), maxDD=round(dd, 1), worst_day=round(w, 1))


F = P[P.src == "fill"]
rows = []
for s in ORDER + ["ALL"]:
    g = F if s == "ALL" else F[F.s == s]
    k = P[(P.blk.fillna("") == "")] if s == "ALL" else P[(P.s == s) & (P.blk.fillna("") == "")]
    a = st(g.booked, g.cl0, g.X); a.update(sleeve=s, step="① as traded"); rows.append(a)
    b = st(g.net, g.cl, g.X); b.update(sleeve=s, step="② today's exit"); rows.append(b)
    c = st(k.net, k.cl, k.X); c.update(sleeve=s, step="③ + today's filters" + (" + admitted" if (k.src == "admitted").any() else "")); rows.append(c)
T = pd.DataFrame(rows)[["sleeve", "step", "N", "WR", "avg", "LOO", "PF", "sum_pct", "DCR", "maxDD", "worst_day"]]
pd.set_option("display.width", 250, "display.max_rows", 200)
print(T.to_string(index=False))
print("\nfiltered out by today's filters:")
print(P[P.blk.fillna("") != ""].groupby(["s", "blk"]).agg(N=("net", "size"), W=("net", lambda x: (x > 0).sum()), avg=("net", "mean"), sum=("net", "sum")).round(2).to_string())
print("\nadmitted:", P[P.src == "admitted"].agg(dict(net=["size", "mean", "sum"])).round(2).to_dict())
PH = [("P1 slide", "2026-11-17", "2026-11-22"), ("P2 range", "2026-11-22", "2026-12-03 04:00"), ("P3 crash", "2026-12-03 04:00", "2026-12-05 13:00"),
      ("P4 rebound", "2026-12-05 13:00", "2026-12-31")]
k = P[P.blk.fillna("") == ""].copy()
k["ph"] = ""
for n, a, b in PH:
    k.loc[(k.op >= a) & (k.op < b), "ph"] = n
k["usd1"] = k.net * k.X * 100      # $ per $10k of account at today's size
t = k.groupby(["s", "ph"]).agg(N=("net", "size"), W=("net", lambda x: (x > 0).sum()), avg=("net", "mean"), acct_pct=("usd1", lambda x: x.sum() / 100)).round(2)
print("\nBTC phases on today's stack (acct_pct = Σ fill % × today's size, % of the account):")
print(t.to_string())
print(k.groupby("ph").agg(N=("net", "size"), W=("net", lambda x: (x > 0).sum()), avg=("net", "mean"), acct_pct=("usd1", lambda x: x.sum() / 100)).round(2).to_string())
T.to_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "today_stack_summary.csv"), index=False)
t.to_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "today_stack_phases.csv"))
