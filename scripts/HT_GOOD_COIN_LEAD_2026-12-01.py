#!/usr/bin/env python3
"""HT_GOOD_COIN_LEAD_2026-12-01 — post-hoc stress of the one lead ($ volume 24 h at the +10 % re-buy): dose-response, every trend exit, w/o best 3, halves, real; and the same cut on HT itself (A cells). argv: folder"""
import os, sys, numpy as np, pandas as pd
W = sys.argv[1]; X = pd.read_pickle(W + "/htgood.pkl"); B = pd.read_pickle(W + "/httrend_B.pkl"); A = pd.read_pickle(W + "/httrend_A.pkl"); v = lambda d, c: d[c].str[0].astype(float); DAY = 86_400_000; rng = np.random.default_rng(5)
hf = lambda te: [f"{q.year}-H{1 if q.month <= 6 else 2}" for q in pd.to_datetime(te, unit="ms")]; f = ["src", "pair", "te", "usd24", "vol24_7d", "px_200_1h", "e50_200_1h", "topp", "ret7d", "funding", "glob", "off7hi"]
M3 = X[X.m == "M3"][f]; U = B[B.trg == "UP10"].merge(M3, on=["src", "pair", "te"]); U["half"] = hf(U.te); U["ev"] = (U.pair == "EVAAUSDT") & (pd.to_datetime(U.te, unit="ms") >= "2026-11-29"); b = U[U.src != "REAL"]; r = U[U.src == "REAL"]; med = np.median(b.usd24); print("UP10 rows", len(b), len(r), "median usd24 $M", 10**med / 1e6)
q = pd.qcut(b.usd24, 5); print(pd.DataFrame({c: v(b, c).groupby(q.values).mean() for c in ("1h<EMA20", "15m<EMA20", "3xATR1h", "trail20%", "trail30%", "stale6h")}).assign(N=b.groupby(q.values).size()).round(2)); print("per half N", b.groupby("half").size().to_dict(), "median usd24 per half", b.groupby("half").usd24.median().round(2).to_dict())
TR = [c for c in B.columns if c not in ("src", "pair", "te", "ref", "era", "kept", "E", "trg", "ent_t", "up")]
def line(d, c):
    x = np.sort(v(d, c))[::-1]; return f"{len(x):3d} {(x > 0).mean():4.0%} {x.mean():+6.2f} w/o1 {x[1:].mean():+6.2f} w/o3 {x[3:].mean():+6.2f}"
def boot(d, c):
    g = v(d, c).groupby(d.te // DAY).agg(["sum", "count"]).values; m = [(lambda k: g[k, 0].sum() / g[k, 1].sum())(rng.integers(0, len(g), len(g))) for _ in range(3000)]; return (np.array(m) > 0).mean()
def dcr(d, c, sz):
    x = (v(d, c) * sz / 100).groupby(d[c].str[1].values).sum(); i = np.arange(x.index.min(), x.index.max() + 1); x = x.reindex(i, fill_value=0.); e = np.r_[1, (1 + x).cumprod()]; return (max(e[-1], 1e-9)**(1 / len(x)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100
for nm, zb, zr in (("usd24 > median", b.usd24 > med, r.usd24 > med), ("usd24 > median ∧ px<EMA200 1h", (b.usd24 > med) & (b.px_200_1h < 0), (r.usd24 > med) & (r.px_200_1h < 0)), ("usd24 > median ∧ vol24/7d ≤ 1.582", (b.usd24 > med) & (b.vol24_7d <= 1.582), (r.usd24 > med) & (r.vol24_7d <= 1.582)), ("usd24 > median ∧ px<+25 % EMA200 1h", (b.usd24 > med) & (b.px_200_1h < 25), (r.usd24 > med) & (r.px_200_1h < 25))):
    print("\n==", nm, "N", int(zb.sum()), "real", int(zr.sum()))
    for c in TR:
        d = b[zb]; h = v(d, c).groupby(d.half).mean(); z = dcr(d, c, .15); rr = r[zr & ~r.ev]
        print(f"{c:22s} BT {line(d, c)} P {boot(d, c):.2f} halves {''.join('+' if x > 0 else '-' for x in h)} PASS {v(d[d.src == 'PASS'], c).mean():+.2f} REF {v(d[d.src == 'REFUSED'], c).mean():+.2f} DCR@.15 {z[0]:+.2f} DD {z[1]:.0f} | rest {v(b[~zb], c).mean():+.2f} | REAL exEVAA {len(rr)} {v(rr, c).mean():+.2f} kept {v(rr[rr.kept], c).mean():+.2f} w/o best {np.sort(v(rr, c))[:-1].mean():+.2f} rest {v(r[~zr], c).mean():+.2f}")
print("\n== same cut at the +6 touch: hold HT instead of selling (A cells), Δ vs today per TP hit"); M1 = X[X.m == "M1"][f]; Y = A[A.w == "TP"].merge(M1, on=["src", "pair", "te"]); Y["half"] = hf(Y.te); y = Y[Y.src != "REAL"]; m1 = np.median(y.usd24); print("median $M", 10**m1 / 1e6)
for c in [k for k in A.columns if k.startswith("A stop-10")] + ["A stop-4 trail20%", "A stop+0.2 trail20%"]:
    d = v(y, c) - v(y, "TODAY"); z = y.usd24 > m1; s = np.sort(d[z])[::-1]; R_ = Y[(Y.src == "REAL") & Y.kept]; R_ = R_[~((R_.pair == "EVAAUSDT") & (R_.te > 1795900000000))]; dr = v(R_, c) - v(R_, "TODAY"); zr = R_.usd24 > m1
    print(f"{c:32s} HI {z.sum()} Δ {d[z].mean():+.2f} w/o3 {s[3:].sum() / len(s):+.2f} halves {''.join('+' if x > 0 else '-' for x in d[z].groupby(y.half[z]).mean())} | LO Δ {d[~z].mean():+.2f} | REAL kept exEVAA HI {zr.sum()} {dr[zr].mean():+.2f} LO {dr[~zr].mean():+.2f}")
