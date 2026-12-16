#!/usr/bin/env python3
"""DIST chart-pattern features of the top (P1–P8, pre-registered: reports/DIST_MODEL_PATTERN_2026-12-16_PREREG.md). Research only.
Local futures 5m bars (frenzy_ta_build loader via exh_expand_build sources, no network) → 15m UTC bars. Signal bar = the 15m bar closing at
entry_ms; window = the 288 15m bars (72 h) before it. Output reports/DIST_MODEL_PATTERN_2026-12-16_data/patterns.csv (pair, entry_ms, P1…P8).
Usage: venv/bin/python -I scripts/DIST_PATTERN_FEATURES_2026-12-16.py"""
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "scripts"))
import exh_expand_build as EB  # noqa: E402  (sets the k5m sources)

OUT = os.path.join(R, "reports", "DIST_MODEL_PATTERN_2026-12-16_data")
os.makedirs(OUT, exist_ok=True)
M15 = 900_000
W = 288


def rsi14(c):
    d = np.diff(c, prepend=c[0]); up = np.clip(d, 0, None); dn = np.clip(-d, 0, None)
    a = 1 / 14; ru = np.zeros(len(c)); rd = np.zeros(len(c))
    ru[0], rd[0] = up[0], dn[0]
    for i in range(1, len(c)):
        ru[i] = ru[i - 1] + a * (up[i] - ru[i - 1]); rd[i] = rd[i - 1] + a * (dn[i] - rd[i - 1])
    return 100 - 100 / (1 + ru / np.maximum(rd, 1e-12))


def to15(x):
    t, o, h, l, c, v, q = x
    k = t // M15 * M15
    df = pd.DataFrame(dict(k=k, o=o, h=h, l=l, c=c, q=q, n=1))
    g = df.groupby("k").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), q=("q", "sum"), n=("n", "sum"))
    g = g[g.n == 3]                                         # complete 15m bars only
    return g.index.values.astype(np.int64), g.o.values, g.h.values, g.l.values, g.c.values, g.q.values


def feats(k, o, h, l, c, q, T):
    nan = dict(P1=np.nan, P2=np.nan, P3=np.nan, P4=np.nan, P5=np.nan, P6=np.nan, P7=np.nan, P8=np.nan)
    s = np.searchsorted(k, T - M15)                         # signal bar opens at T − 15m
    if s >= len(k) or k[s] != T - M15 or s < W:
        return nan
    w = slice(s - W, s)
    if k[s - 1] - k[s - W] != (W - 1) * M15:                # gap in the window
        return nan
    hh, ll, oo, cc, qq = h[w], l[w], o[w], c[w], q[w]
    pk = int(np.argmax(hh)); peak = hh[pk]
    out = dict(nan)
    if pk >= 1:
        lo = int(np.argmin(ll[:pk])); run = peak / ll[lo] - 1   # lowest low BEFORE the peak (PREREG)
        if run > 0 and pk - lo >= 2:
            best = max(cc[i + 2] / oo[i] - 1 for i in range(lo, pk - 1))
            out["P1"] = best / run
        if pk - lo + 1 >= 9:
            rv = qq[lo:pk + 1]; m = len(rv) * 2 // 3
            out["P5"] = rv[m:].mean() / max(rv[:m].mean(), 1e-12)
        if pk - 4 >= 1:
            j = int(np.argmax(hh[:pk - 4 + 1]))
            r = rsi14(c[s - W - 100 if s - W - 100 >= 0 else 0:s])
            r = r[-W:] if len(r) >= W else np.r_[np.full(W - len(r), np.nan), r]
            out["P6"] = float(peak > hh[j] and r[pk] < r[j]) if np.isfinite(r[pk]) and np.isfinite(r[j]) else np.nan
    if W - 1 - (pk + 2) >= 0:
        out["P2"] = (hh[pk + 2:].max() / peak - 1) * 100
    h8, l8 = hh[-8:].max(), ll[-8:].min()
    out["P3"] = (h8 - c[s]) / (h8 - l8) if h8 > l8 else np.nan
    rr = 0
    for i in range(W - 1, -1, -1):
        if cc[i] < oo[i]:
            rr += 1
        else:
            break
    out["P4"] = rr
    vmax = qq.max(); nb = qq[max(pk - 1, 0):pk + 2]
    out["P7"] = float(nb.max() >= vmax)
    rng = hh[pk] - ll[pk]
    out["P8"] = (hh[pk] - max(oo[pk], cc[pk])) / rng if rng > 0 else np.nan
    return out


def main():
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False, usecols=["pair", "entry_ms"])
    kk = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    B = kk.merge(T, on=["pair", "entry_ms"])
    rows = []
    for p, g in B.groupby("pair"):
        x = EB.TB.load(p)
        if x is None:
            for e in g.entry_ms:
                rows.append(dict(pair=p, entry_ms=e))
            continue
        bars = to15(x)
        for e in g.entry_ms:
            rows.append(dict(pair=p, entry_ms=e, **feats(*bars, int(e))))
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(OUT, "patterns.csv"), index=False)
    print(len(P), "fills · coverage:", {c: f"{P[c].notna().mean() * 100:.0f} %" for c in ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]})


if __name__ == "__main__":
    main()
