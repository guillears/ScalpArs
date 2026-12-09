#!/usr/bin/env python3
"""EXH_BEAR80 deep read before any OFF (operator 12-09: "it will re-admit bad trades for sure, that's why the filter was created"). Backtest = the
breadth study's 2,793 EXH trades on today's exit (reports/EXH_BREADTH_2026-11-25_trades.csv: bear %, BTC 60-min move before / after). Live = the
gate's priced refusals (exh_combo_b28.csv, bear80_live) + the B28 fills it blocks. Window units, half-years, interactions. Research only."""
import os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
F = pd.read_pickle(os.path.join(OUT, "btc_funding_2024.pkl")).sort_values("t"); ft, fr = F.t.values, F.r.values
d = pd.read_pickle(os.path.join(OUT, "btc_1d_2023.pkl")).drop_duplicates("t").set_index("t").sort_index(); d["dd30"] = (d.c / d.h.rolling(30).max() - 1) * 100
B = pd.read_csv(os.path.join(R, "reports", "EXH_BREADTH_2026-11-25_trades.csv"))
te = B.entry_ms.values.astype("int64")
B["crowd"] = fr[np.clip(np.searchsorted(ft, te, side="right") - 1, 0, len(ft) - 1)] < 0
B["dd30"] = d.dd30.values[np.clip(np.searchsorted(d.index.values, (te // 86_400_000) * 86_400_000 - 86_400_000, side="right") - 1, 0, len(d) - 1)]
B["z"] = B.bear > 80; B["day"] = te // 86_400_000
B["hl"] = pd.to_datetime(te, unit="ms").year.astype(str) + "-H" + ((pd.to_datetime(te, unit="ms").month > 6) + 1).astype(str)
st = lambda x: f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}" if len(x) else "0"
def wins(t):
    t = np.sort(np.asarray(t)); return int(1 + (np.diff(t) > 6 * 3_600_000).sum()) if len(t) else 0
rng = np.random.default_rng(1209); dix = {x: np.where(B.day.values == x)[0] for x in np.unique(B.day)}
def ci(z):
    days = np.array(list(dix)); out = []
    for _ in range(2000):
        s = np.concatenate([dix[x] for x in rng.choice(days, len(days))])
        if z[s].any() and (~z[s]).any(): out.append(B.net.values[s][z[s]].mean() - B.net.values[s][~z[s]].mean())
    return np.percentile(out, [5, 95])
z = B.z.values; lo, hi = ci(z)
zw = B[z].groupby(pd.Series(np.r_[0, np.cumsum(np.diff(np.sort(te[z])) > 6 * 3_600_000)], index=B[z].sort_values("entry_ms").index)).net.sum()
print(f"① BACKTEST 2024–26 (today's exit, all breadth levels): bear > 80 {st(B.net[z])} in {wins(te[z])} windows ({int((zw > 0).sum())} +) vs ≤ 80 {st(B.net[~z])} · Δ 90 % CI {lo:+.2f} … {hi:+.2f}")
print("   per half-year: " + " · ".join(f"{h} {st(B.net[z & (B.hl == h).values])} vs {B.net[~z & (B.hl == h).values].mean():+.2f}" for h in sorted(B.hl.unique()) if (z & (B.hl == h).values).sum() >= 3))
print("   dose (bear %):", " · ".join(f"{a}–{b}: {st(B.net[(B.bear > a) & (B.bear <= b)])}" for a, b in ((0, 40), (40, 60), (60, 70), (70, 80), (80, 90), (90, 100))))
print("\n② INSIDE bear > 80 — theory splits (a crash still falling vs a capitulation that bounces):")
for lab, m in (("BTC fell in the 60 min before (btc_m60 < 0)", B.btc_m60 < 0), ("BTC rose in the 60 min before", B.btc_m60 >= 0),
               ("BTC ≤ −20 % under its 30-day high (crash market)", B.dd30 <= -20), ("BTC > −20 % (normal market)", B.dd30 > -20),
               ("market crowded short (BTC funding < 0)", B.crowd), ("not crowded", ~B.crowd)):
    m = m.values
    print(f"   {lab:52s} bear>80 {st(B.net[z & m]):22s} ({wins(te[z & m])} win) | bear≤80 {st(B.net[~z & m])}")
L = pd.read_csv(os.path.join(OUT, "exh_combo_b28.csv"))
for src, lab in (("bear80_live", "③ LIVE refusals since the DL 650 deploy (the gate's evidence)"), ("bear80", "④ B28 fills before arming that BEAR80 blocks")):
    g = L[L.src == src].copy(); g["t"] = pd.to_datetime(g.entry_ms, unit="ms")
    print(f"\n{lab}: {st(g.net)} in {wins(g.entry_ms.values)} windows")
    print("   by day: " + " · ".join(f"{k}: {st(v.net)}" for k, v in g.groupby(g.t.dt.strftime('%m-%d'))))
