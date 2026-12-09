#!/usr/bin/env python3
"""EXH × BTC funding (market crowded short): ① the cut sweep (is < 0 the right cut? dose-response, luck over cut choice) and ② the 2D inside the
crowded zone (every pair feature of the EXH backtest + BTC macro at entry; median splits; interaction vs the same split outside; day-block
shuffle null for the max). Operator 12-09: "Check if there is not a 2D, or if the best cut is < 0 or different". Research only."""
import os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
F = pd.read_pickle(os.path.join(OUT, "btc_funding_2024.pkl")).sort_values("t"); ft, fr = F.t.values, F.r.values
b = pd.read_pickle(os.path.join(OUT, "btc_1h_2024hl.pkl")).drop_duplicates("t").set_index("t").sort_index()
b["e13"], b["e50"] = ema(b.c, 13), ema(b.c, 50); b["r4"] = b.c.pct_change(4) * 100; b["r24"] = b.c.pct_change(24) * 100
b["off24lo"] = (b.c / b.l.rolling(24).min() - 1) * 100; b["off24hi"] = (b.c / b.h.rolling(24).max() - 1) * 100
d = pd.read_pickle(os.path.join(OUT, "btc_1d_2023.pkl")).drop_duplicates("t").set_index("t").sort_index(); d["dd30"] = (d.c / d.h.rolling(30).max() - 1) * 100
d["bear"] = (ema(d.c, 50) < ema(d.c, 200)).astype(float)
t = b.index.values
E = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_exh_1129.pkl"))
P = pd.read_csv(os.path.join(R, "reports", "BASELINE_TRADES_EXHAUSTION_2026-11-18.csv"), low_memory=False)
PF = ["q5", "fund", "vd", "rsi15", "atrp", "h_since", "vol24", "vs_vwap", "run_pct", "off_peak", "ssc", "f_last", "oi_usd", "oi_vol", "ls_top_acc", "ls_top_pos", "ls_glob", "taker_1h"]
E = E.merge(P[["pair", "entry_ms"] + PF].rename(columns={"atrp": "atrp_p"}), on=["pair", "entry_ms"], how="left")
te = E.entry_ms.values.astype("int64")
i = np.clip(np.searchsorted(t, (te // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(t) - 1)
j = np.clip(np.searchsorted(d.index.values, (te // 86_400_000) * 86_400_000 - 86_400_000, side="right") - 1, 0, len(d) - 1)
k = np.clip(np.searchsorted(ft, te, side="right") - 1, 0, len(ft) - 1)
E["btc_fund"] = fr[k] * 100; E["btc_fund_prev"] = fr[np.clip(k - 1, 0, None)] * 100
E["btc_13over50"] = (b.e13.values[i] > b.e50.values[i]).astype(float); E["btc_r4"] = b.r4.values[i]; E["btc_r24"] = b.r24.values[i]
E["btc_off24lo"] = b.off24lo.values[i]; E["btc_off24hi"] = b.off24hi.values[i]; E["btc_dd30"] = d.dd30.values[j]; E["btc_bear"] = d.bear.values[j]
E["day"] = te // 86_400_000; E["hl"] = pd.to_datetime(te, unit="ms").year.astype(str) + "-H" + ((pd.to_datetime(te, unit="ms").month > 6) + 1).astype(str)
X = 0.5 * 0.24375 * 5; DAYS = np.arange(E.day.min(), (E.xm.max() // 86_400_000) + 1); E["xday"] = E.xm // 86_400_000
def path(g):
    r = (g.net * X / 100).groupby(g.xday).sum().reindex(DAYS).fillna(0); e = np.r_[1, (1 + r).cumprod()]
    return (e[-1] ** (1 / len(DAYS)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100
rng = np.random.default_rng(1209); dix = {x: np.where(E.day.values == x)[0] for x in np.unique(E.day)}
def ci(z, n=1500):
    days = np.array(list(dix)); out = []
    for _ in range(n):
        s = np.concatenate([dix[x] for x in rng.choice(days, len(days))])
        if z[s].any() and (~z[s]).any(): out.append(E.net.values[s][z[s]].mean() - E.net.values[s][~z[s]].mean())
    return np.percentile(out, [5, 95])
st = lambda x: f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}"
d0, dd0 = path(E)
print(f"① CUT SWEEP — block EXH when BTC's last funding < cut (% per 8 h; Binance base +0.0100) · no block: DCR {d0:+.3f} · DD {dd0:.1f}")
rows = []
for cut in (-0.01, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.0075, 0.01):
    z = (E.btc_fund < cut - 1e-12).values; lo, hi = ci(z); a, dd = path(E[~z])
    hs = sum(1 for h in E.hl.unique() if (z & (E.hl == h).values).sum() >= 3 and E.net[z & (E.hl == h).values].mean() < E.net[~z & (E.hl == h).values].mean())
    hn = sum(1 for h in E.hl.unique() if (z & (E.hl == h).values).sum() >= 3)
    rows.append(dict(cut=f"< {cut:+.4f}", zone=st(E.net[z]), rest=f"{E.net[~z].mean():+.2f}", CI=f"{lo:+.2f}…{hi:+.2f}", halves_worse=f"{hs}/{hn}", DCR_after=round(a, 3), DD_after=round(dd, 1)))
pd.set_option("display.width", 260); print(pd.DataFrame(rows).to_string(index=False))
# luck over the cut choice: shuffle funding across days (day blocks), best Δ over the 8 cuts
obs = min(E.net[(E.btc_fund < c - 1e-12)].mean() - E.net[~(E.btc_fund < c - 1e-12)].mean() for c in (-0.01, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.0075, 0.01))
dfund = E.groupby("day").btc_fund.first(); null = []
for _ in range(500):
    m = dict(zip(dfund.index, rng.permutation(dfund.values))); f2 = E.day.map(m).values
    null.append(min(E.net[(f2 < c - 1e-12)].mean() - E.net[~(f2 < c - 1e-12)].mean() for c in (-0.01, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.0075, 0.01) if (f2 < c - 1e-12).any()))
print(f"luck over the 8 cuts (BTC funding shuffled by day): best Δ {obs:+.2f} · p {np.mean(np.array(null) <= obs):.3f}")
# ② 2D inside the crowded zone (< 0)
Z = (E.btc_fund < 0).values
feats = PF + ["atrp", "hrs", "bear", "btc_fund", "btc_fund_prev", "btc_13over50", "btc_r4", "btc_r24", "btc_off24lo", "btc_off24hi", "btc_dd30", "btc_bear"]
out = []
for c in feats:
    x = pd.to_numeric(E[c], errors="coerce").values; ok = ~np.isnan(x)
    if (ok & Z).sum() < 60: continue
    cut = np.nanmedian(x[ok & Z]) if not set(np.unique(x[ok])) <= {0.0, 1.0} else 0.5
    hi = ok & (x > cut); lo = ok & (x <= cut)
    if (Z & hi).sum() < 25 or (Z & lo).sum() < 25: continue
    zi, zl = E.net.values[Z & hi], E.net.values[Z & lo]; oi, ol = E.net.values[~Z & hi], E.net.values[~Z & lo]
    worse = "hi" if zi.mean() < zl.mean() else "lo"; zz = Z & (hi if worse == "hi" else lo)
    hs = sum(1 for h in E.hl.unique() if (zz & (E.hl == h).values).sum() >= 3 and E.net[zz & (E.hl == h).values].mean() < E.net[(Z & ~zz) & (E.hl == h).values].mean())
    hn = sum(1 for h in E.hl.unique() if (zz & (E.hl == h).values).sum() >= 3)
    out.append(dict(var=c, cut=round(float(cut), 4), crowded_hi=st(zi), crowded_lo=st(zl), gap=round(abs(zi.mean() - zl.mean()), 2), outside_hi=f"{oi.mean():+.2f}", outside_lo=f"{ol.mean():+.2f}",
                    worse_side=worse, halves=f"{hs}/{hn}", block_cell=st(E.net[zz])))
O = pd.DataFrame(out).sort_values("gap", ascending=False)
zi_ = np.where(Z)[0]; zday = E.day.values[zi_]; ud = np.unique(zday); null2 = []
for _ in range(300):   # shuffle the zone's outcomes by day block, best gap over every variable
    perm = dict(zip(ud, rng.permutation(ud))); src = np.concatenate([np.where(zday == perm[x])[0] for x in zday])[:len(zi_)] if False else None
    net2 = E.net.values.copy(); days_sh = rng.permutation(ud); mp = dict(zip(ud, days_sh))
    pool = {x: E.net.values[zi_][zday == x] for x in ud}
    net2[zi_] = np.concatenate([np.resize(pool[mp[x]], (zday == x).sum()) for x in ud])[np.argsort(np.argsort(np.concatenate([np.where(zday == x)[0] for x in ud])))]
    g = 0
    for c in O["var"]:
        x = pd.to_numeric(E[c], errors="coerce").values; cut = O.loc[O["var"] == c, "cut"].iloc[0]
        hi = Z & (x > cut); lo = Z & (x <= cut)
        if hi.sum() and lo.sum(): g = max(g, abs(net2[hi].mean() - net2[lo].mean()))
    null2.append(g)
print(f"\n② 2D inside the crowded zone (BTC funding < 0: {st(E.net[Z])}) — {len(O)} variables · best gap {O.gap.max():.2f} · shuffle p {np.mean(np.array(null2) >= O.gap.max() - 1e-12):.3f}")
print(O.head(12).to_string(index=False))
E.to_pickle(os.path.join(OUT, "exh_crowded_2d.pkl"))
