#!/usr/bin/env python3
"""FLATBASE "low market volume + weak BTC" on the 545-trade backtest — see reports/FLATBASE_LOWVOL_BTC_2026-11-29_PREREG.md. Research only."""
import glob, itertools, os, sys
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(R, "scripts"))
B5, HR, DAY = 300_000, 3_600_000, 86_400_000; rng = np.random.default_rng(1129)
b = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv")); b = b[(b.src == "BT")].copy()
real = pd.read_pickle(os.path.join(os.environ["FS_SCRATCH"], "fb_wl.pkl"))
tes = np.unique(np.r_[b.te.values, real.te.values // B5 * B5]).astype("int64")
SRC = [os.path.join(R, "reports", "backtest_cache_2025", "k5m_full"), os.path.join(R, "reports", "backtest_cache", "k5m_full")]
pairs = sorted({os.path.basename(f)[:-4] for d in SRC for f in glob.glob(d + "/*USDT.csv")})
V, A, Q = (np.full((len(pairs), len(tes)), np.nan) for _ in range(3)); btc = None
for i, p in enumerate(pairs):
    xs = [pd.read_csv(os.path.join(d, p + ".csv"), usecols=["open_time", "h", "c", "vol", "qvol"]) for d in SRC if os.path.exists(os.path.join(d, p + ".csv"))]
    x = pd.concat(xs).drop_duplicates("open_time", keep="last").sort_values("open_time"); t = x.open_time.values.astype("int64")
    if p == "BTCUSDT": btc = x
    if len(t) < 300: continue
    g = pd.Series(x.vol.values); e = g.ewm(span=5, adjust=False).mean().values; a = g.rolling(48).mean().values; q = pd.Series(x.qvol.values).rolling(288).sum().values
    k = np.searchsorted(t, tes - B5); ok = (k < len(t)); ok[ok] = t[k[ok]] == (tes - B5)[ok]
    V[i, ok], A[i, ok], Q[i, ok] = e[k[ok]], a[k[ok]], q[k[ok]]
gv = np.full(len(tes), np.nan)
for j in range(len(tes)):
    q = Q[:, j]; n = np.isfinite(q).sum()
    if n < 60: continue
    top = np.argsort(-np.where(np.isfinite(q), q, -1))[:50]; m = np.isfinite(A[top, j]) & (A[top, j] > 0)
    if m.sum() >= 30: gv[j] = V[top, j][m].sum() / A[top, j][m].sum()
bt, bc = btc.open_time.values.astype("int64"), btc.c.values; hh = pd.Series(btc.h.values).rolling(288).max().values
k = np.searchsorted(bt, tes - B5); ok = k < len(bt); off = np.full(len(tes), np.nan); ok2 = ok.copy(); ok2[ok] = bt[k[ok]] == (tes - B5)[ok]; off[ok2] = (bc[k[ok2]] / hh[k[ok2]] - 1) * 100
mp = dict(zip(tes, zip(gv, off)))
real["gv"] = [mp[int(t) // B5 * B5][0] for t in real.te]; real["off"] = [mp[int(t) // B5 * B5][1] for t in real.te]
r = real[real.gv.notna() & real.entry_global_volume_ratio.notna()]
print("PARITY real fills", len(r), "corr gvol", round(r.gv.corr(r.entry_global_volume_ratio.astype(float)), 3), "median |diff|", round((r.gv - r.entry_global_volume_ratio).abs().median(), 3), "same side of 0.7958:", int(((r.gv <= .7958) == (r.entry_global_volume_ratio <= .7958)).sum()), "/", len(r))
r2 = real[real.off.notna()]; print("PARITY btc off24h", len(r2), "corr", round(r2.off.corr(r2.entry_btc_off24h_pct.astype(float)), 3), "same side:", int(((r2.off <= -1.47) == (r2.entry_btc_off24h_pct <= -1.47)).sum()), "/", len(r2))
b["gv"] = [mp[t][0] for t in b.te]; b["off"] = [mp[t][1] for t in b.te]; print("backtest", len(b), "volume scored", int(b.gv.notna().sum()), "btc scored", int(b.off.notna().sum()))
b = b[b.gv.notna() & b.off.notna()].copy(); b["day"] = pd.to_datetime(b.te, unit="ms").dt.strftime("%Y-%m-%d"); b["half"] = [f"{x.year}H{1 if x.month < 7 else 2}" for x in pd.to_datetime(b.te, unit="ms")]; b["mon"] = b.day.str[:7]
s = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
def pneg(g, n=3000):
    u = g.day.unique(); ix = [g.net.values[g.day.values == d] for d in u]; return float(np.mean([np.concatenate([ix[i] for i in rng.integers(0, len(u), len(u))]).mean() < 0 for _ in range(n)]))
def rd(lab, q): print(f"{lab}: cell {s(b[q])} ({b[q].day.nunique()} days, P(mean<0) {pneg(b[q]) if q.sum() > 5 else float('nan'):.2f}) vs rest {s(b[~q])} | by half " + " ; ".join(f"{h} {s(g[q[g.index]])} vs {s(g[~q[g.index]])}" for h, g in b.groupby("half")))
F = lambda v, o: (b.gv <= v) & (b.off <= o)
rd("FROZEN 0.7958 x -1.47", F(.7958, -1.47)); rd("low volume alone", b.gv <= .7958); rd("BTC weak alone", b.off <= -1.47)
for v, o in itertools.product((.7, .7958, .9), (-1, -1.47, -2)): q = F(v, o); print(f"  neighbour {v} x {o}: {s(b[q])} vs {s(b[~q])} P(mean<0) {pneg(b[q]) if q.sum() > 5 else float('nan'):.2f}")
b["vt"], b["ot"] = pd.qcut(b.gv, 3, labels=["low", "mid", "high"]), pd.qcut(b.off, 3, labels=["weak", "mid", "strong"])
print(pd.crosstab(b.vt, b.ot, b.net, aggfunc=lambda z: f"{len(z)} · {(z > 0).mean():.0%} · {z.mean():+.2f}").to_string()); print("vol deciles", [f"{i.right:.2f}: {s(g)}" for i, g in b.groupby(pd.qcut(b.gv, 6), observed=True)])
obs = min(b[F(v, o)].net.mean() for v, o in itertools.product((.7, .7958, .9), (-1, -1.47, -2)) if F(v, o).sum() >= 15); idx = [np.nonzero(b.mon.values == m)[0] for m in b.mon.unique()]; cnt = 0; ms = [F(v, o).values for v, o in itertools.product((.7, .7958, .9), (-1, -1.47, -2)) if F(v, o).sum() >= 15]
for _ in range(3000):
    y = b.net.values.copy()
    for ix in idx: y[ix] = y[rng.permutation(ix)]
    cnt += min(y[q].mean() for q in ms) <= obs
print("best (lowest) of the 9 neighbours", round(obs, 2), "luck p (month-stratified)", round((1 + cnt) / 3001, 3))
X = .61; D = pd.date_range(pd.to_datetime(b.te.min(), unit="ms").floor("D"), pd.to_datetime(b.tx.max(), unit="ms").floor("D"))
def dc(g): r = (g.net * X / 100).groupby(pd.to_datetime(g.tx, unit="ms").dt.floor("D")).sum().reindex(D, fill_value=0); e = (1 + r).cumprod(); return f"DCR {(e.iloc[-1] ** (1 / len(D)) - 1) * 100:+.3f} DD {(e / e.cummax().clip(lower=1) - 1).min() * 100:.1f}"
q = F(.7958, -1.47); print("before", s(b), dc(b), "-> after blocking", s(b[~q]), dc(b[~q]))
