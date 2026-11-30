#!/usr/bin/env python3
"""EXH: funding x OI/volume 2D grid + every partner variable inside the two zones (theory partners first; 2-year backtest at today's exit and filters, batch beside). Research only. 🟠 Rows without a breadth stamp (524 of 2,826, mostly before 2024-07) pass the BEAR80 filter; rows without a funding rate count as not deep; the null covers only the listed family (a lower bound). Batch rows = booked exit (superseded by scout_exh_squeeze_674)."""
import numpy as np, pandas as pd, warnings, sys
warnings.filterwarnings("ignore"); rng = np.random.default_rng(30); B = pd.read_pickle(sys.argv[1])
t = pd.read_csv("reports/EXH_BREADTH_2026-11-25_trades.csv")[["pair", "entry_ms", "bear"]].drop_duplicates(["pair", "entry_ms"]); B = B.merge(t, on=["pair", "entry_ms"], how="left", suffixes=("_o", ""))
K = B[(B.hrs >= .5) & ~(B.bear > 80)].reset_index(drop=True); K["d"] = pd.to_datetime(K.entry_ms, unit="ms").dt.floor("D"); K["mo"] = K.d.dt.strftime("%Y-%m"); K["f"] = K.s_f_last * (100 if K.s_f_last.abs().max() < .2 else 1); K["des"] = K.d < "2025-07-01"
b = pd.read_csv(sys.argv[2], low_memory=False); b = b[(b.entry_strategy == "EXHAUSTION_SHORT") & (b.status == "CLOSED")].copy(); b["net"] = b.pnl_percentage; b["f"] = b.entry_funding_rate * 100; b = b[(b.entry_bear_pct <= 80) & (b.entry_frenzy_hours >= .5) & ~((b.entry_exh_spot_share_chg >= -.0366) & (b.entry_exh_oi_vol >= .128))]
def s(g): return f"{len(g):4d} {(g.net > 0).mean():4.0%} {g.net.mean():+5.2f}" if len(g) else "   0"
def ci(g):
    u = g.net.groupby(g.d).agg(["sum", "size"]).values; i = rng.integers(0, len(u), (2000, len(u))); z = u[i, 0].sum(1) / u[i, 1].sum(1); return f"({np.percentile(z, 2.5):+.2f}…{np.percentile(z, 97.5):+.2f})"
fb, ob = [-9, -1.5, -.5, -.1, 9], [0, .05, .075, .128, 9]
print("backtest (n, WR, avg) and batch; rows funding, columns OI/vol", ob)
for a, c in zip(fb, fb[1:]):
    print(f"funding {a}..{c}: ", " | ".join(s(K[(K.f > a) & (K.f <= c) & (K.s_oi_vol > x) & (K.s_oi_vol <= y)]) + " [" + s(b[(b.f > a) & (b.f <= c) & (b.entry_exh_oi_vol > x) & (b.entry_exh_oi_vol <= y)]).strip() + "]" for x, y in zip(ob, ob[1:])))
K["spot"] = K.spot_share1h
TH = [("coin still rising 1 h", lambda x: x.ret1h_pct > 0, "bad"), ("OI rising 1 h (new shorts = fuel)", lambda x: x.oi_chg1h > 0, "bad"), ("funding hourly", lambda x: x.fund_hourly > 0, "bad"), ("BTC 1 h up", lambda x: x.btc_ret1h > 0, "bad"), ("BTC 4 h up", lambda x: x.btc_ret4h > 0, "bad"), ("price near the peak (≤ 3 % below)", lambda x: x.dd_peak_pct.abs() <= 3, "bad"), ("strong volume (vmult15 high half)", lambda x: x.vmult15 > K.vmult15.median(), "bad"), ("taker buyers 1 h (high half)", lambda x: x.s_taker_1h > K.s_taker_1h.median(), "bad"), ("crowded shorts (global L/S low half)", lambda x: x.glob_ls < K.glob_ls.median(), "bad"), ("first 4 h after the spike", lambda x: x.hrs < 4, "bad")]
Z = {"funding ≤ −1.5": K.f <= -1.5, "funding ≤ −0.5": K.f <= -.5, "OI/vol ≤ 0.075": K.s_oi_vol <= .075, "both (≤ −0.5 ∧ ≤ 0.075)": (K.f <= -.5) & (K.s_oi_vol <= .075), "both (≤ −1.5 ∧ ≤ 0.075)": (K.f <= -1.5) & (K.s_oi_vol <= .075)}
def tt(a, b): return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if len(a) > 7 and len(b) > 7 else np.nan
print("\nTHEORY partners (predicted bad side of the short)")
for zn, zm in Z.items():
    g = K[zm]; print(f"\n{zn}: {s(g)} {ci(g)}")
    for n, fn, _ in TH:
        q = fn(g).fillna(False).astype(bool); a, o = g[q], g[~q]; print(f"   {n:38s} {s(a)} vs {s(o)} | DESIGN {tt(a.net[a.des], o.net[o.des]):+.1f} HOLDOUT {tt(a.net[~a.des], o.net[~o.des]):+.1f}")
# exhaustive partners: every numeric variable, high/low half (median in DESIGN zone) inside each zone
skip = {"net", "net20", "k", "x", "xi", "reach", "worked", "best", "slip", "row", "q5_row", "eidx", "xm", "entry_ms", "spike_ms", "spike_ms_e", "ep_on_ms", "ep", "des", "label", "block", "g_ANY", "f", "g", "in_pool", "EXH", "exh_flag", "ok", "ret", "half"}
V = [c for c in K.columns if c not in skip and not c.startswith("g_") and not c.startswith("st_prior_fill_reach") and pd.api.types.is_numeric_dtype(K[c]) and K[c].notna().mean() > .8 and K[c].nunique() > 2]; print("\nexhaustive: partners", len(V))
def scan(g, y, cut):
    out = []
    for v in V: q = (g[v] > cut[v]).values; ok = g[v].notna().values; out.append((lambda a, o: tt(a, o))(y[q & ok], y[~q & ok]))
    return np.array(out)
for zn, zm in Z.items():
    g = K[zm].reset_index(drop=True); d, h = g[g.des].reset_index(drop=True), g[~g.des].reset_index(drop=True); cut = {v: d[v].median() for v in V}; t0 = scan(d, d.net.values, cut); nl = []
    for _ in range(300):
        y = d.net.values.copy()
        for m in d.mo.unique(): i = np.where(d.mo == m)[0]; y[i] = y[i][rng.permutation(len(i))]
        nl.append(np.nanmax(np.abs(scan(d, y, cut))))
    th = scan(h, h.net.values, cut); o = np.argsort(-np.abs(np.nan_to_num(t0)))[:4]; print(f"\n{zn}: DESIGN {len(d)} / HOLDOUT {len(h)}; bar |t| {np.quantile(nl, .95):.2f}")
    for i in o: q = g[V[i]] > cut[V[i]]; print(f"   {V[i]}: high {s(g[q])} vs low {s(g[~q])} | DESIGN t {t0[i]:+.1f} (fam p {(np.array(nl) >= abs(t0[i])).mean():.2f}) HOLDOUT t {th[i]:+.1f}")
# the quadrant scan of the two 2D axes over all partners: cells with negative mean in BOTH halves, N >= 60
print("\ncells (zone ∧ half of a partner) with mean < 0 in DESIGN and HOLDOUT, N ≥ 60:")
tot = 0; hit = []
for zn, zm in Z.items():
    for v in V:
        m = K[v][zm & K.des].median()
        for side in (">", "≤"):
            g = K[zm & ((K[v] > m) if side == ">" else (K[v] <= m))]; tot += 1
            if len(g) >= 60 and g.des.sum() >= 20 and (~g.des).sum() >= 20 and g.net[g.des].mean() < 0 and g.net[~g.des].mean() < 0: hit.append((g.net.mean(), zn, v, side, s(g), g.net[g.des].mean(), g.net[~g.des].mean(), g.d.dt.to_period("6M").nunique()))
print(tot, "cells;", len(hit)); [print("  ", x) for x in sorted(hit)[:8]]
print("\nbase", s(K), "batch kept", s(b))
