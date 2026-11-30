#!/usr/bin/env python3
"""EXH squeeze cells (deep funding x low OI/vol x 'squeeze still alive' partners): removal case (DCR / max DD / worst day), dose, half-years, luck, batch. Research only. argv: frame pickle, orders export 🟠 Rows without a breadth stamp (524 of 2,826, mostly before 2024-07) pass the BEAR80 filter; rows without a funding rate count as not deep; the null covers only the listed family (a lower bound). Batch rows = booked exit (superseded by scout_exh_squeeze_674)."""
import numpy as np, pandas as pd, warnings, sys, itertools
warnings.filterwarnings("ignore"); rng = np.random.default_rng(31); B = pd.read_pickle(sys.argv[1]); B["kk"] = 1
t = pd.read_csv("reports/EXH_BREADTH_2026-11-25_trades.csv")[["pair", "entry_ms", "bear"]].drop_duplicates(["pair", "entry_ms"]); B = B.merge(t, on=["pair", "entry_ms"], how="left", suffixes=("_o", ""))
K = B[(B.hrs >= .5) & ~(B.bear > 80)].sort_values("entry_ms").reset_index(drop=True); K["d"] = pd.to_datetime(K.entry_ms, unit="ms").dt.floor("D"); K["mo"] = K.d.dt.strftime("%Y-%m"); K["hh"] = K.d.dt.year.astype(str) + "H" + ((K.d.dt.month > 6) + 1).astype(str); K["f"] = K.s_f_last * (100 if K.s_f_last.abs().max() < .2 else 1); K["des"] = K.d < "2025-07-01"
vm = K.vmult15.median(); P = {"rising": K.ret1h_pct > 0, "OI rising": K.oi_chg1h > 0, "strong vol": K.vmult15 > vm, "BTC up 1h": K.btc_ret1h > 0, "first 4h": K.hrs < 4}; K["score"] = sum(P[k].fillna(False).astype(int) for k in P)
D = (K.d.max() - K.d.min()).days + 1
def dcr(x, size=.61):
    r = x.groupby("d").net.sum() * size / 100; e = (1 + r).cumprod(); return ((1 + r).prod() ** (1 / D) - 1) * 100, (e / e.cummax() - 1).min() * 100, r.min() * 100
def ci(g):
    u = g.net.groupby(g.d).agg(["sum", "size"]).values; i = rng.integers(0, len(u), (3000, len(u))); z = u[i, 0].sum(1) / u[i, 1].sum(1); return np.percentile(z, 2.5), np.percentile(z, 97.5), (z < 0).mean()
b0 = dcr(K); print(f"base {len(K)} · {K.net.mean():+.2f} · DCR {b0[0]:+.3f} · maxDD {b0[1]:.0f} · worst {b0[2]:.1f}")
def rep(n, m):
    g, k = K[m], K[~m]; c = ci(g) if len(g) > 7 else (np.nan,) * 3; a = dcr(k); w, l = g.net[g.net > 0].mean(), -g.net[g.net <= 0].mean(); e = 100 * g.net[g.net <= 0].sum(); 
    md = g.groupby("mo").net.sum().abs().max() / abs(g.net.sum()) if g.net.sum() else np.nan; pc = g[g.net < 0].groupby("pair").net.sum(); hh = g.groupby("hh").net.agg(["size", "mean"]).round(1).apply(lambda x: f"{x['mean']:+.1f}({x['size']:.0f})", axis=1).to_dict()
    print(f"{n}: {len(g)} · {g.d.nunique()}d · {(g.net > 0).mean():.0%} (BE {l / (w + l):.0%}) · {g.net.mean():+.2f} ({c[0]:+.2f}…{c[1]:+.2f}, P<0 {c[2]:.0%}) · des {g.net[g.des].mean():+.2f} ({g.des.sum()}) hold {g.net[~g.des].mean():+.2f} ({(~g.des).sum()}) | DCR {b0[0]:+.3f}→{a[0]:+.3f} · DD {b0[1]:.0f}→{a[1]:.0f} · worst {b0[2]:.0f}→{a[2]:.0f} · top pair share of loss {pc.min() / pc.sum():.0%}\n      {hh}")
dp, lo = K.f <= -1.5, K.s_oi_vol <= .075
print("\n— both ∧ partner"); [rep("both ∧ " + n, (dp & lo & p.fillna(False))) for n, p in P.items()]
for s in (1, 2, 3, 4): rep(f"both ∧ score ≥ {s}", dp & lo & (K.score >= s))
print("\n— dose, both ∧ rising"); [rep(f"f ≤ {a} ∧ oi ≤ {o} ∧ ret1h > {r}", (K.f <= a) & (K.s_oi_vol <= o) & (K.ret1h_pct > r)) for a, o, r in [(-1.5, .075, 0), (-1.5, .075, 3), (-1.5, .1, 0), (-1.5, 9, 0), (-1, .075, 0), (-1, .1, 0), (-.75, .075, 0), (-.5, .075, 0), (-1.5, .06, 0), (-2, .1, 0)]]
print("\n— funding only × rising"); [rep(f"f {a}..{c} ∧ rising", (K.f > a) & (K.f <= c) & (K.ret1h_pct > 0)) for a, c in ((-9, -1.5), (-1.5, -1), (-1, -.5), (-.5, 0))]; rep("f ≤ −1.5 ∧ rising ∧ oi > .075", dp & ~lo & P["rising"])
# luck: shuffle net within month over the whole pool; statistic = the lowest t of (cell − rest) over the searched family (5 partners + 3 scores on both; 10 dose cells)
fam = [dp & lo & p.fillna(False) for p in P.values()] + [dp & lo & (K.score >= s) for s in (2, 3, 4)] + [(K.f <= a) & (K.s_oi_vol <= o) & (K.ret1h_pct > r) for a, o, r in [(-1.5, .075, 3), (-1.5, .1, 0), (-1.5, 9, 0), (-1, .075, 0), (-1, .1, 0)]]; fam = np.array([np.asarray(m, bool) for m in fam]); fam = fam[fam.sum(1) >= 12]
def T(y): return np.array([(y[m].mean() - y[~m].mean()) / np.sqrt(y[m].var(ddof=1) / m.sum() + y[~m].var(ddof=1) / (~m).sum()) for m in fam])
y0 = K.net.values; t0 = T(y0); ix = [np.where(K.mo == m)[0] for m in K.mo.unique()]; nl = []
for _ in range(500):
    y = y0.copy()
    for i in ix: y[i] = y[i][rng.permutation(len(i))]
    nl.append(T(y).min())
nl = np.array(nl); print("\nlowest t in family", t0.min().round(2), "family p", (nl <= t0.min()).mean(), "rising-cell t", t0[0].round(2), "single p", (nl <= t0[0]).mean())
b = pd.read_csv(sys.argv[2], low_memory=False); b = b[(b.entry_strategy == "EXHAUSTION_SHORT") & (b.status == "CLOSED")].copy(); b["net"] = b.pnl_percentage; b["f"] = b.entry_funding_rate * 100; b = b[(b.entry_bear_pct <= 80) & (b.entry_frenzy_hours >= .5) & ~((b.entry_exh_spot_share_chg >= -.0366) & (b.entry_exh_oi_vol >= .128))]; b["d"] = pd.to_datetime(b.opened_at).dt.floor("D")
def bd(x, n=13): r = x.groupby("d").net.sum() * .61 / 100; return ((1 + r).prod() ** (1 / n) - 1) * 100
for n, m in (("both", (b.f <= -1.5) & (b.entry_exh_oi_vol <= .075)), ("both ∧ rising", (b.f <= -1.5) & (b.entry_exh_oi_vol <= .075) & (b.entry_exh_ret_1h_pct > 0)), ("f ≤ −1 ∧ oi ≤ .1 ∧ rising", (b.f <= -1) & (b.entry_exh_oi_vol <= .1) & (b.entry_exh_ret_1h_pct > 0))):
    g = b[m]; k = b[~m]; print(f"batch {n}: {len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f} | before → after DCR {bd(b):+.2f} → {bd(k):+.2f}; kept {len(k)} · {(k.net > 0).mean():.0%} · {k.net.mean():+.2f}; ret1h stamped on {b.entry_exh_ret_1h_pct.notna().sum()}/{len(b)} fills; trades {[(p, round(x, 1)) for p, x in zip(g.pair, g.net)]}")
