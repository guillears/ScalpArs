#!/usr/bin/env python3
"""EXH 2D search (operator 12-09 "and there is no 2D?"): A. theory family frozen before reading — T1 BTC funding < base (+0.010 %/8 h) ∧ BTC ≤ −20 %
under its 30-day high · T2 funding < base ∧ BTC 1h EMA13 > EMA50 · T3 funding < 0 ∨ T1; B. exhaustive 2D over every pair of entry-time variables
(median quadrants, cell ≥ 60, day-shuffle null of the best Δ). Backtest = exh_crowded_2d.pkl (EXH 2024–26, today's exit + filters); real = the 15
B28 fills 12-05 → 12-09. Research only."""
import itertools, os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
E = pd.read_pickle(os.path.join(OUT, "exh_crowded_2d.pkl")).reset_index(drop=True)
K = pd.read_csv(os.path.join(OUT, "exh_macro_pair.csv"), low_memory=False); K["op"] = pd.to_datetime(K.op); L = K[K.op >= "2026-12-05 13:00"].copy()
# B28 late fills: the same features from their own stamps / BTC data (btc_fund in fraction → %/8h)
L["btc_fund_pct"] = L.btc_fund * 100
rng = np.random.default_rng(1209); dix = {x: np.where(E.day.values == x)[0] for x in np.unique(E.day)}
def ci(z):
    days = np.array(list(dix)); out = []
    for _ in range(1500):
        s = np.concatenate([dix[x] for x in rng.choice(days, len(days))])
        if z[s].any() and (~z[s]).any(): out.append(E.net.values[s][z[s]].mean() - E.net.values[s][~z[s]].mean())
    return np.percentile(out, [5, 95])
st = lambda x: f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}"
halves = lambda z: f"{sum(1 for h in E.hl.unique() if (z & (E.hl == h).values).sum() >= 3 and E.net[z & (E.hl == h).values].mean() < E.net[~z & (E.hl == h).values].mean())}/{sum(1 for h in E.hl.unique() if (z & (E.hl == h).values).sum() >= 3)}"
X = 0.5 * 0.24375 * 5; DAYS = np.arange(E.day.min(), E.xday.max() + 1)
def dcr(g):
    r = (g.net * X / 100).groupby(g.xday).sum().reindex(DAYS).fillna(0); e = np.r_[1, (1 + r).cumprod()]
    return f"DCR {(e[-1] ** (1 / len(DAYS)) - 1) * 100:+.3f} · DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.1f}"
print(f"no block: {st(E.net)} · {dcr(E)}")
print("\nA. THEORY FAMILY (frozen before reading)")
f, dd, up = E.btc_fund.values, E.btc_dd30.values, E.btc_13over50.values > 0.5
lf, ldd = L.btc_fund_pct.values, L.btc_dd30.values
T = {"T1 fund<base ∧ BTC ≤ −20 % off 30d": ((f < 0.01) & (dd <= -20), (lf < 0.01) & (ldd <= -20)),
     "T2 fund<base ∧ BTC 1h EMA13>EMA50": ((f < 0.01) & up, None),
     "T3 fund<0 ∨ T1": ((f < 0) | ((f < 0.01) & (dd <= -20)), (lf < 0) | ((lf < 0.01) & (ldd <= -20))),
     "ref: fund<0 (CROWDED_SHORTS)": (f < 0, lf < 0)}
for n, (z, zl) in T.items():
    lo, hi = ci(z)
    cap = (f" · B28 late: catches {int((zl & (L.net.values <= 0)).sum())}/11 losers, {int((zl & (L.net.values > 0)).sum())}/4 winners" if zl is not None else "")
    print(f"   {n:38s} zone {st(E.net[z]):20s} vs rest {E.net[~z].mean():+.2f} · CI {lo:+.2f}…{hi:+.2f} · halves worse {halves(z)} · after block {dcr(E[~z])}{cap}")
print("\nB. EXHAUSTIVE 2D (median quadrants, cell ≥ 60)")
V = [c for c in ["q5", "vd", "rsi15", "atrp", "h_since", "vol24", "vs_vwap", "run_pct", "off_peak", "ssc", "f_last", "oi_usd", "oi_vol", "ls_top_acc", "ls_top_pos",
                 "ls_glob", "taker_1h", "hrs", "bear", "btc_fund", "btc_13over50", "btc_r4", "btc_r24", "btc_off24lo", "btc_off24hi", "btc_dd30"] if c in E]
M = {c: pd.to_numeric(E[c], errors="coerce").values for c in V}
Q = {c: (np.nanmedian(M[c]) if not set(np.unique(M[c][~np.isnan(M[c])])) <= {0.0, 1.0} else 0.5) for c in V}
def cells(net):
    out = []
    for a, b in itertools.combinations(V, 2):
        xa, xb = M[a], M[b]; ok = ~np.isnan(xa) & ~np.isnan(xb)
        for sa in (True, False):
            for sb in (True, False):
                z = ok & ((xa > Q[a]) == sa) & ((xb > Q[b]) == sb)
                if z.sum() >= 60:
                    out.append((net[z].mean() - net[ok & ~z].mean(), a, sa, b, sb, int(z.sum())))
    return out
C = sorted(cells(E.net.values))
print(f"   {len(C)} cells · worst Δ {C[0][0]:+.2f}")
null = []
ud = np.unique(E.day.values)
for _ in range(200):
    mp = dict(zip(ud, rng.permutation(ud))); pool = {x: E.net.values[dix[x]] for x in ud}
    net2 = np.empty(len(E))
    for x in ud: net2[dix[x]] = np.resize(pool[mp[x]], len(dix[x]))
    null.append(min(c[0] for c in cells(net2)))
print(f"   day-shuffle null of the worst Δ: p {np.mean(np.array(null) <= C[0][0]):.3f}")
for dlt, a, sa, b, sb, n in C[:10]:
    z = (M[a] > Q[a]) == sa; z &= (M[b] > Q[b]) == sb; z &= ~np.isnan(M[a]) & ~np.isnan(M[b])
    print(f"   {a}{'>' if sa else '≤'}{Q[a]:.4g} ∧ {b}{'>' if sb else '≤'}{Q[b]:.4g}: {st(E.net[z])} · Δ {dlt:+.2f} · halves worse {halves(z)}")
