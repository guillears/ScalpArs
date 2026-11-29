#!/usr/bin/env python3
"""EXH_AFTER_DIST part 2 — theory of 'EXH 6–24 h after a LOST DIST' (PREREG addendum, reports/EXH_AFTER_DIST_2026-11-29_PREREG.md). Research only."""
import importlib, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]
DD = importlib.import_module("DIST_DEEP_DIVE_2026-11-27"); SAL = importlib.import_module("SHORT_AFTER_LOSS_2026-11-26"); C = importlib.import_module("STATE_EXIT_2026-11-21_common"); W = DD.W; HR, DAY = 3_600_000, 86_400_000; rng = np.random.default_rng(1129)
B = pd.read_pickle(os.path.join(R, "reports/BATCH28_REVIEW_2026-11-27_data/runner_bt_exh_1129.pkl")).sort_values("entry_ms").reset_index(drop=True)
t = pd.read_csv(os.path.join(R, "reports/DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False); t["dd"] = DD.btc_dd().reindex(pd.to_datetime(t.entry_ms, unit="ms").dt.normalize()).values
t = t[t.net_LIVE.notna()]; arm = (t.rsi1h >= 74.07) & ~((t.dd <= -20) & (t.fund_last >= .005 - 1e-9)); K, REF = t[arm], t[t.rsi1h < 74.07]
def tag(D, X):
    G = {p: g.sort_values("entry_ms") for p, g in D.groupby("pair")}; o = []
    for r in X.itertuples():
        g = G.get(r.pair); rec = ("none", np.nan, np.nan, np.nan)
        if g is not None:
            e = g.entry_ms.values; m = (e < r.entry_ms) & (e >= (r.spike_ms if np.isfinite(r.spike_ms) else r.entry_ms - 72 * HR))
            if m.any(): q = g[m].iloc[-1]; rec = ("OPEN" if q.LIVE_x > r.entry_ms else "WON" if q.net_LIVE > 0 else "LOST", (r.entry_ms - q.LIVE_x) / HR, q.entry_ms, q.LIVE_x)
        o.append(rec)
    return pd.DataFrame(o, columns=["st", "gap", "dent", "dx"], index=X.index)
B = B.join(tag(K, B)); Z = tag(REF, B); B["rst"], B["rgap"] = Z.st, Z.gap
B["age"] = pd.cut(B.hrs, [0, 3, 6, 12, 24, 36, 80], labels=False); v = B.net.values; IX = list(B.groupby(["half", "age"]).indices.values())
def matched(m, n=1000):
    o = [];  w = m.values if hasattr(m, "values") else m
    for _ in range(n):
        s = k = 0
        for ix in IX:
            c = w[ix].sum()
            if c: s += v[rng.choice(ix, c, replace=False)].sum(); k += c
        o.append(s / k)
    return np.array(o)
def L(nm, m, X=B, mt=True):
    g = X[m]; n = len(g)
    if n < 3: print(f"{nm:52s} {n}"); return
    s = ""
    if mt and X is B and n >= 8: z = matched(m, 500); s = f"| matched {z.mean():+.2f} · p(lower) {(z <= g.net.mean()).mean():.2f}"
    gd = g.groupby(g.entry_ms // DAY).net.agg(["sum", "size"]).values; bs = [(lambda q: q[:, 0].sum() / q[:, 1].sum())(gd[rng.integers(0, len(gd), len(gd))]) for _ in range(1000)]
    print(f"{nm:52s} {n:4d} · {(g.net>0).mean():.0%} · {g.net.mean():+.2f} P(<0) {np.mean(np.array(bs)<0):.2f} days {len(gd)} {s}")
BN = [(0, .5), (.5, 1), (1, 2), (2, 4), (4, 6), (6, 9), (9, 12), (12, 18), (18, 24), (24, 72)]
print("== gap curve after a LOST DIST (kept)"); [L(f"LOST {a}–{b} h", (B.st == "LOST") & (B.gap > a) & (B.gap <= b)) for a, b in BN]
cell = (B.st == "LOST") & (B.gap > 6) & (B.gap <= 24); L("CELL 6–24", cell)
c = B[cell]; mth = pd.to_datetime(c.entry_ms, unit="ms").dt.to_period("M").astype(str); lo = [c.net[mth != q].mean() for q in mth.unique()]; pl = [c.net[c.pair != q].mean() for q in c.pair.unique()]; wk = c.net.groupby(c.pair + (c.entry_ms // DAY).astype(str)).mean()
print(f"cell leave-one-month {min(lo):+.2f}…{max(lo):+.2f} · leave-one-coin {min(pl):+.2f}…{max(pl):+.2f} · coin-days {len(wk)} mean {wk.mean():+.2f} · episodes {c.ep.nunique()} mean {c.groupby('ep').net.mean().mean():+.2f}")
print("by half", c.groupby("half").net.agg(["size", "mean"]).round(2).T.to_string())
print("\n== fresh data"); [L(f"(a) RSI-refused DIST signal LOST {a}–{b} h", (B.rst == "LOST") & (B.rgap > a) & (B.rgap <= b) & ~cell) for a, b in ((0, 6), (6, 24), (24, 72))]; L("(a) RSI-refused WON 6–24", (B.rst == "WON") & (B.rgap > 6) & (B.rgap <= 24))
E = SAL.exh(); E = E[E.entry_ms < B.entry_ms.min()].reset_index(drop=True); E["spike_ms"] = np.nan; E = E.join(tag(K, E)); print("(b) EXH before 2024-06:", len(E), f"{E.net.mean():+.2f}"); [L(f"(b) LOST {a}–{b} h", (E.st == "LOST") & (E.gap > a) & (E.gap <= b), E) for a, b in ((0, 6), (6, 24))]
Er = E[["pair", "entry_ms", "net", "spike_ms"]].join(tag(REF, E)); L("(b) RSI-refused LOST 6–24 h", (Er.st == "LOST") & (Er.gap > 6) & (Er.gap <= 24), Er)
print("\n== T2 age: 6–24 h after loss vs same-age EXH, no DIST"); [L(f"no DIST, {a}–{b} h after the spike", (B.st == "none") & (B.hrs > a) & (B.hrs <= b), mt=False) for a, b in ((0, 6), (6, 12), (12, 24), (24, 48), (48, 72))]; [L(f"cell, {a}–{b} h after the spike", cell & (B.hrs > a) & (B.hrs <= b), mt=False) for a, b in ((6, 12), (12, 24), (24, 48), (48, 72))]
PX = {}; FU = {}
def feat(r):
    if r.pair not in PX: PX[r.pair] = W.load(r.pair); FU[r.pair] = C.funding(r.pair)
    z = PX[r.pair]; f = dict(rel=np.nan, newhi=np.nan, offhi=np.nan, fund=np.nan, volr=np.nan)
    if z is None: return f
    k = np.searchsorted(z[0], r.entry_ms) - 1; a, x = np.searchsorted(z[0], r.dent) - 1, np.searchsorted(z[0], r.dx)
    if k < 10 or a < 0: return f
    P = z[4][k]; f["rel"] = (P / z[4][a] - 1) * 100; hb = z[2][max(0, a - 288):x + 1].max(); f["newhi"] = float(z[2][x + 1:k + 1].max() > hb) if x + 1 <= k else 0.; f["offhi"] = (P / z[2][a:k + 1].max() - 1) * 100
    f["volr"] = z[6][k - 11:k + 1].sum() / max(z[6][a - 11:a + 1].sum(), 1)
    ft, fr = FU[r.pair]; j = np.searchsorted(ft, r.entry_ms) - 1; f["fund"] = fr[j] * 100 if j >= 0 else np.nan
    return f
Q = B[B.st == "LOST"].copy(); Q = Q.join(pd.DataFrame([feat(r) for r in Q.itertuples()], index=Q.index)); q = (Q.gap > 6) & (Q.gap <= 24)
print("\n== T1 / T3 splits"); 
for nm, m in (("above DIST entry by > 10 %", Q.rel > 10), ("above by 0–10 %", (Q.rel >= 0) & (Q.rel <= 10)), ("below DIST entry", Q.rel < 0), ("new high since the stop", Q.newhi == 1), ("no new high", Q.newhi == 0), ("≥ 8 % off the high", Q.offhi <= -8), ("within 8 % of the high", Q.offhi > -8), ("funding < 0 (shorts pay)", Q.fund < 0), ("funding ≥ 0", Q.fund >= 0), ("last-hour volume ≥ 50 % of the DIST hour", Q.volr >= .5), ("< 50 %", Q.volr < .5)):
    for a, mm in (("CELL", q), ("other LOST", ~q)): L(f"{nm} · {a}", m & mm, Q)
B["npe"] = B.sort_values("entry_ms").groupby("ep").cumcount(); B["pl"] = [int(((B.ep == e) & (B.xm <= m) & (B.net < 0)).sum()) for e, m in zip(B.ep, B.entry_ms)]
print("\n== T4 repeat EXH in the same spike"); [L(f"EXH #{k+1} of the spike, no DIST", (B.st == "none") & (B.npe == k), mt=False) for k in (0, 1, 2)]; L("EXH #4+ , no DIST", (B.st == "none") & (B.npe >= 3), mt=False); [L(f"cell, EXH #{'1' if k == 0 else '2+'}", cell & ((B.npe == 0) if k == 0 else (B.npe >= 1)), mt=False) for k in (0, 1)]; L("cell, an EXH already lost", cell & (B.pl > 0), mt=False); L("cell, none lost before", cell & (B.pl == 0), mt=False); L("no DIST, an EXH already lost", (B.st == "none") & (B.pl > 0), mt=False)
print("\n== T5 max-stat over the gap scan"); cand = [(s, a, b) for s in ("WON", "LOST") for a in (0, .5, 1, 2, 4, 6, 9, 12, 18) for b in (.5, 1, 2, 4, 6, 9, 12, 18, 24, 72) if b > a]; ms = [(B.st == s).values & (B.gap > a).values & (B.gap <= b).values for s, a, b in cand]; ms = [m for m in ms if m.sum() >= 15]
def tstat(vals): return min((vals[m].mean() - vals.mean()) / (vals.std() / np.sqrt(m.sum())) for m in ms)
ob = tstat(v); ce = (v[cell.values].mean() - v.mean()) / (v.std() / np.sqrt(cell.sum())); nl = []
for _ in range(2000):
    w = v.copy()
    for ix in IX: w[ix] = v[rng.permutation(ix)]
    nl.append(tstat(w))
print(len(ms), "cells; cell t", round(ce, 2), "worst t", round(ob, 2), "luck p (cell)", np.mean(np.array(nl) <= ce), "single-cell p", (matched(cell, 2000) <= v[cell.values].mean()).mean())
r = B[(B.st != "OPEN")]; 
def dcr(X):
    s = (X.net * .61 / 100).groupby(X.xm // DAY).sum().reindex(range(int(B.xm.min() // DAY), int(B.xm.max() // DAY) + 1), fill_value=0); e = np.r_[1, (1 + s).cumprod()]; return f"{len(X)} · {X.net.mean():+.2f} · DCR {(e[-1]**(1/len(s))-1)*100:+.2f} · DD {(e/np.maximum.accumulate(e)-1).min()*100:.1f}"
print("\nbefore", dcr(r), "→ block cell", dcr(r[~cell.loc[r.index]]))
