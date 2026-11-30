#!/usr/bin/env python3
"""FLATBASE_EMA20_2D_2026-11-29 — INSIDE 'coin below its 1D EMA20 before the pump' (315 backtest, 23 real kept): which second variable separates winners from losers?
Every entry-time column of the 11-17 rebuild + the long-trend set + BTC daily, every sign / median / tercile split, null = max |t| over all splits (labels shuffled
in half-years, splits ≥ 60 a side). A split is read on the refused rebuild and on the real fills (same cut). Second pass: every PAIR inside the zone. Research only."""
import os, itertools, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(R, "reports", "FLATBASE_LONGTREND_2026-11-29_data"); rng = np.random.default_rng(1130); DAY = 86_400_000
X = pd.read_pickle(D + "/feat_bt.pkl"); X["net"] = X.net.astype(float); w = pd.read_csv(os.path.join(R, "reports/OOS_REAL_FLATBASE_data/wl_features.csv"), low_memory=False)
OUTC = ("X0", "X1", "X2", "X3", "X4", "X5", "X6", "X7", "L1", "L2", "L3", "L4", "cf_", "s4_", "re_", "stack", "pnl", "tp_first", "worked", "reach", "complete", "acct", "why", "key", "spike", "on_t", "conf_t", "s4_t", "slip", "period", "month", "day", "era", "mode", "batch", "block", "status", "kind", "route", "pair", "hour_block", "weekday", "close_reason")
nc = [c for c in w.columns if not c.startswith(OUTC) and c not in X.columns and pd.to_numeric(w[c], errors="coerce").notna().mean() > .8 and pd.to_numeric(w[c], errors="coerce").nunique() > 3]
X = X.merge(w[["key"] + nc], on="key", how="left", validate="1:1"); b = pd.read_csv(os.path.join(R, "reports/OOS_REAL_FLATBASE_data/btc1d.csv"), nrows=2); print("btc1d cols", list(b.columns)[:8], "| extra columns", len(nc))
import requests
js = []; s = 1_640_000_000_000
while True:
    q = requests.get("https://fapi.binance.com/fapi/v1/klines", params=dict(symbol="BTCUSDT", interval="1d", startTime=s, limit=1000), timeout=20).json()
    if not q: break
    js += q; s = q[-1][0] + DAY
    if len(q) < 1000: break
bt = pd.DataFrame([[r[0], float(r[2]), float(r[4])] for r in js], columns=["t", "h", "c"]); e20 = bt.c.ewm(span=20, adjust=False).mean(); bt["b_ema20"] = (bt.c / e20 - 1) * 100; bt["b_dd30"] = (bt.c / bt.h.rolling(30).max() - 1) * 100; bt["b_r7"] = (bt.c / bt.c.shift(7) - 1) * 100; bt["b_r30"] = (bt.c / bt.c.shift(30) - 1) * 100; bt["b_r1"] = (bt.c / bt.c.shift(1) - 1) * 100
BV = ["b_ema20", "b_dd30", "b_r7", "b_r30", "b_r1"]
def addb(F): i = np.searchsorted(bt.t.values, F.te.values // DAY * DAY) - 1; return F.assign(**{c: bt[c].values[i] for c in BV})
X = addb(X); Y = pd.read_pickle(D + "/feat_real.pkl"); M = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); M = M[(M.entry_strategy == "FLATBASE_SHORT") & M.stack_keep.astype(bool)]; sp = {(p, int(pd.Timestamp(o).value // 10**6)): v for p, o, v in zip(M.pair, M.opened_at, M.stack_pct)}; Y["net"] = [sp.get((p, t), n) if k else n for p, t, n, k in zip(Y.pair, Y.te // 1000 * 1000, Y.net, Y.kept.astype(bool))]; Y = addb(Y[Y.net.notna() & Y.kept.astype(bool)])
for F in (X, Y): F["half"] = [f"{t.year}-H{1 + (t.month > 6)}" for t in pd.to_datetime(F.te, unit="ms")]; F["w"] = F.te // (4 * 3_600_000); F["hol"] = F.te >= pd.Timestamp("2025-07-01").value // 10**6
Z = X[(X.src == "KEPT") & (X.d1_ema20 < 0)].reset_index(drop=True); U = X[(X.src == "REFUSED") & (X.d1_ema20 < 0)]; Q = Y[Y.d1_ema20 < 0]; net = Z.net.values; H = list(Z.groupby("half").indices.values())
FE = [c for c in X.columns if c not in ("src", "pair", "te", "sp", "key", "net", "why", "E", "n1d", "half", "hol", "w", "d1_ema20") and pd.to_numeric(Z[c], errors="coerce").notna().mean() > .85]
def s(g): return f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
print("zone BT", s(Z), "| refused", s(U), "| real", s(Q), "|", {k: s(g) for k, g in Q.groupby("blk")}, "| columns", len(FE))
cuts = []
for c in FE:
    x = pd.to_numeric(Z[c], errors="coerce"); ok = x.notna().values
    for nm, v in (("sign", 0.), ("med", x.median()), ("T1", x.quantile(1 / 3)), ("T3", x.quantile(2 / 3))):
        a = (x < v).values & ok; bb = ~(x < v).values & ok
        if nm == "sign" and (c in () or x.min() >= 0): continue
        if a.sum() >= 60 and bb.sum() >= 60: cuts.append((c, nm, float(v), a, bb))
A = np.array([c[3] for c in cuts], float); Bm = np.array([c[4] for c in cuts], float); na, nb = A.sum(1), Bm.sum(1)
def tt(n): ma, mb = A @ n / na, Bm @ n / nb; p = (A @ (n * n)) / na - ma**2; q = (Bm @ (n * n)) / nb - mb**2; return ma - mb, (ma - mb) / np.sqrt(p / na + q / nb)
d, t = tt(net); nl = []
for _ in range(1500):
    n = net.copy()
    for ix in H: n[ix] = net[rng.permutation(ix)]
    nl.append(np.abs(tt(n)[1]).max())
nl = np.array(nl); print("1D-inside-zone splits", len(cuts), "null 95% |t|", round(np.quantile(nl, .95), 2))
for k in np.argsort(-np.abs(t))[:18]:
    c, nm, v, a, bb = cuts[k]; hs = [np.sign(net[a & (Z.half == h).values].mean() - net[bb & (Z.half == h).values].mean()) == np.sign(d[k]) for h in Z.half.unique() if (a & (Z.half == h).values).sum() >= 4 and (bb & (Z.half == h).values).sum() >= 4]
    xu = pd.to_numeric(U[c], errors="coerce"); uu = U[xu < v].net.mean() - U[xu >= v].net.mean(); rq = pd.to_numeric(Q[c], errors="coerce") if c in Q else None; rt = f"real <: {s(Q[rq < v])} ≥: {s(Q[rq >= v])}" if rq is not None else "real: not stamped here"
    print(f"{c:22s} {nm:4s} < {v:8.2f}: {a.sum()} · {(net[a] > 0).mean():.0%} · {net[a].mean():+.2f}  vs ≥ {bb.sum()} · {(net[bb] > 0).mean():.0%} · {net[bb].mean():+.2f} | t {t[k]:+.2f} fw p {(nl >= abs(t[k])).mean():.2f} | des/hol diff {net[a & ~Z.hol.values].mean() - net[bb & ~Z.hol.values].mean():+.2f}/{net[a & Z.hol.values].mean() - net[bb & Z.hol.values].mean():+.2f} halves {sum(hs)}/{len(hs)} | refused diff {uu:+.2f} | {rt}")
# pairs inside the zone (quadrants at the medians)
C = [(c, float(pd.to_numeric(Z[c], errors="coerce").median())) for c in FE]; V = {c: pd.to_numeric(Z[c], errors="coerce") for c, _ in C}; MM = []
for (c1, v1), (c2, v2) in itertools.combinations(C, 2):
    o = V[c1].notna().values & V[c2].notna().values; p, q = (V[c1] < v1).values, (V[c2] < v2).values
    for i in (True, False):
        for j in (True, False):
            m = o & (p == i) & (q == j)
            if m.sum() >= 40 and (o & ~m).sum() >= 100: MM.append((c1, v1, i, c2, v2, j, m, o & ~m))
A = np.array([m[6] for m in MM], np.float32); Bm = np.array([m[7] for m in MM], np.float32); na, nb = A.sum(1), Bm.sum(1)
d, t = tt(net); lo = []; hi = []
for _ in range(200):
    n = net.copy()
    for ix in H: n[ix] = net[rng.permutation(ix)]
    z = tt(n)[1]; lo.append(z.min()); hi.append(z.max())
print(f"\n3-way cells (zone × pairs) {len(MM)}: worst t {t.min():.2f} luck p {np.mean(np.array(lo) <= t.min()):.2f} · best t {t.max():.2f} luck p {np.mean(np.array(hi) >= t.max()):.2f}")
for k in list(np.argsort(t)[:6]) + list(np.argsort(-t)[:5]):
    c1, v1, i, c2, v2, j, m, o = MM[k]; f = lambda F: (pd.to_numeric(F[c1], errors="coerce").lt(v1) == i) & (pd.to_numeric(F[c2], errors="coerce").lt(v2) == j)
    print(f"  {c1} {'<' if i else '≥'} {v1:.2f} ∧ {c2} {'<' if j else '≥'} {v2:.2f}: {m.sum()} · {(net[m] > 0).mean():.0%} · {net[m].mean():+.2f} (rest {net[o].mean():+.2f}, t {t[k]:.2f}) | refused {s(U[f(U)])} vs {s(U[~f(U)])} | real {s(Q[f(Q)]) if c1 in Q and c2 in Q else 'n/a'}")
# what tells the real zone winners (master) from losers (batch): every column both sides have
P = [c for c in FE if c in Q]; W, Lq = Q[Q.net > 0], Q[Q.net < 0]; o = [(c, pd.to_numeric(W[c]).median(), pd.to_numeric(Lq[c]).median(), abs(pd.to_numeric(W[c]).median() - pd.to_numeric(Lq[c]).median()) / (pd.to_numeric(Q[c]).std() + 1e-9)) for c in P]
print("\nREAL zone: winners", len(W), "losers", len(Lq)); print(pd.DataFrame(o, columns="var W L std".split()).sort_values("std", ascending=False).head(10).round(2).to_string())
# a-priori reads inside the zone (added after the real W / L table: BTC, smoothness, steepness)
def pr(nm, f):
    a, b_ = Z[f(Z)], Z[~f(Z)]; gd = a.groupby("w").net.agg(["sum", "size"]).values; bs = [(lambda q: q[:, 0].sum() / q[:, 1].sum())(gd[rng.integers(0, len(gd), len(gd))]) for _ in range(1500)]; hh = a.groupby("half").net.mean().round(1).to_dict()
    print(f"{nm:36s} BT {s(a)} vs {s(b_)} P(<0) {np.mean(np.array(bs) < 0):.2f} | refused {s(U[f(U)])} vs {s(U[~f(U)])} | real {s(Q[f(Q)])} vs {s(Q[~f(Q)])} | batch {s(Q[f(Q) & (Q.blk == 'batch')])} master {s(Q[f(Q) & (Q.blk == 'master')])} | halves {hh}")
print("--- inside 'below EMA20'")
pr("BTC ≤ −20 % off 30d high", lambda F: F.b_dd30 <= -20); pr("BTC ≤ −15 %", lambda F: F.b_dd30 <= -15); pr("BTC 30d return < −15", lambda F: F.b_r30 < -15); pr("BTC below its EMA20", lambda F: F.b_ema20 < 0); pr("smooth 60d downtrend r2 < −0.7", lambda F: F.r2_60 < -.7); pr("60d return < −35", lambda F: F.r60 < -35); pr("entry ≥ 20 % below 1D EMA200", lambda F: F.e_vs_d1_200 < -20); pr("smooth downtrend ∧ BTC ≤ −15", lambda F: (F.r2_60 < -.7) & (F.b_dd30 <= -15)); pr("smooth downtrend ∧ BTC > −15", lambda F: (F.r2_60 < -.7) & (F.b_dd30 > -15)); pr("steep (4h EMA200 < −2.2)", lambda F: F.h4_s200 < -2.2); pr("mild (4h EMA200 ≥ −2.2)", lambda F: F.h4_s200 >= -2.2)
