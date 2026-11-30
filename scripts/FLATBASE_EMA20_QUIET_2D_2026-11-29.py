#!/usr/bin/env python3
"""FLATBASE 1D-EMA20 side × second variable, read for 'keep only the good zone' (research only). Quiet base = std of the last 14 daily log returns before the pump
(the 11-27 lead, cut 3.732 %) + pump ÷ noise + every other a-priori second axis; keep-rules judged on backtest, refused, master, batch. Luck: the best keep-rule's
per-trade edge vs random subsets of the same size inside half-years, over every rule tried."""
import os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(R, "reports", "FLATBASE_LONGTREND_2026-11-29_data"); rng = np.random.default_rng(2)
def v14(p, s):
    f = f"{D}/k/{p}_1d_{int(s)}.npy"
    if not os.path.exists(f): return np.nan
    a = np.load(f); a = a[a[:, 5] <= s - 25 * 60_000] if len(a) else a; return np.diff(np.log(a[-15:, 4])).std(ddof=1) * 100 if len(a) >= 16 else np.nan
X = pd.read_pickle(D + "/feat_bt.pkl"); Y = pd.read_pickle(D + "/feat_real.pkl"); M = pd.read_csv(os.path.join(R, "reports/MASTER_POOL_stacked.csv"), low_memory=False); M = M[(M.entry_strategy == "FLATBASE_SHORT") & M.stack_keep.astype(bool)]; sp = {(p, int(pd.Timestamp(o).value // 10**6)): (v, c) for p, o, v, c in zip(M.pair, M.opened_at, M.stack_pct, M.closed_at)}
Y["net"] = [sp[(p, t)][0] if (p, t) in sp and k else n for p, t, n, k in zip(Y.pair, Y.te // 1000 * 1000, Y.net, Y.kept.astype(bool))]; Q = Y[Y.kept.astype(bool) & Y.net.notna()].copy(); X["net"] = X.net.astype(float)
for F in (X, Q): F["v14"] = [v14(p, s) for p, s in zip(F.pair, F.sp)]; F["pn"] = F.pk_run / F.v14; F["half"] = [f"{t.year}-H{1 + (t.month > 6)}" for t in pd.to_datetime(F.te, unit="ms")]
K, U = X[X.src == "KEPT"].reset_index(drop=True), X[X.src == "REFUSED"]; s = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
m = pd.read_csv(os.path.join(R, "reports/FLATBASE_THEORY_2026-11-27_data/metrics.csv")); m = m[m.set == "BT"]; z = K.merge(m[["pair", "te", "F2_vol", "F6_pump_vs_noise"]], on=["pair", "te"]); print("v14 (daily closes) vs the 11-27 backtest base vol: corr", round(z.v14.corr(z.F2_vol), 2), "N", len(z), "coverage", K.v14.notna().mean().round(2))
CUT = 3.732; A = lambda F: F.d1_ema20 >= 0; B = lambda F: F.d1_ema20 < 0; q = lambda F: F.v14 <= CUT
pnc = K.pn.median(); rules = {}
for a, f in (("above EMA20", A), ("below EMA20", B)):
    for b, g in (("quiet base", lambda F: q(F)), ("noisy base", lambda F: ~q(F) & F.v14.notna()), ("big pump ÷ noise", lambda F: F.pn >= pnc), ("small pump ÷ noise", lambda F: F.pn < pnc)):
        rules[f"{a} ∧ {b}"] = (lambda F, f=f, g=g: f(F) & g(F))
def row(nm, f):
    mk, mu, mq = f(K).fillna(False), f(U).fillna(False), f(Q).fillna(False); bt = {h: s(g) for h, g in K[mk].groupby("half")}; print(f"{nm:36s} BT {s(K[mk])} vs {s(K[~mk])} | refused {s(U[mu])} vs {s(U[~mu])} | master {s(Q[mq & (Q.blk == 'master')])} | batch {s(Q[mq & (Q.blk == 'batch')])} | all real {s(Q[mq])}"); return mk
for n, f in rules.items(): row(n, f)
print("--- keep-rules (good zones)"); KR = {"today": lambda F: F.net == F.net, "above": A, "above OR quiet": lambda F: A(F) | q(F), "above OR big pump÷noise": lambda F: A(F) | (F.pn >= pnc), "above OR steep": lambda F: A(F) | (F.h4_s200 < -2.2), "above OR (quiet & big pump)": lambda F: A(F) | (q(F) & (F.pn >= pnc)), "not (below & noisy)": lambda F: ~(B(F) & ~q(F) & F.v14.notna()), "not (below & small pump)": lambda F: ~(B(F) & (F.pn < pnc)), "not (below & mild)": lambda F: ~(B(F) & (F.h4_s200 >= -2.2))}
def dcr(g, cl, sp_, k=1.):
    ds = pd.date_range(*sp_); r = (g.net * .2438 * k / 100).groupby(cl.dt.normalize()).sum().reindex(ds, fill_value=0); e = np.r_[1, (1 + r).cumprod()]; return f"{(e[-1] ** (1 / len(ds)) - 1) * 100:+.3f}/{(e / np.maximum.accumulate(e) - 1).min() * 100:.1f}"
P = pd.read_csv(os.path.join(R, "reports/BATCH28_REVIEW_2026-11-27_data/before_after_1129_2058.csv")); P = P[P.s == "FLATBASE_SHORT"]; cl = {(r.pair, r.op): pd.Timestamp(r.cl) for r in P.itertuples()}; Q["cl"] = [pd.Timestamp(sp[(p, t)][1]) if (p, t) in sp else cl.get((p, pd.to_datetime(t0, unit="ms").strftime("%Y-%m-%dT%H:%M"))) for p, t, t0 in zip(Q.pair, Q.te // 1000 * 1000, Q.te)]; Kc = pd.to_datetime(K.te, unit="ms"); sBT = (Kc.min().date(), Kc.max().date())
pf = lambda x: x[x > 0].sum() / -x[x < 0].sum() if (x < 0).any() else np.inf; obs = {}
for n, f in KR.items():
    mk, mq = f(K).fillna(False), f(Q).fillna(False); g = Q[mq]; out = [f"{n:28s} BT {s(K[mk])} PF {pf(K[mk].net):.2f} DCR/DD {dcr(K[mk], Kc[mk], sBT)}"]
    for b, sp_ in (("master", ("2026-10-23", "2026-11-17")), ("batch", ("2026-11-18", "2026-11-29"))): h = g[g.blk == b]; out.append(f"{b} {s(h)} DCR/DD {dcr(h, h.cl, sp_)}")
    out.append(f"refused {s(U[f(U).fillna(False)])}"); print(" | ".join(out)); obs[n] = K[mk].net.mean(), mk.sum()
best = max((v[0], k) for k, v in obs.items() if k != "today"); H = list(K.groupby("half").indices.values()); nl = []
for _ in range(1000):
    v = K.net.values.copy()
    for ix in H: v[ix] = v[rng.permutation(ix)]
    nl.append(max(v[f(K).fillna(False).values].mean() for n, f in KR.items() if n != "today"))
print("best keep-rule avg", best, "luck p over the 8 rules", np.mean(np.array(nl) >= best[0]).round(3))
def inc(rule):   # incremental: permute inside half-year × EMA20 side, so the EMA20 side itself cannot help
    v0 = K.net.values; gr = list(K.groupby([K.half, K.d1_ema20 >= 0]).indices.values()); f = rule(K).fillna(False).values; o = v0[f].mean(); c = []
    for _ in range(800):
        v = v0.copy()
        for ix in gr: v[ix] = v[rng.permutation(ix)]
        c.append(v[f].mean())
    return (np.array(c) >= o).mean()
print("second variable adds (luck p inside half-year × EMA20 side):", {n: round(float(inc(f)), 3) for n, f in KR.items() if n not in ("today", "above")})
print("real Q v14 cover", Q.v14.notna().mean())
