#!/usr/bin/env python3
"""FLATBASE_LONGTREND follow-up: the one lead (1D EMA20 before the pump), real split by era, lower highs fixed, DCR. Research only."""
import os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(R, "reports", "FLATBASE_LONGTREND_2026-11-29_data"); rng = np.random.default_rng(7); DAY = 86_400_000
X = pd.read_pickle(D + "/feat_bt.pkl"); Y = pd.read_pickle(D + "/feat_real.pkl"); X["net"] = X.net.astype(float); X["half"] = [f"{t.year}-H{1 + (t.month > 6)}" for t in pd.to_datetime(X.te, unit="ms")]; X["w"] = X.te // (4 * 3_600_000)
M = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); M = M[(M.entry_strategy == "FLATBASE_SHORT") & M.stack_keep.astype(bool)]; sp = {(p, int(pd.Timestamp(o).value // 10**6)): v for p, o, v in zip(M.pair, M.opened_at, M.stack_pct)}; Y["net"] = [sp.get((p, t), n) if k else n for p, t, n, k in zip(Y.pair, Y.te // 1000 * 1000, Y.net, Y.kept.astype(bool))]; Y = Y[Y.net.notna()]
def lh(pair, spk):
    f = f"{D}/k/{pair}_1d_{spk}.npy"
    if not os.path.exists(f): return np.nan
    a = np.load(f); d = a[a[:, 5] <= spk - 25 * 60_000] if len(a) else a
    if len(d) < 35: return np.nan
    h = d[:, 2]; a1, a2, a3 = h[-30:-20].max(), h[-20:-10].max(), h[-10:].max(); return float(int(a2 < a1) + int(a3 < a2))
Y0 = pd.read_pickle(D + "/feat_real.pkl"); Y0["lh"] = [lh(p, int(s)) for p, s in zip(Y0.pair, Y0.sp)]; Y0.to_pickle(D + "/feat_real.pkl")   # the lower-highs fix on both frames
for F in (X, Y): F["lh"] = [lh(p, int(s)) for p, s in zip(F.pair, F.sp)]
K, U = X[X.src == "KEPT"].copy(), X[X.src == "REFUSED"]; RK = Y[Y.kept.astype(bool)]; s = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
print("lower highs 2/2 BT", s(K[K.lh >= 2]), "rest", s(K[K.lh < 2]), "| refused", s(U[U.lh >= 2]), s(U[U.lh < 2]), "| real kept", s(RK[RK.lh >= 2]), s(RK[RK.lh < 2]))
print("REAL kept by era:", {b: s(g) for b, g in RK.groupby("blk")}, "| batch losing windows", RK[(RK.blk == "batch") & (RK.net < 0)].te.floordiv(6 * 3_600_000).nunique(), "losers", (RK.net < 0).sum())
for nm, f in (("below 1D EMA20", lambda F: F.d1_ema20 < 0), ("r60<0", lambda F: F.r60 < 0), ("60d downtrend (reg<-3, R2<-.3)", lambda F: (F.reg60 < -3) & (F.r2_60 < -.3)), ("12h EMA50 falling", lambda F: F.h12_s50 < 0), ("r90<-20", lambda F: F.r90 < -20)):
    print(f"\n{nm}: BT {s(K[f(K)])} vs {s(K[~f(K)])} | refused {s(U[f(U)])} vs {s(U[~f(U)])}"); g = K.assign(z=f(K)).groupby(["half", "z"]).net.agg(["size", "mean"]).unstack().round(2); print(g.to_string())
    for b, q in RK.groupby("blk"): print("   real", b, "zone", s(q[f(q)]), "rest", s(q[~f(q)]))
    z = K[f(K)]; gd = z.groupby("w").net.agg(["sum", "size"]).values; bs = np.array([(lambda v: v[:, 0].sum() / v[:, 1].sum())(gd[rng.integers(0, len(gd), len(gd))]) for _ in range(2000)]); print("   P(mean<0)", (bs < 0).mean().round(3), "windows", len(gd))
def path(K, w):
    v = (K.net * w * .2438 / 100).groupby(K.te // DAY).sum().reindex(range(int(K.te.min() // DAY), int(K.te.max() // DAY) + 1), fill_value=0); e = np.r_[1, (1 + v).cumprod()]; return f"DCR {(e[-1] ** (1 / len(v)) - 1) * 100:+.3f} DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.1f}"
one = pd.Series(1., K.index); z = K.d1_ema20 < 0
print("\nsize 0.2 all:", path(K, one), "| block below EMA20:", path(K, (~z) * 1.), "| half size below:", path(K, 1 - .5 * z), "| 1.5x above:", path(K, 1 + .5 * (~z)), "| 1.5x above & 0.5x below", path(K, np.where(z, .5, 1.5)))
rd = []
for _ in range(500):
    m = np.ones(len(K)); m[rng.choice(len(K), int(z.sum()), replace=False)] = 0; v = (K.net * m * .2438 / 100).groupby(K.te // DAY).sum(); rd.append((1 + v.reindex(range(int(K.te.min() // DAY), int(K.te.max() // DAY) + 1), fill_value=0)).prod())
v = ((K.net * (~z) * .2438 / 100).groupby(K.te // DAY).sum()); print("block vs random removal of the same count: percentile", np.mean(np.array(rd) < (1 + v).prod()).round(3))
print("real kept d1_ema20 distribution W/L:", RK.groupby(RK.net > 0).d1_ema20.describe().round(1).to_string())
X.to_pickle(D + "/feat_bt.pkl")
