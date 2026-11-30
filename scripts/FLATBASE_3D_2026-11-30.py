#!/usr/bin/env python3
"""FLATBASE 3D: inside 'below the 1D EMA20 ∧ noisy base' (backtest 178, refused, real 16 = master 9 · 100 %, batch 7 · 29 %): does any third variable tell the real
winners from the real losers AND point the same way in the backtest and in the refused rebuild? Research only."""
import os, glob, sys, warnings, numpy as np, pandas as pd, requests
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(R, "reports", "FLATBASE_LONGTREND_2026-11-29_data"); rng = np.random.default_rng(3); DAY = 86_400_000
def v14(p, s):
    f = f"{D}/k/{p}_1d_{int(s)}.npy"
    if not os.path.exists(f): return np.nan
    a = np.load(f); a = a[a[:, 5] <= s - 25 * 60_000] if len(a) else a; return np.diff(np.log(a[-15:, 4])).std(ddof=1) * 100 if len(a) >= 16 else np.nan
X = pd.read_pickle(D + "/feat_bt.pkl"); X["net"] = X.net.astype(float); w = pd.read_csv(os.path.join(R, "reports/OOS_REAL_FLATBASE_data/wl_features.csv"), low_memory=False); MAP = dict(funding_rate_pct=("entry_funding_rate", 100.), hours=("entry_frenzy_hours", 1.), vs_vwap=("entry_frenzy_vs_vwap_pct", 1.), run_pct=("entry_frenzy_run_pct", 1.), off_peak_pct=("entry_flatbase_off_peak_pct", 1.), turnover=("entry_vol_mcap_ratio", 1.), listing_age_d=("entry_pair_age_days", 1.), flat14=("entry_flatbase_flat14_pct", .01), atr_5m=("entry_atr_pct", 1.))
X = X.merge(w[["key"] + list(MAP)], on="key", how="left"); Y = pd.read_pickle(D + "/feat_real.pkl"); M = pd.read_csv(os.path.join(R, "reports/MASTER_POOL_stacked.csv"), low_memory=False); M = M[(M.entry_strategy == "FLATBASE_SHORT") & M.stack_keep.astype(bool)]; sp = {(p, int(pd.Timestamp(o).value // 10**6)): v for p, o, v in zip(M.pair, M.opened_at, M.stack_pct)}
Y["net"] = [sp.get((p, t), n) if k else n for p, t, n, k in zip(Y.pair, Y.te // 1000 * 1000, Y.net, Y.kept.astype(bool))]; Q = Y[Y.kept.astype(bool) & Y.net.notna()].copy()
o = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv"))) + [sys.argv[1]]], ignore_index=True); o = o[o.entry_strategy == "FLATBASE_SHORT"].drop_duplicates(["opened_at", "pair"], keep="last"); o["te"] = [int(pd.Timestamp(v).value // 10**6) for v in o.opened_at]
for v, (c, k) in MAP.items(): o[v] = pd.to_numeric(o[c], errors="coerce") * k
Q = Q.merge(o[["pair", "te"] + list(MAP)], on=["pair", "te"], how="left", suffixes=("", "_o"))
js = []; s0 = 1_640_000_000_000
while True:
    q = requests.get("https://fapi.binance.com/fapi/v1/klines", params=dict(symbol="BTCUSDT", interval="1d", startTime=s0, limit=1000), timeout=20).json()
    if not q: break
    js += q; s0 = q[-1][0] + DAY
    if len(q) < 1000: break
bt = pd.DataFrame([[r[0], float(r[2]), float(r[4])] for r in js], columns=["t", "h", "c"]); bt["b_dd30"] = (bt.c / bt.h.rolling(30).max() - 1) * 100; bt["b_ema20"] = (bt.c / bt.c.ewm(span=20, adjust=False).mean() - 1) * 100; bt["b_r7"] = (bt.c / bt.c.shift(7) - 1) * 100; bt["b_r30"] = (bt.c / bt.c.shift(30) - 1) * 100; BV = ["b_dd30", "b_ema20", "b_r7", "b_r30"]
for F in (X, Q):
    i = np.searchsorted(bt.t.values, F.te.values // DAY * DAY) - 1
    for c in BV: F[c] = bt[c].values[i]
    F["v14"] = [v14(p, s) for p, s in zip(F.pair, F.sp)]; F["pn"] = F.pk_run / F.v14
Zn = lambda F: F[(F.d1_ema20 < 0) & (F.v14 > 3.732)]
X["half"] = [f"{t.year}-H{1 + (t.month > 6)}" for t in pd.to_datetime(X.te, unit="ms")]; K, U, G = Zn(X[X.src == "KEPT"]).reset_index(drop=True), Zn(X[X.src == "REFUSED"]), Zn(Q).copy(); G["win"] = G.net > 0; K["w"] = (K.net > 0).astype(float); U = U.assign(w=(U.net > 0).astype(float)); print("zone BT", len(K), round(K.net.mean(), 2), "refused", len(U), round(U.net.mean(), 2), "real", len(G), {b: f"{len(g)} · {g.win.mean():.0%} · {g.net.mean():+.2f}" for b, g in G.groupby("blk")})
FE = [c for c in list(X.columns) if c not in ("src", "pair", "te", "sp", "key", "net", "why", "E", "n1d", "half") and c in G and K[c].notna().mean() > .85 and G[c].notna().mean() > .85]
def rk(a): return pd.Series(a).rank().values
def auc(x, w):
    a, b = x[w], x[~w]; return np.nan if not (len(a) and len(b)) else np.mean([(a[i] > b).mean() + .5 * (a[i] == b).mean() for i in range(len(a))])
H = list(K.groupby("half").indices.values()); rows = []
def spear(x, n): ok = np.isfinite(x) & np.isfinite(n); return np.corrcoef(rk(x[ok]), rk(n[ok]))[0, 1] if ok.sum() > 20 else np.nan
# WIN label on every side (net is two-point: its ranks inside the winners are funding)
for c in FE:
    xr, wr = G[c].values.astype(float), G.win.values; ar = auc(xr[np.isfinite(xr)], wr[np.isfinite(xr)]); bt_s = spear(K[c].values.astype(float), K.w.values); u_s = spear(U[c].values.astype(float), U.w.values); bb = G[G.blk == "batch"]; ab = auc(bb[c].values.astype(float), bb.win.values) if bb.win.nunique() == 2 else np.nan; med = np.nanmedian(K[c]); hi = (K[c] >= med) & K[c].notna(); em = auc(xr[np.isfinite(xr)], (G.blk == "master").values[np.isfinite(xr)])
    rows.append(dict(var=c, AUC_W_hi=ar, AUC_master_hi=em, batch_AUC=ab, bt_spear=bt_s, ref_spear=u_s, bt_hi=K.net[hi].mean(), bt_lo=K.net[~hi].mean(), W=np.nanmedian(G[G.win][c]), L=np.nanmedian(G[~G.win][c])))
T = pd.DataFrame(rows); T["agree_bt"] = np.sign(T.AUC_W_hi - .5) == np.sign(T.bt_spear); T["agree_ref"] = np.sign(T.AUC_W_hi - .5) == np.sign(T.ref_spear); T["str"] = (T.AUC_W_hi - .5).abs(); pd.set_option("display.width", 260, "display.max_columns", 20)
print("variables", len(T), "| agree with backtest", int(T.agree_bt.sum()), "| with refused", int(T.agree_ref.sum()), "| with both", int((T.agree_bt & T.agree_ref).sum()))
print("--- separators of the REAL winners vs losers (AUC far from 0.5), with backtest direction"); print(T.sort_values("str", ascending=False).head(22).round(2).to_string())
print("--- those that also agree with backtest AND refused, by backtest strength"); Z = T[T.agree_bt & T.agree_ref].copy(); Z["bs"] = Z.bt_spear.abs(); print(Z.sort_values("bs", ascending=False).head(12).round(3).to_string())
# luck: how often would >= this many real-strong variables agree with the backtest if the backtest labels were shuffled
S = T[T.str >= .25]; obs = int((S.agree_bt & S.agree_ref).sum()); nl = []
for _ in range(500):
    n = K.w.values.copy()
    for ix in H: n[ix] = n[rng.permutation(ix)]
    n2 = U.w.values.copy(); n2 = n2[rng.permutation(len(n2))]; nl.append(sum((np.sign(spear(K[c].values.astype(float), n)) == np.sign(a - .5)) and (np.sign(spear(U[c].values.astype(float), n2)) == np.sign(a - .5)) for c, a in zip(S["var"], S.AUC_W_hi)))
print("real-strong variables (AUC ≥ 0.75 or ≤ 0.25)", len(S), "agree with both", obs, "luck p(≥)", np.mean(np.array(nl) >= obs).round(2))
# third variable rules: real splits 9-7 with backtest effect
best = []
for c in FE:
    x = K[c].values.astype(float); xr = G[c].values.astype(float)
    for v in np.unique(xr[np.isfinite(xr)])[1:]:
        for sg in (1, -1):
            keep = (G[c] >= v) if sg == 1 else (G[c] < v); kb = (K[c] >= v) if sg == 1 else (K[c] < v); ku = (U[c] >= v) if sg == 1 else (U[c] < v)
            if kb.sum() < 30 or (~kb).sum() < 30: continue
            acc = ((keep == G.win).mean()); best.append((acc, c, sg, round(v, 2), int(keep.sum()), f"{G[keep].win.mean():.0%}", G[~keep].net.mean(), K.net[kb].mean(), K.net[~kb].mean(), U.net[ku].mean() - U.net[~ku].mean(), int(kb.sum())))
B = pd.DataFrame(best, columns="acc var sg cut realKept realWR realOut bt_kept bt_out ref_diff btN".split()).sort_values(["acc"], ascending=False)
print("--- best real splits (accuracy) and what the backtest does on the same cut"); print(B.drop_duplicates("var").head(14).round(2).to_string())
B["ok"] = (B.bt_kept > B.bt_out + 1) & (B.ref_diff > 0) & (B.acc >= .75); print("--- real accuracy ≥ 75 % ∧ backtest kept ≥ 1 pt better ∧ refused same sign:", len(B[B.ok])); print(B[B.ok].sort_values("bt_kept", ascending=False).drop_duplicates("var").head(8).round(2).to_string())
