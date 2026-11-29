#!/usr/bin/env python3
"""FLATBASE W/L re-screen with the fills closed since 11-27 (research only). Cohort = today's-filter real fills: reports/KEPT_LIST_FLATBASE_2026-11-21.csv
(master part, by opened_at + pair) + the current batch minus PHAROS 11-19 08:00 (DL 601). Labels: WIN, net (booked batch / master 'net' of the list), and each fill's
own-path REACH = best favourable move before +10 % against (1m, real fill price) with WORKED = +1 % first. 1D: median + terciles; 2D: every pair of
medians (4 quadrants, >= 4 a side); max-|t| family-wise null, 2,000 shuffles of the labels by WINDOW (fills opened within 6 h share a label block)."""
import glob, importlib, itertools, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; sys.dont_write_bytecode = True
FA = importlib.import_module("FAILED_SPIKE_AUDIT_2026-11-29"); C, MIN, DAY = FA.C, FA.MIN, FA.DAY
rng = np.random.default_rng(1129)
o = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv")))], ignore_index=True)
o = o[(o.entry_strategy == "FLATBASE_SHORT") & (o.status == "CLOSED")]; G = o.groupby(["opened_at", "pair"], as_index=False).last(); G["k"] = G.opened_at.str[:16] + G.pair
K = pd.read_csv(os.path.join(R, "reports", "KEPT_LIST_FLATBASE_2026-11-21.csv")); print("kept list columns", list(K.columns)); 
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); m = m[(m.entry_strategy == "FLATBASE_SHORT") & (m.stack_keep == True)]; m["k"] = m.opened_at.str[:16] + m.pair
K["kk"] = K.k.str[:16] + K.pair; mk = K[K.block == "MASTER"]
rows = []
for kk in mk.kk:
    g = G[G.k == kk]; s = m[m.k == kk]
    if len(g) and len(s): r = g.iloc[0].to_dict(); r.update(net=float(s.stack_pct.iloc[0]), blk="master"); rows.append(r)
    else: print("missing", kk, len(g), len(s))
for r in G[G.opened_at >= "2026-11-18T08"].to_dict("records"):
    if r["pair"] == "PHAROSUSDT": continue
    r.update(net=float(r["pnl_percentage"]), blk="batch"); rows.append(r)
F = pd.DataFrame(rows).sort_values("opened_at").reset_index(drop=True); F["te"] = [int(pd.Timestamp(x).value // 10**6) for x in F.opened_at]
F["w"] = (pd.to_datetime(F.opened_at).diff() > pd.Timedelta("6h")).cumsum(); F["win"] = (F.net > 0).astype(float)
rc = []
for p, t, E in zip(F.pair, F.te, F.entry_price.astype(float)):
    a = C.k1m(p, t // MIN * MIN, t + 3 * DAY)
    if a is None: rc.append(np.nan); continue
    h = np.nonzero(a["h"] >= E * 1.10)[0]; j = h[0] if len(h) else len(a["l"]); rc.append((1 - a["l"][:max(j, 1)].min() / E) * 100)
F["reach"] = rc
def s(g): return f"{len(g)} · {g.win.mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
print("cohort", s(F), "| master", s(F[F.blk == "master"]), "| batch", s(F[F.blk == "batch"]), "| windows", F.w.nunique(), "losing windows", F[F.win == 0].w.nunique())
n, w = len(F), F.win.sum(); z = 1.645; ph = w / n; print("Wilson floor one-sided 95%", round((ph + z * z / 2 / n - z * np.sqrt(ph * (1 - ph) / n + z * z / 4 / n / n)) / (1 + z * z / n), 3), "| avg win", round(F.net[F.win == 1].mean(), 2), "avg loss", round(F.net[F.win == 0].mean(), 2), "| reach W", round(F.reach[F.win == 1].median(), 1), "L", round(F.reach[F.win == 0].median(), 1), "| L best move >= 1%:", int((F.reach[F.win == 0] >= 1).sum()), "of", int((F.win == 0).sum()))
cols = []; blind = []
for c in F.columns:
    if not c.startswith("entry_") or c in ("entry_price", "entry_strategy", "entry_fee"): continue
    x = pd.to_numeric(F[c], errors="coerce")
    if x.nunique() < 3: continue
    (cols if x.notna().mean() >= .8 else blind).append(c)
SIZE = [c for c in cols if any(q in c for q in ("notional", "cap_", "book_", "bracket", "depth", "lag", "slippage", "fill_vs", "spread", "leverage", "invest"))]
cols = [c for c in cols if c not in SIZE]; print("tested", len(cols), "| size / execution columns left out (not entry information):", len(SIZE), "| blind (< 80 %):", len(blind), [c[6:] for c in blind][:60])
X = F[cols].apply(pd.to_numeric, errors="coerce"); med = X.median(); H = (X > med).values & X.notna().values; Lw = (X <= med).values & X.notna().values
T, names = [], []
for i, c in enumerate(cols):
    T.append(H[:, i]); names.append(f"{c[6:]} > {med[c]:.4g}")
    q1, q2 = X[c].quantile([1 / 3, 2 / 3])
    T.append((X[c] > q2).values); names.append(f"{c[6:]} > {q2:.4g} (T3)"); T.append((X[c] <= q1).values); names.append(f"{c[6:]} <= {q1:.4g} (T1)")
n1d = len(T)
for i, j in itertools.combinations(range(len(cols)), 2):
    for A, an in ((H, ">"), (Lw, "<=")):
        for B, bn in ((H, ">"), (Lw, "<=")):
            T.append(A[:, i] & B[:, j]); names.append(f"{cols[i][6:]}{an}{med.iloc[i]:.4g} x {cols[j][6:]}{bn}{med.iloc[j]:.4g}")
T = np.array(T); n1 = T.sum(1); ok = (n1 >= 5) & (n1 <= len(F) - 5); T, names, n1, is1 = T[ok], [x for x, k in zip(names, ok) if k], n1[ok], np.arange(len(ok))[ok] < n1d
Tf = T.astype(float)
def stat(y):
    a = Tf @ y; t = y.sum(); m1, m0 = a / n1, (t - a) / (len(y) - n1); v = np.maximum(((Tf @ (y * y)) - n1 * m1**2 + ((y * y).sum() - Tf @ (y * y)) - (len(y) - n1) * m0**2), 1e-9) / (len(y) - 2); return (m1 - m0) / np.sqrt(v * (1 / n1 + 1 / (len(y) - n1)))
wi = [np.nonzero(F.w.values == k)[0] for k in F.w.unique()]; fin = F.reach.fillna(F.reach.median()).values
for lab, y in (("WIN", F.win.values), ("net", F.net.values), ("REACH", fin)):
    for scope, strat in (("all 27", None), ("shuffled inside master / batch", F.blk.values)):
        t = stat(y); mx = []
        for _ in range(2000):
            yy = y.copy()
            for g in ([np.arange(len(y))] if strat is None else [np.nonzero(strat == k)[0] for k in np.unique(strat)]): yy[g] = y[rng.permutation(g)]
            mx.append(np.abs(stat(yy)).max())
        o_ = np.argsort(-np.abs(t))[:5]; print(f"\n{lab} [{scope}] tests {len(t)} family p {np.mean(np.array(mx) >= np.abs(t).max()):.3f} | 1D best p {np.mean(np.array(mx) >= np.abs(t[is1]).max()):.3f}")
        if strat is None:
            for k in list(o_) + list(np.nonzero(is1)[0][np.argsort(-np.abs(t[is1]))[:8]]): q = T[k]; print(f"   t {t[k]:+.2f} {names[k]}: in {s(F[q])} (batch {s(F[q & (F.blk == 'batch')])}) vs out {s(F[~q])} (batch {s(F[~q & (F.blk == 'batch')])})")
print("\n## named candidates (already priced before), real 27 then batch")
for nm, q in (("funding <= -0.10 %", F.entry_funding_rate.astype(float) <= -.001), ("funding <= -0.12 %", F.entry_funding_rate.astype(float) <= -.0012), ("BTC <= -20 % off 30d high", F.entry_btc_off30d_high_pct.astype(float) <= -20)):
    print(nm, "| zone", s(F[q]), "batch", s(F[q & (F.blk == "batch")]), "windows", F[q].w.nunique(), "| rest", s(F[~q]), "batch", s(F[~q & (F.blk == "batch")]))
F.to_pickle(os.path.join(os.environ.get("FS_SCRATCH", "/tmp"), "fb_wl.pkl"))
