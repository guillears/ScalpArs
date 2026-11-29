#!/usr/bin/env python3
"""HT_MOONSHOT_EVAL_2026-11-29 — reads htmoon.pkl (scripts/HT_MOONSHOT_2026-11-29.py); bar in reports/HT_MOONSHOT_2026-11-29_PREREG.md."""
import sys, numpy as np, pandas as pd
Z = pd.read_pickle(sys.argv[1]); SZ = .61; rng = np.random.default_rng(1129); DAY = 86_400_000
CE = [c for c in Z.columns if c == "TODAY" or c.startswith(("TP", "run", "split", "reentry"))]; V = {c: Z[c].str[0].astype(float).values for c in CE}
Z["evaa"] = (Z.pair == "EVAAUSDT") & (pd.to_datetime(Z.te, unit="ms") >= "2026-11-29")
bt = (Z.src == "BT").values; ma = ((Z.src == "master") & Z.kept).values; ba = ((Z.src == "B28") & Z.kept).values; re = ma | ba; rx = re & ~Z.evaa.values; a65 = (~bt); y25 = bt & (Z.te < pd.Timestamp("2026-01-01").value // 10**6).values; y26 = bt & ~y25
d = lambda s: int(pd.Timestamp(s).value // 10**6 // DAY)
def perf(c, m, a, b):
    r = {}
    for parts in Z.loc[m, c].str[1]:
        for dd, n in parts: r[dd] = r.get(dd, 0) + n * SZ / 100
    x = pd.Series(r).reindex(np.arange(a, b + 1), fill_value=0.).fillna(0); e = np.r_[1, (1 + x).cumprod()]; return (max(e[-1], 1e-9) ** (1 / len(x)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100
SP = {"bt": (bt, d("2025-02-13"), d("2026-11-19")), "ma": (ma, d("2026-10-23"), d("2026-11-19")), "ba": (ba, d("2026-11-18"), d("2026-11-29")), "re": (re, d("2026-10-23"), d("2026-11-29"))}
print("N", bt.sum(), ma.sum(), ba.sum(), a65.sum()); print("=== moonshot frequency: best price before −4, 48 h")
for nm, m in (("bt", bt), ("bt 2025", y25), ("bt 2026", y26), ("real kept", re), ("real all", a65)):
    x = Z.MFE[m].values; print(nm, m.sum(), {k: f"{(x >= k).mean():.1%} ({int((x >= k).sum())})" for k in (6, 10, 15, 20, 30, 50, 100)}, "| 24h", {k: int((Z.MFE24[m] >= k).sum()) for k in (20, 50, 100)})
tp = np.array([x[2] == "TP" for x in Z.TODAY]); 
for nm, m in (("bt", bt), ("real kept", re)):
    q = m & tp; mo = q & (Z.MFE >= 20).values; print(nm, "TP hits", q.sum(), "of them ≥ +20 before −4:", mo.sum(), "· lowest price in the 60 min after the TP: moonshots", np.round(np.sort(Z.dip_after[mo].astype(float).values), 1)[:40], "· below +5:", (Z.dip_after[mo] < 5).sum(), "below 0:", (Z.dip_after[mo] < 0).sum(), "| other", "below +5", f"{(Z.dip_after[q & ~mo] < 5).mean():.0%}", "below 0", f"{(Z.dip_after[q & ~mo] < 0).mean():.0%}")
base = V["TODAY"]; days = Z.day.values; rows = []
for c in CE[1:]:
    D = V[c] - base; x = D[bt]; s = np.sort(x)[::-1]; h = pd.Series(x).groupby(Z.half[bt].values).mean(); p = perf(c, *SP["bt"])
    rows.append(dict(cell=c, d=x.mean(), hp=int((h > 0).sum()), wo3=s[3:].sum() / len(x), wo1=s[1:].sum() / len(x), y25=D[y25].mean(), y26=D[y26].mean(), bt=V[c][bt].mean(), btwr=(V[c][bt] > 0).mean(), btD=p[0], btDD=p[1], dma=D[ma].mean(), dba=D[ba].mean(), dre=D[re].mean(), drx=D[rx].mean(), d65=D[a65].mean(), re=V[c][re].mean(), rewr=(V[c][re] > 0).mean(), reD=perf(c, *SP["re"])[0], evaa=float(V[c][Z.evaa.values & re][0])))
T = pd.DataFrame(rows).set_index("cell"); ud = np.unique(days[bt]); M = np.stack([V[c][bt] - base[bt] for c in T.index], 1); A = pd.DataFrame(M).groupby(days[bt]).sum().values; n = bt.sum(); obs = M.mean(0); B = 3000
sd = np.zeros(len(T)); mx = []; bs = np.empty((B, len(T)))
for b in range(B): k = rng.integers(0, len(A), len(A)); bs[b] = A[k].sum(0) / n
sd = bs.std(0) + 1e-9; null = ((bs - obs) / sd).max(1); T["t"] = obs / sd; T["P"] = (bs > 0).mean(0); T["fw"] = [(null >= q).mean() for q in T.t]
T["pass"] = (T.hp >= 3) & (T.d > 0) & (T.wo3 > 0) & (T.fw <= .10) & (T.y25 > 0) & (T.y26 > 0) & (T.dma >= 0) & (T.drx >= 0)
pd.set_option("display.width", 320, "display.max_columns", 40, "display.max_rows", 400); print("=== cells", len(T), "pass", int(T["pass"].sum())); p0 = {k: perf("TODAY", *v) for k, v in SP.items()}; print("TODAY", {k: (round(base[v[0]].mean(), 2), f"{(base[v[0]] > 0).mean():.0%}", [round(q, 2) for q in p0[k]]) for k, v in SP.items()}, "EVAA today", base[Z.evaa.values & re])
for nm, o in (("by bt mean", T.sort_values("d", ascending=False).head(25)), ("by t", T.sort_values("t", ascending=False).head(15)), ("by real ex-EVAA", T.sort_values("drx", ascending=False).head(15)), ("by wo3", T.sort_values("wo3", ascending=False).head(15))): print("---", nm); print(o.round(2).to_string())
print("best by 2025:"); b = T.sort_values("y25", ascending=False).head(5); print(b[["y25", "y26", "dma", "drx", "wo3", "fw"]].round(2).to_string())
print("--- fixed TP"); print(T[T.index.str.startswith("TP")].round(2).to_string()); print("--- split"); print(T[T.index.str.startswith("split")].round(2).to_string()); print("--- reentry"); print(T[T.index.str.startswith("reentry")].round(2).to_string())
print("--- focus runners 24h"); print(T[T.index.str.contains("stop-4|stop\\+0.2") & T.index.str.contains("24h") & T.index.str.startswith("run")].round(2).to_string())
print("drx>=0 & d>0:", T[(T.drx >= 0) & (T.d > 0)].index.tolist()); print("dma>=0 count", (T.dma >= 0).sum(), "drx>=0", (T.drx >= 0).sum())
T.to_csv("reports/HT_MOONSHOT_2026-11-29_cells.csv")
