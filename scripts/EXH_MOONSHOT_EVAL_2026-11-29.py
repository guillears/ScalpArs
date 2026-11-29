#!/usr/bin/env python3
"""EXH_MOONSHOT_EVAL_2026-11-29 — reads exhmoon.pkl; bar in reports/EXH_MOONSHOT_2026-11-29_PREREG.md."""
import sys, numpy as np, pandas as pd
Z = pd.read_pickle(sys.argv[1]).reset_index(drop=True); SZ = .61; rng = np.random.default_rng(1129); DAY = 86_400_000; d = lambda s: int(pd.Timestamp(s).value // 10**6 // DAY)
CE = [c for c in Z.columns if c.startswith(("TP", "run", "split", "reshort"))]; V = {c: Z[c].str[0].astype(float).values for c in CE}; bt = (Z.src == "BT").values; re = ~bt; hol = (Z.te >= d("2025-07-01") * DAY).values; base = Z.n0.astype(float).values; day = (Z.te // DAY).values
def eq(parts, a, b):
    x = pd.Series(parts).reindex(np.arange(a, b + 1), fill_value=0.).fillna(0); e = np.r_[1, (1 + x).cumprod()]; return (max(e[-1], 1e-9) ** (1 / len(x)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100
def perf(c, m, a, b):
    r = {}
    for parts in Z.loc[m, c].str[1]:
        for dd, n in parts: r[dd] = r.get(dd, 0) + n * SZ / 100
    return eq(r, a, b)
def perf0(m, a, b):
    r = {}
    for dd, n in zip((Z.xm[m] // DAY), base[m]): r[int(dd)] = r.get(int(dd), 0) + n * SZ / 100
    return eq(r, a, b)
S1, S2 = (bt, d("2024-06-02"), d("2026-11-18")), (re, d("2026-11-18"), d("2026-11-29")); hit = Z.hit.values.astype(bool); p0 = perf0(*S1); q0 = perf0(*S2); print("N", bt.sum(), re.sum(), "TODAY bt", base[bt].mean(), p0, "real", base[re].mean(), q0)
for nm, m in (("bt TP hits", bt & hit), ("real TP hits", re & hit)):
    x = Z.MFE[m].astype(float); print(nm, m.sum(), "drop before own stop, 48 h:", {k: f"{(x >= k).sum()} ({(x >= k).mean():.0%})" for k in (10, 15, 20, 30, 50)}); b = Z.bounce60[m].astype(float); mo = (x >= 20); print("   highest bounce vs entry in the hour after TP (− = still profit): big drops median", round(b[mo].median(), 1), "others", round(b[~mo].median(), 1), "back above −5 (≈ +5 profit lost):", f"{(b[mo] > -5).mean():.0%} vs {(b[~mo] > -5).mean():.0%}", "above entry", f"{(b[mo] > 0).mean():.0%} vs {(b[~mo] > 0).mean():.0%}")
rows = []; bi = np.where(bt)[0]
for c in CE:
    D = V[c] - base; x = D[bt]; s = np.sort(x)[::-1]; h = pd.Series(x).groupby(Z.half[bt].values).mean(); a, b = perf(c, *S1); ra, rb = perf(c, *S2); y = np.sort(D[re])[::-1]
    rows.append(dict(cell=c, d=x.mean(), hp=int((h > 0).sum()), nh=len(h), wo3=s[3:].sum() / len(x), des=D[bt & ~hol].mean(), hld=D[bt & hol].mean(), bt=V[c][bt].mean(), WR=(V[c][bt] > 0).mean(), DCR=a, DD=b, dre=D[re].mean(), dre1=y[1:].sum() / len(y), re=V[c][re].mean(), reWR=(V[c][re] > 0).mean(), reDCR=ra, reDD=rb))
T = pd.DataFrame(rows).set_index("cell"); M = np.stack([V[c][bt] - base[bt] for c in T.index], 1); A = pd.DataFrame(M).groupby(day[bt]).sum().values; n = bt.sum(); obs = M.mean(0); BN = 1500; bs = np.stack([A[rng.integers(0, len(A), len(A))].sum(0) / n for _ in range(BN)]); sd = bs.std(0) + 1e-9; nl = ((bs - obs) / sd).max(1); T["t"] = obs / sd; T["fw"] = [(nl >= q).mean() for q in T.t]
T["pass"] = (T.hp >= 4) & (T.d > 0) & (T.wo3 > 0) & (T.fw <= .1) & (T.des > 0) & (T.hld > 0) & (T.DCR >= p0[0]) & (T.DD >= p0[1] - 5) & (T.dre >= 0) & (T.dre1 >= 0)
pd.set_option("display.width", 320, "display.max_columns", 40, "display.max_rows", 300); print("cells", len(T), "pass", int(T["pass"].sum()), "d>0:", int((T.d > 0).sum()), "DCR>=today:", int((T.DCR >= p0[0]).sum()))
for nm, o in (("by d", T.sort_values("d", ascending=False).head(14)), ("by DCR", T.sort_values("DCR", ascending=False).head(10)), ("by real ex-best", T.sort_values("dre1", ascending=False).head(8))): print("---", nm); print(o.round(2).to_string())
F = T[T.index.str.startswith(("TP", "reshort"))]; print(F.round(2).to_string()); T.to_csv("reports/EXH_MOONSHOT_2026-11-29_cells.csv")
