#!/usr/bin/env python3
"""ENCORE extreme-ATR (≥ 10 %) re-buys — alternative exits (PREREG addendum 2 of reports/ENCORE_EXTREME_ATR_2026-12-19_PREREG.md). Research only."""
import importlib, os, sys, inspect
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.argv = [sys.argv[0]]
sys.path[:0] = [os.path.join(R, "scripts"), R]
M = importlib.import_module("ENCORE_TRAIL_CAP_2026-12-18")
X, C = M.X, M.C
src = inspect.getsource(M.walk).replace("def walk(G, q, ft, fr, E=None, nmax=7200):", "def walk2(G, q, ft, fr, E=None, nmax=7200, LK=None):")
src = src.replace("    base = st(pk - 5 * A)\n",
                  "    base = st(pk - 5 * A)\n"
                  "    if LK:\n"
                  "        fl = E * (100 + LK[1] + FEE) / (100 - FEE)\n"
                  "        base = np.where((pk / E - 1) * 100 >= LK[0], np.fmax(base, fl), base)\n")
assert "LK[0]" in src
ns = dict(vars(M)); exec(src, ns); walk2 = ns["walk2"]
F = pd.read_pickle(os.path.join(R, "reports/ENCORE_TRAIL_CAP_2026-12-18_data/walk.pkl"))
F = F[(F.R >= 1) & ~((F.taker24h <= .503) & (F.vol24_7d > 1.613))]
x = F[F.atr_e >= 10].sort_values("ent_t")
DAY, MIN = X.DAY, X.MIN
LOCKS = {"L30F10": (30, 10), "L20F5": (20, 5), "L15F0": (15, 0), "L10F0": (10, 0), "L15F5": (15, 5)}   # L15F5 = post-hoc check (ENCORE_LOCK +15 -> +5), shown as such
rows = []
for r in x.to_dict("records"):
    p, te = r["pair"], int(r["te"])
    a = C.k1m(p, te - 2 * DAY, te + 10 * DAY); a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN))
    G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"], qv=a["qv"], tb=a["tbq"])
    q = int(np.searchsorted(G["t"], r["ent_t"])); ft, fr = C.funding(p)
    d = dict(pair=p, date=str(pd.Timestamp(r["ent_t"], unit="ms").date()), TODAY=r["TODAY"], CAP20=r["CAP20"], CAP25=r["CAP25"], CAP30=r["CAP30"])
    d["chk"] = walk2(G, q, ft, fr)["TODAY"][0]
    for k, lk in LOCKS.items():
        d[k] = walk2(G, q, ft, fr, LK=lk)["TODAY"][0]
    rows.append(d)
D = pd.DataFrame(rows)
print("parity today |d|", round((D.chk - D.TODAY).abs().max(), 6))
cells = ["TODAY"] + list(LOCKS) + ["CAP20", "CAP25", "CAP30"]
print(D[["pair", "date"] + cells].round(1).to_string())
g = D.TODAY >= 30
print("| exit | Σ 10 | giants Σ | losers Σ |")
for c in cells:
    print(f"| {c} | {D[c].sum():+.1f} | {D.loc[g, c].sum():+.1f} ({D.loc[g, c].sum() / D.loc[g, 'TODAY'].sum():.0%}) | {D.loc[~g, c].sum():+.1f} |")
