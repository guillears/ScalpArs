#!/usr/bin/env python3
"""ENCORE extreme-ATR (≥ 10 %) re-buys — lock grid on ALL trades by ATR (information, post-hoc; addendum 3 of the report; PREREG reports/ENCORE_EXTREME_ATR_2026-12-19_PREREG.md). Research only."""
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
F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26"); x = pd.concat([X.one(F[F.era == e], "TODAY") for e in ("2025-26", "2021-24")]).sort_values("ent_t")
DAY, MIN = X.DAY, X.MIN
LOCKS = {"L15F0": (15, 0), "L15F5": (15, 5), "L20F5": (20, 5), "L30F10": (30, 10)}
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
D["era"]=x.era.values; D["atr"]=x.atr_e.values; D["yr"]=pd.to_datetime(x.ent_t.values,unit="ms").year
D["b"]=np.where(D.atr>=10,">=10","<10")
cells=list(LOCKS)
print("| era | ATR | N | today Σ | "+" | ".join(f"{c} Δ (giants kept)" for c in cells)+" |")
for e in ("2025-26","2021-24"):
    for b in ["<10",">=10","ALL"]:
        y=D[D.era==e] if b=="ALL" else D[(D.era==e)&(D.b==b)]
        g=y.TODAY>=30
        print(f"| {e} | {b} | {len(y)} | {y.TODAY.sum():+.0f} | "+" | ".join(f"{(y[c]-y.TODAY).sum():+.0f} ({int((y[c][g]>=30).sum())}/{int(g.sum())})" for c in cells)+" |")
D["b4"]=pd.cut(D.atr,[0,5,8,10,999],labels=["<5","5-8","8-10",">=10"],right=False)
print("| era | ATR | N | "+" | ".join(f"{c} Δ (giants kept)" for c in cells)+" |")
for e in ("2025-26","2021-24"):
    for b in ["<5","5-8","8-10",">=10"]:
        y=D[(D.era==e)&(D.b4==b)]; g=y.TODAY>=30
        print(f"| {e} | {b} | {len(y)} | "+" | ".join(f"{(y[c]-y.TODAY).sum():+.0f} ({int((y[c][g]>=30).sum())}/{int(g.sum())})" for c in cells)+" |")
for yr in (2025,2026):
    y=D[D.yr==yr]; print(yr, " ".join(f"{c} {(y[c]-y.TODAY).sum():+.0f}" for c in cells))
