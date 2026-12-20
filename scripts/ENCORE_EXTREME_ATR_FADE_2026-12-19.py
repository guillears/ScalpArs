#!/usr/bin/env python3
"""ENCORE extreme-ATR (>= 10 %) re-buys - buyers-fade arm +10/15/20/50 vs +30 (PREREG addendum 1 of reports/ENCORE_EXTREME_ATR_2026-12-19_PREREG.md). Research only."""
import importlib, os, sys, inspect
import numpy as np, pandas as pd
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.argv=[sys.argv[0]]
sys.path[:0]=[os.path.join(R,"scripts"),R]
M=importlib.import_module("ENCORE_TRAIL_CAP_2026-12-18")
X,C=M.X,M.C
src=inspect.getsource(M.walk).replace("def walk(G, q, ft, fr, E=None, nmax=7200):","def walk2(G, q, ft, fr, E=None, nmax=7200, ARM=30):").replace("gain[x] >= 30","gain[x] >= ARM")
assert "gain[x] >= ARM" in src
ns=dict(vars(M)); exec(src, ns); walk2=ns["walk2"]
F=pd.read_pickle(os.path.join(R,"reports/ENCORE_TRAIL_CAP_2026-12-18_data/walk.pkl"))
F=F[(F.R>=1)&~((F.taker24h<=.503)&(F.vol24_7d>1.613))]
x=F[F.atr_e>=10].sort_values("ent_t")
DAY,MIN=X.DAY,X.MIN
rows=[]
for r in x.to_dict("records"):
    p,te=r["pair"],int(r["te"])
    a=C.k1m(p,te-2*DAY,te+10*DAY); a=C.grid(a,max(te-2*DAY,int(a["t"][0])),min(te+10*DAY,int(a["t"][-1])+MIN))
    G=dict(t=a["t"],o=a["o"],h=a["h"],l=a["l"],c=a["c"],qv=a["qv"],tb=a["tbq"])
    q=int(np.searchsorted(G["t"],r["ent_t"])); ft,fr=C.funding(p)
    d=dict(pair=p,date=pd.Timestamp(r["ent_t"],unit="ms").date(),today=r["TODAY"])
    for arm in (30,10,15,20,50):
        o=walk2(G,q,ft,fr,ARM=arm)["TODAY"]; d[f"A{arm}"]=o[0]; d[f"A{arm}_how"]=o[2]; d[f"A{arm}_h"]=o[1]/60
    rows.append(d)
D=pd.DataFrame(rows)
print("parity A30 vs TODAY max |d|", (D.A30-D.today).abs().max())
print(D[["pair","date","today"]+[f"A{a}" for a in (10,15,20,50)]+[f"A{a}_how" for a in (10,15,20,50)]].round(1).to_string())
g=D.today>=30
for a in (30,10,15,20,50):
    print(f"A{a}: sum {D[f'A{a}'].sum():+.1f} avg {D[f'A{a}'].mean():+.2f} giants {D.loc[g,f'A{a}'].sum():+.1f} losers {D.loc[~g,f'A{a}'].sum():+.1f}")
