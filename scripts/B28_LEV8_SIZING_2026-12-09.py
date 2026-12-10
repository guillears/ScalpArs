#!/usr/bin/env python3
"""B28 lev 5x -> 8x for HT / WILLY / ENCORE / EXH on today's rules (operator 2026-12-09). One size per sleeve (X x 1.6), plus a book-capped
variant from each fill's depth-guard stamps (entry / exit side capacity). Research only. Next review: point the export + data dir at the new batch, add 10x (K = 2.0)."""
import os, numpy as np, pandas as pd
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT=os.path.join(R,"reports","BATCH28_REVIEW_2026-12-09_data")
src=open(os.path.join(R,"scripts","BATCH28_PORTFOLIO_2026-12-09.py")).read()
__file__=os.path.join(R,"scripts","BATCH28_PORTFOLIO_2026-12-09.py"); exec(src[:src.index("def wil(")])          # T (after, today's rules incl. DL 692-694), X, D, path()
E=pd.read_csv(os.path.expanduser("~/Downloads/scalpars_orders_paper_2026-12-09_12-29-26.csv"),low_memory=False)
E["op"]=pd.to_datetime(E.opened_at); E=E[["pair","op","entry_cap_planned_usd","entry_cap_entry_side_usd","entry_cap_exit_side_usd","entry_cap_frac"]]
T["op_s"]=T.op.dt.floor("s"); E["op_s"]=E.op.dt.floor("s")
T=T.merge(E.drop(columns="op"),on=["pair","op_s"],how="left")
UP=["FRENZY_WILLY_HT","FRENZY_WILLY","ENCORE_LONG","EXHAUSTION_SHORT"]; K=8/5
cap=T[["entry_cap_entry_side_usd","entry_cap_exit_side_usd"]].min(axis=1); pl=T.entry_cap_planned_usd
mcap=np.where(pl.notna(), np.minimum(pl*K,cap)/np.minimum(pl,cap), K)
def run(mult):
    g=T.copy(); g["X"]=g.X*mult
    a,dd,w,r=path(g); eq=5000*np.prod(1+r.values)
    L=g[g.net<=0]; sd=(L.net*L.X).groupby(L.cl.dt.normalize()).sum()
    return a,dd,w,sd.min(),eq,g
base=np.ones(len(T)); up=T.s.isin(UP).values
res={"5× today":run(base),"8× (full size)":run(np.where(up,K,1)),"8× capped by the book":run(np.where(up,mcap,1))}
print(f"{'':24s}{'DCR %/day':>10s}{'max DD':>9s}{'worst day':>10s}{'worst stop-day':>15s}{'$5k →':>10s}")
for k,(a,dd,w,sd,eq,_) in res.items(): print(f"{k:24s}{a:+10.2f}{dd:9.1f}{w:10.1f}{sd:15.1f}{eq:10,.0f}")
print("\nper sleeve: N · WR · avg% | account % 5× → 8× → 8×capped | one avg stop (acct %) 5× → 8×")
for s in X:
    g=T[T.s==s]; 
    if not len(g): continue
    al=-g.net[g.net<=0].mean()
    v=[(res[k][5].query("s==@s").net*res[k][5].query("s==@s").X).sum() for k in res]
    m=K if s in UP else 1
    print(f"  {s:18s} {len(g):3d} · {(g.net>0).mean():.0%} · {g.net.mean():+.2f} | {v[0]:+7.1f} → {v[1]:+7.1f} → {v[2]:+7.1f} | {al*g.X.iloc[0]:.1f} → {al*g.X.iloc[0]*m:.1f}")
print("\nbook-capped fills:", int(((mcap<K-1e-9)&up).sum()), "of", int(up.sum()), "· stamped", int((pl.notna()&up).sum()), "· avg effective mult %.2f"%mcap[up].mean())
for s in UP: print("  ",s, "avg mult %.2f"%mcap[(T.s==s).values].mean(), "shrunk", int(((mcap<K-1e-9)&(T.s==s).values).sum()), "/", int((T.s==s).sum()))
