import os, numpy as np, pandas as pd
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); __file__=os.path.join(R,"scripts","BATCH28_PORTFOLIO_2026-12-09.py")
src=open(__file__).read(); exec(src[:src.index("def wil(")])
T=T[T.src!="HH_off"]
ev=sorted([(t,1) for t in T.op]+[(t,-1) for t in T.cl]); c=mx=0
for _,d in ev: c+=d; mx=max(mx,c)
L=T[T.net<=0].sort_values("cl")
for w in ("15min","1h","4h","24h"):
    best=(0,0,None)
    for t in L.cl:
        g=L[(L.cl>=t)&(L.cl<t+pd.Timedelta(w))]
        v=(g.net*g.X).sum()
        if len(g)>best[0] or (len(g)==best[0] and v<best[1]): best=(len(g),v,t)
    print(f"most stops within {w:5s}: {best[0]} ({best[1]:+.1f} % acct) from {best[2]}")
print("max positions open at once (after-rules fills):",mx)
# losers open at the same moment
ev=sorted([(t,1) for t in L.op]+[(t,-1) for t in L.cl]); c=mx=0
for _,d in ev: c+=d; mx=max(mx,c)
print("max LOSING positions open at the same moment:",mx)
sd=(L.net*L.X).groupby(L.cl.dt.normalize()).agg(['size','sum']).sort_values('sum').head(3); print(sd.round(1))
