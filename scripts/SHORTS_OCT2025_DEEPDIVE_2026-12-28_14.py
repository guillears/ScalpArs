# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,os; S=os.environ["SCRATCH"]; sys.path.insert(0,S); sys.argv=["x",S]
import od9; od9.OFF=(0,5,10,15,20,30); from od9 import dl; from multiprocessing import Pool; import numpy as np,pandas as pd
if __name__=="__main__":
    from su3 import *; g2=lambda v:f"{len(v)}·{(v>0).mean():.0%}·{v.mean():+.2f}"
    x=pd.read_pickle(S+"/ox3.pkl"); x=x[(x.gate!="")&(x.te<Q0)]; a=A[(A.s=="EXH")&(A.op<Q0)]
    for n,p,t in(("EXH kept 2020-23",a.pair.astype(str).values,a.op.values.astype("int64")),("EXH refused 2020-23",x.pair.astype(str).values,x.te.values.astype("int64"))):
        with Pool(6) as P: R_=pd.DataFrame([q or {} for q in P.map(dl,[(q,int(u),6) for q,u in zip(p,t)],chunksize=8)]).reindex(columns=list(od9.OFF))
        ok=R_.notna().all(axis=1).values
        for nm,z in(("rally",mk()),("rally 3%",mk(3)),("rally no daily",mk(5,5,False))):
            r=on(z,t)&ok; d=(R_[15]-R_[0]).values[r]; u=pd.DataFrame(dict(k=t[r]//D,d=d)).groupby("k").d.agg(["sum","size"]).values; s=u[rg.integers(0,len(u),(4000,len(u)))].sum(1); print(n,nm,"covered",ok.mean().round(2),{f"+{q}":g2(R_[q].values[r]) for q in od9.OFF},"P(+15 better)",(s[:,0]>0).mean().round(2))
        o=~on(mk(),t)&ok; print("   normal",{f"+{q}":g2(R_[q].values[o]) for q in od9.OFF})
