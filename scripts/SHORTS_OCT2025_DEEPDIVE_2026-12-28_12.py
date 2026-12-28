# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,os; S=os.environ["SCRATCH"]; sys.path.insert(0,S); sys.argv=["x",S]
from od9 import dl,OFF; from multiprocessing import Pool; import numpy as np,pandas as pd
if __name__=="__main__":
    from su3 import *; z=mk(); g2=lambda v:f"{len(v)}·{(v>0).mean():.0%}·{v.mean():+.2f}"
    b=pd.read_pickle("reports/DIST_WL_2026-11-18_data/base.pkl"); b=b[(b.rsi1h<74.07)&b.net_LIVE.notna()]; x=pd.read_pickle(S+"/ox3.pkl"); x=x[(x.gate!="")&(x.te>=Q0)]
    for n,p,t,tp in(("refused DIST",b.pair.astype(str).values,b.entry_ms.values.astype("int64"),10),("refused EXH",x.pair.astype(str).values,x.te.values.astype("int64"),6)):
        r=on(z,t); k=np.nonzero(r)[0]; o=np.random.default_rng(1).choice(np.nonzero(~r)[0],min(700,(~r).sum()),False)
        for nm,ii in(("rally",k),("normal (sample)",o)):
            with Pool(6) as P: R_=pd.DataFrame([q or {} for q in P.map(dl,[(p[i],int(t[i]),tp) for i in ii],chunksize=8)])
            R_=R_.reindex(columns=list(OFF)); ok=R_.notna().all(axis=1).values; tt_=t[ii][ok]; R_=R_[ok]; d=(R_[15]-R_[0]).values
            u=pd.DataFrame(dict(k=tt_//D,d=d)).groupby("k").d.agg(["sum","size"]).values; s=u[rg.integers(0,len(u),(4000,len(u)))].sum(1); print(n,nm,"|",{f"+{q}m":g2(R_[q].values) for q in OFF},"| change +15m",d.mean().round(2),"P(better)",(s[:,0]>0).mean().round(2))
