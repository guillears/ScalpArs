# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,os; S=os.environ["SCRATCH"]; sys.path.insert(0,S); sys.argv=["x",S]
import od9; od9.OFF=(0,2,5,8,10,12,15,18,20,25,30); from od9 import dl; from multiprocessing import Pool; import numpy as np,pandas as pd
if __name__=="__main__":
    from su3 import *; z=mk(); a=A[A.s.isin(["DIST","EXH"])&(A.op>=Q0)]; a=a[on(z,a.op.values)]
    with Pool(6) as P: R_=pd.DataFrame([q or {} for q in P.map(dl,[(p,int(t),10 if s=="DIST" else 6) for p,t,s in zip(a.pair.astype(str),a.op,a.s)],chunksize=6)],index=a.index)
    w=((a.op>=int(pd.Timestamp("2025-10-01").value//10**6))&(a.op<int(pd.Timestamp("2025-10-09").value//10**6))).values; o1=(a.op<B0).values
    for s_ in("DIST","EXH"):
        b=(a.s==s_).values; print(s_); [print(f"  +{d:2}m week {(R_[d][b&w]>0).mean():.0%} {R_[d][b&w].mean():+.2f} | rally ex week {(R_[d][b&~w]>0).mean():.0%} {R_[d][b&~w].mean():+.2f} [{R_[d][b&~w&o1].mean():+.2f}/{R_[d][b&~w&~o1].mean():+.2f}]") for d in od9.OFF]
    # last week losers: how soon stop
    x=pd.read_pickle(S+"/od4.pkl"); m=(x.s=="DIST")&x.w; print("week DIST stopped within 15m",(x.tstop[m]<=15).sum(),"of",m.sum(),"| others",round((x.tstop[(x.s=="DIST")&~x.w]<=15).mean(),2))
