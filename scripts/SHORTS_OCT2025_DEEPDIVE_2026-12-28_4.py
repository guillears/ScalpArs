# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import os,sys; S=os.environ["SCRATCH"]; sys.path.insert(0,S); import numpy as np,pandas as pd; from multiprocessing import Pool; M=60000; DD=86400000
def ft(a):
    import fe; p,te=a
    try:
        x=fe.C.k1m(p,te-DD-3600000,te+DD); g={k:np.asarray(x[k],float) for k in x}; t,o,h,l=g["t"],g["o"],g["h"],g["l"]; i=int(np.searchsorted(t,te//M*M)); 
        if i<1200 or len(t)-i<1200: return None
        E=o[i]; a_=max(0,i-1440); vk=[k for k in g if k in("q","qv","vq","quote","v","vol")]; r=dict(vk=",".join(g.keys()))
        r["rng1m60"]=np.median((h[i-60:i]/l[i-60:i]-1)*100); r["rng1m24"]=np.median((h[a_:i]/l[a_:i]-1)*100); r["hr1"]=(h[i-60:i].max()/l[i-60:i].min()-1)*100
        # largest bounce >=? from a running low inside last 6h (how violent the squeezes already were)
        w=slice(max(0,i-360),i); lo=np.minimum.accumulate(l[w]); r["maxup6h"]=((h[w]/lo-1)*100).max()
        r["pull60"]=(E/h[i-60:i].max()-1)*100
        for sl in(6,8,10,12,15,20):
            H_,L_=h[i:i+1440],l[i:i+1440]; s=np.nonzero(H_>=E*(1+sl/100))[0]; k=np.nonzero(L_<=E*.9)[0]; s=s[0] if len(s) else 10**9; k=k[0] if len(k) else 10**9; r[f"s{sl}"]=(-sl if s<=k else 10)-.2 if min(s,k)<10**9 else (1-o[min(i+1440,len(o)-1)]/E)*100-.2
        s=np.nonzero(h[i:i+1440]>=E*1.06)[0]; r["tstop"]=s[0] if len(s) else np.nan
        for k in vk: r["Q24"]=g[k][a_:i].sum(); r["Q1"]=g[k][i-60:i].sum()
        return r
    except Exception as e: return None
if __name__=="__main__":
    A=pd.read_pickle(S+"/wb.pkl"); A=A[A.s.isin(["DIST","EXH"])&(A.op>=int(pd.Timestamp("2023-07-01").value//10**6))].reset_index(drop=True)
    with Pool(6) as P: r=P.map(ft,[(p,int(t)) for p,t in zip(A.pair.astype(str),A.op)],chunksize=12)
    R=pd.DataFrame([x or {} for x in r]); print(R.vk.dropna().iloc[0],"covered",R.vk.notna().mean().round(3)); A=pd.concat([A,R],axis=1); A["w"]=(A.op>=int(pd.Timestamp("2025-10-01").value//10**6))&(A.op<int(pd.Timestamp("2025-10-09").value//10**6)); A.to_pickle(S+"/od4.pkl")
    for s in("DIST","EXH"):
        a=A[(A.s==s)&A.s6.notna()]; print("\n",s); print(a.groupby("w")[["rng1m60","rng1m24","hr1","maxup6h","pull60","tstop"]+[c for c in("Q24","Q1") if c in a]].median().round(3).to_string()); print("same entries, TP 10, stop at:",{w:{sl:f"{(b['s%d'%sl]>0).mean():.0%} {b['s%d'%sl].mean():+.2f}" for sl in(6,8,10,12,15,20)} for w,b in a.groupby("w")})
