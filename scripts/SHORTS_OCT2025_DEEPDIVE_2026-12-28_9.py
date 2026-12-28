# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import os,sys; S=os.environ["SCRATCH"]; sys.path.insert(0,S); import numpy as np,pandas as pd; from multiprocessing import Pool; M=60000; DD=86400000; OFF=(0,15,30,45,60,90)
def dl(a):
    import fe; p,te,tp=a
    try:
        x=fe.C.k1m(p,te-M,te+DD+2*3600000); t,o,h,l=(np.asarray(x[k],float) for k in("t","o","h","l")); i0=int(np.searchsorted(t,te//M*M)); r={}
        for d in OFF:
            i=i0+d; E=o[i]; hh,ll=h[i:i+1440],l[i:i+1440]
            if len(hh)<1200: continue
            f=lambda z:int(z[0]) if len(z) else 10**9; s,k=f(np.nonzero(hh>=E*1.06)[0]),f(np.nonzero(ll<=E*(1-tp/100))[0]); n=min(s,k); r[d]=((1-o[min(i+1440,len(o)-1)]/E)*100 if n==10**9 else (-6 if s<=k else tp))-.2; r[f"x{d}"]=int(t[min(i+(n+1 if n<10**9 else 1440),len(t)-1)])
        return r
    except Exception: return None
if __name__=="__main__":
    A=pd.read_pickle(S+"/wb.pkl"); A=A[A.s.isin(["DIST","EXH"])&(A.op>=int(pd.Timestamp("2023-07-01").value//10**6))]
    with Pool(5) as P: r=P.map(dl,[(p,int(t),10 if s=="DIST" else 6) for p,t,s in zip(A.pair.astype(str),A.op,A.s)],chunksize=12)
    pd.DataFrame([x or {} for x in r],index=A.index).to_pickle(S+"/od9.pkl")
