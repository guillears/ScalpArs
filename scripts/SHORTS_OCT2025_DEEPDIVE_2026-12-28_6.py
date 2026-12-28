# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import os,sys; S=os.environ["SCRATCH"]; sys.path.insert(0,S); import numpy as np,pandas as pd; from multiprocessing import Pool; M=60000; DD=86400000
TPS=(2,3,4,5,6,8,10); SLS=(4,6,8,10)
def ex(a):
    import fe; p,te=a
    try:
        x=fe.C.k1m(p,te-M,te+DD); t,o,h,l=(np.asarray(x[k],float) for k in("t","o","h","l")); i=int(np.searchsorted(t,te//M*M)); E=o[i]; h,l,o,t=h[i:i+1440],l[i:i+1440],o[i:i+1440],t[i:i+1440]
        if len(h)<1200: return None
        f=lambda z:int(z[0]) if len(z) else 10**9; s={k:f(np.nonzero(h>=E*(1+k/100))[0]) for k in SLS}; k_={k:f(np.nonzero(l<=E*(1-k/100))[0]) for k in TPS}; r={}
        for tp in TPS:
            for sl in SLS:
                a_,b_=s[sl],k_[tp]; n=min(a_,b_); r[f"{tp}/{sl}"]=((1-o[-1]/E)*100 if n==10**9 else (-sl if a_<=b_ else tp))-.2; r[f"{tp}/{sl}|x"]=int(t[-1] if n==10**9 else t[n]+M)
        return r
    except Exception: return None
if __name__=="__main__":
    A=pd.read_pickle(S+"/wb.pkl"); A=A[A.s.isin(["DIST","EXH"])&(A.op>=int(pd.Timestamp("2023-07-01").value//10**6))]
    with Pool(5) as P: r=P.map(ex,[(p,int(t)) for p,t in zip(A.pair.astype(str),A.op)],chunksize=12)
    pd.DataFrame([x or {} for x in r],index=A.index).to_pickle(S+"/od6.pkl")
