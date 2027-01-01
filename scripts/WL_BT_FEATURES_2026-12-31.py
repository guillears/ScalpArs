# Study record 2026-12-31 (DECISION_LOG 873): backtest entry features (writes w3.pkl). Run from the repo root with SCRATCH = the folder of the cached study files.
import os,sys,time; S=os.environ["SCRATCH"]; sys.path[:0]=[S,"scripts",os.getcwd()]
import numpy as np,pandas as pd; from multiprocessing import get_context
import bd9; TB=bd9.TB; ox2=bd9.ox2; M5=300000
em=lambda x,n:pd.Series(x).ewm(span=n,adjust=False).mean().values
def ld(p,old):
    x=ox2.ld(p) if old else TB.load(p)
    return None if x is None else [np.asarray(a) for a in x[:7]]
def job(a):
    p,v,old=a
    try:
        g=ld(p,old); 
        if g is None: return (p,old,"none")
        t,o,h,l,c=g[:5]; vol=g[5]; q_=g[6] if len(g)>6 else g[5]*c; T=v.op.values.astype("int64")//M5*M5
        f=bd9.feats(t,o,h,l,c,vol,T).add_prefix("coin_"); k=np.searchsorted(t,T)-1; ok=(k>300)&(T-t[np.maximum(k,0)]<=M5); k=np.maximum(k,0); e5,e8,e13,e20,e50=[em(c,n) for n in(5,8,13,20,50)]
        z={}; z["gap520"]=(e5-e20)/c*100; z["gap520_prev"]=np.r_[np.nan,z["gap520"][:-1]]; z["gap58"]=(e5-e8)/c*100; z["gap813"]=(e8-e13)/c*100; z["gap1350px"]=(e13-e50)/c*100; z["e50slope12"]=(e50/np.r_[np.full(12,np.nan),e50[:-12]]-1)*100
        s=pd.Series(q_); z["vol24"]=s.rolling(288).sum().values; z["q5"]=q_; hh=pd.Series(h).rolling(288).max().values; ll=pd.Series(l).rolling(288).min().values; z["rng24"]=(hh/ll-1)*100; z["off24"]=(1-c/hh)*100; z["up24"]=(c/ll-1)*100
        for n,x in z.items(): f[n]=np.where(ok,x[k],np.nan)
        f.index=v.index; return f
    except Exception as e: return (p,old,repr(e)[:150])
if __name__=="__main__":
    t0=time.time(); A=pd.read_pickle(S+"/wb.pkl"); w=A[A.s!="EXH"].reset_index(drop=True); w["op"]=w.op.astype("int64"); C=1717286400000+20*86400000; old=w.op<C
    J=[(p,v,bool(e)) for (p,e),v in w.groupby([w.pair.astype(str),old])]; print(len(J),flush=True)
    with get_context("fork").Pool(6) as P_: F=P_.map(job,J,chunksize=2)
    er=[x for x in F if isinstance(x,tuple)]; print("errors",len(er),er[:4]); F=pd.concat([x for x in F if not isinstance(x,tuple)])
    T=w.op.values//M5*M5
    for nm,fl in(("btc","btcall2.npy"),("eth","ethall.npy")):
        z=np.load(S+"/"+fl); print(nm,z.shape,z[1,0]-z[0,0]); tb=z[:,0].astype("int64")
        if tb[1]-tb[0]!=M5: continue
        fb=bd9.feats(tb,*[z[:,i] for i in range(1,6)],T).add_prefix(nm+"_"); c=z[:,4]; k=np.maximum(np.searchsorted(tb,T)-1,900); fb[nm+"_off24h"]=(c[k]/pd.Series(z[:,2]).rolling(288).max().values[k]-1)*100; fb[nm+"_r24"]=(c[k]/c[k-288]-1)*100; fb[nm+"_r72"]=(c[k]/c[k-864]-1)*100; w=pd.concat([w,fb],axis=1)
    X=w.join(F); X.to_pickle(S+"/w3.pkl"); print(X.shape,X.groupby("s").gap520.agg(lambda x:x.notna().mean()).to_dict(),round(time.time()-t0))
