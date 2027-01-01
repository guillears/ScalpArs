# Study record 2026-12-31 (DECISION_LOG 873): refused HT signals check (writes w6.pkl). Run from the repo root with SCRATCH = the folder of the cached study files.
import sys; S=(__import__("os").environ.get("SCRATCH", ".") + "/"); sys.path[:0]=[S,"scripts","."]
import numpy as np,pandas as pd; from multiprocessing import get_context; import w3,bd9; from w5b import f,pneg
D=86400000; M5=300000
if __name__=="__main__":
    a=pd.read_csv("reports/HT_BLOCKERS_AUDIT_2026-11-27.csv"); a["op"]=a.te.astype("int64"); a["y"]=a.net; print(len(a),a[["FS","NH","BU","base_block"]].sum().to_dict(),"net na",a.net.isna().sum(),"why",a.why.value_counts().to_dict(),"cover<1",(a.cover<1).sum())
    J=[(p,v,bool(e)) for (p,e),v in a.groupby([a.pair,a.op<0])]
    with get_context("fork").Pool(6) as P_: F=P_.map(w3.job,J,chunksize=2)
    print("err",[x for x in F if isinstance(x,tuple)][:3]); a=a.join(pd.concat([x for x in F if not isinstance(x,tuple)])); z=np.load(S+"btcall2.npy"); fb=bd9.feats(z[:,0].astype("int64"),*[z[:,i] for i in range(1,6)],a.op.values//M5*M5).add_prefix("btc_"); a=pd.concat([a,fb],axis=1); a.to_pickle(S+"w6.pkl")
    X=pd.read_pickle(S+"w3.pkl"); h=X[X.s=="HT"]; tr={}; 
    for p,t in zip(h.pair.astype(str),h.op): tr.setdefault(p,[]).append(t)
    a["traded"]=[any(abs(t-x)<=6*3600000 for x in tr.get(p,[])) for p,t in zip(a.pair,a.op)]
    a=a[a.y.notna()&a.vol24.notna()]; a["half_"]=pd.PeriodIndex(pd.to_datetime(a.op,unit="ms"),freq="Q").year.astype(str)
    fq=(a.btc_adx_1h<=20)&(a.rng24<=40); a["fq"]=fq
    for n,m in(("refused by today's other filters, not traded",~a.traded&(a.FS|a.NH|a.BU)),("same, FLAT_QUIET removed",~a.traded&(a.FS|a.NH|a.BU)&~fq),("all not traded",~a.traded)):
        q=a[m].sort_values("op"); last={}; k=[]
        for p,t in zip(q.pair,q.op): ok=t-last.get(p,0)>=D; k.append(ok); last[p]=t if ok else last[p]
        q=q[k]; print("==",n,f(q.y))
        for v,e in((130e6,1.5),(100e6,1.5),(130e6,1),(130e6,2),(150e6,1.5)):
            m2=(q.vol24<v)&(q.e50slope12<e); p_,d=pneg(q[m2]); Y=q.y.values; rng=np.random.default_rng(1); ob=Y[m2].mean()-Y[~m2].mean(); u,inv=np.unique(q.op//D,return_inverse=True); g=[np.flatnonzero(inv==i) for i in range(len(u))]; mm=m2.values; pp=np.mean([(lambda y:y[mm].mean()-y[~mm].mean())(Y[np.concatenate([g[i] for i in rng.permutation(len(u))])])<=ob for _ in range(1500)])
            print(f"  vol<{v/1e6:.0f}M e50<{e}: zone {f(q.y[m2])} P≥0 {p_:.3f} {d}d rest {f(q.y[~m2])} diff p {pp:.3f} | "+" ".join(f"{h_} {f(q.y[m2&(q.half_==h_)])} v {q.y[~m2&(q.half_==h_)].mean():+.2f};" for h_ in sorted(q.half_.unique())))
