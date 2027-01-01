# Study record 2026-12-31 (DECISION_LOG 873): HT / WILLY lead features (writes w10.pkl). Run from the repo root with SCRATCH = the folder of the cached study files.
import sys; S=(__import__("os").environ.get("SCRATCH", ".") + "/"); sys.path[:0]=[S,"scripts","."]
import numpy as np,pandas as pd; from multiprocessing import get_context; import w3,bd9; D=86400000; M5=300000
def mf(a):
    p,v=a
    try:
        g=w3.ld(p,False); t,o,h,l,c=g[:5]; r=[]
        for op,cl in zip(v.op,v.cl):
            i=int(np.searchsorted(t,op//M5*M5)); j=max(int(np.searchsorted(t,cl)),i+1); E=o[i]; r.append([(h[i:j].max()/E-1)*100,(cl-op)/60000])
        r=pd.DataFrame(r,columns=["mfe","mins"],index=v.index); return r
    except Exception as e: return None
if __name__=="__main__":
    X=pd.read_pickle(S+"w3.pkl"); X["cl"]=X.cl.astype("int64"); q=X[X.s.isin(["HT","WILLY"])]
    with get_context("fork").Pool(6) as P: F=P.map(mf,[(p,v) for p,v in q.groupby(q.pair.astype(str))])
    M=pd.concat([x for x in F if x is not None]); X=X.join(M)
    b=pd.read_csv("reports/HT_BREADTH_2026-12-10_data/bt_fills.csv"); X.to_pickle(S+"w10.pkl"); print("mfe cov",M.mfe.notna().sum(),len(q))
    e=pd.read_csv("reports/WILLY_VOLUME_FLOOR_2026-10-23_entries_priced.csv",low_memory=False); print(e.rule.value_counts().head(6).to_dict(),e.block.value_counts().to_dict(),e.route.value_counts(dropna=False).to_dict(),e.L_F0.value_counts().head(8).to_dict(),e.vol24_red.describe().to_dict())
    e=e[e.pct.notna()&e.red_close.notna()&(e.vol24_red>=5e6)]; e["op"]=e.red_close.astype("int64"); e=e.drop_duplicates(["pair","op"]).reset_index(drop=True); tr={}
    for p,t in zip(X.pair[X.s=="WILLY"].astype(str),X.op[X.s=="WILLY"]): tr.setdefault(p,[]).append(t)
    e["traded"]=[any(abs(t-x)<=6*3600000 for x in tr.get(p,[])) for p,t in zip(e.pair,e.op)]; e=e[~e.traded&(e.op<1794960000000)].sort_values("op")
    last={};k=[]
    for p,t in zip(e.pair,e.op): ok=t-last.get(p,0)>=D; k.append(ok); last[p]=t if ok else last[p]
    e=e[k].reset_index(drop=True); print("refused/untraded WILLY signals, one per coin-day",len(e))
    with get_context("fork").Pool(6) as P: F=P.map(w3.job,[(p,v,False) for p,v in e.groupby("pair")],chunksize=3)
    print("err",sum(isinstance(x,tuple) for x in F)); e=e.join(pd.concat([x for x in F if not isinstance(x,tuple)])); z=np.load(S+"btcall2.npy"); fb=bd9.feats(z[:,0].astype("int64"),*[z[:,i] for i in range(1,6)],e.op.values//M5*M5).add_prefix("btc_"); e=pd.concat([e,fb],axis=1); e.to_pickle(S+"w10e.pkl"); print("cov",e.gap1350px.notna().mean())
