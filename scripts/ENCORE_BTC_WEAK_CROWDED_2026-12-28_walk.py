import sys,os,importlib,multiprocessing as mp,numpy as np,pandas as pd
R=os.getcwd(); S=os.environ["SCRATCH"]   # folder with the study inputs, not kept
sys.argv=["x",S+"/none",S+"/none"]; sys.path[:0]=[R+"/scripts",R]; ST=importlib.import_module("ENCORE_STOP_2026-12-27"); C=ST.C; MIN,DAY=ST.MIN,ST.DAY; H=3600000
b=np.array(pd.read_pickle(S+"/room_btc.pkl"),float); b=b[np.unique(b[:,0],return_index=True)[1]]; BT=b[:,0].astype("int64"); BC=b[:,4]; EM={n:pd.Series(BC).ewm(span=n,adjust=False).mean().values for n in(10,13,20,25,30,50)}
def job(a):
    nm,p,te,et=a
    try:
        x=C.k1m(p,te-2*DAY,te+10*DAY); x=C.grid(x,max(te-2*DAY,int(x["t"][0])),min(te+10*DAY,int(x["t"][-1])+MIN)); G=dict(t=x["t"],o=x["o"],h=x["h"],l=x["l"],c=x["c"],qv=x["qv"],tb=x["tbq"]); ft,fr=C.funding(p); t=G["t"]; q=int(np.searchsorted(t,et))
        r=dict(nm=nm,pair=p,te=te,ent_t=et); w=ST.walk(G,q,ft,fr,[]); r.update({k:w[k] for k in("TODAY","1h<EMA20","1h<EMA20_h","best")})
        e=int(np.searchsorted(t,et//H*H)); cv,cb=np.r_[0,np.cumsum(G["qv"])],np.r_[0,np.cumsum(G["tb"])]
        for k in(1,2,3,4,6,8,12,24): i=max(e-60*k,0); r[f"buy{k}"]=(cb[e]-cb[i])/max(cv[e]-cv[i],1e-9)*100
        j=int(np.searchsorted(BT,et//H*H))-1
        for n,z in EM.items(): r[f"bv{n}"]=(BC[j]/z[j]-1)*100
        for k in(1,4,24): r[f"b_after{k}"]=(BC[min(j+k,len(BC)-1)]/BC[j]-1)*100
        r["b_before4"]=(BC[j]/BC[j-4]-1)*100
        for k in(1,4,8): i=min(q+60*k,len(t)-1); r[f"c_after{k}"]=(G["c"][i]/G["o"][q]-1)*100
        u=next((z for z in range(j+1,j+26) if z<len(BC) and BC[z]>EM[20][z]),None); r["wait"]=np.nan; r["wait_h"]=np.nan
        if u is not None and BT[u]+H-et<=24*H:
            q2=int(np.searchsorted(t,BT[u]+H)); r["wait_h"]=(BT[u]+H-et)/H; r["wait_px"]=(G["o"][q2]/G["o"][q]-1)*100
            if r["wait_px"]>=-4: r["wait"]=ST.walk(G,q2,ft,fr,[])["1h<EMA20"]
        return r
    except Exception as x: return dict(nm=nm,pair=p,te=te,ent_t=et,err=repr(x)[:80])
if __name__=="__main__":
    d=pd.read_pickle(R+"/reports/ENCORE_FADE_ARM_2026-12-21_data/walk.pkl");
    with mp.Pool(5) as P: o=pd.DataFrame(P.map(job,[(r.nm,r.pair,int(r.te),int(r.ent_t)) for r in d.itertuples()],chunksize=6))
    o=o.merge(d[["nm","pair","te","ent_t","taker24h","vol24_7d","FADE"]],on=["nm","pair","te","ent_t"],how="left"); o.to_pickle(S+"/bw.pkl"); print(o.shape,"err",o.get("err",pd.Series(dtype=str)).value_counts().head(4).to_dict())
    e=pd.read_pickle(S+"/es3.pkl")[["pair","ent_t","1h EMA20"]]; m=e.merge(o.drop_duplicates(["pair","ent_t"]),on=["pair","ent_t"]); print("parity 151:",len(m),"max|d|",(m["1h EMA20"]-m["1h<EMA20"]).abs().max(),"n diff>.01",((m["1h EMA20"]-m["1h<EMA20"]).abs()>.01).sum())
    q=pd.read_pickle(S+"/lvl2d_q.pkl")[["pair","ent_t","b_ve20","c_buy4"]].merge(o.drop_duplicates(["pair","ent_t"]),on=["pair","ent_t"]); print("buy4 diff",(q.c_buy4-q.buy4).abs().max(),"bve diff",(q.b_ve20-q.bv20).abs().max())
    n=o[~o.set_index(["pair","ent_t"]).index.isin(e.set_index(["pair","ent_t"]).index)]; print("others",len(n),n.nm.value_counts().to_dict(),"FADE",n.FADE.astype(str).value_counts().head(3).to_dict())
