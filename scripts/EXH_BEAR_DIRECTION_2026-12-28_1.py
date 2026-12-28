# Study record (DECISION_LOG 867 / 868): bearish share now and 15 … 240 min before, every signal. Reads the session's scratch data (SCRATCH); modules bd1 … bd14 are these files under their scratch names.
import os,sys,time,numpy as np,pandas as pd; from multiprocessing import Pool; S=os.environ["SCRATCH"]; M5=300000; CUT=1717286400000
OF=[0,-3,-6,-9,-12,-18,-24,-36,-48]
def one(a):
    p,T,era=a
    try:
        if era=="new":
            import frenzy_ta_build as TB; z=TB.load(p)
            if z is None: return None
            t,c,qv=z[0],z[4],z[6]; g0=t[0]
            if not np.all(np.diff(t)==M5): 
                g=np.arange(t[0],t[-1]+1,M5); j=((t-t[0])//M5).astype(int); C=np.full(len(g),np.nan); C[j]=c; C=pd.Series(C).ffill().values; Q=np.zeros(len(g)); Q[j]=qv; t,c,qv=g,C,Q
        else:
            import ox2; x=ox2.ld(p); t,c,qv=x[0],x[4],x[6]
        e=pd.Series(c).ewm(span=20,adjust=False).mean().values; s=np.r_[[np.nan]*3,(e[3:]/e[:-3]-1)*100]; q=pd.Series(qv).rolling(288).sum().values
        ok=(T>=t[0]+300*M5)&(T<=t[-1]); i=((T[ok]-t[0])//M5).astype(int); A=np.full((2,len(T)),np.nan,"float32"); A[0,ok]=q[i]; A[1,ok]=s[i]; return A
    except Exception as ex: return None
def br(T,era,P,ps):
    t0=time.time(); V=[v for v in P.imap_unordered(one,[(p,T,era) for p in ps],chunksize=4) if v is not None]; Q=np.stack([v[0] for v in V]); L=np.stack([v[1] for v in V]); bad=~(np.isfinite(Q)&np.isfinite(L)); Q[bad]=-1; n=(~bad).sum(0); ix=np.argpartition(-Q,50,axis=0)[:50]; o=(np.take_along_axis(L,ix,0)<-.02).mean(0)*100; o[n<50]=np.nan; print(era,"pairs",len(V),"times",len(T),"nan",np.isnan(o).mean().round(3),"sec",round(time.time()-t0),flush=True); return o
if __name__=="__main__":
    import frenzy_ta_build as TB, ox2
    e=pd.read_pickle(S+"/ee1b.pkl")["EXH"][["pair","te","y","ex"]].assign(set="K"); x=pd.read_pickle(S+"/ox3.pkl"); x=x[(x.gate=="EXH_BEAR80")&x.y.notna()&(x.te<CUT)]; x=x.rename(columns=dict(x="ex"))[["pair","te","y","ex","age","bear"]].assign(set="Z"); b=pd.read_csv("reports/EXH_BREADTH_2026-11-25_trades.csv"); b=b[b.bear>80].rename(columns=dict(entry_ms="te",net="y7"))[["pair","te","y7","bear","fund"]].assign(set="Z2")
    G=pd.concat([e,x,b],ignore_index=True); G["te"]=G.te.astype("int64"); G["bt"]=G.te//M5*M5-M5; new=(G.te>=CUT).values; pn=sorted({f[:-4] for d in TB.K5M_SRC if os.path.isdir(d) for f in os.listdir(d) if f.endswith("USDT.csv") and f.isascii()}); po=sorted({f[:-4] for d,_,_ in ox2.KS if os.path.isdir(d) for f in os.listdir(d) if f.endswith("USDT.csv") and f.isascii()}); print(len(pn),len(po)); R=np.full((len(G),len(OF)),np.nan)
    with Pool(6) as P:
        for era,m,ps in(("new",new,pn),("old",~new,po)):
            T=np.unique((G.bt.values[m][:,None]+np.array(OF)*M5).ravel()); o=br(T,era,P,ps); d=dict(zip(T,o)); R[m]=[[d[v+k*M5] for k in OF] for v in G.bt.values[m]]
    for k,v in zip(OF,R.T): G[f"b{-k*5}"]=v
    G.to_pickle(S+"/bd1.pkl"); print(G.groupby("set").size()); q=G[G.set!="K"]; print("rebuilt vs recorded |d|",(q.b0-q.bear).abs().describe().round(1).to_dict())
