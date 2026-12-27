# Study record. Its helper modules ran from a scratch folder ($SCRATCH) under short names (ox1, ox2, ox3, alloc = the EXH_AB_OOS_2026-12-24_* files, fsa = EXH_STRUCTURE_2026-12-24, exht not kept); the input pickles are not in the repo.
import sys,os,time,re,numpy as np,pandas as pd,io,warnings; warnings.filterwarnings("ignore")
S=(__import__("os").environ.get("SCRATCH", ".") + "/"); sys.path.insert(0,S); from ox1 import *
sys.path.insert(0,R); sys.path.insert(0,R+"scripts")
import study_frenzy_swing_short_walk as W, config
from services import exhaustion as X
TH=config.trading_config.thresholds; K=O+"k5m/"; M5=300000; H=3600000; D=86400000; P5=dict(X.exhaustion_params(TH))
RP=R+"reports/"; KS=[(RP+"LEADS_DEEP_2026-11-18_data/k5m/",0,1685232000000),(RP+"EXHAUSTION_EXPAND_data/k5m/",0,1698796800000),(RP+"SPOT_SHARE_DEEP_data/k5m/",0,1711929600000),(RP+"LEAD1_VWAP_SHORT_data/k5m/",0,1717200000000),(RP+"backtest_cache_2025/k5m_full/",0,1737000000000)]
def raw(p):
    z=[]
    for d,_,hi in KS:
        if os.path.exists(d+p+".csv"):
            y=pd.read_csv(d+p+".csv"); y=y[y.open_time<1737000000000]; z.append(y[["open_time","o","h","l","c","vol","qvol"]].values.astype(float))
    return np.concatenate(z) if z else np.zeros((0,7))
def ld(p):
    a=raw(p); a=a[(a[:,0]%M5==0)&(a[:,4]>0)]; _,i=np.unique(a[:,0],return_index=True); a=a[i]; g=np.arange(a[0,0],a[-1,0]+1,M5); j=((a[:,0]-g[0])//M5).astype(int); real=np.zeros(len(g),bool); real[j]=True
    B=np.full((len(g),7),np.nan); B[j]=a; c=pd.Series(B[:,4]).ffill().values; B[:,0]=g; B[:,4]=c
    for z in(1,2,3): B[:,z]=np.where(real,B[:,z],c)
    B[~real,5:]=0; return g.astype("int64"),*[B[:,i] for i in range(1,7)],real
def rs(c,n=14):
    d=np.diff(c); u=pd.Series(np.maximum(d,0)).ewm(alpha=1/n,adjust=False).mean().values; v=pd.Series(np.maximum(-d,0)).ewm(alpha=1/n,adjust=False).mean().values
    return np.r_[np.nan,100-100/(1+u/np.where(v>0,v,1e-300))]
def sig(p):
    try:
        x=ld(p)
        if len(x[0])<3000: return []
        W.load=lambda _p:x; eps=W.walk(p,SKIP); t,o,h,l,c,v,q,real=x; n0=int(-(t[0]//M5)%3); e=np.arange(n0+2,len(t),3); T=t[e]+M5; r=rs(c[e]); cr=np.r_[False,(r[:-1]>70.5)&(r[1:]<=70.5)|((r[:-1]>69.5)&(r[1:]<=70.5)&(r[:-1]>r[1:]))]; out=[]
        for ep in eps:
            sp=ep["spike_ts"]; on=sp-M5
            for i in np.flatnonzero(cr&(T>=sp)&(T<=sp+72*H)):
                j=e[i]; a=max(0,j-1498); s=[k for k in range(a,j+1) if real[k]]; rows=[[int(t[k]),o[k],h[k],l[k],c[k],v[k],0,q[k]] for k in s]
                f=X.features(rows,None,int(T[i]),on,False,TH)
                if not f["ok"] or not f["cross"] or f["vol24"]<P5["min_vol"] or f["vol_decay"]<P5["vol_decay_min"]: continue
                ru,ag=X.e2_features(rows,int(T[i])); g=np.searchsorted(t,T[i]-25*H); out.append(dict(pair=p,te=int(T[i]),sp=sp,close=f["close"],atrp=f["atr_pct"],vol24=f["vol24"],vd=f["vol_decay"],p1=q[j-11:j+1].sum(),p24=q[g:j-11].sum(),run=ru,age=ag,ret1=f["ret_1h"],rsi=f["rsi"],hrs=(T[i]-sp)/H))
        return out
    except Exception as z: return [dict(pair=p,err=repr(z))]
def br(a):
    p,T=a; x=ld(p); t=x[0]; T=T[(T>=t[0]+300*M5)&(T<=t[-1])]
    if not len(T): return p,None
    c=x[4]; e=pd.Series(c).ewm(span=20,adjust=False).mean().values; s=np.r_[[np.nan]*3,(e[3:]/e[:-3]-1)*100]; q=pd.Series(x[6]).rolling(288).sum().values; i=((T-t[0])//M5).astype(int); return p,(T,q[i],s[i],c[i])
SKIP=W.blacklist()
if __name__=="__main__":
    t0=time.time(); P=sorted({f[:-4] for d,_,_ in KS for f in os.listdir(d) if f.endswith('USDT.csv') and f.isascii()}); P=[p for p in P if len(raw(p))>3000]; print('pairs',len(P),flush=True); NB=[p for p in P if p not in("BTCUSDT","ETHUSDT")]
    with ProcessPoolExecutor(8) as ex: r=[z for y in ex.map(sig,NB,chunksize=2) for z in y]
    G=pd.DataFrame(r); 
    if "err" in G: print(G[G.err.notna()][["pair","err"]].head(),G.err.notna().sum()); G=G[G.err.isna()].drop(columns="err")
    G=G.sort_values("sp").drop_duplicates(["pair","te"],keep="last").sort_values("te").reset_index(drop=True); print("candidates before spot",len(G),"sec",round(time.time()-t0))
    b0=G.te.values.astype("int64")//M5*M5-M5; T=np.unique(b0)
    with ProcessPoolExecutor(8) as ex: z=list(ex.map(br,[(p,T) for p in P],chunksize=4))
    ix={a:i for i,a in enumerate(T)}; rows=[[] for _ in T]
    for p,u in z:
        if u:
            for a,qq,s,_ in zip(*u):
                if qq==qq and s==s: rows[ix[a]].append((qq,s))
    bear=[]
    for u in rows: u=sorted(u,reverse=True)[:50]; bear.append(np.mean([s< -.02 for _,s in u])*100 if len(u)==50 else np.nan)
    G["bear"]=[bear[ix[a]] for a in b0]
    t,o,h,l,c,v,q,real=ld("BTCUSDT"); n=int(-(t[0]//M5)%288); m=(len(t)-n)//288; dh=h[n:n+m*288].reshape(m,288).max(1); dc=c[n:n+m*288].reshape(m,288)[:,-1]; d0=t[n]//D
    hh=pd.Series(dh).rolling(30).max().values; dd=(dc/hh-1)*100; G["dd30"]=[dd[a//D-1-d0] if a//D-1-d0>=29 else np.nan for a in G.te]; r5=rs(c); G["brsi"]=[r5[(a-t[0])//M5-1] for a in G.te]
    pd.Series(dd,index=pd.to_datetime((d0+np.arange(m))*D,unit="ms")).to_pickle(S+"ox_dd.pkl"); G.to_pickle(S+"ox2.pkl"); print("saved; per half",G.groupby(pd.to_datetime(G.te,unit="ms").dt.to_period("Q")).size().to_dict(),"sec",round(time.time()-t0))
