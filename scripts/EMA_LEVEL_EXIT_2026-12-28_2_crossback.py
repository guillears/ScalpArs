# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
# builds, per trade, today's result and the result under each of 36 line x gate exits
import sys,os,importlib,glob,numpy as np,pandas as pd; from multiprocessing import Pool; S=os.environ["SCRATCH"]; C=importlib.import_module("STATE_EXIT_2026-11-21_common"); MIN,D=60000,86400000
O="reports/EXH_OOS_2026-12-24_data/"; LN="1mE20 5mE9 5mE20 5mE50 15mE20 1hE20 5mX9_20 5mLv1h 5mLv4h".split(); GT="LOSING BEST3 BEST4 HALF".split(); SLIP=.10
def ema(x,n): return pd.Series(x).ewm(span=n,adjust=False).mean().values
def rs(a,m):
    k=a["t"]//(m*MIN); i=np.nonzero(np.r_[True,k[1:]!=k[:-1]])[0]; e=np.r_[i[1:],len(k)]; return dict(t=k[i]*m*MIN,o=a["o"][i],h=np.maximum.reduceat(a["h"],i),l=np.minimum.reduceat(a["l"],i),c=a["c"][e-1])
def lines(a,sg,p,te):
    f=rs(a,5); fn=O+"k5m/"+p+".npy"
    if a["t"][0]>te-2.9*D and os.path.exists(fn):
        q=np.load(fn,mmap_mode="r"); q=np.array(q[(q[:,0]>=te-5*D)&(q[:,0]<f["t"][0])]); 
        if len(q): f={k:np.r_[q[:,j],f[k]] for k,j in(("t",0),("o",1),("h",2),("l",3),("c",4))}; f["t"]=f["t"].astype("int64")
    out={}; w=a["t"]; out["1mE20"]=(w+MIN,a["c"],sg*(a["c"]-ema(a["c"],20))<0,w[0]+100*MIN)
    t5=f["t"]+5*MIN; E={n:ema(f["c"],n) for n in(9,20,50)}; w0=f["t"][0]
    for n in(9,20,50): out[f"5mE{n}"]=(t5,f["c"],sg*(f["c"]-E[n])<0,w0+n*3*5*MIN)
    out["5mX9_20"]=(t5,f["c"],sg*(E[9]-E[20])<0,w0+300*MIN)
    for n,nm in((12,"5mLv1h"),(48,"5mLv4h")): x=(pd.Series(f["l"]).rolling(n).min() if sg>0 else pd.Series(f["h"]).rolling(n).max()).shift(1).values; out[nm]=(t5,f["c"],sg*(f["c"]-x)<0,w0+n*5*MIN)
    for m,nm in((15,"15mE20"),(60,"1hE20")): r=rs(dict(f,t=f["t"]),m); out[nm]=(r["t"]+m*MIN,r["c"],sg*(r["c"]-ema(r["c"],20))<0,w0+(45 if m==60 else 50)*m*MIN)
    return out
def one(r):
    p,te,sg,E,y,x,tp,sl=r; T0=te//MIN*MIN; a=C.k1m(p,T0-4*D,T0+D+5*MIN)
    if a is None: return None
    q=int(np.searchsorted(a["t"],T0)); 
    if q>=len(a["t"]) or a["t"][q]-T0>5*MIN: return None
    E=E or a["o"][q]; t,o,h,l,c=(a[k] for k in "tohlc"); n=int(np.searchsorted(t,T0+D)); fav=sg*((h if sg>0 else l)/E-1)*100; adv=sg*((l if sg>0 else h)/E-1)*100
    if tp is not None:      # own walk (HT): stop first
        s0=q+(1 if te%MIN else 0); zs=np.nonzero(adv[s0:n]<=-sl)[0]; zt=np.nonzero(fav[s0:n]>=tp*1.0005)[0]; a1=zs[0] if len(zs) else 10**9; b1=zt[0] if len(zt) else 10**9
        if a1<=b1 and a1<10**9: ex=s0+a1; yy=-sl-.1
        elif b1<10**9: ex=s0+b1; yy=tp-.07
        else: ex=n-1; yy=sg*(c[ex]/E-1)*100-.2
        why="S" if yy<-sl else ("T" if b1<10**9 and ex==s0+b1 else "H")
    else: ex=min(int(np.searchsorted(t,x-MIN if x%MIN==0 else x//MIN*MIN)),n-1); yy=y; why="S" if y<-2 else "T" if y>4 else "H"
    bs=np.maximum.accumulate(np.r_[0.,fav[q:ex]]); L=lines(a,sg,p,te); ft,fr=C.funding(p); fo=O+"fund/"; 
    if not len(ft) or ft[0]>te:
        z=[np.load(g) for g in {fo+f"{p}-{pd.Timestamp(int(v),unit='ms').strftime('%Y-%m')}.npy" for v in(te,te+D)} if os.path.exists(g)]; z=[v for v in z if len(v)]
        if z: z=np.concatenate(z); ft,fr=z[:,0].astype("int64"),z[:,1]
    o_={}
    for ln,(ct,cc,bad,ok) in L.items():
        inn=(ct>T0+MIN)&~bad; fg=ct[inn][0] if inn.any() else 1<<62; bad=bad&(ct>fg)
        if ok>te+MIN: 
            for g in GT: o_[ln,g]=(np.nan,0)
            continue
        m=(ct>T0+MIN)&(ct<=t[ex])&bad; j=np.minimum(np.searchsorted(t,ct[m]),len(t)-1); pn=sg*(cc[m]/E-1)*100; b=bs[np.minimum(j-q,len(bs)-1)] if len(j) else np.zeros(0)
        for g,k in dict(LOSING=pn<0,BEST3=b>=3,BEST4=b>=4,HALF=(b>=3)&(pn<=b/2)).items():
            z=np.nonzero(k&(j<=ex))[0]
            if not len(z): o_[ln,g]=(0.,0); continue
            i=j[z[0]]; px=o[i]*(1-sg*SLIP/100); gr=sg*(px/E-1)*100-.1; fu=0.
            if len(ft): v=(ft>te)&(ft<=t[ex]); v2=v&(ft<=t[i]); f1=lambda w:sum(-sg*r_*100 for r_ in fr[w]); fu=0. if tp is not None else f1(v2)
            o_[ln,g]=(gr+fu-yy-((0 if tp is not None else 0)),int(t[i]))
    return dict(pair=p,te=te,sg=sg,y=yy,ex=int(t[ex]),why=why,best=float(fav[q:ex+1].max()),**{f"{a_}|{b_}":v[0] for (a_,b_),v in o_.items()},**{f"{a_}|{b_}|x":v[1] for (a_,b_),v in o_.items()})
def run(rows):
    with Pool(6) as P: r=[z for z in P.map(one,rows,chunksize=20) if z]
    return pd.DataFrame(r)
if __name__=="__main__":
    A=pd.read_pickle(S+"/wb.pkl"); out={}
    g=A[A.s=="HT"]; out["HT"]=run([(p,int(t),1,None,y,int(x),6.,4.) for p,t,y,x in zip(g.pair,g.op,g.y,g.cl)]); z=out["HT"].merge(g[["pair","op","y"]].rename(columns=dict(op="te",y="y0")),on=["pair","te"]); print("HT",len(g),len(z),"same outcome",((z.y>0)==(z.y0>0)).mean(),"max gap",(z.y-z.y0).abs().max())
    g=A[A.s=="EXH"]; g=g.assign(cl=g.cl.astype("int64")); out["EXH"]=run([(p,int(t),-1,None,y,int(x),None,None) for p,t,y,x in zip(g.pair,g.op,g.y,g.cl)]); print("EXH",len(g),len(out["EXH"]))
    r=pd.read_pickle(S+"/hw_f.pkl")["r"]; r=r[~((r.b_adx<=20)&(r.c_rng24<=40))]; rows=[(p,int(t),1,float(e),0,0,6.,4.) for p,t,e in zip(r.pair,r.te,r.entry_price)]+[("BANKUSDT",1798452310000,1,.0163488,0,0,6.,4.)]
    out["HTR"]=run(rows); out["HTR"]["src"]=out["HTR"].te.map({**dict(zip(r.te,r.src)),1798452310000:"LIVE"})
    V=pd.read_pickle(S+"/tp3.pkl")["V"]; V=V[~V.pair.isna()]; cs=["opened_at","pair","direction","entry_price"]; X=pd.concat([z[cs] for z in (pd.read_csv(f,low_memory=False,usecols=lambda c:c in cs) for f in glob.glob("exports_archive/*paper_2026-1[12]*.csv")) if len(z.columns)==4]); X=X[X.direction=="SHORT"]; X["te"]=pd.to_datetime(X.opened_at,format="ISO8601").values.astype("datetime64[s]").astype("int64")*1000; ep={(p,t):e for p,t,e in zip(X.pair,X.te,X.entry_price)}
    sq=[(p,str(pd.Timestamp(int(t),unit="ms"))[:10]) in {("RAREUSDT","2026-11-20"),("EULUSDT","2026-11-30")} for p,t in zip(V.pair,V.te)]; print("sq",sum(sq),"no entry price",sum((p,int(t)) not in ep for p,t in zip(V.pair,V.te)))
    rows=[(p,int(t),-1,ep.get((p,int(t))),y,int(x),None,None) for p,t,y,x in zip(V.pair,V.te,V.y,V.x)]; out["EXHR"]=run(rows); out["EXHR"]["src"]="B28"
    L=pd.read_csv("exports_archive/scalpars_orders_live_2026-12-28_13-58-47.csv",low_memory=False); L=L[(L.status=="CLOSED")&(L.entry_strategy=="EXHAUSTION_SHORT")&~(L.entry_exh_high_age_h>.75)]; ms=lambda v:pd.to_datetime(v,format="ISO8601").values.astype("datetime64[ms]").astype("int64")
    q=run([(p,int(t),-1,float(e),y,int(x),None,None) for p,t,e,y,x in zip(L.pair,ms(L.opened_at),L.entry_price,L.pnl_percentage,ms(L.closed_at))]); q["src"]="LIVE"; out["EXHR"]=pd.concat([out["EXHR"],q],ignore_index=True)
    for k,v in out.items(): print(k,len(v),v.y.mean().round(2),v.why.value_counts().to_dict(),"cells missing",{l:round(v[f"{l}|LOSING"].isna().mean(),2) for l in LN})
    pd.to_pickle(out,S+"/ee1b.pkl")
