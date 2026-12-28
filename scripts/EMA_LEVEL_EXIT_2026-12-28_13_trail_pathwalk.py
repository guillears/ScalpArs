# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
from ee6 import *
FR=(.5,.67,.83); GV=(1,1.5,2,3,"half"); HS=(1,2,3,4,6)
TC=[f"T{a}|{g}" for a in FR for g in GV]; SC=[f"S{h}|{r}|{k}" for h in HS for r in("any",3) for k in("B4","BOX","TR1")]; CS=TC+SC
def f1(r):
    p,te,sg,E,y,ex,tp=r; T0=te//MIN*MIN; a=C.k1m(p,T0,ex+2*MIN)
    if a is None or not len(a["t"]): return {}
    t,o,h,l=(a[k] for k in "tohl"); E=E or o[0]; n=min(int(np.searchsorted(t,ex)),len(t)-1); fav=sg*((h if sg>0 else l)/E-1)*100; adv=sg*((l if sg>0 else h)/E-1)*100; op=sg*(o/E-1)*100; bs=np.maximum.accumulate(fav); pb=np.r_[-99,bs[:-1]]; idx=np.arange(len(t)); last=np.maximum.accumulate(np.where(fav>pb,idx,0)); ft,fr=C.funding(p)
    if sg<0 and (not len(ft) or ft[0]>te):
        z=[np.load(g) for g in {O+f"{p}-{pd.Timestamp(int(v),unit='ms').strftime('%Y-%m')}.npy" for v in(te,te+D)} if os.path.exists(g)]; z=[v for v in z if len(v)]
        if z: z=np.concatenate(z); ft,fr=z[:,0].astype("int64"),z[:,1]
    F=lambda i:0. if sg>0 or not len(ft) else sum(fr[(ft>te)&(ft<=t[i])])*100
    mk=lambda g,i:g-.1*(1+sg*g/100)-.1+F(i); q=dict(best=bs[:n+1].max())
    for c in CS: q[c]=0.; q[c+"|x"]=0; q[c+"|k"]=0.
    def put(c,g,i,kind=False):
        if kind: q[c+"|k"]=mk(g,i)-y
        else: q[c]=mk(g,i)-y; q[c+"|x"]=int(t[i])
    # n = the bar where today's exit happens: only earlier bars can sell
    for fr_ in FR:
        arm=fr_*tp
        for g in GV:
            c=f"T{fr_}|{g}"; ln=(lambda b:b/2 if g=="half" else b-g)
            Lw,Lk=ln(bs),ln(pb); w=np.nonzero((bs[:n]>=arm)&(adv[:n]<=Lw[:n]))[0]; k=np.nonzero((pb[:n]>=arm)&(adv[:n]<=Lk[:n]))[0]
            if len(w): i=w[0]; put(c,min(Lw[i],max(op[i],Lk[i]) if pb[i]>=arm and op[i]<Lk[i] and False else Lw[i]) if not(pb[i]>=arm and op[i]<Lk[i]) else op[i],i)
            if len(k): i=k[0]; put(c,min(Lk[i],op[i]),i,True)
    for hh in HS:
        w=hh*60; hi=pd.Series(fav).rolling(w).max().values; lo=pd.Series(adv).rolling(w).min().values; rg=((pd.Series(h).rolling(w).max()/pd.Series(l).rolling(w).min()-1)*100).values
        for r_ in("any",3):
            k=(bs>=.67*tp)&(idx-last>=w)&(idx<n-1); k=k if r_=="any" else k&(rg<=3); z=np.nonzero(k)[0]; K=f"S{hh}|{r_}"
            if not len(z): continue
            i=z[0]+1; now=op[i]; q[K+"|now"]=now; box=lo[z[0]]
            if now<.67*tp: put(K+"|B4",now,i); put(K+"|B4",now,i,True)
            u=np.nonzero(adv[i:n]<=box)[0]
            if len(u): m=i+u[0]; put(K+"|BOX",min(box,op[m]),m); put(K+"|BOX",min(box,op[m]),m,True)
            b2=np.maximum.accumulate(np.r_[now,fav[i:n]])
            for kd,L in((False,b2[1:]-1),(True,b2[:-1]-1)):
                u=np.nonzero(adv[i:n]<=L)[0]
                if len(u): m=i+u[0]; Lo=b2[u[0]]-1; put(K+"|TR1",op[m] if op[m]<Lo else L[u[0]],m,kd)
    return q
def run(P,z,ep=None): 
    z=z.reset_index(drop=True); R=pd.DataFrame(P.map(f1,[(p,int(te),int(g),None if ep is None else ep.get((p,int(te)//1000*1000)),y,int(x),tp) for p,te,g,y,x,tp in zip(z.pair,z.te,z.sg,z.y,z.ex,z.tp)],chunksize=20)); z=pd.concat([z[[c for c in("pair","te","sg","y","ex","tp","src","gate") if c in z]],R],axis=1); b=z.best.isna(); print("  dropped",int(b.sum()),"of",len(z)); return z[~b].reset_index(drop=True)
if __name__=="__main__":
    o=pd.read_pickle(S+"/tr_ee9.pkl"); X=pd.concat([pd.read_csv(f,low_memory=False,usecols=lambda c:c in("opened_at","pair","entry_price")) for f in glob.glob("exports_archive/*_2026-1[12]*.csv")]).dropna(); X["te"]=pd.to_datetime(X.opened_at,format="ISO8601").values.astype("datetime64[s]").astype("int64")*1000; ep={(p,t):e for p,t,e in zip(X.pair,X.te,X.entry_price)}
    x=pd.read_pickle(S+"/ox3.pkl"); u=x[(x.gate!="")&x.y.notna()].copy(); u["ex"]=u.x; u["sg"]=-1; u["tp"]=6.; ek=set(zip(o["EXH"][0].pair,o["EXH"][0].te.astype("int64"))); u=u[[(p,int(t)) not in ek for p,t in zip(u.pair,u.te)]]; h=pd.read_pickle(S+"/tr_ee10.pkl"); hh=pd.concat([h["R"],h["F"]])[["pair","te","y","ex"]].copy(); hh["sg"]=1; hh["tp"]=6.; res={}
    with Pool(6) as P:
        for s in("HT","EXH","DIST"): res[s]=run(P,o[s][0]); res[s+"R"]=run(P,o[s][1],ep)
        res["EXHN"]=run(P,u); res["HTN"]=run(P,hh)
    pd.to_pickle(res,S+"/tr1.pkl")
