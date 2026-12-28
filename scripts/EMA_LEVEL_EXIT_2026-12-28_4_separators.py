# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
import sys,os,importlib,itertools,numpy as np,pandas as pd; from multiprocessing import Pool; S=os.environ["SCRATCH"]; C=importlib.import_module("STATE_EXIT_2026-11-21_common"); from ee1 import rs,ema,D,MIN
def ft(r):
    p,te,sg,E,x=r; a=C.k1m(p,te//MIN*MIN-3*D,x)     # only candles closed before the sale minute x
    if a is None or len(a["t"])<1500: return {}
    t,c,h,l,q,b=(a[k] for k in("t","c","h","l","qv","tbq")); T0=te//MIN*MIN; i=int(np.searchsorted(t,T0)); E=E or a["o"][i]; px=c[-1]; fv=sg*((h if sg>0 else l)[i:]/E-1)*100; k=int(np.argmax(fv)); now=sg*(px/E-1)*100; o=dict(now=now,best=fv[k],given=(fv[k]-now)/fv[k],age=(x-te)/6e4,since_best=len(fv)-1-k)
    f=rs(a,5); m15,h1=rs(a,15),rs(a,60); o.update(d5e20=sg*(px/ema(f["c"],20)[-1]-1)*100,d5e50=sg*(px/ema(f["c"],50)[-1]-1)*100,d15e20=sg*(px/ema(m15["c"],20)[-1]-1)*100,d1he20=sg*(px/ema(h1["c"],20)[-1]-1)*100)
    d=np.diff(f["c"]); u,v=(pd.Series(z).ewm(alpha=1/14,adjust=False).mean().values[-1] for z in(np.maximum(sg*d,0),np.maximum(-sg*d,0))); o["rsi5"]=100*u/max(u+v,1e-12); tr=np.maximum(f["h"][1:]-f["l"][1:],np.maximum(abs(f["h"][1:]-f["c"][:-1]),abs(f["l"][1:]-f["c"][:-1]))); o["atr5"]=tr[-14:].mean()/px*100
    for n in(5,15,60): o[f"take{n}"]=(b[-n:].sum()/max(q[-n:].sum(),1))*(1 if sg>0 else -1)
    o["volx"]=q[-15:].sum()/15/max(q[-135:-15].sum()/120,1); o["r15"]=sg*(px/c[-16]-1)*100; o["r60"]=sg*(px/c[-61]-1)*100; o["rng24"]=(h[-1440:].max()/l[-1440:].min()-1)*100
    z=C.k1m("BTCUSDT",min(T0,x-61*MIN),x); 
    if z is not None and len(z["t"])>55: w=int(np.searchsorted(z["t"],T0)); o["btc_since"]=sg*(z["c"][-1]/z["o"][min(w,len(z["o"])-1)]-1)*100; o["btc60"]=sg*(z["c"][-1]/z["c"][-min(61,len(z["c"]))]-1)*100
    return o
if __name__=="__main__":
    o=pd.read_pickle(S+"/ee1b.pkl"); rng=np.random.default_rng(3); LE=pd.read_csv("exports_archive/scalpars_orders_live_2026-12-28_13-58-47.csv",low_memory=False)
    for s,c in(("EXH","5mE20|BEST3"),("HT","1mE20|BEST3")):
        z=o[s]; z=z[z[c+"|x"]>0].copy(); r=o[s+"R"]; r=r[r[c+"|x"]>0].copy()
        with Pool(6) as P: F=pd.DataFrame(P.map(ft,[(p,int(t),g,None,int(x)) for p,t,g,x in zip(z.pair,z.te,z.sg,z[c+"|x"])],chunksize=10)); R=pd.DataFrame(P.map(ft,[(p,int(t),g,None,int(x)) for p,t,g,x in zip(r.pair,r.te,r.sg,r[c+"|x"])]))
        d=z[c].values; V=list(F.columns); per=(z.te.values>=(1738540800000 if s=="EXH" else 1767225600000)); A=per if s=="EXH" else ~per; day=pd.factorize(z.te//D)[0]
        print(f"\n### {s} at first cross-back after +3 %: n {len(z)}; went to target {np.mean(z.y>4):.0%}, stop {np.mean(z.y<-2):.0%}; selling there vs waiting {d.mean():+.2f} per trade; coverage",F.notna().mean().min().round(2),F.notna().mean().idxmin())
        X=F.values; Ms=[];nm=[]; Q=np.nanquantile(X[A],[1/3,.5,2/3],axis=0)
        for j,v in enumerate(V):
            Ms+= [X[:,j]<=Q[0,j],(X[:,j]>Q[0,j])&(X[:,j]<=Q[2,j]),X[:,j]>Q[2,j]]; nm+=[f"{v} low (<= {Q[0,j]:.2f})",f"{v} mid",f"{v} high (> {Q[2,j]:.2f})"]
        for i,j in itertools.combinations(range(len(V)),2):
            for a in(0,1):
                for b in(0,1): Ms.append(((X[:,i]>Q[1,i])==a)&((X[:,j]>Q[1,j])==b)&~np.isnan(X[:,i])&~np.isnan(X[:,j])); nm.append(f"{V[i]} {'<>'[a]} {Q[1,i]:.2f} & {V[j]} {'<>'[b]} {Q[1,j]:.2f}")
        M=np.array(Ms).astype(float); 
        def ts(sel):
            m=M*sel; CC=np.zeros((day.max()+1,len(M))); np.add.at(CC,day,(m*d).T); se=np.sqrt((CC**2).sum(0)); return m.sum(1),(m@d)/np.maximum(m.sum(1),1),CC,np.where(se>0,se,np.inf)
        n1,m1,C1,s1=ts(A); n2,m2,_,s2=ts(~A); t1=C1.sum(0)/s1; ok=(n1>=(30 if s=="EXH" else 8)); mx=np.concatenate([((rng.choice([-1.,1.],(250,len(C1)))@C1)/s1)[:,ok].max(1) for _ in range(8)])
        nA,mA,CA,sA=ts(np.ones(len(d))); tA=CA.sum(0)/sA; mxA=np.concatenate([((rng.choice([-1.,1.],(250,len(CA)))@CA)/sA)[:,ok].max(1) for _ in range(8)])
        both=(m1>0)&(m2>0)&ok&(n2>=(20 if s=="EXH" else 5)); print("tests",ok.sum(),"| selling better in the choice period",int(((m1>0)&ok).sum()),"| in both",int(both.sum()),"| expected best-of-luck t",np.quantile(mxA,.5).round(2),"5% line",np.quantile(mxA,.95).round(2))
        RX=R.reindex(columns=V).values
        for i in sorted(np.nonzero(ok)[0],key=lambda i:-tA[i])[:8]: print(f"  {nm[i]:58} choose {n1[i]:.0f} {m1[i]:+.2f} | confirm {n2[i]:.0f} {m2[i]:+.2f} | all {nA[i]:.0f} stop {np.mean(z.y.values[M[i]>0]<-2):.0%} t {tA[i]:+.1f} luck p {(mxA>=tA[i]).mean():.2f}")
        pd.to_pickle((F,z,R,r),f"{S}/ee3_{s}.pkl"); print("  real",len(r),"selling",r[c].mean().round(2)); q=r.te.values>1798400000000; print("  prompting trade at its signal:",R[q].round(2).to_dict("records"),r[c][q].round(2).tolist())
