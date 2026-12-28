# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import io,contextlib,sys
src=open(sys.argv[1]+"/or1.py").read(); 
from su3 import *
pre,body=src.split("for s_,X in(",1); exec(pre.replace("from su3 import *; ",""))
def build(s_,X):
    X=X.rename(columns={"te":"op"}).copy(); X["op"]=X.op.astype("int64"); X=X[X.op>=Q0].reset_index(drop=True); X["pair"]=X.pair.astype(str)
    return X.merge(o5[o5.s==s_][["pair","op","rng1m60","rng1m24","hr1","maxup6h","pull60","Q24","mcap","turn","turn1h","share1h"]].drop_duplicates(["pair","op"]),on=["pair","op"],how="left")
V=dict(DIST=["gap15","rng1m24","gap1h","dist_vwap_pct","atr1h_pct","mcap","hrs_since_spike","rsi4h","adx15","rsi1h","maxup6h","F72","F24","ret24h_pct","list_age_d","dist_base_pct","atr15_pct","run_pct","turn","ret4h_pct","btc_ret4h","eth_1d_rsi"],EXH=["hrs","ls_glob","tacc","btc_r4","rng1m24","glob","ret4","taker_1h","bear","maxup6h","f_last","oi1h","volx","pre7","btc_off24hi"])
z14=N["nath"].astype(float).rolling(336,min_periods=1).max()>0; ra=mk().astype(bool)
for s_,X0_ in(("DIST",D_),("EXH",E_)):
    X=build(s_,X0_); y=X.y.values; op=X.op.values; m3=on(z,op); oc=m3&(op>=ms("2025-10-05"))&(op<ms("2025-10-10")); wk=((op>=W0)&(op<W1)); out=~wk&~oc; o1=op<B0
    vs=V[s_]; R=X[vs].rank(pct=True).fillna(.5).values; c0=np.median(R[oc],0); d=np.sqrt(((R-c0)**2).mean(1)); idx=np.nonzero(out)[0]; idx=idx[np.argsort(d[idx])]
    print(f"\n### {s_} all other dates {g(y[out])}; look-alikes:",{n:(g(y[idx[:n]]),round(y[idx[:n]][o1[idx[:n]]].mean(),2),round(y[idx[:n]][~o1[idx[:n]]].mean(),2)) for n in(25,50,100,200)},"| corr dist-y",np.round(np.corrcoef(d[out],y[out])[0,1],3))
    dO=d[oc].mean(); print("  own distance of Oct trades",dO.round(3),"closest 50 mean",d[idx[:50]].mean().round(3))
    Rk=X[vs].rank(pct=True); best=[]
    for rn,zz in(("new high 14d",z14),("rally",ra)):
        r=on(zz,op)&out; print(f"  {rn} without the week {g(y[r])}")
        rows=[]; ks=[]
        for c in vs:
            v=Rk[c].values; s=1 if np.nanmedian(v[oc])>=.5 else -1; q=.6 if s>0 else .4; k=(v>=q) if s>0 else (v<=q); a_,b_=r&k,r&~k&~np.isnan(v); 
            if a_.sum()<15: continue
            ks.append((c,k)); rows.append((c,"hi" if s>0 else "lo",g(y[a_]),round(y[a_&o1].mean(),2),round(y[a_&~o1].mean(),2),g(y[b_])))
        T_=pd.DataFrame(rows,columns=["var","side","in rally: like Oct","23-25","25-26","in rally: not"]); print(T_.to_string())
        yr=y[r]; f=lambda Y:min((Y[k[r]].mean()-Y[~k[r]].mean())/np.sqrt(Y.var()*(1/k[r].sum()+1/(~k[r]).sum())) for _,k in ks); ob=f(yr); print("   strongest t",round(ob,2),"luck",np.mean([f(rg.permutation(yr))<=ob for _ in range(1500)]).round(3))
    if s_=="DIST":
        for lab,k in(("coin listed <= 6 months",X.list_age_d<=183),("pumped >= 50% (run)",X.run_pct>=50),("both",(X.list_age_d<=183)&(X.run_pct>=50))):
            k=k.values; print("  ",lab,"Oct 1-8",g(y[k&wk]),"| other coins that week",g(y[~k&wk]),"| new-high 14d ex week",g(y[k&on(z14,op)&out]),"| all other dates",g(y[k&out]))
