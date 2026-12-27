# Study record. Its helper modules ran from a scratch folder ($SCRATCH) under short names (ox1, ox2, ox3, alloc = the EXH_AB_OOS_2026-12-24_* files, fsa = EXH_STRUCTURE_2026-12-24, exht not kept); the input pickles are not in the repo.
import pandas as pd,numpy as np,itertools,warnings; warnings.filterwarnings("ignore")
S=(__import__("os").environ.get("SCRATCH", ".") + "/"); R=(__import__("os").getcwd() + "/"); D=86400000; X=.609375
d=pd.read_pickle(S+"struct.pkl"); DK={}
for p,v in d["d"].items():
    a=np.array(sorted({r[0]:r for r in v}.values()),float) if v else np.zeros((0,6)); DK[p]=a
def feat(p,te):
    o={}; k=DK[p]; k=k[k[:,0]+D<=te-D]; q=np.array(d["q"].get((p,te)) or np.zeros((0,6)),float)
    if len(q)<200: return o
    px=q[-1,4]; w=q[-96:]; i=len(q)-96+int(np.argmax(w[:,2])); top=q[i,2]; lo=q[max(0,i-96):i+1,3].min(); rise=top/lo-1
    o.update(back=(top-px)/(top-lo)*100,pump=rise*100,hr_top=(len(q)-1-i)/4,press=(q[-4:,2].max()/top-1)*100,off_top=(px/top-1)*100,top=top)
    if len(k)>=20: o["nh30"]=(top/k[-30:,2].max()-1)*100
    if len(k)>=60: o["d90"]=(top/k[-90:,2].max()-1)*100; o["lo90"]=(px/k[-90:,3].min()-1)*100
    if len(k)>=8: o["pre7"]=(k[-1,4]/k[-8,4]-1)*100
    if len(k)>=31: o["pre30"]=(k[-1,4]/k[-31,4]-1)*100
    return o
def add(G): return pd.concat([G.reset_index(drop=True),pd.DataFrame([feat(a,b) for a,b in zip(G.pair,G.te)])],axis=1)
B=pd.read_pickle(S+"exh8.pkl"); B["y"]=B.T6.map(lambda v:v[0]); B["x"]=B.T6.map(lambda v:v[1]); B=add(B[["pair","te","y","x"]])
K=pd.read_pickle(R+"reports/BATCH28_REVIEW_2026-12-09_data/exh_crowded_2d.pkl").drop_duplicates(["pair","entry_ms"]).rename(columns={"entry_ms":"te"})
OLD="q5 vd rsi15 atrp hrs vol24 vs_vwap run_pct off_peak ssc f_last oi_usd oi_vol ls_top_acc ls_top_pos ls_glob taker_1h btc_fund btc_13over50 btc_r4 btc_r24 btc_off24lo btc_off24hi btc_dd30 btc_bear bear".split()
B=B.merge(K[["pair","te"]+OLD],on=["pair","te"],how="left")
V=pd.read_pickle(S+"exh8_28.pkl"); P=pd.read_pickle(S+"exh28.pkl"); V["y"]=V.T6.map(lambda v:v[0]); V["x"]=V.T6.map(lambda v:v[1]); V=add(V[["pair","te","y","x"]].merge(P[["pair","te","peak"]],on=["pair","te"],how="left"))
L=pd.DataFrame([("BANKUSDT",1797964223000),("TOWNSUSDT",1798002023000),("TOWNSUSDT",1798009230000),("ZILUSDT",1798114531000)],columns=["pair","te"]); L["y"]=[-4.2111, -5.8915, 5.4523, -6.1671]; L["x"]=L.te+3600000; L=add(L)
ZN=dict(N1=("new high",lambda g:g.nh30>0,"nh30"),N2=("top >=30% under 90d high",lambda g:g.d90<=-30,"d90"),N3=("not turned <20% back",lambda g:g.back<20,"back"),N4=("late >60% back",lambda g:g.back>60,"back"),N5=("up >=30% prior 7d",lambda g:g.pre7>=30,"pre7"),N6=("pump <20%",lambda g:g.pump<20,"pump"),N7=("last hour within 1% of top",lambda g:g.press>-1,"press"))
def st(g,d0,d1):
    r=np.zeros(d1-d0+1); np.add.at(r,(g.x//D).astype(int).clip(d0,d1)-d0,g.y.values*X/100); e=np.cumprod(1+r); pk=np.maximum.accumulate(np.r_[1,e])[1:]; return (e[-1]**(1/len(r))-1)*100,(e/pk-1).min()*100,r.min()*100
rng=(int(B.te.min()//D),int(B.x.max()//D)); rv=(pd.Timestamp("2026-11-18").value//10**6//D,int(V.x.max()//D))
B["hy"]=pd.to_datetime(B.te,unit="ms").map(lambda t:f"{t.year}-H{1+(t.month>6)}")
fm=lambda s:f"{len(s):4d} {(s>0).mean()*100 if len(s) else 0:3.0f}% {s.mean() if len(s) else 0:+.2f}"
def tt(M,y,day,nb=2000,seed=0):
    M=M.astype(float); n1=M.sum(1,keepdims=True); n0=len(y)-n1; W=M/n1-(1-M)/n0; dl=W@y; m1=(M@y)[:,None]/n1; m0=((1-M)@y)[:,None]/n0; E=W*(y[None]-np.where(M>0,m1,m0))
    u,ix=np.unique(day,return_inverse=True); C=np.zeros((len(M),len(u))); [C.__setitem__((slice(None),j),0) for j in []]
    np.add.at(C.T,ix,E.T); se=np.sqrt((C**2).sum(1)); t=dl/se; r=np.random.default_rng(seed); mx=[]
    for _ in range(nb//200): mx.append(np.abs((C/se[:,None])@r.choice([-1.,1.],(len(u),200))).max(0))
    return dl,t,np.concatenate(mx)
if __name__=="__main__":
    print("coverage BT",len(B),B[["back","nh30","d90","pre7"]].notna().mean().round(3).to_dict(),"| B28",len(V),V[["back","nh30","d90","pre7"]].notna().mean().round(3).to_dict(),"| live",L[["back","nh30","d90","pre7"]].notna().sum().to_dict())
    print("BASE BT",fm(B.y),"dcr/dd/worst",np.round(st(B,*rng),3),"| B28",fm(V.y),np.round(st(V,*rv),3),"| live",fm(L.y))
    B["day"]=B.te//D; rows=[]; Ms=[];
    for n,(nm,f,c) in ZN.items():
        ok=B[c].notna(); z=f(B)&ok; Ms.append(z.values)
        blk=z if n!="N2" else (ok&~z); hh=[(h,B[z&(B.hy==h)].y.mean(),B[ok&~z&(B.hy==h)].y.mean(),int((z&(B.hy==h)).sum())) for h in sorted(B.hy.unique())]
        vz=f(V)&V[c].notna(); lz=f(L)&L[c].notna(); vb=vz if n!="N2" else (V[c].notna()&~vz); lb=lz if n!="N2" else ~lz
        print(f"\n{n} {nm} | BT zone {fm(B[z].y)} rest {fm(B[ok&~z].y)} days {B[z].day.nunique()} | HY zone lower {sum(a<b for _,a,b,k in hh if k)}/{sum(k>0 for *_,k in hh)}",[f"{a:+.1f}/{b:+.1f}({k})" for _,a,b,k in hh])
        print("   block -> BT",np.round(st(B[~blk],*rng),3),"| B28 zone",fm(V[vz].y),"rest",fm(V[V[c].notna()&~vz].y),"block ->",np.round(st(V[~vb],*rv),3),"| live blocked",L[lb].pair.str[:-4].tolist(),L[lb].y.sum().round(2))
    dl,t,mx=tt(np.array(Ms),B.y.values,B.day.values); print("\nfamily7:",{n:(round(a,2),round(b,2),round((mx>=abs(b)).mean(),3)) for n,a,b in zip(ZN,dl,t)},"bar95",np.percentile(mx,95).round(2))
    NEW=["back","pump","hr_top","press","off_top","nh30","d90","lo90","pre7","pre30"]; cells=[];nm=[]
    for v in NEW+OLD:
        s=B[v]; 
        if s.notna().mean()<.5: print("low coverage",v,s.notna().mean().round(2)); 
        a,b=s.quantile([1/3,2/3])
        for l,m in (("low",s<=a),("mid",(s>a)&(s<=b)),("high",s>b)):
            if 30<=m.sum()<=len(B)-30: cells.append(m.values); nm.append(f"{v} {l}")
    n1=len(nm); med=B[NEW+OLD].median()
    for a,b in itertools.combinations(NEW+OLD,2):
        if a not in NEW and b not in NEW: continue
        for i,j in itertools.product((0,1),(0,1)):
            m=((B[a]>med[a]) if i else (B[a]<=med[a]))&((B[b]>med[b]) if j else (B[b]<=med[b]))
            if m.sum()>=30: cells.append(m.values); nm.append(f"{a} {'>' if i else '<='}{med[a]:.3g} & {b} {'>' if j else '<='}{med[b]:.3g}")
    M=np.array(cells); dl,t,mx=tt(M,B.y.values,B.day.values); print("\nEXHAUSTIVE cells",len(nm),"1D",n1,"bar95",np.percentile(mx,95).round(2),"max|t|",abs(t).max().round(2),"p",(mx>=abs(t).max()).mean())
    for i in np.argsort(-abs(t))[:14]: print(f"  {nm[i]:55s} N {M[i].sum():4d} zone {B.y[M[i]].mean():+.2f} rest {B.y[~M[i]].mean():+.2f} t {t[i]:+.2f}")
    print("\nworst zones by avg:"); 
    for i in np.argsort([B.y[m].mean() for m in M])[:8]: print(f"  {nm[i]:55s} N {M[i].sum():4d} {B.y[M[i]].mean():+.2f} t {t[i]:+.2f}")
    print("\nLIVE"); print(L[["pair","y"]+NEW].round(1).to_string()); V["wk"]=pd.to_datetime(V.te,unit="ms").dt.strftime("%G-%V"); print(V.groupby([V.y>0])[NEW+["peak"]].median().round(1).to_string())
    bad=V[(V.te>=pd.Timestamp("2026-12-07").value//10**6)&(V.te<pd.Timestamp("2026-12-14").value//10**6)]; print("week 12-07",fm(bad.y)); print(bad.groupby(bad.y>0)[NEW].median().round(1).to_string())
    V["grp"]=np.select([V.y>4,V.y>0,V.peak<1,V.peak<3],["win TP","small win","never worked <1%","worked 1-3% then lost"],"worked >3% then lost"); print(V.groupby("grp").y.agg(["size","mean","sum"]).round(2))
    B.to_pickle(S+"fsaB.pkl"); V.to_pickle(S+"fsaV.pkl")
