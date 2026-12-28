# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
from ee6 import *
import ee1
XS,WI,AF=(.5,1,1.5,2),(.5,1,2,4,8,99),(1,2,4); V=.2; CS=[f"{x}|in{w}" for x in XS for w in WI]+[f"{x}|after{w}" for x in XS for w in AF]
def thr(r):
    s,p,te,sg,E,y,ex,tp,sl=r; T0=te//MIN*MIN; a=C.k1m(p,T0-(D if s=="DIST" else 0),T0+D+3*MIN)
    if a is None: return {}
    q0=int(np.searchsorted(a["t"],T0)); lo24=a["l"][:q0].min() if s=="DIST" and q0>1200 else np.nan; at=None
    t,o,h,l,c=(a[k][q0:] for k in "tohlc"); E=E or o[0]; fav=sg*((h if sg>0 else l)/E-1)*100; adv=sg*((l if sg>0 else h)/E-1)*100; op=sg*(o/E-1)*100
    if s=="DIST":
        if not lo24==lo24: return {}
        tp=min(10.,20*sl/1.5 if sl<6 else 10.,(1-lo24*1.05/E)*100)
        if ex is None: # real: own walk
            N=int(np.searchsorted(t,T0+D)); i0=1; z1=np.nonzero(adv[i0:N]<=-sl)[0]; z2=np.nonzero(fav[i0:N]>=tp+.05)[0]; A1=z1[0] if len(z1) else 10**9; B1=z2[0] if len(z2) else 10**9; ex=int(t[i0+min(A1,B1)]) if min(A1,B1)<10**9 else int(t[N-1])
    n=min(int(np.searchsorted(t,ex)),len(t)-1); ft,fr=C.funding(p)
    if sg<0 and (not len(ft) or ft[0]>te):
        z=[np.load(g) for g in {O+f"{p}-{pd.Timestamp(int(v),unit='ms').strftime('%Y-%m')}.npy" for v in(te,te+D)} if os.path.exists(g)]; z=[v for v in z if len(v)]
        if z: z=np.concatenate(z); ft,fr=z[:,0].astype("int64"),z[:,1]
    F=lambda i:0. if sg>0 or not len(ft) else sum(fr[(ft>te)&(ft<=t[i])])*100
    q=dict(tp=tp,exx=int(ex),peak=fav[:n+1].max(),low=adv[:n+1].min())
    for x in XS:
        arm=tp-x; u=np.nonzero(fav[:n]>=arm)[0] if arm>=.5 else []; j=u[0]+1 if len(u) and u[0]+1<n else None; q[f"{x}|h"]=(u[0]/60 if len(u) else np.nan); hit=None
        if j is not None:
            v=np.nonzero(adv[j:n]<=V)[0]
            if len(v): m=j+v[0]; g=min(V,op[m]); hit=(g-.1*(1+sg*g/100)-.1+F(m)-y,int(t[m]))
        for nm,ok in [(f"{x}|in{w}",j is not None and u[0]<w*60) for w in WI]+[(f"{x}|after{w}",j is not None and u[0]>=w*60) for w in AF]: q[nm],q[nm+"|x"]=hit if (ok and hit) else (0.,0)
    return q
if __name__=="__main__":
    o=pd.read_pickle(S+"/ee1b.pkl"); X=pd.concat([pd.read_csv(f,low_memory=False,usecols=lambda c:c in("opened_at","pair","entry_price","entry_atr_pct","direction")) for f in glob.glob("exports_archive/*_2026-1[12]*.csv")]).dropna(subset=["opened_at","entry_price"]); X["te"]=pd.to_datetime(X.opened_at,format="ISO8601").values.astype("datetime64[s]").astype("int64")*1000; ep={(p,t):e for p,t,e in zip(X.pair,X.te,X.entry_price)}; atr={(p,t):e for p,t,e in zip(X.pair,X.te,X.get("entry_atr_pct",pd.Series(np.nan,index=X.index)))}
    G=A[A.s=="DIST"].rename(columns=dict(op="te")).copy(); dd=pd.read_pickle(S+"/dd.pkl"); G=G.merge(dd[["pair","te","atr15_pct"]],on=["pair","te"],how="left"); G["ex"]=G.cl.astype("int64"); G["sg"]=-1; G["sl"]=np.minimum(1.5*G.atr15_pct,6)
    import io,contextlib
    ns=dict(__name__="q"); src=open(S+"/adx6.py").read().split('print("@@@")')[0].replace("print(","(lambda *a,**k:None)("); exec(src,ns); exec('z=(at(I1,1,te15).adx.values<=20)&(r24(ec,te15)<=-.5); r["flat"]=z',ns); r0=ns["r"]; r0=r0[~r0.flat].copy(); r0["src"]=r0.b; r0["te"]=r0.te.astype("int64"); r0["te"]=r0.te//1000*1000; r0["sl"]=[min(1.5*atr.get((p,t),np.nan),6) for p,t in zip(r0.pair,r0.te)]; r0["sg"]=-1; print("real DIST",len(r0),r0.src.value_counts().to_dict(),"no entry",sum((p,t) not in ep for p,t in zip(r0.pair,r0.te)),"no atr",r0.sl.isna().sum()); r0["ex"]=None; o["DIST"],o["DISTR"]=G,r0; rng=np.random.default_rng(10); SV={}
    for s,XX in(("HT",1.4625),("EXH",.609375),("DIST",.609375)):
        res=[]
        with Pool(6) as P:
            for k in(s,s+"R"):
                z=o[k].reset_index(drop=True); R=pd.DataFrame(P.map(thr,[(s,p,int(t),int(g),ep.get((p,int(t)//1000*1000)) if k[-1]=="R" else None,y,None if x is None else int(x),6.,sl) for p,t,g,y,x,sl in zip(z.pair,z.te,z.sg,z.y,z.ex,z.sl if s=="DIST" else [4.]*len(z))],chunksize=20)); z=pd.concat([z.drop(columns=[c for c in("tp",) if c in z]),R],axis=1); z["ex"]=z.exx; bad=z.tp.isna(); print(s,k,"n",len(z),"dropped",int(bad.sum())); z=z[~bad].reset_index(drop=True); z[["te","ex"]]=z[["te","ex"]].astype("int64"); [z.__setitem__(c+"|x",z[c+"|x"].astype("int64")) for c in CS]; res.append(z)
        z,r=res; SV[s]=res
        if s=="DIST":
            for nm,w in(("bt",z),("real",r)): W=w[(w.y>1.5)&(w.peak>=w.tp-.02)]; print("target parity",nm,len(W),"median |y-(tp-.07)|",(W.y-(W.tp-.07)).abs().median().round(3),"within .6",((W.y-(W.tp-.07)).abs()<.6).mean().round(2),"tp quartiles",w.tp.quantile([.05,.25,.5,.75]).round(1).tolist())
        per=np.where(z.te<T0_,"old",np.where(z.te<Y,"25","26")); U=sorted(set(per)); day=pd.factorize(z.te//D)[0]; CC=np.zeros((day.max()+1,len(CS))); np.add.at(CC,day,z[CS].values); se=np.sqrt((CC**2).sum(0)); se=np.where(se>0,se,np.inf); t=CC.sum(0)/se; mx=np.concatenate([((rng.choice([-1.,1.],(500,len(CC)))@CC)/se).max(1) for _ in range(8)]); rx=r[r.te<1798400000000]; W=z.y>=z.tp-.7
        print("\n###",s,"speed: reached 1 point below target in ... -> then target / not"); 
        for a,b in((0,.5),(.5,1),(1,2),(2,4),(4,8),(8,25)):
            f=(z["1|h"]>=a)&(z["1|h"]<b); fr=(r["1|h"]>=a)&(r["1|h"]<b); print(f"   {a}-{b}h n {f.sum()} target {W[f].mean():.0%} lost {(z.y[f]<-1).mean():.0%} avg {z.y[f].mean():+.2f} | real n {fr.sum()} target {(r.y>=r.tp-.7)[fr].mean():.0%}")
        for i,c in enumerate(CS): f=z[c+"|x"]>0; d=z[c]; fr=rx[c+"|x"]>0; ok=all(d[per==p].mean()>0 for p in U); print(f"{c:12} fires {f.sum():4d} losers {(f&(z.y<-1)).sum():3d} winners {(f&W).sum():3d} avg {d.mean():+.3f} "+" ".join(f"{p} {d[per==p].mean():+.3f}" for p in U)+f" -3best {(d.sum()-d.nlargest(3).sum())/len(d):+.3f} luck {(mx>=t[i]).mean():.2f} | real {fr.sum()} {rx[c].mean():+.2f}"+(" *" if ok else ""))
        PP=[("2023-25",z[(z.te>=ms("2023-02-03"))&(z.te<ms("2025-02-03"))],"2023-02-03","2025-02-02"),("2025-26",z[z.te>=T0_],"2025-02-03","2026-11-17"),("MASTER",r[r.src=="MASTER"],"2026-10-30","2026-11-17"),("B28",r[r.src=="B28"],"2026-11-18","2026-12-22"),("LIVE",r[r.src=="LIVE"],"2026-12-22","2026-12-28")]
        for c in("1|in1","1|after1","1|in99"):
            print("BEFORE/AFTER",s,c); [print("  ",n,ba(q,c,XX,a,b)) for n,q,a,b in PP if len(q)]
            for a,b in(("2023-02-03","2025-02-03"),("2025-02-03","2026-11-14")): print("   WHOLE",a[:4],whole(s,z,c,ms(a),ms(b)))
        q=r[r.te>1798400000000]; print("today's trade",q.pair.tolist(),{c:round(float((q.y+q[c]).iloc[0]),2) for c in CS if len(q) and q[c+"|x"].iloc[0]>0})
    pd.to_pickle(SV,S+"/ee9.pkl")
