# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,pandas as pd,numpy as np; S=sys.argv[1]; D=86400000; A=pd.read_pickle(S+"/wb.pkl"); A["pair"]=A.pair.astype(str)
B0,B1=[int(pd.Timestamp(x).value//10**6) for x in("2025-02-03","2026-11-14")]
X0=dict(HT=1.4625,WILLY=.9140625,EXH=.609375,DIST=.609375,ENCORE=.609375)
def book(a,x=X0,cap=4,yc="y",cc="cl",gross=None,samepair=True):
    a=a.sort_values("op",kind="stable"); eq=1.; op=[]; ev=[]; kept=[]; sk={}
    for r in zip(a.s,a.pair,a.op,a[cc],a[yc],a.index):
        s,p,o,c,y,i=r; done=sorted([q for q in op if q[0]<=o]); 
        for q in done: eq+=q[2]; ev.append((q[0],eq)); op.remove(q)
        if samepair and any(q[1]==p for q in op): sk["coin"]=sk.get("coin",0)+1; continue
        if len(op)>=cap: sk["slots"]=sk.get("slots",0)+1; continue
        op.append((max(c,o+60000),p,eq*x[s]*y/100)); kept.append(i)
    for q in sorted(op): eq+=q[2]; ev.append((q[0],eq))
    return a.loc[kept],pd.DataFrame(ev,columns=["t","eq"]),sk
def ind(ev,b0,b1):
    d0,d1=b0//D,(b1-1)//D; e=ev.assign(d=ev.t//D).groupby("d")["eq"].last().reindex(range(d0,max(d1,ev.t.max()//D)+1)).ffill().fillna(1.).values; r=np.diff(np.r_[1.,e])/np.r_[1.,e[:-1]]; E=np.r_[1.,ev["eq"].values]; pk=np.maximum.accumulate(E); dd=(E/pk-1).min()*100
    pk2=np.maximum.accumulate(e); uw=m=0
    for q in e<pk2-1e-12: uw=uw+1 if q else 0; m=max(m,uw)
    return dict(dcr=(e[-1]**(1/len(e))-1)*100 if e[-1]>0 else -100,dd=dd,wd=r.min()*100,uw=m,r=r,e=e,mult=e[-1])
f=lambda k,i:f"n {len(k)} WR {(k.y>0).mean():.0%} avg {k.y.mean():+.2f} | {i['dcr']:+.2f} %/d DD {i['dd']:.0f} worst {i['wd']:.0f} under water {i['uw']} d x{i['mult']:.2f}"
if __name__=="__main__":
    a=A[(A.op>=B0)&(A.op<B1)]; k,ev,sk=book(a); i=ind(ev,B0,B1); print("ALL",len(a),"skipped",sk,f(k,i)); K,I=k,i
    print("no slot limit",f(*(lambda z:(z[0],ind(z[1],B0,B1)))(book(a,cap=99))))
    print("\nsleeve in the book:"); 
    for s,g in k.groupby("s"): kk,e,_=book(a[a.s==s]); w,ew,_=book(a[a.s!=s]); print(f"{s:7} in book {len(g)} WR {(g.y>0).mean():.0%} avg {g.y.mean():+.2f} sum-of-account {(g.y*X0[s]).sum():+.0f}% | alone {f(kk,ind(e,B0,B1))} || without it {f(w,ind(ew,B0,B1))}")
    m=pd.Series(1+i["r"],index=pd.date_range("2025-02-03",periods=len(i["r"]))); mo=(m.groupby(m.index.to_period("M")).prod()-1)*100; print("\nmonths",mo.round(0).astype(int).to_dict(),"| positive",(mo>0).sum(),"/",len(mo)); 
    for h,b,c in(("25-H1","2025-02-03","2025-07-01"),("25-H2","2025-07-01","2026-01-01"),("26-H1","2026-01-01","2026-07-01"),("26-H2","2026-07-01","2026-11-14")):
        q0,q1=[int(pd.Timestamp(z).value//10**6) for z in(b,c)]; kk,e,_=book(a[(a.op>=q0)&(a.op<q1)]); print(h,f(kk,ind(e,q0,q1)))
    E=i["e"]; pk=np.maximum.accumulate(E); t=np.argmin(E/pk-1); st=np.argmax(E[:t+1]); d0=pd.Timestamp("2025-02-03"); dd0,dd1=[(d0+pd.Timedelta(days=int(z))) for z in(st,t)]; z=k[(k.cl>=dd0.value//10**6+D)&(k.cl<dd1.value//10**6+D)]; print("DD window",dd0.date(),dd1.date(),{s:(len(g),round((g.y*X0[s]).sum(),1)) for s,g in z.groupby("s")}); o=np.argsort(i["r"])[:5]; print("worst days",[(str((d0+pd.Timedelta(days=int(q))).date()),round(i["r"][q]*100,1),{s:round((g.y*X0[s]).sum(),1) for s,g in k[(k.cl//D)==(B0//D+q)].groupby("s")}) for q in o])
    r=i["r"]; g=np.random.default_rng(1); L=10; n=len(r); out=[]
    for _ in range(3000): ix=np.concatenate([np.arange(q,q+L)%n for q in g.integers(0,n,n//L+1)])[:n]; w=np.r_[1,np.cumprod(1+r[ix])]; out.append(((w[-1]**(1/n)-1)*100,(w/np.maximum.accumulate(w)-1).min()*100))
    out=np.array(out); print("resampled 10-day blocks: %/d p5/50/95",np.percentile(out[:,0],[5,50,95]).round(2),"DD p5/50/95",np.percentile(out[:,1],[5,50,95]).round(0),"P(dd<-50)",(out[:,1]<-50).mean().round(2),"P(lose money)",(out[:,0]<0).mean().round(2))
    t=[]
    for _ in range(3000): ix=np.concatenate([np.arange(q,q+L)%n for q in g.integers(0,n,4)])[:30]; t.append((np.prod(1+r[ix])-1)*100)
    print("any 30 days: p5/25/50/75/95",np.percentile(t,[5,25,50,75,95]).round(0),"P(neg)",np.mean(np.array(t)<0).round(2))
    dy=k.assign(d=k.cl//D,z=k.y*k.s.map(X0)).pivot_table(index="d",columns="s",values="z",aggfunc="sum").reindex(range(B0//D,B1//D)).fillna(0); print("daily corr\n",dy.corr().round(2).to_string())
    print("\nwhat-ifs"); 
    for nm,kw in dict(ENC075=dict(x={**X0,"ENCORE":.9140625}),HT10=dict(x={**X0,"HT":1.828}),HT5=dict(x={**X0,"HT":.914}),lock=dict(yc="yl",cc="cll"),HALF=dict(x={q:v/2 for q,v in X0.items()}),X75=dict(x={q:v*.75 for q,v in X0.items()}),cap3=dict(cap=3),cap6=dict(cap=6)).items(): kk,e,sk=book(a,**kw); kk=kk.assign(y=kk[kw.get("yc","y")]); print(f"{nm:7}",f(kk,ind(e,B0,B1)),sk)
    print("\ntrim: every sleeve minus haircut on avg"); 
    for h in(.3,.5): aa=a.copy(); aa["y"]=a.y-a.s.map(lambda s:0)-a.groupby("s").y.transform("mean").clip(lower=0)*h; kk,e,_=book(aa); print(h,f(kk,ind(e,B0,B1)))
    for nm,yr0 in(("four sleeves w/o HT 2023-07→2025-02","2023-07-01"),): q0=int(pd.Timestamp(yr0).value//10**6); kk,e,_=book(A[(A.op>=q0)&(A.op<B0)]); print("\nOLDER",nm,f(kk,ind(e,q0,B0)),kk.s.value_counts().to_dict())
