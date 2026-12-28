# Study record: reads P1-P6 of reports/ENCORE_BTC_WEAK_CROWDED_2026-12-28.md (argument = the study's input folder, not kept; run ..._walk.py first).
import pandas as pd,numpy as np,sys; S=sys.argv[1]; D=86400000; rng=np.random.default_rng(3)
o=pd.read_pickle(S+"/bw.pkl").drop_duplicates(["pair","ent_t"]); e=pd.read_pickle(S+"/es3.pkl"); K=set(zip(e.pair,e.ent_t)); o["y"]=o["1h<EMA20"]; o["era"]=pd.to_datetime(o.ent_t,unit="ms").dt.year.map(lambda y:"2021-24" if y<2025 else str(y)); o["in"]=[(p,t) in K for p,t in zip(o.pair,o.ent_t)]
A=o[o["in"]].copy(); B=o[~o["in"]].sort_values("ent_t"); kp=[];last={}
for r in B.itertuples():
    if any(p==r.pair and abs(t-r.ent_t)<5*D for p,t in K): continue
    if r.pair in last and r.ent_t-last[r.pair]<5*D: continue
    last[r.pair]=r.ent_t; kp.append(r.Index)
B=B.loc[kp]; print("151:",len(A),"independent:",len(B),B.era.value_counts().to_dict()); ERA=["2021-24","2025","2026"]
f=lambda x:f"{len(x):3d} {(x.y>0).mean() if len(x) else 0:4.0%} {x.y.mean() if len(x) else 0:+6.2f} med{x.y.median() if len(x) else 0:+5.1f} big{(x.y>=30).sum()}"
def perm(d,m,n=4000):
    z=np.minimum(d.y.values,30); mv=m.values; ob=z[mv].mean()-z[~mv].mean(); c=0; ix=[np.where(d.era.values==e)[0] for e in ERA]
    for _ in range(n):
        w=z.copy()
        for i in ix: w[i]=rng.permutation(z[i])
        c+=w[mv].mean()-w[~mv].mean()<=ob
    return c/n
Rr=lambda d,bv="bv20",bu="buy4",a=0,b=50:(d[bv]<=a)&(d[bu]>b)
print("\nP2 INDEPENDENT")
for a,b in((0,50),(.03,50),(.1,50),(.25,50),(-.1,50),(0,51),(.1,51),(0,49)):
    m=Rr(B,a=a,b=b); print(f"BTC<={a} buys>{b}: skip",f(B[m]),"| keep",f(B[~m]),"| p",round(perm(B,m),3),"|",(" / ".join(f"{(m&(B.era==e)).sum()} {B[m&(B.era==e)].y.mean():+.1f} vs {B[~m&(B.era==e)].y.mean():+.1f}" for e in ERA)))
for n,m in(("BTC<EMA20 alone",B.bv20<=0),("buys>50 alone",B.buy4>50),("BTC weak, buys<=50",(B.bv20<=0)&(B.buy4<=50))): print(n,"skip",f(B[m]),"| keep",f(B[~m]),"p",round(perm(B,m),3))
print("\nSame cuts on the 151");
for a,b in((0,50),(.03,50),(.1,50),(.25,50)): m=Rr(A,a=a,b=b); print(a,b,f(A[m]),"| keep",f(A[~m]),"p",round(perm(A,m),3))
print("\nP1 dose (151 | indep)")
for lo,hi in((-9,-.5),(-.5,-.2),(-.2,0),(0,.25),(.25,.6),(.6,9)): g=lambda d:f(d[(d.buy4>50)&(d.bv20>lo)&(d.bv20<=hi)]); print("buys>50 BTC",lo,hi,g(A),"|",g(B))
for lo,hi in((0,49),(49,50),(50,51),(51,52),(52,99)): g=lambda d:f(d[(d.bv20<=0)&(d.buy4>lo)&(d.buy4<=hi)]); print("BTC weak buys",lo,hi,g(A),"|",g(B))
print("\nP4 definitions")
for bv,bu in[("bv13","buy4"),("bv25","buy4"),("bv30","buy4"),("bv50","buy4"),("bv20","buy2"),("bv20","buy3"),("bv20","buy6"),("bv20","buy8"),("bv20","buy1"),("bv20","buy12"),("bv20","buy24")]:
    print(bv,bu,"151:",f(A[Rr(A,bv,bu)]),"keep",f"{A[~Rr(A,bv,bu)].y.mean():+.1f}","| indep:",f(B[Rr(B,bv,bu)]),"keep",f"{B[~Rr(B,bv,bu)].y.mean():+.1f}")
print("\nP3 mechanism")
for n,d in(("151",A),("indep",B)):
    m=Rr(d)
    for l,x in(("R",d[m]),("rest",d[~m])): print(n,l,f"best gain med {x.best.median():.1f} never+5 {(x.best<5).mean():.0%} reach+20 {(x.best>=20).mean():.0%} hold med {x['1h<EMA20_h'].median():.1f}h stopped-10 {(x.y<-9.5).mean():.0%} avgloss {x.y[x.y<=0].mean():.1f} avgwin {x.y[x.y>0].mean():.1f}| BTC before4 {x.b_before4.mean():+.2f} after1/4/24 {x.b_after1.mean():+.2f} {x.b_after4.mean():+.2f} {x.b_after24.mean():+.2f} | coin after 1/4/8h med {x.c_after1.median():+.1f} {x.c_after4.median():+.1f} {x.c_after8.median():+.1f}")
def dc(x,a,X=.609375):
    da=a.ent_t//D; g=(x.y*X/100).groupby(x.ent_t//D).sum().reindex(range(int(da.min()),int(da.max())+1),fill_value=0).values; w=np.r_[1,np.cumprod(1+g)]; return (w[-1]**(1/len(g))-1)*100,(w/np.maximum.accumulate(w)-1).min()*100
print("\nP5 random drop"); m=Rr(A); a0=dc(A[~m],A); c1=c2=c3=0
for _ in range(1500):
    k=np.ones(len(A),bool)
    for e_ in ERA: i=np.where(A.era.values==e_)[0]; k[rng.choice(i,int((m.values&(A.era.values==e_)).sum()),replace=False)]=False
    u=dc(A[k],A); c1+=u[0]>=a0[0]; c2+=u[1]>=a0[1]; c3+=u[0]>=a0[0] and u[1]>=a0[1]
print("today",dc(A,A),"rule",a0,"P dcr>=",c1/1500,"P dd>=",c2/1500,"both",c3/1500)
print("indep today",dc(B,B),"rule",dc(B[~Rr(B)],B))
print("\nP6 wait");
for n,d in(("151",A),("indep",B)):
    m=Rr(d); x=d[m]; W=x[x.wait.notna()]; print(n,"R",len(x),"entered later",len(W),"later avg",round(W.wait.mean(),2),"same at once",round(W.y.mean(),2),"wins",f"{(W.wait>0).mean():.0%}","median wait h",W.wait_h.median()); z=pd.concat([d[~m][["ent_t","y"]],W[["ent_t"]].assign(y=W.wait)]); print("   DCR/DD today",dc(d,d),"skip",dc(d[~m],d),"wait",dc(z,d))
print("\nconcentration",A[m:=Rr(A)].pair.value_counts().head(4).to_dict(),"days",(A[m].ent_t//D).nunique()); L=A[m]; print("giants in R",[(p,pd.Timestamp(t,unit='ms').strftime('%Y-%m-%d'),round(y,1),round(bb,2),round(bu,1)) for p,t,y,bb,bu in zip(L.pair,L.ent_t,L.y,L.bv20,L.buy4) if y>=30]); print("loss sum",L.y[L.y<=0].sum().round(1),"win sum",L.y[L.y>0].sum().round(1),"worst coin share",(L[L.y<=0].groupby("pair").y.sum()/L.y[L.y<=0].sum()).max().round(2))
print(A[m].groupby(pd.to_datetime(A[m].ent_t,unit="ms").dt.to_period("Q")).y.agg(["size","mean"]).round(1).T.to_string())

# BTC cut ladder, both sets
def dcs(x,a,X=.609375):
    da=a.ent_t//D; g=(x.y*X/100).groupby(x.ent_t//D).sum().reindex(range(int(da.min()),int(da.max())+1),fill_value=0).values; w=np.r_[1,np.cumprod(1+g)]; return f"{(w[-1]**(1/len(g))-1)*100:+.2f} DD{(w/np.maximum.accumulate(w)-1).min()*100:.0f}"
for a in(-.5,-.3,-.25,-.2,-.15,-.1,-.05,0):
    for l,d in(("151",A),("ind",B)): m=Rr(d,a=a); print(a,l,f(d[m]),"| keep",f(d[~m]),"p",round(perm(d,m,2000),3),"|",dcs(d,d),"->",dcs(d[~m],d),"|"," / ".join(f"{(m&(d.era==e)).sum()} {d[m&(d.era==e)].y.mean():+.1f} vs {d[~m&(d.era==e)].y.mean():+.1f}" for e in ERA))
