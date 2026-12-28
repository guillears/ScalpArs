# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from wb1 import *; rg=np.random.default_rng(7); Q0=int(pd.Timestamp("2023-07-01").value//10**6)
def wk(g_,n=4000):
    u=g_.assign(k=(g_.op-4*D)//(7*D)).groupby("k").y.agg(["sum","size"]).values; s=u[rg.integers(0,len(u),(n,len(u)))].sum(1); m=s[:,0]/s[:,1]; return np.percentile(m,[5,95]),(m<=0).mean(),len(u)
for nm,q0 in(("2023-07 on",Q0),("2025-02 on",B0),("all",0)):
    print("##",nm)
    for s,b in A[(A.op>=q0)&(A.op<B1)].groupby("s"):
        c,p,nw=wk(b); y=np.sort(b.y.values)[::-1]; k=max(1,int(round(.05*len(y)))); print(f"{s:7} {len(y):5} weeks {nw:3} WR {(y>0).mean():.0%} avg {y.mean():+.2f} [{c[0]:+.2f},{c[1]:+.2f}] P<=0 {p:.3f} median {np.median(y):+.2f} | w/o best 5 {y[5:].mean():+.2f}, w/o best 5% ({k}) {y[k:].mean():+.2f}, best 5 = {y[:5].sum()/y.sum():.0%} of gain, coins of best5% {b.sort_values('y').pair.tail(k).nunique()}")
a=A[(A.op>=B0)&(A.op<B1)]; k,ev,_=book(a); n=(B1-B0)//D; S_=list(X0)
def Z(k): return k.assign(d=np.clip(k.cl//D-B0//D,0,n-1),z=k.y*k.s.map(X0)/100).pivot_table(index="d",columns="s",values="z",aggfunc="sum").reindex(index=range(n),columns=S_).fillna(0).values
z=Z(k); cnt=k.assign(d=np.clip(k.cl//D-B0//D,0,n-1),z=k.s.map(X0)/100).pivot_table(index="d",columns="s",values="z",aggfunc="sum").reindex(index=range(n),columns=S_).fillna(0).values
mu=np.array([k.y[k.s==s].mean() for s in S_]); print("\nin book",dict(zip(S_,mu.round(2))),"linear DCR",(np.exp(np.log1p(z.sum(1)).mean())-1)*100); share=z.sum(0)/z.sum(); print("share of gain",dict(zip(S_,share.round(2))))
L=14; ns=4000; ix=(rg.integers(0,n,(ns,27))[:,:,None]+np.arange(L)).reshape(ns,-1)[:,:365]%n
def sim(w,h):
    zz=z-h*np.clip(mu,0,None)*cnt; r=np.clip((zz*w).sum(1),-.95,None)[ix]; lw=np.cumsum(np.log1p(r),1); dc=(np.exp(lw[:,-1]/365)-1)*100; pk=np.maximum.accumulate(np.maximum(lw,0),1); dd=(1-np.exp((lw-pk).min(1)))*100
    return f"{np.median(dc):+.2f} (p5 {np.percentile(dc,5):+.2f}) fall {np.median(dd):.0f} / p95 {np.percentile(dd,95):.0f} P>50 {(dd>50).mean():.0%} P(loss yr) {(dc<0).mean():.0%}"
for h in(0,.3,.5):
    print("\ncut",h); [print(f"  all x{q}",sim(np.full(5,q),h)) for q in(.25,.5,.75,1,1.25,1.5)]
print("\neach sleeve, cut 50%")
for i,s in enumerate(S_):
    for q in(0,.5,1.5): w=np.ones(5); w[i]=q; print(f"  {s:7} x{q}",sim(w,.5))
print("\npast-only"); dts=pd.date_range("2025-02-03",periods=n); W=np.ones((n,5)); 
for mth in pd.unique(dts.to_period("M")):
    m=np.nonzero(dts.to_period("M")==mth)[0]; j=m[0]
    if j>=90: q=z[:j]; W[m]=np.clip(.5*q.mean(0)/np.maximum(q.var(0),1e-9),0,1); print(mth,dict(zip(S_,W[j].round(2))))
o=np.arange(90,n)
for nm,w in(("fixed",np.ones((n,5))),("past-only",W),("fixed scaled to same average",np.ones((n,5))*W[o].mean())): r=(z*w).sum(1)[o]; e=np.r_[1,np.cumprod(1+r)]; print(nm,f"{(e[-1]**(1/len(r))-1)*100:+.2f} fall {(e/np.maximum.accumulate(e)-1).min()*100:.0f} worst {r.min()*100:.0f}")
pd.to_pickle((z,cnt,mu,S_,k),S+"/qe1.pkl")
