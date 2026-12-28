# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from wb1 import *; Q0=int(pd.Timestamp("2023-07-01").value//10**6); rg=np.random.default_rng(5)
g=lambda y:f"{len(y)}·{(y>0).mean():.0%}·{y.mean():+.2f}" if len(y) else "0"
d=A[(A.s=="DIST")&(A.op>=Q0)].sort_values("op"); cl=d.sort_values("cl"); ct=cl.cl.values; win=(cl.y.values>0).astype(float); cs=np.r_[0,np.cumsum(win)]; j=np.searchsorted(ct,d.op.values,side="right"); y=d.y.values; o1=d.op.values<B0
W0,W1=[int(pd.Timestamp(t).value//10**6) for t in("2025-10-01","2025-10-09")]; wk=(d.op.values>=W0)&(d.op.values<W1)
print("all",g(y),"without the week",g(y[~wk]),"after the week, next 26",g(y[d.op.values>=W1][:26]),"next 60",g(y[d.op.values>=W1][:60]))
LIM={"25-26":(B0,B1),"23-25":(Q0,B0)}
def acc(drop):
    o=[]
    for n,(a_,b_) in LIM.items(): x=A[(A.op>=a_)&(A.op<b_)&~A.index.isin(drop)]; k,e,_=book(x); i=ind(e,a_,b_); o.append(f"{n} {len(k)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    return " · ".join(o)
print("account today",acc([])); print("DIST off     ",acc(A.index[A.s=="DIST"]))
for n in(10,20,26):
    wr=np.where(j>=n,(cs[j]-cs[np.maximum(j-n,0)])/n,np.nan)
    for c in(.1,.15,.2,.25,.3): m=wr<=c+1e-9; print(f"last {n} WR<={c:.0%}: next trades {g(y[m])} [{g(y[m&o1])} / {g(y[m&~o1])}] excl week {g(y[m&~wk])} | rest {g(y[~m])} | paused",acc(d.index[m]) if m.sum() else "-")
print("years",{k:g(v.y.values) for k,v in d.groupby(pd.to_datetime(d.op,unit="ms").map(lambda t:f"{t.year}H{1+(t.month>6)}"))})
u=d.assign(k=(d.op-4*D)//(7*D)).groupby("k").y.agg(["size","mean"]); print("weeks",len(u),"positive",(u["mean"]>0).mean().round(2))
for s in("WILLY","HT"): b=A[(A.s==s)&(A.op>=Q0)]; print(s,{k:g(v.y.values) for k,v in b.groupby(pd.to_datetime(b.op,unit="ms").map(lambda t:f"{t.year}H{1+(t.month>6)}"))},"| off:",acc(A.index[A.s==s]))
