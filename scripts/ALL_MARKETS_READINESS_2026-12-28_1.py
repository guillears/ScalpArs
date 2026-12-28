# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su3 import *; g2=lambda y:f"{len(y)}·{(y>0).mean():.0%}·{y.mean():+.2f}" if len(y) else "0"
r24=(q.c/q.c.shift(24)-1)*100; d1=U.d1.astype(bool); ra=mk().astype(bool); c_=np.select([r24<=-5,ra,d1&(U.r7<=-5),d1,U.r7>=5,U.r7<=-5],["1 CRASH","2 RALLY","3 BULL PULLBACK","4 BULL QUIET","5 BEAR BOUNCE","6 BEAR FALL"],"7 BEAR QUIET"); Cn=pd.Series(c_,index=q.index)
A["c"]=Cn.reindex(A.op.values//H*H-H).values; W=A[A.op>=Q0]; t=Cn[(Cn.index>=Q0)&(Cn.index<B1)]; print("time",t.value_counts(normalize=True).round(3).sort_index().to_dict()); print("since 11-18",Cn[Cn.index>=int(pd.Timestamp("2026-11-18").value//10**6)].value_counts(normalize=True).round(2).to_dict())
def pw(b,n=3000):
    u=b.assign(k=b.op//(7*D)).groupby("k").y.agg(["sum","size"]).values
    if len(u)<4: return np.nan
    s=u[rg.integers(0,len(u),(n,len(u)))].sum(1); return (s[:,0]<=0).mean()
for s_ in("HT","WILLY","ENCORE","EXH","DIST"):
    print("\n",s_)
    for k,b in W[W.s==s_].groupby("c"): o=b.op<B0; p=pw(b); m=b.y.mean(); print(f"  {k:16}{g2(b.y.values):>18} [{b.y[o].mean():+.2f}/{b.y[~o].mean():+.2f}] P<=0 {p:.2f}"+("   <<< GAP" if len(b)>=20 and (m<=0 or(m<.3 and p>.25)) else ""))
K=[]
for n,l in LIM.items(): k,e,_=book(A[(A.op>=l[0])&(A.op<l[1])]); K.append(k)
K=pd.concat(K); K["z"]=K.y*K.s.map(X0); print("\naccount per condition: trades, avg, % of account per day of that condition")
dy=t.groupby(t).size()/24
for k,b in K.groupby("c"): print(f"  {k:16}{g2(b.y.values)} sum {b.z.sum():+.0f}% over {dy[k]:.0f} d = {b.z.sum()/dy[k]:+.2f}%/d | 23-25 {b.z[b.op<B0].sum():+.0f} 25-26 {b.z[b.op>=B0].sum():+.0f}")
pd.to_pickle(Cn,S+"/am1.pkl")
