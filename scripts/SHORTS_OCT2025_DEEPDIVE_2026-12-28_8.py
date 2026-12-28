# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
# how unusual was the week: every separate 8-day window since 2023-07 with >=8 DIST trades; what the coins did after the signal
from su1 import *; a=pd.read_pickle(S+"/od4.pkl"); W0=int(pd.Timestamp("2025-10-01").value//10**6)
b=a[a.s=="DIST"].copy(); b["k"]=(b.op-W0)//(8*D); u=b.groupby("k").agg(n=("y","size"),wr=("y",lambda v:(v>0).mean()),avg=("y","mean"),viol=("maxup6h","median"),r1=("rng1m60","median"),stop=("tstop","median")); u=u[u.n>=8]; print("8-day windows",len(u),"rank of the week by avg",(u.avg<u.avg[0]).sum()+1,"by violence",(u.viol>u.viol[0]).sum()+1); print("corr avg with violence",u[["avg","viol","r1","stop"]].corr(method="spearman").avg.round(2).to_dict()); print(u.sort_values("viol",ascending=False).head(8).round(2).to_string())
y=b.y.values; n=26; rg2=np.random.default_rng(0)
s=pd.Series(b.sort_values("op").y.values>0).rolling(26).sum(); print("runs of 26 with <=4 wins, actual:",(s<=4).sum(),"| P(at least one run of 26 with <=4 wins) if trades are independent",np.mean([(pd.Series(rg2.permutation(y>0)).rolling(26).sum()<=4).any() for _ in range(2000)]).round(3))
w=b[b.k==0].sort_values("op"); print("trades/day",w.groupby(w.op//D).y.agg(["size","mean"]).round(1).T.to_string())
# overlap: how many DIST+EXH positions share the same 2 hours
print("same coin repeats",w.pair.duplicated().sum(),"of",len(w))
# the pumps themselves: 24h later level vs entry, max up, across DIST+EXH week vs other, by hour to the top
