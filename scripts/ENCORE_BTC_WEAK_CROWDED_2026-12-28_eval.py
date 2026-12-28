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

q=pd.read_pickle(S+"/lvl2d_q.pkl"); z=q[(q.pair=="AKEUSDT")][["ent_t","y","b_ve20","c_buy4"]]; z["ent_t"]=pd.to_datetime(z.ent_t,unit="ms"); print(z.to_string()); print("unscored",q[q.c_buy4.isna()].pair.tolist())
b=np.array(pd.read_pickle(S+"/room_btc.pkl"),float); b=b[np.unique(b[:,0],return_index=True)[1]]; c=pd.Series(b[:,4]); e2=c.ewm(span=20,adjust=False).mean(); v=(c/e2-1)*100; sl=(e2/e2.shift(4)-1)*100; bt=b[:,0].astype("int64")
print("\nBTC distance to its 1h EMA20: share of hours |d|<0.1:",round((v.abs()<.1).mean(),2),"<0.25:",round((v.abs()<.25).mean(),2))
for lo,hi in((0,.05),(.05,.1),(.1,.25),(.25,.5),(.5,9)): m=(v.abs()>=lo)&(v.abs()<hi); print(f"|d| {lo}-{hi}: other side after 1h {((np.sign(v.shift(-1))!=np.sign(v))[m]).mean():.0%} · 4h {((np.sign(v.shift(-4))!=np.sign(v))[m]).mean():.0%}")
for d in(A,B): d["sl"]=sl.values[np.searchsorted(bt,d.ent_t//3600000*3600000)-1]
X=[("R under line",lambda d:d.bv20<=0),("clearly under <=-0.25",lambda d:d.bv20<=-.25),("clearly under <=-0.5",lambda d:d.bv20<=-.5),("flat |d|<0.25",lambda d:d.bv20.abs()<.25),("EMA20 falling 4h",lambda d:d.sl<0),("EMA20 falling & under",lambda d:(d.sl<0)&(d.bv20<=0)),("EMA20 falling >0.1% & under",lambda d:(d.sl<-.1)&(d.bv20<=0)),("clearly above >0.25",lambda d:d.bv20>.25)]
for n,g in X:
    print("\n",n)
    for l,d in(("151",A),("indep",B)):
        for k,m in(("all buys",g(d)),("buys>50",g(d)&(d.buy4>50))): print(f"   {l:6s}{k:9s} skip",f(d[m]),"| keep",f(d[~m]),"p",round(perm(d,m,1500),3),"|"," / ".join(f"{(m&(d.era==e)).sum()} {d[m&(d.era==e)].y.mean():+.1f}" for e in ERA))
