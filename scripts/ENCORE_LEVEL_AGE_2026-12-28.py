import pandas as pd,numpy as np,sys,json,time,os,urllib.request as U
S=sys.argv[1]; D=86400000; rng=np.random.default_rng(1)
d=pd.read_pickle(S+"/room_d.pkl"); e=pd.read_pickle(S+"/es3.pkl")[["pair","ent_t","1h EMA20"]].rename(columns={"1h EMA20":"y"})
d=d.merge(e,on=["pair","ent_t"],how="left"); assert len(d)==151 and d.y.notna().all(); d=d[["pair","ent_t","era","y","E","be"]]
B=pd.read_csv("reports/BASELINE28_batch1118-1222_orders.csv",low_memory=False); B=B[B.entry_strategy=="ENCORE_LONG"]; b=[(r.pair,int(pd.Timestamp(r.opened_at).timestamp()*1000),"B28",np.nan,float(r.entry_price),np.nan) for r in B.itertuples()]
b.append(("SKYAIUSDT",1798305307000,"LIVE",-10.2,.115315,27.7)); r=pd.DataFrame(b,columns=d.columns)
W=pd.read_pickle(S+"/we_F.pkl"); W=W[(W.s=="E")&(W.b=="B28")]
c=S+"/lvl_1d.json"; K=json.load(open(c)) if os.path.exists(c) else {}
def get(p):
    if p in K: return
    out=[];st=1546300800000
    while 1:
        q=U.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol={p}&interval=1d&startTime={st}&limit=1500",timeout=15); u=int(q.headers.get("X-MBX-USED-WEIGHT-1M",0)); x=json.load(q); out+=[[int(z[0]),float(z[2])] for z in x]
        if u>900: time.sleep(30)
        if len(x)<1500: break
        st=int(x[-1][0])+D
    K[p]=out; time.sleep(.12)
for p in sorted(set(d.pair)|set(r.pair)):
    try: get(p)
    except Exception as x: print("ERR",p,x); K.pop(p,None)
json.dump(K,open(c,"w"))
def hr(p,t):
    x=json.load(U.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol={p}&interval=1h&endTime={t//3600000*3600000-1}&limit=15",timeout=15)); h=np.array([[float(v) for v in z[1:5]] for z in x]); return np.mean([max(h[i,1]-h[i,2],abs(h[i,1]-h[i-1,3]),abs(h[i,2]-h[i-1,3])) for i in range(1,15)])
for i in r.index[r.be.isna()]:
    r.loc[i,"be"]=5*hr(r.pair[i],r.ent_t[i])/r.E[i]*100; m=W[(W.pair==r.pair[i])&((W.te-r.ent_t[i]).abs()<180000)]; r.loc[i,"y"]=m.y.iloc[0] if len(m) else np.nan
def age(o):
    k=K.get(o.pair) or []; L=o.E*(1+o.be/100); t0=o.ent_t//D*D; k=[z for z in k if z[0]<t0]
    if not k or not np.isfinite(L): return pd.Series(dict(age=np.nan,hist=np.nan))
    a=[z[0] for z in k if z[1]>=L]; return pd.Series(dict(age=(t0-a[-1])/D if a else np.inf,hist=(t0-k[0][0])/D))
d=pd.concat([d,d.apply(age,axis=1)],axis=1); r=pd.concat([r,r.apply(age,axis=1)],axis=1); print("unscored",d.age.isna().sum(),d[d.age.isna()].pair.unique())
d["fin"]=np.isfinite(d.age); ERA=["2021-24","2025","2026"]; print(d.era.astype(str).value_counts().to_dict()); d["era"]=pd.to_datetime(d.ent_t,unit="ms").dt.year.map(lambda y:"2021-24" if y<2025 else str(y)); print(d.era.value_counts().to_dict())
f=lambda q:f"{len(q):3d} {(q.y>0).mean() if len(q) else 0:4.0%} {q.y.mean():+6.2f} med{q.y.median():+5.1f} big{(q.y>=30).sum()}"
def dcr(q,a,X=.609375):
    day=a.ent_t//D; g=(q.y*X/100).groupby(q.ent_t//D).sum().reindex(range(day.min(),day.max()+1),fill_value=0).values; w=np.r_[1,np.cumprod(1+g)]; return f"{(w[-1]**(1/len(g))-1)*100:+.2f} DD{(w/np.maximum.accumulate(w)-1).min()*100:.0f}"
def show(n,m):
    x,k=d[m],d[~m]; o=x.y.mean()-k.y.mean(); g=d.groupby("era").groups; y=d.y.values; mv=m.values; P=0
    for _ in range(3000):
        z=y.copy()
        for ii in g.values(): z[ii]=rng.permutation(z[ii])
        P+=z[mv].mean()-z[~mv].mean()<=o
    print(f"\n{n}: IN {f(x)} | OUT {f(k)} | p {P/3000:.2f}");
    for E in ERA: a=d.era==E; print("  ",E,"in",f(d[m&a]),"| out",f(d[~m&a]),"|",dcr(d[a],d[a]),"->",dcr(d[~m&a],d[a]))
show("AGE>=180",(d.age>=180)&d.fin)
for c0 in(90,120,270,365): show(f"AGE>={c0}",(d.age>=c0)&d.fin)
show("NEVER",(~d.fin)&d.age.notna()); show(">=180 or NEVER",d.age>=180)
print("\nbuckets");
for lo,hi in((0,7),(7,30),(30,90),(90,180),(180,365),(365,1e9)): print(lo,hi,f(d[(d.age>=lo)&(d.age<hi)]))
print("reached level (net>=? proxy) share y>0 above; REAL\n",r.assign(when=pd.to_datetime(r.ent_t,unit="ms")).drop(columns=["ent_t"]).round(3).to_string())
