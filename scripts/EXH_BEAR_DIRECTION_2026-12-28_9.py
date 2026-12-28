# Study record (DECISION_LOG 867 / 868): live [BREADTH] log vs the rebuild, 60 min change. Reads the session's scratch data (SCRATCH); modules bd1 … bd14 are these files under their scratch names.
import json,time,urllib.request as U,numpy as np,pandas as pd; S=__import__("os").environ["SCRATCH"]+"/"; M5=300000
def g(u):
    r=U.urlopen("https://fapi.binance.com/fapi/v1/"+u,timeout=20); w=int(r.headers.get("x-mbx-used-weight-1m",0)); d=json.load(r)
    if w>1000: time.sleep(20)
    return d
ex={s["symbol"] for s in g("exchangeInfo")["symbols"] if s["contractType"]=="PERPETUAL" and s["quoteAsset"]=="USDT" and s["status"]=="TRADING"}
tk=sorted([(float(x["quoteVolume"]),x["symbol"]) for x in g("ticker/24hr") if x["symbol"] in ex],reverse=True)[:110]; end=int(time.time()*1000)//M5*M5; st=end-1500*M5; O={}
for _,s in tk: O[s]=g(f"klines?symbol={s}&interval=5m&startTime={st}&limit=1500"); time.sleep(.45)
grid=np.arange(st,end,M5); Q=[];L=[]
for s,k in O.items():
    d=pd.DataFrame([(int(r[0]),float(r[4]),float(r[7])) for r in k],columns=["t","c","q"]).drop_duplicates("t").set_index("t").reindex(grid); e=d.c.ffill().ewm(span=20,adjust=False).mean().values; L.append(np.r_[[np.nan]*3,(e[3:]/e[:-3]-1)*100]); Q.append(d.q.rolling(288,min_periods=250).sum().fillna(-1).values)
Q=np.stack(Q);L=np.stack(L); ix=np.argsort(-Q,0)[:50]; b=(np.take_along_axis(L,ix,0)<-.02).mean(0)*100; b[:300]=np.nan
lg=pd.read_pickle(S+"brlog.pkl"); at=lambda t:(lambda q:q.bear.iloc[-1] if len(q) else np.nan)(lg[(lg.t<=t)&(lg.t>t-600000)])
R=[]
for i in range(320,len(grid),3):
    T=grid[i]+M5; a,c=at(T+25000),at(T+25000-3600000); R.append((b[i],b[i-12],a,c))
r=pd.DataFrame(R,columns=["k","k60","l","l60"]).dropna(); dk,dl=r.k-r.k60,r.l-r.l60; print(len(r),"level corr",np.corrcoef(r.k,r.l)[0,1].round(3),"median|d| level",(r.k-r.l).abs().median().round(1),"| 60m change corr",np.corrcoef(dk,dl)[0,1].round(3),"median|d|",(dk-dl).abs().median().round(1)); print("study says easing",(dk<=-5).mean().round(2),"live says easing",(dl<=-5).mean().round(2),"agree",((dk<=-5)==(dl<=-5)).mean().round(3),"live catches",((dl<=-5)&(dk<=-5)).sum()/(dk<=-5).sum(),"false",((dl<=-5)&(dk>-5)).sum()/(dl<=-5).sum())
