# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,os; S=os.environ["SCRATCH"]; sys.path.insert(0,S); import fe,numpy as np,pandas as pd,json,urllib.request as U,time
from multiprocessing import Pool
C,MIN,DAY,FEE=fe.C,fe.MIN,fe.DAY,fe.FEE
d=pd.read_pickle(S+"/fe3.pkl"); te=pd.read_pickle(S+"/room_d.pkl")[["pair","ent_t","te"]]; d=d.drop(columns=[c for c in d if c.startswith("te")]).merge(te,on=["pair","ent_t"]); G=d[d.age>=90]
def loc(a):
    p,t0,et,ch=a; x=C.k1m(p,t0-2*DAY,t0+10*DAY); x=C.grid(x,max(t0-2*DAY,int(x["t"][0])),min(t0+10*DAY,int(x["t"][-1])+MIN)); t,h,l,o,c=(x[k] for k in("t","h","l","o","c")); q=int(np.searchsorted(t,et)); E=o[q]*1.001; A=E*1.15; z=np.nonzero(h[q:q+7200]>=A)[0]
    if not len(z): return None
    a=q+z[0]; L=E*(105+FEE)/(100-FEE); w=np.nonzero(l[a+1:q+7200]<=L)[0]; b=a+1+w[0] if len(w) else -1
    return dict(pair=p,ent_t=et,ch=ch,E=E,A=A,L=L,arm_t=int(t[a]),arm_low=l[a],same_min=bool(l[a]<=L),ex_t=int(t[b]) if b>0 else 0,ex_open=o[b] if b>0 else 0,ex_low=l[b] if b>0 else 0,nxt_o=o[b+1] if b>0 else 0)
if __name__=="__main__":
    with Pool(5) as P: r=[x for x in P.map(loc,[(z.pair,int(z.te),int(z.ent_t),abs(z["L15>5"]-z.TODAY)>.01) for _,z in G.iterrows()]) if x]
    r=pd.DataFrame(r); r.to_pickle(S+"/tk.pkl"); print("reach +15:",len(r),"changed",r.ch.sum(),"arming minute low <= stop level:",r.same_min.sum()); print(r[r.ch|r.same_min][["pair","ch","arm_t","ex_t","same_min"]].assign(a=lambda k:pd.to_datetime(k.arm_t,unit="ms"),x=lambda k:pd.to_datetime(k.ex_t,unit="ms")).drop(columns=["arm_t","ex_t"]).to_string())
    for p,t in((r[r.ch].pair.iloc[0],r[r.ch].arm_t.iloc[0]),(r[r.ch].pair.iloc[-1],r[r.ch].arm_t.iloc[-1])):
        try: q=U.urlopen(f"https://fapi.binance.com/fapi/v1/aggTrades?symbol={p}&startTime={t}&endTime={t+59999}&limit=1000",timeout=15); j=json.load(q); print(p,"api trades",len(j),j[:1],"w",q.headers.get("X-MBX-USED-WEIGHT-1M"))
        except Exception as e: print(p,"ERR",e,getattr(e,"read",lambda:b"")()[:150])
