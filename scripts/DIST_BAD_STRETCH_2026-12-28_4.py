# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,os; S=os.environ["SCRATCH"]; sys.path.insert(0,S); import numpy as np,pandas as pd; DD=86400000
def pa(a):
    import fe; p,te=a
    try:
        x=fe.C.k1m(p,te,te+DD); t,oo,h,l=(np.asarray(x[k]) for k in("t","o","h","l")); k=(t>=te)&(t<te+DD); oo,h,l=oo[k],h[k],l[k]; E=oo[0]; s=np.nonzero(h>=E*1.06)[0]
        if not len(s): return (np.nan,)*2
        n=s[0]; return (1-l[n+1:].min()/E)*100,(h[n:].max()/E-1)*100
    except Exception: return (np.nan,)*2
if __name__=="__main__":
    from multiprocessing import Pool; q=pd.read_pickle(S+"/dq.pkl"); q=q[q.y<0]
    with Pool(5) as P: z=np.array(P.map(pa,list(zip(q.pair,q.te.astype("int64"))),chunksize=8),float)
    for n,m in(("window",q.w.values),("outside",~q.w.values)): k=m&np.isfinite(z[:,0]); print(n,"stopped at +6%",k.sum(),"of losers",m.sum(),"| AFTER the stop fell >=5% under entry within 24h",(z[k,0]>=5).mean().round(2),"| highest above entry median",np.median(z[k,1]).round(1))
    sys.argv=["x",S]; ns={}; import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): exec(open(S+"/adx6.py").read().split('print("@@@")')[0],ns)
    H=3600000; bc,ec,r,b,at,r24=[ns[k] for k in("bc","ec","r","b","at","r24")]; v7=lambda te:(lambda h:(bc.reindex(h).values/bc.reindex(h-168*H).values-1)*100)(np.asarray(te).astype("int64")//H*H-H); F=lambda y:f"{len(y)}·{(y>0).mean():.0%}·{y.mean():+.2f}" if len(y) else "0"
    qq=pd.read_pickle(S+"/dq.pkl"); print("parity 7d",np.nanmedian(np.abs(v7(qq.te)-qq.btc_ret168h)).round(3))
    te=ns["te15"]; k=~((at(ns["I1"],1,te).adx.values<=20)&(r24(ec,te)<=-.5)); v=v7(te); y=r.y.values
    for bb in("B28","LIVE"): m=(r.b==bb).values&k; print(bb,"all",F(y[m]),"BTC7d>=3",F(y[m&(v>=3)]),">=5",F(y[m&(v>=5)]),">=10",F(y[m&(v>=10)]),"<3",F(y[m&(v<3)]))
    v=v7(b.entry_ms.values); y=b.net_LIVE.values; print("refused signals >=5",F(y[v>=5]),">=8",F(y[v>=8]),">=10",F(y[v>=10]),"<5",F(y[v<5]))
