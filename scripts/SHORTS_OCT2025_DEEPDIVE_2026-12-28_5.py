# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su1 import *; import os
a=pd.read_pickle(S+"/od4.pkl"); W0,W1=[int(pd.Timestamp(t).value//10**6) for t in("2025-10-01","2025-10-09")]
import fe
if os.path.exists(S+"/supply.pkl"):
    o=pd.read_pickle(S+"/supply.pkl"); cs={}
    for p,v in o.items():
        if isinstance(v,dict):
            for k in v:
                if "irculat" in k and float(v[k] or 0)>0: cs[p]=float(v[k])
    ent=a.Q24*0; pr=[]
    from concurrent.futures import ProcessPoolExecutor
    def px(z):
        try: x=fe.C.k1m(z[0],z[1]-120000,z[1]+120000); return float(np.asarray(x["o"])[0])
        except Exception: return np.nan
    a["px"]=[px((p,int(t))) if p in cs else np.nan for p,t in zip(a.pair,a.op)]; a["mcap"]=a.pair.map(cs)*a.px; a["turn"]=a.Q24/a.mcap; a["turn1h"]=a.Q1/a.mcap; print("mcap read",a.mcap.notna().groupby([a.s,a.w]).mean().round(2).to_dict())
a["share1h"]=a.Q1/a.Q24
F=[c for c in("Q24","Q1","share1h","mcap","turn","turn1h","rng1m60","rng1m24","hr1","maxup6h") if c in a]
for s_ in("DIST","EXH"):
    b=a[(a.s==s_)&a.Q24.notna()].reset_index(drop=True); y=b.y.values; w=b.w.values; te=b.op.values; print("\n##",s_,"median week / other:",{c:(float(f"{b[c][w].median():.3g}"),float(f"{b[c][~w].median():.3g}"),"pctile",round(b[c].rank(pct=True)[w].median(),2)) for c in F})
    for c in F:
        v=b[c]; e=v.quantile([0,.2,.4,.6,.8,1]).values; q5=np.clip(np.searchsorted(e[1:-1],v.values,side="right"),0,4).astype(float); q5[v.isna()]=np.nan
        print(f"{c:8} edges {[float(f'{x:.3g}') for x in e[1:-1]]} OUT by fifth",[f"{(y[(q5==k)&~w]>0).mean():.0%} {y[(q5==k)&~w].mean():+.2f}" for k in range(5)],"| WEEK",[g(y[(q5==k)&w]) for k in range(5)])
    if "mcap" in a:
        print("volume x mcap (thirds), OUT | WEEK"); 
        vq=pd.qcut(b.Q24,3,labels=False); mq=pd.qcut(b.mcap,3,labels=False)
        for i in range(3): print("  vol",i,[g(y[((vq==i)&(mq==j)).values&~w])+" | "+g(y[((vq==i)&(mq==j)).values&w]) for j in range(3)])
a.to_pickle(S+"/od5.pkl")
