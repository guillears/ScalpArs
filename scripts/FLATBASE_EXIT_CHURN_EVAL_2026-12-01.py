#!/usr/bin/env python3
"""FLATBASE_EXIT_CHURN_EVAL 2026-12-01 — the reads of reports/FLATBASE_EXIT_CHURN_2026-12-01_PREREG.md (research only). argv: the pickle FLATBASE_EXIT_CHURN_2026-12-01.py wrote"""
import sys
import numpy as np,pandas as pd
D=pd.read_pickle(sys.argv[1]);rng=np.random.default_rng(7);DAY=86400000;D["t"]=pd.to_datetime(D.te,unit="ms");D["half"]=D.t.dt.year.astype(str)+np.where(D.t.dt.month<=6,"H1","H2");D["day"]=D.te//DAY
S=2/3
def boot(x,day):
    g=pd.Series(np.asarray(x)).groupby(np.asarray(day)).agg(["sum","count"]).values;i=rng.integers(0,len(g),(4000,len(g)));return ((g[i,0].sum(1)/g[i,1].sum(1))>0).mean()
def dcr(d,x,sz):
    s=(pd.Series(np.asarray(x))*sz/100).groupby(np.asarray(d.day)).sum();r=np.arange(s.index.min(),s.index.max()+1);s=s.reindex(r,fill_value=0.);e=np.r_[1,(1+s).cumprod()];return f"DCR {(max(e[-1],1e-9)**(1/len(s))-1)*100:+.2f} DD {(e/np.maximum.accumulate(e)-1).min()*100:.0f} wd {s.min()*100:.1f}"
b,r=D[~D.real],D[D.real];b=b.sort_values("te");r=r.sort_values("te")
for nm,d in(("BT",b),("REAL20",r),("REAL batch >=11-19",r[r.t>="2026-11-19"]),("REAL master",r[r.t<"2026-11-19"])):
    for k,sc,sl in(("X5",1,10),("X8",S,15),("X8_12",10/12,12),("X6",1,10)):
        x=d[k]*sc;dl=x-d.X5;s=np.sort(dl)[::-1];c=max(1,int(len(s)*.05));print(f"{nm:18s} {k:6s} x{sc:.2f} N{len(d)} WR{(d[k]>0).mean():.0%} raw {d[k].mean():+.2f} riskeq {x.mean():+.2f} Δ {dl.mean():+.2f} wo5% {s[c:].sum()/len(s):+.2f} P {boot(dl,d.day):.2f} {dcr(d,x,.244)} | halves "+" ".join(f"{h}:{g.mean():+.2f}({len(g)})" for h,g in dl.groupby(d.half)))
    st=d[d.X5w=="STOP"];print("   live-stopped",len(st),"saved by 8/15:",(st.X8>0).sum(),"deeper raw:",(st.X8<st.X5).sum(),"deeper risk-equal:",(st.X8*S<st.X5-1e-9).sum(),"Σ risk-equal on stopped",round((st.X8*S-st.X5).sum()),"on winners: TP→STOP",round((d.X8*S-d.X5)[(d.X5w=="TP")&(d.X8w=="STOP")].sum()),"TP→TIME",round((d.X8*S-d.X5)[(d.X5w=="TP")&(d.X8w=="TIME")].sum()),"TP both",round((d.X8*S-d.X5)[(d.X5w=="TP")&(d.X8w=="TP")].sum()),"| X5 TP that X8 stops:",((d.X5w=="TP")&(d.X8w=="STOP")).sum(),"TP both",((d.X5w=="TP")&(d.X8w=="TP")).sum(), "TP->TIME",((d.X5w=="TP")&(d.X8w=="TIME")).sum())
for h,d in(("DESIGN",b[b.t<"2025-07-01"]),("HOLDOUT",b[b.t>="2025-07-01"])): print(h,len(d),round((d.X8*S-d.X5).mean(),2),"8/12",round((d.X8_12*10/12-d.X5).mean(),2))
print("\nCHURN");be=(-b.X5[b.X5<=0].mean())/(b.X5[b.X5>0].mean()-b.X5[b.X5<=0].mean());print("BE WR",round(be,3),"taker q",b.taker.quantile([.1,.5,.9]).round(3).tolist(),"vr q",b.vr.quantile([.1,.5,.9]).round(2).tolist())
Z={"CHURN buys<=.503 & vr>1.613":lambda d:(d.taker<=.503)&(d.vr>1.613),"BUYERS >.503 & vr>1.613":lambda d:(d.taker>.503)&(d.vr>1.613),"buys<=.503":lambda d:d.taker<=.503,"vr>1.613":lambda d:d.vr>1.613}
def tt(d,m,x): a,c=x[m],x[~m];return (a.mean()-c.mean())/np.sqrt(a.var()/len(a)+c.var()/len(c))
ts=[tt(b,f(b),b.X5) for f in Z.values()];ud=b.day.values;nul=[]
for _ in range(2000):
    p=rng.permutation(np.unique(ud));o=np.concatenate([np.nonzero(ud==q)[0] for q in p]);xs=pd.Series(b.X5.values[np.roll(o,rng.integers(len(o)))],index=b.index);nul.append(max(abs(tt(b,f(b),xs)) for f in Z.values()))
for (n,f),t in zip(Z.items(),ts):
    for nm,d in(("BT",b),("REAL",r)):
        m=f(d);a,c=d.X5[m],d.X5[~m];print(f"{n:28s} {nm:4s} zone {len(a)} {(a>0).mean():.0%} {a.mean():+.2f} | rest {len(c)} {(c>0).mean():.0%} {c.mean():+.2f}"+(f" t {t:+.2f} p {np.mean(np.array(nul)>=abs(t)):.2f} halves "+" ".join(f"{h}:{g[f(g)].X5.mean():+.1f}({int(f(g).sum())})" for h,g in b.groupby("half")) if nm=="BT" else ""))
dm=[abs(b.X5[f(b)].mean()-b.X5[~f(b)].mean()) for f in Z.values()];nd=[]
for _ in range(2000):
    xs=pd.Series(rng.permutation(b.X5.values),index=b.index);nd.append([abs(xs[f(b)].mean()-xs[~f(b)].mean()) for f in Z.values()])
nd=np.array(nd);print("difference in means, permutation p each (then x4)",[round(float((nd[:,i]>=dm[i]).mean()),3) for i in range(4)])
print(r[["t","pair","taker","vr","X5","X8","X5w","X8w","full"]].round(2).to_string())
print("\nvolume-ratio dose (after the read, description only)")
for a,c in((0,1.613),(1.613,3),(3,4.5),(4.5,6),(6,9)):
    x=b[(b.vr>a)&(b.vr<=c)];y=r[(r.vr>a)&(r.vr<=c)];print(f"vr {a}-{c}: BT {len(x)} {(x.X5>0).mean():.0%} {x.X5.mean():+.2f} D {x[x.te<1751328000000].X5.mean():+.2f} H {x[x.te>=1751328000000].X5.mean():+.2f} | REAL {len(y)} {(y.X5>0).mean() if len(y) else 0:.0%} {y.X5.mean():+.2f}")
g=b.sort_values("te");W=g.X5.rolling(13).mean();print("13-fill windows avg <=-4.38:",(W<=-4.38).mean(), "min",W.min(), "share <0",(W<0).mean())
