#!/usr/bin/env python3
"""HT_NEAR_HIGH_REBUILD 2026-12-01 (DECISION_LOG 678) — the 0.7–1.4 % slice on a second, independent rebuild (signals of scripts/ENCORE_OOS_2026-12-01.py) beside the audit
backtest; FAILED_SPIKE and BURST passed, HT +6 / −4 / 24 h. argv: scratch folder (enc_DEV_S.pkl, enc_OOS_S.pkl, ht65.pkl)"""
import sys,os,importlib,warnings,numpy as np,pandas as pd
warnings.filterwarnings("ignore");R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));W=sys.argv[1];sys.path[:0]=[R+"/scripts",R];sys.argv=["x",W+"/htmoon.pkl"]
HM=importlib.import_module("HT_MOONSHOT_2026-11-29");C=HM.C;MIN,HR,DAY=60000,3600000,86400000;rng=np.random.default_rng(1)
A=pd.read_csv(R+"/reports/HT_BLOCKERS_AUDIT_2026-11-27.csv");A=A[A.net.notna()&~A.FS.astype(bool)&~A.BU.astype(bool)].copy();A["dipx"]=A.dip
res=[]
def price(S,lbl):
    out=[]
    for r in S.itertuples():
        a=C.k1m(r.pair,r.te-6*HR,r.te+24*HR+MIN)
        if a is None or not len(a["t"]): continue
        g=C.grid(a,r.te-6*HR,min(r.te+24*HR+MIN,int(a["t"][-1])+MIN));i=int(np.searchsorted(g["t"],r.te))
        if i>=len(g["t"]) or not g["present"][i]: continue
        live=float(g["o"][i]);E=live*1.001;ft,fr=C.funding(r.pair);z={k:g[k][i:] for k in "tohlc"};z["fund"]=C.fund_cum(z["t"],z["o"],E,1,ft,fr,r.te);w,j,n=HM.base(z,E,24,6.0);
        # +20s/+60s later entry & no slip sensitivities
        out.append(dict(pair=r.pair,te=r.te,R=r.R,dip=(1-live/r.H)*100,hi_prev=float(z["h"][0]),net=n,w=w,fut=bool(len(ft))))
    d=pd.DataFrame(out);d["src"]=lbl;return d
P=[]
for nm in("DEV","OOS"):
    S=pd.read_pickle(f"{W}/enc_{nm}_S.pkl");S=S[(S.vs_vwap>0)&(S.BU!=True)];S=S[~(S.R<1)];P.append(price(S,nm))
D=pd.concat(P);D.to_pickle(W+"/nh_second.pkl")
def s(g):
    if len(g)<1: return "0"
    u=g.groupby(g.te//DAY).net.agg(["sum","count"]).values;i=rng.integers(0,len(u),(3000,len(u)));b=u[i,0].sum(1)/u[i,1].sum(1);return f"{len(g)} · {(g.net>0).mean():.0%} · {g.net.mean():+.2f} [{np.percentile(b,5):+.2f},{np.percentile(b,95):+.2f}]"
print("FIRST machine (audit csv)");B=[(-9,.0),(0,.7),(.7,1.4),(1.4,2.1),(2.1,3),(3,99)]
for a,b in B: print(a,b,s(A[(A.dip>=a)&(A.dip<b)]))
for h,g in A.groupby("half"): print("  half",h,"slice",s(g[(g.dip>=.7)&(g.dip<1.4)]),"| kept",s(g[g.dip>=1.4]))
for nm in("DEV","OOS"):
  for cl,m in(("R>=1",D.R>=1),("R>=1/unk",~(D.R<1))):
    d=D[(D.src==nm)&m];print("SECOND",nm,cl)
    for a,b in B: print("  ",a,b,s(d[(d.dip>=a)&(d.dip<b)]))
# agreement on shared rows
m=A.merge(D[D.src=="DEV"],on=["pair","te"],suffixes=("","2"));print("shared",len(m),"dip diff med",(m.dip-m.dip2).abs().median().round(4),"p95",(m.dip-m.dip2).abs().quantile(.95).round(2),"net diff",(m.net-m.net2).abs().median().round(3),"slice agree",(((m.dip>=.7)&(m.dip<1.4))==((m.dip2>=.7)&(m.dip2<1.4))).mean().round(3))
k=set(zip(m.pair,m.te));only1=A[[x not in k for x in zip(A.pair,A.te)]];d2=D[(D.src=="DEV")&(D.R>=1)];only2=d2[[x not in k for x in zip(d2.pair,d2.te)]]
sl=lambda g:g[(g.dip>=.7)&(g.dip<1.4)];print("slice: shared",s(sl(m[["te","dip","net"]])),"only first",s(sl(only1)),"only second",s(sl(only2)));
u=pd.concat([A[["pair","te","dip","net"]],only2[["pair","te","dip","net"]]]);print("UNION slice",s(sl(u)),"kept",s(u[u.dip>=1.4]))
