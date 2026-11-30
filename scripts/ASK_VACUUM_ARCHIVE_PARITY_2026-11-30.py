#!/usr/bin/env python3
"""ASK_VACUUM: the archive 0.2 % / 1 % depth at the recorder's seen H4 triggers, split by recorder reach (writes seen_z2.pkl for ASK_VACUUM_DEEP). Already-seen rows only. Research only."""
import os,numpy as np,pandas as pd,datetime as dt
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))); D="reports/ASK_VACUUM_BT_2026-11-30_data/"
z=pd.read_pickle(D+"seen_z.pkl"); MIN=60000
def tick(s,d):
    f=f"{D}k1m/{s}/{d}.npz"
    if not os.path.exists(f): return np.nan
    k=np.load(f)
    if int(k["n"])==0: return np.nan
    v=np.unique(np.concatenate([k[c][np.isfinite(k[c])] for c in "ohlc"])); g=np.diff(v); g=g[g>v[0]*1e-9]
    return g.min()/np.nanmedian(k["c"])*100
def ser(s,d,k):
    f=f"{D}book/{s}/{d}.npz"
    if not os.path.exists(f): return np.full(1440,np.nan)
    x=np.load(f); return x[k].astype(float) if int(x["n"])==1 else np.full(1440,np.nan)
r=[]
for i,t in z.iterrows():
    d=pd.Timestamp(t.minute,unit="ms"); day=d.date(); m=d.hour*60+d.minute; pv=(day-dt.timedelta(days=1)).isoformat(); o={}
    for k in ("a02","a1","b02","b1"):
        a=np.concatenate([ser(t.pair,pv,k),ser(t.pair,day.isoformat(),k)]); j=1440+m; md=np.nanmedian(a[j-1440:j]) if np.isfinite(a[j-1440:j]).sum()>60 else np.nan; o[k+"_r"]=np.nanmin(a[max(j-1,0):j+2])/md if np.isfinite(a[j-1:j+2]).any() else np.nan; o[k]=a[j]
    o["tick"]=tick(t.pair,day.isoformat()); r.append(o)
z=pd.concat([z.reset_index(drop=True),pd.DataFrame(r)],axis=1)
z["sl"]=(z.eaten>=3.64)&(z.rb_ask_usd_05>=6000)
for nm,q in (("20: sleeve deep",z.sl&z.deep),("23: sleeve shallow",z.sl&~z.deep),("all deep",z.deep),("all shallow",~z.deep)):
    g=z[q]; print(nm,len(g),g[["a02_r","a1_r","tick","a02","a1","rb_ask_usd_05","rb_reach_ask_pct"]].median().round(3).to_dict(), "a02_r<.35",(g.a02_r<.35).mean().round(2),"a1_r<.5",(g.a1_r<.5).mean().round(2))
print(z.groupby(pd.cut(z.tick,[0,.003,.01,.02,.05,9])).net24.agg(["size","mean"]).round(2)); print(z[z.sl].groupby(pd.cut(z[z.sl].tick,[0,.003,.01,.02,.05,9])).agg(n=("net24","size"),avg=("net24","mean"),deep=("deep","mean")).round(2))
print(z[z.sl].groupby(z[z.sl].a02_r<.35).net24.agg(["size","mean"]));print(z[z.sl].groupby(z[z.sl].a1_r<.5).net24.agg(["size","mean"])); z.to_pickle(D+"seen_z2.pkl")
print(z[z.sl&z.deep][["pair","day","net24","a02_r","a1_r","tick","eaten","rb_ask_usd_05","a02","a1"]].round(2).to_string())
