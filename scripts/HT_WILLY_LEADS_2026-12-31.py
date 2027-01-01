# Study record 2026-12-31 (DECISION_LOG 873): HT / WILLY leads deep dive, theory checks and before / after. Run from the repo root with SCRATCH = the folder of the cached study files.
import sys,numpy as np,pandas as pd; S=(__import__("os").environ.get("SCRATCH", ".") + "/"); D=86400000; rng=np.random.default_rng(5)
X=pd.read_pickle(S+"w10.pkl"); f=lambda y:f"{len(y)}·{(y>0).mean()*100:.0f}%·{y.mean():+.2f}" if len(y) else "0"
def P(q):
    g=q.groupby(q.op//D).y.agg(["sum","count"]).values
    if len(g)<4: return np.nan
    i=rng.integers(0,len(g),(4000,len(g))); return ((g[i,0].sum(1)/g[i,1].sum(1))>=0).mean()
ms=lambda s:pd.Timestamp(s).value//10**6
PR=[("25H1",ms("2025-01-01"),ms("2025-07-01")),("25H2",ms("2025-07-01"),ms("2026-01-01")),("26H1",ms("2026-01-01"),ms("2026-07-01")),("26H2",ms("2026-07-01"),ms("2026-12-01"))]
def dcr(q,a,b,m):
    n=max(1,round((b-a)/D)); r=(q.y*m/100).groupby(q.cl//D).sum().sort_index(); e=np.r_[1,np.cumprod(1+r.values)]; return f"{(e[-1]**(1/n)-1)*100:+.2f}/{(e/np.maximum.accumulate(e)-1).min()*100:.0f}/{min(0,r.min() if len(r) else 0)*100:.0f}"
m=pd.read_csv("reports/MASTER_POOL_stacked.csv",low_memory=False); m=m[m.stack_keep.astype(bool)&m.stack_pct.notna()].copy(); m["y"]=m.stack_pct.astype(float); m["op"]=pd.to_datetime(m.opened_at.str[:19]).values.astype("datetime64[ms]").astype("int64"); m["cl"]=pd.to_datetime(m.closed_at.str[:19]).values.astype("datetime64[ms]").astype("int64")
al=pd.read_csv("reports/MASTER_POOL_stacked.csv",low_memory=False,usecols=["era","opened_at","closed_at"]); sp=al.groupby("era").agg(a=("opened_at","min"),b=("closed_at","max"))
def batches(st,zf,mul):
    d=m[m.entry_strategy==st]
    for e in sorted(d.era.unique(),key=lambda x:int(x[1:]) if x[1:].isdigit() else 0)+["ALL"]:
        q=d if e=="ALL" else d[d.era==e]; z=zf(q).fillna(False)
        if e!="ALL": a,b=ms(sp.a[e][:10]),ms(sp.b[e][:10])+D
        else: a,b=ms(sp.a[d.era].min()[:10]),ms("2027-01-01")
        print(f"   {e:4} {f(q.y)} {dcr(q,a,b,mul)} → {f(q.y[~z])} {dcr(q[~z],a,b,mul)} | skipped {f(q.y[z])} | unread {int(q.entry_pair_volume_24h_usd.isna().sum())}")
def bt(q,z,mul):
    for n,a,b in PR+[("ALL",ms("2025-02-03"),ms("2026-11-18"))]:
        k=(q.op>=a)&(q.op<b); print(f"   {n} {f(q.y[k])} {dcr(q[k],max(a,ms('2025-02-03')),min(b,ms('2026-11-18')),mul)} → {f(q.y[k&~z])} {dcr(q[k&~z],max(a,ms('2025-02-03')),min(b,ms('2026-11-18')),mul)} | skipped {f(q.y[k&z])}")
def leg(q,c,cuts,lab):
    b_=np.digitize(q[c],cuts); print("  ",lab," ".join(f"[{'<' if i==0 else cuts[i-1]}{'' if i==0 else '+' if i==len(cuts) else '-'}{cuts[i] if i<len(cuts) else ''}] {f(q.y[b_==i])}" for i in range(len(cuts)+1)))
h=X[X.s=="HT"].reset_index(drop=True); z=(h.vol24<130e6)&(h.e50slope12<1.5); print("##### HT"); batches("FRENZY_WILLY_HT",lambda q:(q.entry_pair_volume_24h_usd<130e6)&(q.entry_ema50_slope<1.5),1.4625); bt(h,z,1.4625); print("  P(zone>=0)",P(h[z]))
h["volM"]=h.vol24/1e6; leg(h,"volM",[50,80,130,200,400],"H1 volume"); leg(h,"e50slope12",[.5,1,1.5,2.5,4],"H1 EMA50 rise")
for lo,hi in((0,130),(130,1e9)): leg(h[(h.volM>=lo)&(h.volM<hi)],"e50slope12",[1,1.5,2.5],f"rise inside vol {lo}-{hi}")
R=lambda q,t:f"{(q.mfe>=t).mean()*100:.0f}%"
print("   H2 reached +1/+2/+3/+5: zone",*[R(h[z],t) for t in(1,2,3,5)],"rest",*[R(h[~z],t) for t in(1,2,3,5)],"median min to loss",h.mins[z&(h.y<0)].median(),h.mins[~z&(h.y<0)].median())
for c in("rng24","up24","off24","coin_atrp_5m","coin_ret12_5m"):
    md=h[c].median(); print(f"   H3 {c} low: zone {f(h.y[z&(h[c]<=md)])} rest {f(h.y[~z&(h[c]<=md)])} | high: zone {f(h.y[z&(h[c]>md)])} rest {f(h.y[~z&(h[c]>md)])}")
def conc(q): s=q.y.groupby(q.pair.astype(str)).sum(); d_=q.y.groupby(q.op//D).sum(); return f"worst coin {s.min()/q.y.sum()*100:.0f}% of loss ({s.idxmin()}), worst day {d_.min()/q.y.sum()*100:.0f}%"
print("   conc",conc(h[z]))
a=pd.read_pickle(S+"w6.pkl"); tr={}
for p,t in zip(h.pair.astype(str),h.op): tr.setdefault(p,[]).append(t)
a["tr"]=[any(abs(t-x)<=6*3600000 for x in tr.get(p,[])) for p,t in zip(a.pair,a.op)]; a=a[~a.tr&(a.FS|a.NH|a.BU)].sort_values("op"); last={};k=[]
for p,t in zip(a.pair,a.op): ok=t-last.get(p,0)>=D; k.append(ok); last[p]=t if ok else last[p]
a=a[k]; a["volM"]=a.vol24/1e6; print("   H4 refused",f(a.y)); leg(a,"volM",[50,80,130,200,400],"volume"); leg(a,"e50slope12",[.5,1,1.5,2.5,4],"rise")
e=X[X.s=="ENCORE"].assign(volM=lambda q:q.vol24/1e6); leg(e,"e50slope12",[1,2.5,4],"ENCORE rise")
w=X[X.s=="WILLY"].reset_index(drop=True); z=(w.btc_adx_5m>25)&(w.gap1350px<5); print("##### WILLY"); batches("FRENZY_WILLY",lambda q:(q.entry_btc_adx>25)&(q.entry_pair_ema20_ema50_gap_pct<5),.9140625); bt(w,z,.9140625); print("  P(zone>=0)",P(w[z]),conc(w[z]))
leg(w,"btc_adx_5m",[15,20,25,30,40],"W1 BTC ADX"); leg(w,"gap1350px",[1.5,2.5,3.5,5,8],"W3 coin gap"); leg(w[w.btc_adx_5m<=25],"gap1350px",[2.5,5],"gap, BTC calm"); leg(w[w.btc_adx_5m>25],"gap1350px",[2.5,5],"gap, BTC strong")
up=w.btc_di_5m>0
for n,v in(("up",up),("down",~up)): print(f"   W2 BTC strong {n}: zone {f(w.y[z&v])} | all ADX>25 {f(w.y[(w.btc_adx_5m>25)&v])} vs ADX<=25 {f(w.y[(w.btc_adx_5m<=25)&v])}"," ".join(f"{a_} {f(w.y[z&v&(w.op>=b_)&(w.op<c_)])}" for a_,b_,c_ in PR))
print("   reached +1/+2/+4: zone",*[R(w[z],t) for t in(1,2,4)],"rest",*[R(w[~z],t) for t in(1,2,4)])
for s in("HT","ENCORE"): q=X[X.s==s]; leg(q,"btc_adx_5m",[20,25,30],f"W4 {s} BTC ADX"); zz=(q.btc_adx_5m>25)&(q.gap1350px<5); print(f"      zone {f(q.y[zz])} rest {f(q.y[~zz])}")
r=pd.read_pickle(S+"w10e.pkl"); r["y"]=r.pct
for n,q in(("plain WILLY route",r[r.route=="FULL"]),("HT route",r[r.route=="HT"]),("plain, vol>=20M",r[(r.route=="FULL")&(r.vol24_red>=20e6)])):
    zz=(q.btc_adx_5m>25)&(q.gap1350px<5); Y=q.y.values; u,i=np.unique(q.op//D,return_inverse=True); g=[np.flatnonzero(i==j) for j in range(len(u))]; mm=zz.values; ob=Y[mm].mean()-Y[~mm].mean(); pp=np.mean([(lambda y:y[mm].mean()-y[~mm].mean())(Y[np.concatenate([g[j] for j in rng.permutation(len(u))])])<=ob for _ in range(1000)])
    print(f"   W5 {n}: zone {f(q.y[zz])} rest {f(q.y[~zz])} diff p {pp:.3f}"," ".join(f"{a_} {f(q.y[zz&(q.op>=b_)&(q.op<c_)])} v {q.y[~zz&(q.op>=b_)&(q.op<c_)].mean():+.2f}" for a_,b_,c_ in PR)); leg(q,"btc_adx_5m",[20,25,30],"     ADX"); leg(q,"gap1350px",[1.5,2.5,5],"     gap")
# only-gap alternative for WILLY, profit view
for c in(2,2.5,3,3.5,5): k=w.gap1350px>=c; A=(ms("2025-02-03"),ms("2026-11-18")); print(f"   WILLY only gap>={c}: {f(w.y[k])} {dcr(w[k],*A,.914)} (all {dcr(w,*A,.914)})"," ".join(f"{a_} {f(w.y[k&(w.op>=b_)&(w.op<c_)])}" for a_,b_,c_ in PR)); batches("FRENZY_WILLY",lambda q:q.entry_pair_ema20_ema50_gap_pct<c,.914) if c==5 else None
