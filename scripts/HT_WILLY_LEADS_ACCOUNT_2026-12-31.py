# Study record 2026-12-31 (DECISION_LOG 873): HT / WILLY leads: volume alone, definitions of stretched, whole account. Run from the repo root with SCRATCH = the folder of the cached study files.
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


h=X[X.s=="HT"].reset_index(drop=True); A=(ms("2025-02-03"),ms("2026-11-18"))
a=pd.read_pickle(S+"w6.pkl"); tr={}
for p,t in zip(h.pair.astype(str),h.op): tr.setdefault(p,[]).append(t)
a["tr"]=[any(abs(t-x)<=6*3600000 for x in tr.get(p,[])) for p,t in zip(a.pair,a.op)]; a=a[~a.tr&(a.FS|a.NH|a.BU)].sort_values("op"); last={};k=[]
for p,t in zip(a.pair,a.op): ok=t-last.get(p,0)>=D; k.append(ok); last[p]=t if ok else last[p]
a=a[k].reset_index(drop=True)
def dp(q,zz,n=3000):
    Y=q.y.values; u,i=np.unique(q.op//D,return_inverse=True); g=[np.flatnonzero(i==j) for j in range(len(u))]; mm=np.asarray(zz); ob=Y[mm].mean()-Y[~mm].mean(); c=0
    for _ in range(n): y=Y[np.concatenate([g[j] for j in rng.permutation(len(u))])]; c+=(y[mm].mean()-y[~mm].mean())<=ob
    return c/n
if sys.argv[1]=="HT":
    for v in(100e6,130e6,150e6):
        z=h.vol24<v; q=a.vol24<v; print(f"## HT vol<{v/1e6:.0f}M"); batches("FRENZY_WILLY_HT",lambda q_:q_.entry_pair_volume_24h_usd<v,1.4625); bt(h,z,1.4625); print("   P(zone>=0)",P(h[z]),"diff p",dp(h,z))
        print("   refused: zone",f(a.y[q]),"rest",f(a.y[~q]),"P",P(a[q]),"diff p",dp(a,q)," ".join(f"{n} {f(a.y[q&(a.op>=x)&(a.op<y)])} v {f(a.y[~q&(a.op>=x)&(a.op<y)])}" for n,x,y in PR))
        fq=(a.btc_adx_1h<=20)&(a.rng24<=40); print("   refused, flat-quiet out: zone",f(a.y[q&~fq]),"rest",f(a.y[~q&~fq]),"diff p",dp(a[~fq].reset_index(drop=True),q[~fq].values))
    # account
    w1=pd.read_pickle(S+"wl1.pkl"); w1=w1[~w1.src.isin(["B28","LIVE"])].rename(columns=dict(te="op",ex="cl"))[["pair","op","cl","y"]].assign(s="EXH"); T=pd.concat([X[["s","pair","op","cl","y","vol24"]],w1],ignore_index=True); T["op"]=T.op.astype("int64"); T["cl"]=T.cl.astype("int64"); T=T[(T.op>=A[0])&(T.op<A[1])]
    MU={"HT":1.4625,"WILLY":.9140625,"EXH":.609375,"DIST":.609375,"ENCORE":.609375}
    def book(q):
        q=q.sort_values("op");o=[];k=[]
        for p,x,c in zip(q.pair.astype(str),q.op,q.cl):
            o=[(i,j) for i,j in o if j>x]; ok=len(o)<4 and all(i!=p for i,_ in o); k.append(ok); o+=[(p,c)] if ok else []
        q=q[np.array(k,bool)]; r=(q.y*q.s.map(MU)/100).groupby(q.cl//D).sum().sort_index(); e=np.r_[1,np.cumprod(1+r.values)]; return f"{len(q)} {(e[-1]**(1/653)-1)*100:+.2f}/{(e/np.maximum.accumulate(e)-1).min()*100:.0f}/{r.min()*100:.0f}"
    for v in(100e6,130e6,150e6): print("account",v/1e6,book(T),"->",book(T[~((T.s=="HT")&(T.vol24<v))]))
    for e,(x,y) in dict(B28=("2026-11-18","2026-12-22"),B29=("2026-12-22","2027-01-01")).items():
        N={"FRENZY_WILLY_HT":"HT","FRENZY_WILLY":"WILLY","EXHAUSTION_SHORT":"EXH","DISTRIBUTION_SHORT":"DIST","ENCORE_LONG":"ENCORE"}; q=m[(m.era==e)&m.entry_strategy.isin(N)].copy(); q["s"]=q.entry_strategy.map(N); q["u"]=q.y*q.s.map(MU); z=(q.s=="HT")&(q.entry_pair_volume_24h_usd<130e6); print("account",e,dcr(q.assign(y=q.u),ms(x),ms(y),1),"->",dcr(q.assign(y=q.u)[~z],ms(x),ms(y),1))
else:
    w=X[X.s=="WILLY"].reset_index(drop=True); r=pd.read_pickle(S+"w10e.pkl"); r["y"]=r.pct; r=r[(r.route=="FULL")&r.coin_atrp_5m.notna()].reset_index(drop=True)
    for q in(w,r): q["gapATR"]=q.gap1350px/q.coin_atrp_5m
    for c,n in dict(gap1350px="EMA13-50 gap %",gap520="EMA5-20 gap %",coin_vs20_5m="price over 5m EMA20 %",coin_vs20_1h="price over 1h EMA20 %",e50slope12="EMA50 rise 1h %",coin_rsi_5m="RSI 5m",coin_rsi_1h="RSI 1h",rng24="24h range %",up24="up from 24h low %",coin_ret12_5m="1h return %",gapATR="EMA13-50 gap / ATR").items():
        md=w[c].median(); A_=w.btc_adx_5m>25; B_=r.btc_adx_5m>25; z=A_&(w[c]<md); q=B_&(r[c]<md)
        print(f"{n:22} <{md:.2f}: kept strongBTC&low {f(w.y[z])} high {f(w.y[A_&~z])} | calm low {f(w.y[~A_&(w[c]<md)])} high {f(w.y[~A_&(w[c]>=md)])} || refused low {f(r.y[q])} high {f(r.y[B_&~q])} | WILLY {dcr(w,*A,.914)} -> {dcr(w[~z],*A,.914)} p {dp(w,z,800):.3f} ref p {dp(r,q,300):.3f}")
    for c in(4,5,6): z=w.gap1350px<c; print("gap<",c,"share of kept",round(z.mean(),2))

