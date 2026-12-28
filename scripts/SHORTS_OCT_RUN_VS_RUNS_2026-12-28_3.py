# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
src=open(__import__("sys").argv[1]+"/or2.py").read().split("V=dict(")[0]; exec(src)
X=build("DIST",D_); y=X.y.values; op=X.op.values; wk=(op>=W0)&(op<W1); o1=op<B0; r24=X.ret24h_pct.values
b=pd.read_pickle("reports/DIST_WL_2026-11-18_data/base.pkl"); b=b[(b.rsi1h<74.07)&b.net_LIVE.notna()]; bo=b.entry_ms.values.astype("int64"); by=b.net_LIVE.values; br=b["ret24h_pct"].values if "ret24h_pct" in b else None; print("refused has ret24h",br is not None,len(b),"range",pd.to_datetime([bo.min(),bo.max()],unit="ms"))
a=A[(A.s=="DIST")&(A.op>=Q0)]; key={(p,o):i for i,p,o in zip(a.index,a.pair,a.op)}; aid=np.array([key.get((p,o),-1) for p,o in zip(X.pair,X.op)]); print("matched",(aid>=0).mean())
def acc2(drop):
    o=[]
    for n,(a_,b_) in LIM.items(): x=A[(A.op>=a_)&(A.op<b_)&~A.index.isin(drop)]; k,e,_=book(x); i=ind(e,a_,b_); o.append(f"{n} {len(k)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    return " · ".join(o)
z14=N["nath"].astype(float).rolling(336,min_periods=1).max()>0
Zs=dict(rally=mk(),r3=mk(3),r7=mk(7),h10=mk(5,10),noD1=mk(5,5,False),new_high14=z14,any_market=pd.Series(True,index=U.index)); print("today",acc2([]))
for n,z in Zs.items():
    r=on(z.astype(bool),op); rb=on(z.astype(bool),bo)
    for x in((25,30,35,40,50) if n in("rally","any_market") else (30,40)):
        k=r&(r24>=x); l=r&(r24<x); e=~wk
        print(f"{n:11}>={x} all {g(y[k])} vs {g(y[l])} | w/o week {g(y[k&e])} [{y[k&e&o1].mean():+.2f}/{y[k&e&~o1].mean():+.2f}] vs {g(y[l&e])} [{y[l&e&o1].mean():+.2f}/{y[l&e&~o1].mean():+.2f}]"+(f" | refused {g(by[rb&(br>=x)])} vs {g(by[rb&(br<x)])}" if br is not None else "")+(f" | {acc2(aid[k])}" if n!="any_market" else ""))
r=on(mk(),op); k=r&(r24>=30); q=X[k].sort_values("op"); print("episodes >=30",[(pd.Timestamp(c.op.min(),unit="ms").strftime("%y-%m"),len(c),round(c.y.mean(),2)) for _,c in q.groupby((q.op.diff()>14*D).cumsum())])
# same idea on EXH
XE=build("EXH",E_); r=on(mk(),XE.op.values); ye=XE.y.values; re_=XE.ret24.values
for x in(25,30,40): print("EXH rally 24h rise >=",x,g(ye[r&(re_>=x)]),"vs",g(ye[r&(re_<x)]))
