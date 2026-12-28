# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su1 import *
rs=pd.read_pickle("reports/DIST_WL_2026-11-18_data/base.pkl"); rs=rs[(rs.rsi1h<74.07)&rs.net_LIVE.notna()]
r=pd.read_pickle(S+"/drr.pkl"); T0=int(pd.Timestamp("2026-11-18").value//10**6); print("daily EMA50>200 hours since 11-18:",U.d1[U.index>=T0].mean().round(2))
import glob; V=pd.read_pickle(S+"/fsaV.pkl"); ex=pd.read_pickle(S+"/tp3.pkl")
L=pd.read_csv("exports_archive/scalpars_orders_live_2026-12-27_14-06-11.csv",low_memory=False); L=L[(L.status=="CLOSED")&(L.entry_strategy=="EXHAUSTION_SHORT")]; lt=pd.to_datetime(L.opened_at,format="ISO8601").values.astype("datetime64[ms]").astype("int64")
for n,z in R.items():
    m=on(z,rs.entry_ms.values); y=rs.net_LIVE.values; o=[f"{b} DIST in {on(z,r.te.values)[(r.b==b).values].sum()}/{(r.b==b).sum()}" for b in("B28","LIVE")]; a=A[(A.s=="DIST")&(A.op>=Q0)]; mm=on(z,a.op.values); e=A[(A.s=="EXH")&(A.op>=Q0)]; me=on(z,e.op.values); 
    print(f"{n:11} DIST all {g(a.y.values[mm])} vs {g(a.y.values[~mm])} P<0 {pneg(a.y.values[mm],a.op.values[mm]):.2f} | EXH all {g(e.y.values[me])} vs {g(e.y.values[~me])} | refused DIST {g(y[m])} vs {y[~m].mean():+.2f} |",*o,"| EXH B28",on(z,V.te.values).sum(),"/",len(V),"live",on(z,lt).sum(),"/",len(L),"| Oct window DIST in",on(z,a.op.values)[((a.op>=pd.Timestamp('2025-10-01').value//10**6)&(a.op<pd.Timestamp('2025-10-09').value//10**6)).values].sum())
