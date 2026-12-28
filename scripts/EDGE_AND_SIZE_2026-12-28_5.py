# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su3 import *; g2=lambda y:f"{len(y)}·{(y>0).mean():.0%}·{y.mean():+.2f}" if len(y) else "0"
nh=N["nath"].astype(float); w_=lambda d:nh.rolling(d*24,min_periods=1).max()>0
Zs={"new ATH last 3d":w_(3),"new ATH last 7d":w_(7),"new ATH last 14d":w_(14),"within 2% of ATH":N.ath>=-2,"within 5% of ATH":N.ath>=-5,"new ATH 7d + up 5% in 7d":w_(7)&(N.r7>=5)}
W0,W1=[int(pd.Timestamp(t).value//10**6) for t in("2025-10-01","2025-10-09")]; P=[("23-25",Q0,B0),("25-26",B0,B1)]
def acc2(drop):
    o=[]
    for n,(a_,b_) in LIM.items(): x=A[(A.op>=a_)&(A.op<b_)&~A.index.isin(drop)]; k,e,_=book(x); i=ind(e,a_,b_); o.append(f"{n} {len(k)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    return " · ".join(o)
print("today",acc2([])," last bar ath %",N.ath.iloc[-1].round(1))
for n,z in Zs.items():
    m=pd.Series(on(z,A.op.values),index=A.index); print("\n##",n,"time",round(z[z.index>=Q0].mean(),2))
    for s_ in("DIST","EXH"):
        for p,a_,b_ in P:
            qq=A[(A.s==s_)&(A.op>=a_)&(A.op<b_)]; w=((qq.op>=W0)&(qq.op<W1)).values; mm=m[qq.index].values; print(f"  {s_:5}{p} in {g2(qq.y.values[mm])} | out {g2(qq.y.values[~mm])}"+(f" | in w/o 1-8 Oct {g2(qq.y.values[mm&~w])}" if w.any() else ""))
    for nm,ss in(("DIST off",["DIST"]),("EXH off",["EXH"]),("both off",["DIST","EXH"])): print("  ",nm,acc2(A.index[A.s.isin(ss)&m]))
    if n in("new ATH last 7d","new ATH last 3d"):
        x=A[A.s.isin(["DIST","EXH"])&m&(A.op>=Q0)].sort_values("op"); t=z.index[z&(z.index>=Q0)].values; st_=[t[0]]+[b for a,b in zip(t[:-1],t[1:]) if b-a>14*D]; en=[a for a,b in zip(t[:-1],t[1:]) if b-a>14*D]+[t[-1]]
        for a_,b_ in zip(st_,en): c=x[(x.op>=a_)&(x.op<=b_+2*H)]; print("   run",pd.Timestamp(a_,unit="ms").date(),pd.Timestamp(b_,unit="ms").date(),f"BTC {(q.c[b_]/q.c[a_]-1)*100:+.0f}%","DIST",g2(c.y[c.s=="DIST"].values),"| EXH",g2(c.y[c.s=="EXH"].values))
# B28 and live never near ATH
i=N.index>=int(pd.Timestamp("2026-11-18").value//10**6); print("B28+live closest to ATH",N.ath[i].max().round(1))
