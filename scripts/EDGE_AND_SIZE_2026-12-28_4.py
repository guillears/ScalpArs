# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su3 import *; g2=lambda y:f"{len(y)}·{(y>0).mean():.0%}·{y.mean():+.2f}" if len(y) else "0"
print(list(U.columns),pd.Timestamp(U.index[0],unit="ms"),pd.Timestamp(U.index[-1],unit="ms"))
c=q.c; ma=c.rolling(4800,min_periods=4800).mean(); warm=c.index[0]+200*D; d1=U.d1.astype(bool)
Zs={"EMA50>200":d1,"above 200d avg":c>ma,"trend + 30d up":d1&(c>ma)&(c>c.shift(720)),"trend + within 10% of 90d high":d1&(U.h90>=-10),"rally DL859":mk().astype(bool)}
P=[("2021-23",warm,Q0),("23-25",Q0,B0),("25-26",B0,B1)]; W0,W1=[int(pd.Timestamp(t).value//10**6) for t in("2025-10-01","2025-10-09")]
def acc2(drop):
    o=[]
    for n,(a_,b_) in LIM.items(): x=A[(A.op>=a_)&(A.op<b_)&~A.index.isin(drop)]; k,e,_=book(x); i=ind(e,a_,b_); o.append(f"{n} {len(k)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    return " · ".join(o)
print("today",acc2([]))
for n,z in Zs.items():
    z=z.fillna(False); m=pd.Series(on(z,A.op.values),index=A.index); print("\n##",n,"share of time 23-26",round(z[z.index>=Q0].mean(),2),"now",bool(z.iloc[-1]))
    for s_ in("DIST","EXH"):
        for p,a_,b_ in P:
            qq=A[(A.s==s_)&(A.op>=a_)&(A.op<b_)]; 
            if len(qq): w=((qq.op>=W0)&(qq.op<W1)).values; mm=m[qq.index].values; print(f"  {s_:5}{p:8} bull {g2(qq.y.values[mm])} | not bull {g2(qq.y.values[~mm])}"+(f" | bull w/o 1-8 Oct {g2(qq.y.values[mm&~w])}" if w.any() else ""))
    for nm,ss in(("DIST off",["DIST"]),("EXH off",["EXH"]),("both off",["DIST","EXH"])): print("  ",nm,acc2(A.index[A.s.isin(ss)&m]))
