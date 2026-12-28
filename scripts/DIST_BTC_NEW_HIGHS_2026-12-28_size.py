# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from nh1 import *
Q0=int(pd.Timestamp("2023-07-01").value//10**6)
for n,B,l in(("25-26",A[(A.op>=B0)&(A.op<B1)],(B0,B1)),("23-24",A[(A.op>=Q0)&(A.op<B0)],(Q0,B0))):
    s=st(B.op.values); d=(B.s=="DIST").values
    for a_ in(3,5,7,10):
        for r_ in(3,5):
            m=((s.ath>=-a_)&(s.r7>=r_)).values&d; o=[]
            for h in(1,.5,0): z=B[~m] if h==0 else B.assign(y=np.where(m,B.y*h,B.y)); kk,e,_=book(z); i=ind(e,*l); o.append(f"{len(kk)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
            print(n,f"ATH{a_} 7d{r_} n {m.sum()} avg {B.y.values[m].mean():+.2f} others {B.y.values[d&~m].mean():+.2f} | today {o[0]} half {o[1]} skip {o[2]}")
