# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
import sys,os,numpy as np,pandas as pd; S=os.environ["SCRATCH"]; sys.argv=["x",S]; sys.path.insert(0,S); from ee1 import LN,GT; import wb1; D=86400000
o=pd.read_pickle(S+"/ee1b.pkl"); T0=1738540800000; Y26=int(pd.Timestamp("2026-01-01").value//10**6)
A=wb1.A; bk=A[(A.op>=wb1.B0)&(A.op<wb1.B1)]; k,ev,_=wb1.book(bk); I0=wb1.ind(ev,wb1.B0,wb1.B1); print("whole account today",wb1.f(k,I0))
def whole(s,z,c):
    b=bk.copy(); m={(p,t):(d,x) for p,t,d,x in zip(z.pair,z.te,z[c],z[c+"|x"]) if x>0}; i=(b.s==s); q=[m.get((p,t)) if j else None for p,t,j in zip(b.pair,b.op,i)]
    b["y"]=[y+(v[0] if v else 0) for y,v in zip(b.y,q)]; b["cl"]=[v[1] if v else c_ for c_,v in zip(b.cl,q)]; k,ev,_=wb1.book(b); return wb1.ind(ev,wb1.B0,wb1.B1)
rng=np.random.default_rng(7)
for s in("HT","EXH"):
    z=o[s].copy(); r=o[s+"R"]; cs=[f"{a}|{b}" for a in LN for b in GT]; per=np.where(z.te<T0,"old",np.where(z.te<Y26,"25","26"))
    day=pd.factorize(z.te//D)[0]; M=z[cs].fillna(0).values; C=np.zeros((day.max()+1,len(cs))); np.add.at(C,day,M); se=np.sqrt((C**2).sum(0)); t=C.sum(0)/np.where(se>0,se,1)
    mx=np.concatenate([((rng.choice([-1.,1.],(500,len(C)))@C)/np.where(se>0,se,1)).max(1) for _ in range(8)])
    rx=r[~(r.pair.isin(["BANKUSDT","HOLOUSDT"])&(r.te>1798400000000))]
    print(f"\n### {s} n {len(z)} avg {z.y.mean():+.2f} | real {len(r)} avg {r.y.mean():+.2f} | peaked>=3 and lost: {((z.best>=3)&(z.y<-2)).sum()} of {(z.y<-2).sum()} losers; >=4: {((z.best>=4)&(z.y<-2)).sum()}; TP wins {(z.why=='T').sum()}")
    print(f"{'cell':18} fires saved cut  d/all  "+"  ".join(sorted(set(per)))+"   -3best  t   p | real fires saved cut d | whole acct")
    for i,c in enumerate(cs):
        f=z[c+"|x"]>0; d=z[c].fillna(0); sv=(f&(z.y<-2)).sum(); ct=(f&(z.y>4)).sum(); nb=(d.sum()-d.nlargest(3).sum())/len(d); fr=rx[c+"|x"]>0; dr=rx[c].fillna(0); w=whole(s,z,c)
        ok=all(d[per==p].mean()>0 for p in set(per)) and nb>0; print(f"{c:18} {f.sum():4d} {sv:4d} {ct:4d}  {d.mean():+.2f}  "+"  ".join(f"{d[per==p].mean():+.2f}" for p in sorted(set(per)))+f"  {nb:+.2f} {t[i]:+.1f} {(mx>=t[i]).mean():.2f} | {fr.sum():3d} {(fr&(rx.y<-2)).sum():3d} {(fr&(rx.y>4)).sum():3d} {dr.mean():+.2f} | {w['dcr']:+.2f} {w['dd']:.0f} {w['wd']:.0f}"+(" *" if ok else ""))
