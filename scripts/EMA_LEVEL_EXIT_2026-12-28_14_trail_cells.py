# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
from ee6 import *
from tr1 import CS,TC,SC
if __name__=="__main__":
    o=pd.read_pickle(S+"/tr1.pkl"); rng=np.random.default_rng(7); print("unused EXH exit sanity: y mean",round(o["EXHN"].y.mean(),2),"best>=4 & lost",((o["EXHN"].best>=4)&(o["EXHN"].y<-2)).sum())
    for s,XX in(("EXH",.609375),("DIST",.609375),("HT",1.4625)):
        z,r=o[s],o[s+"R"]; N=o.get(s+"N"); per=np.where(z.te<T0_,"old",np.where(z.te<Y,"25","26")); U=sorted(set(per)); rx=r[r.te<1798400000000]; day=pd.factorize(z.te//D)[0]; CC=np.zeros((day.max()+1,len(CS))); np.add.at(CC,day,z[CS].values); se=np.sqrt((CC**2).sum(0)); se=np.where(se>0,se,np.inf); t=CC.sum(0)/se; mx=np.concatenate([((rng.choice([-1.,1.],(500,len(CC)))@CC)/se).max(1) for _ in range(8)])
        W=.67*z.tp; print(f"\n### {s} today {z.y.mean():+.3f}  reached 67 % of target {(z.best>=W).sum()}, of them lost {((z.best>=W)&(z.y<-1)).sum()}")
        for i,c in enumerate(CS):
            d=z[c]; f=z[c+"|x"]>0; ok=all(d[per==p].mean()>0 for p in U); nb=(d.sum()-d.nlargest(3).sum())/len(d); un="" if N is None else f" | unused {(N[c+'|x']>0).sum()} {N[c].mean():+.3f}"
            print(f"{c:12} fires {f.sum():4d} L{(f&(z.y<-1)).sum():3d}/W{(f&(z.y>=z.tp-.7)).sum():3d} {d.mean():+.3f} (kind {z[c+'|k'].mean():+.3f}) "+" ".join(f"{p} {d[per==p].mean():+.3f}" for p in U)+f" -3b {nb:+.3f} luck {(mx>=t[i]).mean():.2f} real {(rx[c+'|x']>0).sum()} {rx[c].mean():+.2f}{un}"+(" *" if ok else ""))
