# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
from ee6 import *
o=pd.read_pickle(S+"/ee6.pkl"); rng=np.random.default_rng(8)
for s,XX in(("HT",1.4625),("EXH",.609375)):
    z,r=o[s].copy(),o[s+"R"].copy(); B=[]
    for b in(3,4):
        for h in HX[s]:
            for g in("any",3):
                K=f"{b}|{h:g}h|{g}"
                for v in(0,1,2):
                    c=f"{K}|B{v}"; B.append(c)
                    for w in(z,r): k=(w[K+"|SELL|x"]>0)&(w.get(K+"|now",pd.Series(np.nan,index=w.index))<v); w[c]=w[K+"|SELL"].where(k,0.); w[c+"|x"]=w[K+"|SELL|x"].where(k,0)
    CS=[f"{b}|{h:g}h|{g}|{a}" for b in(3,4) for h in HX[s] for g in("any",3) for a in AC]+B
    day=pd.factorize(z.te//D)[0]; CC=np.zeros((day.max()+1,len(CS))); np.add.at(CC,day,z[CS].values); se=np.sqrt((CC**2).sum(0)); se=np.where(se>0,se,np.inf); t=CC.sum(0)/se; mx=np.concatenate([((rng.choice([-1.,1.],(500,len(CC)))@CC)/se).max(1) for _ in range(8)]); per=np.where(z.te<T0_,"old",np.where(z.te<Y,"25","26")); print("\n###",s,len(CS),"cells")
    for c in B:
        if not c.endswith("B2") and not (s=="HT" and c.startswith("4|1h")): continue
        i=CS.index(c); f=z[c+"|x"]>0; d=z[c]; nb=(d.sum()-d.nlargest(3).sum())/len(d); fr=r[c+"|x"]>0; print(f"{c:14} fires {f.sum()} losers {(f&(z.y<-2)).sum()} winners {(f&(z.y>4)).sum()} avg now {z.loc[f,c.rsplit('|',1)[0]+'|now'].mean():+.1f} d {d.mean():+.3f}",{p:round(d[per==p].mean(),3) for p in sorted(set(per))},f"-3best {nb:+.3f} t {t[i]:+.1f} luck {(mx>=t[i]).mean():.2f} | real fires {fr.sum()} losers {(fr&(r.y<-2)).sum()} winners {(fr&(r.y>4)).sum()} d {r[c].mean():+.2f}")
    if s=="HT":
        for c in("4|1h|3|B2","4|1h|any|B2","4|0.5h|any|B2"):
            print("BEFORE/AFTER",c)
            for n,q,a,b in(("2025-26",z,"2025-02-03","2026-11-17"),("MASTER",r[r.src=="MASTER"],"2026-10-30","2026-11-17"),("B28",r[r.src=="B28"],"2026-11-18","2026-12-22"),("LIVE",r[r.src=="LIVE"],"2026-12-22","2026-12-28")): print("  ",n,ba(q,c,XX,a,b))
            print("   WHOLE 25-26",whole(s,z,c,wb1.B0,wb1.B1))
