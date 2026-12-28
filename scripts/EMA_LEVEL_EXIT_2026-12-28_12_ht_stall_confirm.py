# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
from ee6 import *
HX_=(.5,1,2)
def j(r): return one((r[0],r[1],1,None,r[2],r[3],HX_))
if __name__=="__main__":
    q=pd.read_pickle(S+"/ee10.pkl"); rng=np.random.default_rng(4)
    for nm in("K","R","F"):
        z=q[nm]
        with Pool(6) as P: R=pd.DataFrame(P.map(j,[(p,int(t),y,int(x)) for p,t,y,x in zip(z.pair,z.te,z.y,z.ex)],chunksize=20))
        q[nm]=pd.concat([z[["pair","te","y","ex"]],R],axis=1)
    q["R+F"]=pd.concat([q["R"],q["F"]],ignore_index=True)
    for nm in("K","R+F"):
        z=q[nm]
        for h in HX_:
            for g in(3,"any"):
                K=f"4|{h:g}h|{g}"; f=(z[K+"|SELL|x"]>0)&(z[K+"|now"]<2); f2=(z[K+"|SELL|x"]>0)&(z[K+"|now"]>=2); d=z[K+"|SELL"].where(f,0.); dy=d.groupby(z.te//D).sum().values; b=[rng.choice(dy,len(dy)).sum() for _ in range(3000)]; print({"K":"kept","R+F":"never used"}[nm],K,f"below +2: {f.sum()} losers {(f&(z.y<-2)).sum()} winners {(f&(z.y>4)).sum()} change on fired {z[K+'|SELL'][f].mean():+.2f} P>0 {np.mean(np.array(b)>0):.2f} | at +2 or more: {f2.sum()} target {(z.y[f2]>4).mean():.0%}")
    