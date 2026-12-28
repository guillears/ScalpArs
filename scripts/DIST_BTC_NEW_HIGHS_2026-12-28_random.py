# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from nh1 import *; from multiprocessing import Pool
Q0=int(pd.Timestamp("2023-07-01").value//10**6); Bk=[A[(A.op>=B0)&(A.op<B1)],A[(A.op>=Q0)&(A.op<B0)]]; LIM=[(B0,B1),(Q0,B0)]
hh=N.index.values; k0,k1=np.searchsorted(hh,Q0-H),np.searchsorted(hh,B1); base=((N.ath>=-5)&(N.r7>=3)).values[k0:k1]
def ev(sh):
    v=np.roll(base,sh); out=[]
    for B,l in zip(Bk,LIM):
        m=v[np.clip((B.op.values//H*H-H-hh[k0])//H,0,len(v)-1)]&(B.s=="DIST").values; kk,e,_=book(B[~m]); i=ind(e,*l); out+=[i["dcr"],i["dd"],m.sum(),B.y.values[m].mean() if m.any() else np.nan]
    return out
def b0(_):
    out=[]
    for B,l in zip(Bk,LIM): _,e,_=book(B); i=ind(e,*l); out+=[i["dcr"],i["dd"]]
    return out
if __name__=="__main__":
    z=b0(0); r=np.random.default_rng(3).integers(24*20,len(base)-24*20,400)
    with Pool(6) as P: O=np.array(P.map(ev,[0]+list(r),chunksize=5),float)
    a,R=O[0],O[1:]; print("today",np.round(z,2),"rule",np.round(a,2)); okA=(R[:,1]>=a[1]-.01); okB=(R[:,5]>=a[5]-.01)
    print("random: DD as good 2025-26",okA.mean().round(3),"2023-24",okB.mean().round(3),"both",(okA&okB).mean().round(3),"both and returns as good",(okA&okB&(R[:,0]>=a[0])&(R[:,4]>=a[4])).mean().round(3)); print("random skipped avg",np.nanpercentile(R[:,3],[5,50,95]).round(2),"rule",a[3].round(2),"| older",np.nanpercentile(R[:,7],[5,50,95]).round(2),a[7].round(2))
    # leave the two worst windows out
    te=Bk[0]; o=(te.op>=pd.Timestamp("2025-10-01").value//10**6)&(te.op<pd.Timestamp("2025-10-11").value//10**6); s=st(te.op.values); m=((s.ath>=-5)&(s.r7>=3)).values&(te.s=="DIST").values&~o.values
    for n,q in(("today",np.zeros(len(te),bool)),("rule but Oct-2025 trades kept",m),("only Oct 1-10 2025 DIST removed",(o&(te.s=="DIST")).values)): kk,e,_=book(te[~q]); print(n,fb(kk,ind(e,B0,B1)),q.sum())
    d=Bk[1]; s=st(d.op.values); m=((s.ath>=-5)&(s.r7>=3)).values&(d.s=="DIST").values; x=d[m]; print("older skipped by month",x.groupby(pd.to_datetime(x.op,unit="ms").dt.strftime("%y-%m")).y.agg(["size","mean"]).round(2).T.to_string()); c=x.groupby(x.cl//D).y.agg(["size","sum"]); print("older worst skipped days",{pd.Timestamp(int(q)*D,unit="ms").strftime("%y-%m-%d"):(int(v["size"]),round(v["sum"],1)) for q,v in c.sort_values("sum").head(3).iterrows()})
