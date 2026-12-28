# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
from ee6 import *
AR,HR,FL=(3,3.5,4,4.5,5),(.5,.75,1,1.5,2),(0,.2,.5,1)
def h1(r):
    p,te,E=r; T0=te//MIN*MIN; a=C.k1m(p,T0,T0+D+MIN)
    if a is None or a["t"][0]-T0>5*MIN: return {}
    t,o,h,l,c=(a[k] for k in "tohlc"); E=E or o[0]; s0=1 if te%MIN else 0; fav=(h/E-1)*100; adv=(l/E-1)*100; op=(o/E-1)*100; N=int(np.searchsorted(t,T0+D)); z1=np.nonzero(adv[s0:N]<=-4)[0]; z2=np.nonzero(fav[s0:N]>=6.003)[0]; a1=z1[0]+s0 if len(z1) else 10**9; b1=z2[0]+s0 if len(z2) else 10**9
    if a1<=b1 and a1<10**9: n,y=a1,-4.1
    elif b1<10**9: n,y=b1,5.93
    else: n=N-1; y=(c[n]/E-1)*100-.2
    q=dict(y=y,n=n,ex=int(t[n]))
    for A_ in AR:
        u=np.nonzero(fav[:n]>=A_)[0]; q[f"t{A_}"]=u[0]/60 if len(u) else np.nan
        for H_ in HR:
            for f in FL:
                for sl in ((.1,.3,.5) if f==.2 else (.1,)):
                    k=f"{A_}|{H_}|{f}|{sl}"; q[k]=0.; q[k+"|x"]=0
                    if len(u) and u[0]>=H_*60 and u[0]+1<n:
                        j=u[0]+1; v=np.nonzero(adv[j:n]<=f)[0]
                        if len(v): m=j+v[0]; g=min(f,op[m]); q[k]=g-sl-.1-y; q[k+"|x"]=int(t[m])
    return q
def mk(p,te,E=None):
    with Pool(6) as P: R=pd.DataFrame(P.map(h1,[(a,int(b),e) for a,b,e in zip(p,te,E if E is not None else [None]*len(p))],chunksize=20))
    z=pd.concat([pd.DataFrame(dict(pair=list(p),te=list(te))),R],axis=1); return z[z.y.notna()].reset_index(drop=True)
def show(nm,z,sl=.1):
    print(f"\n{nm}: n {len(z)} avg {z.y.mean():+.2f}"); rng=np.random.default_rng(1)
    for A_ in AR:
        o_=[]
        for H_ in HR:
            k=f"{A_}|{H_}|0.2|{sl}"; f=z[k+"|x"]>0; g=z[f]; o_.append(f"{H_}h {f.sum():3d} ({(g.y<-2).sum()}/{(g.y>4).sum()}) {z[k].mean():+.3f}")
        print(f"  arm +{A_}: "+" | ".join(o_))
if __name__=="__main__":
    F=pd.read_pickle(S+"/hw_f.pkl")["b"]; sk=F[(F.b_adx<=20)&(F.c_rng24<=40)]; H=pd.read_pickle(S+"/hx_A.pkl"); g=A[A.s=="HT"]; key=set(zip(g.pair,g.op.astype("int64"))); near=lambda p,t:any(a==p and abs(b-t)<D for a,b in key); H=H[[not near(p,int(t)) for p,t in zip(H.pair,H.te)]]
    print("refused after dropping any within 24 h of a used trade",len(H),"flat-skipped",len(sk)); K=mk(g.pair,g.op.astype("int64")); R=mk(H.pair,H.te.astype("int64")); F2=mk(sk.pair,sk.te.astype("int64")); RR=pd.read_pickle(S+"/ee1b.pkl")["HTR"]
    show("KEPT backtest",K); show("REFUSED signals (independent)",R); show("FLAT-skipped (independent)",F2); rng=np.random.default_rng(2)
    for nm,z in(("kept",K),("refused",R),("flat",F2),("refused+flat",pd.concat([R,F2],ignore_index=True))):
        k="4|1|0.2|0.1"; f=z[k+"|x"]>0; dy=z.groupby(z.te//D)[k].sum().values; b=[rng.choice(dy,len(dy)).sum() for _ in range(4000)]; s=(z["t4"]>=1); yr=pd.to_datetime(z.te,unit="ms").dt.year; print(f"{nm}: reached +4 after 1h: {s.sum()}, target {(z.y[s]>4).mean():.0%}; before 1h: {(z['t4']<1).sum()}, target {(z.y[z['t4']<1]>4).mean():.0%} | rule fires {f.sum()} on losers {(f&(z.y<-2)).sum()} winners {(f&(z.y>4)).sum()} mean on fired {z[k][f].mean():+.2f} P(sum>0) {np.mean(np.array(b)>0):.2f} per year",z[k].groupby(yr).mean().round(3).to_dict()," slip.3/.5",[round(z[f'4|1|0.2|{x}'].mean(),3) for x in(.3,.5)],"floors",{x:round(z[f"4|1|{x}|0.1"].mean(),3) for x in FL})
    pd.to_pickle(dict(K=K,R=R,F=F2),S+"/ee10.pkl"); z=pd.read_pickle(S+"/ee9.pkl")["HT"]
    c="2|after1"
    for n,q,a,b in(("2025-26",z[0],"2025-02-03","2026-11-17"),("MASTER",z[1][z[1].src=="MASTER"],"2026-10-30","2026-11-17"),("B28",z[1][z[1].src=="B28"],"2026-11-18","2026-12-22"),("LIVE",z[1][z[1].src=="LIVE"],"2026-12-22","2026-12-28")): print("  ",n,ba(q,c,1.4625,a,b))
    print("WHOLE 25-26",whole("HT",z[0],c,wb1.B0,wb1.B1)); q=z[1][z[1][c+"|x"]>0]; print(q[["pair","src","y",c]].to_string())
