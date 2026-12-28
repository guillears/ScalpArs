# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,os,pandas as pd,numpy as np,itertools; S=os.environ["SCRATCH"]; sys.path.insert(0,S); np.seterr(all="ignore"); D=86400000
f=pd.read_pickle(S+"/dq.pkl"); w=f.w.values; o=~w; y=f.y.values; rg=np.random.default_rng(2); g=lambda y:f"{len(y)}·{(y>0).mean():.0%}·{y.mean():+.2f}" if len(y) else "0"
def paths(a):
    import fe; p,te=a
    try:
        x=fe.C.k1m(p,te,te+D); t,oo,h,l=(np.asarray(x[k]) for k in("t","o","h","l")); k=(t>=te)&(t<te+D); oo,h,l=oo[k],h[k],l[k]; E=oo[0]; s=np.nonzero(h>=E*1.06)[0]; n=s[0] if len(s) else len(h); best=(1-l[:max(n,1)].min()/E)*100; r=1-l/E; af=(1-l.min()/E)*100; return best,n if len(s) else -1,af,(h.max()/E-1)*100
    except Exception: return (np.nan,)*4
if __name__=="__main__":
    from multiprocessing import Pool
    with Pool(5) as P: r=np.array(P.map(paths,list(zip(f.pair,f.te.astype("int64"))),chunksize=8),float)
    b,mn,af,hi=r.T; print("path coverage window",np.isfinite(b[w]).sum(),"outside",np.isfinite(b[o]).sum())
    for n,m in(("window",w),("outside",o)):
        m=m&np.isfinite(b); L=m&(y<0); print(n,"losers",L.sum(),"| best move before the stop: <1%",(b[L]<1).mean().round(2),"1-3",((b[L]>=1)&(b[L]<3)).mean().round(2),"3-5",((b[L]>=3)&(b[L]<5)).mean().round(2),">=5",(b[L]>=5).mean().round(2),"| median min to stop",np.median(mn[L&(mn>=0)]),"| fell >=5% below entry within 24h anyway",(af[L]>=5).mean().round(2),"| all trades: highest rise median",np.median(hi[m]).round(1))
    # pairs: 25 best singles inside the window -> all quadrants, transfer
    C=[c for c in f.select_dtypes("number") if c not in("y","te") and f[c][w].notna().mean()>.8 and f[c][o].notna().mean()>.6 and f[c][w].nunique()>4]; V=f[C].values.astype(float); B=[]; nm=[]
    for j,c in enumerate(C):
        for q in np.nanquantile(V[w,j],[.33,.5,.67]):
            for s in(1,-1): B.append(V[:,j]*s>=q*s); nm.append(f"{c}{'>=' if s>0 else '<='}{q:.3g}")
    B=np.array(B); BW=B[:,w].astype(np.float32); n=len(B); I,J=np.triu_indices(n,1); N=BW@BW.T; ok=(N[I,J]>=10)&(N[I,J]<=34); I,J=I[ok],J[ok]; nn=N[I,J]; print("pairs",len(I))
    def tt(yw):
        s1=((BW*yw)@BW.T)[I,J]; n0=len(yw)-nn; return (s1/nn-(yw.sum()-s1)/n0)/np.sqrt(yw.var()*(1/nn+1/n0))
    yw=y[w].astype(np.float32); t=tt(yw); mx=[tt(rg.permutation(yw)).min() for _ in range(300)]; print("most losing pair t",t.min().round(2),"luck",(np.array(mx)<=t.min()).mean().round(3))
    top=np.argsort(t)[:200]; yo=y[o]; ou=[(yo[B[I[i]][o]&B[J[i]][o]]) for i in top]; mv=np.array([v.mean() if len(v)>=15 else np.nan for v in ou]); print("200 worst pairs in window: outside mean of means",np.nanmean(mv).round(2),"vs all outside",yo.mean().round(2),"| negative outside",np.nansum(mv<0),"of",np.isfinite(mv).sum())
    for i in top[:6]: a=B[I[i]]&B[J[i]]; print("  ",nm[I[i]],"&",nm[J[i]],"| window",g(y[w&a]),"vs",g(y[w&~a]),"| outside",g(yo[a[o]]))
    # real + independent
    sys.argv=["x",S]; import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): exec(open(S+"/adx6.py").read().split('print("@@@")')[0],globals())
    r7=lambda c,te:(c.reindex(np.asarray(te).astype("int64")//H*H-H).values/c.reindex(np.asarray(te).astype("int64")//H*H-169*H).values-1)*100
    q=~((at(I1,1,te15).adx.values<=20)&(r24(ec,te15)<=-.5)); v=r7(bc,te15)
    for bb in("B28","LIVE"): m=(r.b==bb).values&q; print(bb,"BTC7d>=3",g2(r.y.values[m&(v>=3)]) if False else g(r.y.values[m&(v>=3)]),">=5",g(r.y.values[m&(v>=5)]),"rest(<3)",g(r.y.values[m&~(v>=3)]))
    v=r7(bc,b_.entry_ms.values) if False else r7(bc,globals()["b"].entry_ms.values); yb=globals()["b"].net_LIVE.values; print("refused signals BTC7d>=5",g(yb[v>=5]),">=8",g(yb[v>=8]),"rest",g(yb[v<5]))
