# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys; S=sys.argv[1]; sys.path.insert(0,S); sys.argv=["x",S]; from wb1 import *; fb=f; import warnings; warnings.filterwarnings("ignore"); H=3600000
q=pd.DataFrame(pd.read_pickle(S+"/room_btc.pkl")).iloc[:,:5]; q.columns=list("tohlc"); q=q.drop_duplicates("t").set_index("t").sort_index(); q=q.reindex(range(int(q.index[0]),int(q.index[-1])+H,H)).ffill()
N=pd.DataFrame(index=q.index); 
for d in(30,90,180,365): m=q.h.rolling(d*24,min_periods=d*24).max(); N[f"h{d}"]=(q.c/m-1)*100; N[f"n{d}"]=(q.h>=m)
at_=q.h.cummax().clip(lower=69000.); N["ath"]=(q.c/at_-1)*100; N["nath"]=q.h>=at_; N["r7"]=(q.c/q.c.shift(168)-1)*100; N["r30"]=(q.c/q.c.shift(720)-1)*100
for k in("n30","n90","n180","n365","nath"):
    for w in(3,7): N[f"{k}_{w}d"]=N[k].astype(float).rolling(w*24,min_periods=1).max()>0
def st(te): return N.reindex(np.asarray(te).astype("int64")//H*H-H).reset_index(drop=True)
g=lambda y:f"{len(y)}·{(y>0).mean():.0%}·{y.mean():+.2f}" if len(y) else "0"
rg=np.random.default_rng(4)
def pneg(y,te):
    u=pd.DataFrame(dict(d=te//D,y=y)).groupby("d").y.agg(["sum","size"]).values
    if len(u)<4: return np.nan
    ix=rg.integers(0,len(u),(3000,len(u))); return ((u[ix,0].sum(1)/u[ix,1].sum(1))<0).mean()
C={}
for k in("h30","h90","h180","h365","ath"):
    for c in(1,2,3,5): C[f"{k} within {c}%"]=lambda s,k=k,c=c:s[k]>=-c; 
    for c in(3,5):
        for r in(3,5): C[f"{k} within {c}% & 7d>={r}"]=lambda s,k=k,c=c,r=r:(s[k]>=-c)&(s.r7>=r)
for k in("n30","n90","n180","n365","nath"):
    for w in(3,7): C[f"{k} made in {w}d"]=lambda s,k=k,w=w:s[f"{k}_{w}d"]==True
    C[f"{k} made in 7d & 7d>=3"]=lambda s,k=k:(s[f"{k}_7d"]==True)&(s.r7>=3)
if __name__=="__main__" and True:
    print("now", q.index[-1], N.iloc[-1][["h30","h90","h365","ath","r7"]].round(1).to_dict())
    d=A[A.s=="DIST"].sort_values("op"); te=d.op.values; y=d.y.values; s=st(te); w=(te>=pd.Timestamp("2025-09-20").value//10**6)&(te<pd.Timestamp("2025-10-09").value//10**6)
    rs=pd.read_pickle("reports/DIST_WL_2026-11-18_data/base.pkl"); rs=rs[(rs.rsi1h<74.07)&rs.net_LIVE.notna()]; sr=st(rs.entry_ms.values); yr_=rs.net_LIVE.values
    sl={n:(z:=A[(A.s==n)]) for n in("EXH","HT","WILLY","ENCORE")}; ss={n:st(z.op.values) for n,z in sl.items()}
    for n,c in C.items():
        m=c(s).values.astype(bool); o=~w
        mr=c(sr).values.astype(bool); print(f"{n:26} window {g(y[w&m]):>13}/{g(y[w&~m]):>13} | OUT {g(y[o&m]):>14} vs {y[o&~m].mean():+.2f} P<0 {pneg(y[o&m],te[o&m]):.2f} | refused {g(yr_[mr])} vs {yr_[~mr].mean():+.2f} |",{k:g(z.y.values[(mm:=c(ss[k]).values.astype(bool))])+f" vs {z.y.values[~mm].mean():+.1f}" for k,z in sl.items()})
