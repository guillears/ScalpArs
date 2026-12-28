# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from nh1 import *
def oh(n):
    x=pd.DataFrame(pd.read_pickle(f"{S}/room_{n}.pkl")).iloc[:,:5]; x.columns=list("tohlc"); x=x.drop_duplicates("t").set_index("t").sort_index(); return x.reindex(q.index).ffill()
e_=oh("eth"); U=pd.DataFrame(index=q.index); ema=lambda s,n:s.ewm(span=n,adjust=False).mean()
U["b24"]=(q.c/q.l.rolling(24).min()-1)*100; U["e24"]=(e_.c/e_.l.rolling(24).min()-1)*100; U["up"]=q.c>ema(q.c,50); lr=np.log(q.c).diff(); v=lr.rolling(24).std(); U["vol"]=v/v.rolling(720).median()
dc_=q.c[(q.index+H)%D==0]; g_=(ema(dc_,50)>ema(dc_,200)); U["d1"]=g_.reindex(q.index).ffill().astype(bool); U["r7"]=N.r7; U["h90"]=N.h90
def fast(X,d1=True): 
    z=(U.b24>=X)&U.up&((U.vol>=2)|(U.e24>=X)); return z&U.d1 if d1 else z
R=dict(FAST5=fast(5),FAST4=fast(4),FAST3=fast(3),FAST5_nod1=fast(5,False),FAST4_nod1=fast(4,False),FAST3_nod1=fast(3,False),SLOW=(U.r7>=5)&U.up&U.d1&(U.h90>=-5))
def on(z,te): return z.reindex(np.asarray(te).astype("int64")//H*H-H).fillna(False).values.astype(bool)
Q0=int(pd.Timestamp("2023-07-01").value//10**6)
def nep(te): te=np.sort(te); return 0 if not len(te) else 1+(np.diff(te)>3*D).sum()
if __name__=="__main__":
    fsB=[("B28/live DIST",None)]
    for n,z in R.items():
        print(f"\n## {n} on {z[z.index>=Q0].mean():.1%} of hours since 2023-07")
        for s_ in("DIST","EXH"):
            a=A[A.s==s_]; m=on(z,a.op.values); y=a.y.values; te=a.op.values
            for nm,k in(("20-23",te<Q0),("23-25",(te>=Q0)&(te<B0)),("25-26",te>=B0)):
                if (k&m).sum(): print(f"  {s_:5}{nm} in {g(y[k&m]):>14} out {g(y[k&~m]):>14} P<0 {pneg(y[k&m],te[k&m]):.2f} episodes {nep(te[k&m])}")
        for nm,B,l in(("25-26",A[(A.op>=B0)&(A.op<B1)],(B0,B1)),("23-25",A[(A.op>=Q0)&(A.op<B0)],(Q0,B0))):
            m=on(z,B.op.values); o=[]
            for blk in((),("DIST",),("EXH",),("DIST","EXH")): kk,e,_=book(B[~(m&B.s.isin(blk).values)]); i=ind(e,*l); o.append(f"{'+'.join(blk) or 'today'}: {len(kk)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
            print("  account",nm," | ".join(o))
    d=A[(A.s=="DIST")&(A.op>=Q0)].sort_values("op").reset_index(drop=True); ex=A[A.s=="EXH"]; r=d.y.rolling(30).sum(); used=[]; L=lambda t:pd.Timestamp(int(t),unit="ms").strftime("%y-%m-%d"); print("\n## DIST worst separate 30-trade stretches"); tot=[]
    for i in r.sort_values().index:
        a,b=i-29,i
        if any(not(b<u or a>v) for u,v in used): continue
        used.append((a,b)); t0,t1=d.op[a],d.op[b]; x=ex[(ex.op>=t0)&(ex.op<=t1)]; h=pd.Series(q.c.values,q.index); tot.append(x.y.values); print(L(t0),L(t1),"DIST",g(d.y[a:b+1].values),"| EXH same days",g(x.y.values),f"| BTC {100*(h[t1//H*H]/h[t0//H*H]-1):+.1f}% , vs ATH {N.ath[t1//H*H]:.0f}%")
        if len(used)==8: break
    print("EXH in all 8",g(np.concatenate(tot)),"EXH overall since 23-07",g(ex.y[ex.op>=Q0].values)); w=pd.DataFrame({s_:A[(A.s==s_)&(A.op>=Q0)].assign(w=lambda x:x.op//(7*D)).groupby("w").y.mean() for s_ in("DIST","EXH")}).dropna(); print("weekly avg corr",w.corr(method="spearman").iloc[0,1].round(2),"weeks",len(w))
