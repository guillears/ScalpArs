# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su1 import *
bn,so=oh("bnb"),oh("sol"); X=pd.DataFrame(index=q.index)
for n,c in(("BNB",bn),("ETH",e_),("SOL",so)):
    X[n+"7"]=(c.c/c.c.shift(168)-1)*100; X[n+"rel7"]=X[n+"7"]-N.r7; X[n+"h90"]=(c.c/c.h.rolling(2160,min_periods=2160).max()-1)*100; X[n+"3"]=(c.c/c.c.shift(72)-1)*100; X[n+"rel3"]=X[n+"3"]-(q.c/q.c.shift(72)-1)*100
def xs(te): return X.reindex(np.asarray(te).astype("int64")//H*H-H).reset_index(drop=True)
W0,W1=[int(pd.Timestamp(t).value//10**6) for t in("2025-10-01","2025-10-09")]
if __name__=="__main__":
    print(X.reindex([W0+i*D for i in range(-10,10,1)]).assign(d=lambda x:pd.to_datetime(x.index,unit="ms").strftime("%m-%d"),BTC7=lambda x:N.r7.reindex(x.index)).set_index("d")[["BTC7","BNB7","BNBrel7","ETHrel7","SOLrel7","BNBh90"]].round(1).to_string()); print("share of hours BNBrel7>=5/10/15",[(X.BNBrel7[X.index>=Q0]>=c).mean().round(3) for c in(5,10,15)])
    for s_ in("DIST","EXH"):
        a=A[(A.s==s_)&(A.op>=Q0)]; x=xs(a.op.values); w=((a.op>=W0)&(a.op<W1)).values; y=a.y.values; te=a.op.values; o1=te<B0; print("\n##",s_,"week",g(y[w]))
        for n,cs in(("BNBrel7",(3,5,8,10,15)),("BNB7",(5,10,15,20)),("BNBrel3",(3,5,8)),("BNBh90",(-3,-5)),("ETHrel7",(5,10)),("SOLrel7",(5,10))):
            for c in cs: m=(x[n]>=c).values; print(f"{n:8}>={c:3} week {g(y[w&m]):>13} | OUT {g(y[m&~w]):>14} [{g(y[m&~w&o1])} / {g(y[m&~w&~o1])}] vs {y[~m&~w].mean():+.2f} P<0 {pneg(y[m&~w],te[m&~w]):.2f} ep {nep(te[m&~w])}")
