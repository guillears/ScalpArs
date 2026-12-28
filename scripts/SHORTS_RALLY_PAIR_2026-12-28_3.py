# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from rp1 import *
tp=pd.read_pickle(S+"/tp1.pkl")["D"]; tp["te"]=tp.te.astype("int64"); d=fd.merge(tp[["pair","te","F30","A30","G30","oi30"]].drop_duplicates(["pair","te"]).rename(columns={"te":"op"}),on=["pair","op"],how="left"); print("DIST A30 coverage",d.A30.notna().mean().round(3),"med",d.A30.median(),"EXH med",fe_.A30.median(),"quant",fe_.A30.quantile([.1,.25,.5,.75,.9]).round(3).tolist())
b=pd.read_pickle("reports/DIST_WL_2026-11-18_data/base.pkl"); b=b[(b.rsi1h<74.07)&b.net_LIVE.notna()].reset_index(drop=True); rb=b[on(z,b.entry_ms.values)]; print("refused DIST rally",len(rb))
def show(n,a,bad,y="y",op="op"):
    m=on(z,a[op].values); bad=np.asarray(bad)&m; Y=a[y].values; O=a[op].values; o1=O<B0
    print(f"{n:34} skip {g(Y[bad])} [{g(Y[bad&o1])} / {g(Y[bad&~o1])}] P<0 {pneg(Y[bad],O[bad]):.2f} kept {g(Y[m&~bad])}")
print("\n## EXH"); 
for c in(-.2,-.15,-.1,-.05,0,.05,.1): show(f"EXH A30>={c}",fe_,fe_.A30>=c)
for c in(-.2,-.1,-.05,0,.1): show(f"EXH G30>={c}",fe_,fe_.G30>=c)
for c in(80,83,85,87): show(f"EXH rsi1h>={c}",fe_,fe_.rsi1h>=c)
for c in(-1,-.5,0,.5,1): show(f"EXH ret1<{c}",fe_,fe_.ret1<c)
for c in(.25,.33,.4,.5): show(f"EXH clv<{c}",fe_,fe_.clv<c)
print("\n## same variables on DIST")
for c in(-.2,-.1,-.05,0,.05): show(f"DIST A30>={c}",d,d.A30>=c)
for c in(-.2,-.1,0): show(f"DIST G30>={c}",d,d.G30>=c)
show("DIST rsi1h>=85",d,d.rsi1h>=85)
for c in(5,6,7,7.5,8,9): show(f"DIST gap15>={c}",d,d.gap15>=c)
for c in(-1,-.5,-.3,-.2,-.1): show(f"DIST top_pos_chg1h>={c}",d,d.top_pos_chg1h>=c)
for c in(20,25,30,35,40): show(f"DIST ret24h>={c}",d,d.ret24h_pct>=c)
for c in(30,40,50,60): show(f"DIST run>={c}",d,d.run_pct>=c)
for c in(-.05,-.01,0,.005,.01): show(f"DIST fund>={c}",d,d.fund_last>=c)
print("\n## refused DIST signals in the rally")
for n,q_ in {"gap15>=7.5":b.gap15>=7.5,"gap15>=6":b.gap15>=6,"top_pos_chg1h>=-0.3":b.top_pos_chg1h>=-.3,"ret24h>=25":b.ret24h_pct>=25,"run>=45":b.run_pct>=45,"fund>=0":b.fund_last>=0,"adx15>=55":b.adx15>=55}.items(): show("ref "+n,b,q_,"net_LIVE","entry_ms")
