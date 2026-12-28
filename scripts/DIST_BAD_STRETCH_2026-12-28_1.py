# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,pandas as pd,numpy as np; S=sys.argv[1]; D=86400000
d=pd.read_pickle(S+"/dd.pkl").reset_index(drop=True); f=pd.read_pickle(S+"/dF.pkl").reset_index(drop=True); f=f.loc[:,~f.columns.duplicated()]
F=f.select_dtypes("number").copy(); 
for c in d.columns:
    if c not in F and pd.api.types.is_numeric_dtype(d[c]): F["d_"+c]=d[c]
z=(f.btc_1h_adx<=20)&(f.eth_ret24h<=-.5); d["x"]=d["CAP_F24_5|x"]; d["o"]=pd.to_datetime(d.te,unit="ms"); K=~z; w=(d.te>=pd.Timestamp("2025-09-20").value//10**6)&(d.te<pd.Timestamp("2025-10-09").value//10**6)
g=lambda y:f"{len(y)} · {(y>0).mean():.0%} · {y.mean():+.2f}"
print("window kept",g(d.y[w&K]),"skipped by today's filter",g(d.y[w&~K]),"| rest kept",g(d.y[~w&K]))
t=d[w&K].copy(); t["day"]=t.o.dt.date; 
for c in("btc_ret24h","btc_ret168h","btc_1h_adx","btc_1d_g2050","eth_ret24h","rsi1h","atr1h_pct","run_pct","dd_peak_pct","bar_ret_pct"): t[c]=f[c][t.index]
print(t[["o","pair","y","btc_ret24h","btc_ret168h","btc_1h_adx","eth_ret24h","rsi1h","atr1h_pct","run_pct","dd_peak_pct","bar_ret_pct"]].round(2).to_string())
print("\nper day",t.groupby("day").y.agg(["size","mean","sum"]).round(1).T.to_string()); print("per coin",t.groupby("pair").y.agg(["size","sum"]).round(1).sort_values("sum").T.to_string())
# window vs the rest: standardised shift
r=[]
for c in F:
    a,b=F[c][w&K].dropna(),F[c][~w&K].dropna()
    if len(a)>25 and len(b)>300 and b.std()>0: r.append((c,(a.rank().mean()*0+ (F[c][K].rank(pct=True)[w&K].mean()-.5)),a.median(),b.median()))
r=pd.DataFrame(r,columns=["c","pct_shift","win_med","rest_med"]); print("\nmost unusual in the window"); print(r.reindex(r.pct_shift.abs().sort_values(ascending=False).index).head(28).round(3).to_string())
# rolling chance: worst 37-trade run by luck
y=d.y[K].values; rg=np.random.default_rng(0); n=len(t); roll=lambda v:np.convolve(v,np.ones(n),"valid").min(); print("\nactual worst run of",n,"trades",roll(d[K].sort_values("te").y.values).round(1),"window sum",t.y.sum().round(1),"| shuffled p5/50/95",np.percentile([roll(rg.permutation(y)) for _ in range(5000)],[5,50,95]).round(1),"P",np.mean([roll(rg.permutation(y))<=t.y.sum() for _ in range(5000)]))
dd=d[K].sort_values("te"); s=dd.y.rolling(30).sum(); print("other bad runs (30 trades, sum<-50):",sorted(set(dd.o[s<-50].dt.strftime("%Y-%m")))) 
print([c for c in d.columns if any(k in c.lower() for k in("mfe","mae","best","peak","why","how"))][:20], len(F.columns))
