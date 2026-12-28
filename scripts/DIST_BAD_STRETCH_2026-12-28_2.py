# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,pandas as pd,numpy as np; S=sys.argv[1]; D=86400000; np.seterr(all="ignore")
d=pd.read_pickle(S+"/dd.pkl").reset_index(drop=True); f=pd.read_pickle(S+"/dF.pkl").reset_index(drop=True); f=f.loc[:,~f.columns.duplicated()]
K=~((f.btc_1h_adx<=20)&(f.eth_ret24h<=-.5)); f=f[K].reset_index(drop=True); d=d[K].reset_index(drop=True); y=d.y.values; te=d.te.values; day=te//D
w=(te>=pd.Timestamp("2025-09-20").value//10**6)&(te<pd.Timestamp("2025-10-09").value//10**6); o=~w; yr=np.array(["23-24" if t<1735689600000 else "25" if t<1767225600000 else "26" for t in te])
g=lambda y:f"{len(y)}·{(y>0).mean():.0%}·{y.mean():+.2f}" if len(y) else "0"
rg=np.random.default_rng(0)
def pneg(m):
    u=pd.DataFrame(dict(d=day[m],y=y[m])).groupby("d").y.agg(["sum","size"]).values
    if len(u)<4: return np.nan
    ix=rg.integers(0,len(u),(4000,len(u))); return ((u[ix,0].sum(1)/u[ix,1].sum(1))<0).mean()
def row(n,m): print(f"{n:34} window {g(y[w&m])} vs {g(y[w&~m])} | outside {g(y[o&m])} vs {g(y[o&~m])} P<0 {pneg(o&m):.2f} |",{q:g(y[o&m&(yr==q)]) for q in("23-24","25","26")})
print("## theory A");
for c in(3,5,8,10): row(f"BTC 7d >= {c}",(f.btc_ret168h>=c).values)
for c in(5,10): row(f"BTC 7d>={c} & within 5% of 30d high",((f.btc_ret168h>=c)&(f.btc_off30d>=-5)).values)
row("BTC 7d>=5 & breadth<.5",((f.btc_ret168h>=5)&(f.breadth<.5)).values); row("BTC 4h ADX>=40",(f.btc_4h_adx>=40).values); row("BTC 4h ADX>=40 up",((f.btc_4h_adx>=40)&(f.btc_4h_di>0)).values); row("ETH 7d >= 8",(f.eth_ret168h>=8).values)
print("dose BTC7d outside",{str(c):g(y[o][(q:=pd.cut(f.btc_ret168h[o],[-50,-8,-3,0,3,5,8,10,40]))==c]) for c in pd.cut(f.btc_ret168h[o],[-50,-8,-3,0,3,5,8,10,40]).cat.categories})
print("## theory B"); row("premium >= -0.02",(f.prem_last>=-.02).values); row("hrs since spike >= 2",(f.hrs_since_spike>=2).values); row("run >= 50",(f.run_pct>=50).values)
print("window by BTC7d>=5 by day", len(set(day[w&(f.btc_ret168h>=5).values])),"days")
# search in window -> transfer
C=[c for c in f.select_dtypes("number") if f[c][w].notna().mean()>.8 and f[c][o].notna().mean()>.6 and f[c][w].nunique()>4]; print("vars",len(C)); V=f[C].values.astype(float); W=V[w]; yw=y[w]; cells=[]
for j,c in enumerate(C):
    for q in np.nanquantile(W[:,j],[.25,.33,.4,.5,.6,.67,.75]):
        m=W[:,j]>=q
        if m.sum()>=10 and (~m).sum()>=10: cells.append((j,q))
M=np.array([W[:,j]>=q for j,q in cells]).astype(float); n1=M.sum(1); n0=len(yw)-n1
def T(Y): 
    s1=M@Y; s=Y.sum(0); v=Y.var(0); return (s1/n1[:,None]-(s-s1)/n0[:,None])/np.sqrt(v*(1/n1+1/n0)[:,None])
t=T(yw[:,None])[:,0]; days=day[w]; P=np.stack([rg.permutation(yw) for _ in range(3000)],1); nm=np.abs(T(P)).max(0); print("best |t| in window",np.abs(t).max().round(2),"luck",(nm>=np.abs(t).max()).mean().round(3))
seen=set(); 
A=np.array([V[o][:,j]>=q for j,q in cells]); yo=y[o]
for i in np.argsort(-np.abs(t)):
    j,q=cells[i]
    if j in seen: continue
    seen.add(j); bad=A[i] if t[i]<0 else ~A[i]; bw=M[i]>0 if t[i]<0 else M[i]==0; print(f"{C[j]:18} {'>=' if t[i]<0 else '<'} {q:8.3f} window bad {g(yw[bw])} good {g(yw[~bw])} | outside bad {g(yo[bad])} good {g(yo[~bad])}")
    if len(seen)>=18: break
top=[i for i in range(len(cells)) if abs(t[i])>1.5]; same=np.mean([np.sign(np.nanmean(yo[A[i]])-np.nanmean(yo[~A[i]]))==np.sign(t[i]) for i in top]); print("cells |t|>1.5:",len(top),"same direction outside",round(same,2))
f.assign(y=y,te=te,w=w,pair=d.pair).to_pickle(S+"/dq.pkl")
