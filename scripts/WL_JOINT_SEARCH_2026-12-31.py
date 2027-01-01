# Study record 2026-12-31 (DECISION_LOG 873): joint real + backtest search; argument = sleeve. Run from the repo root with SCRATCH = the folder of the cached study files.
import sys,numpy as np,pandas as pd; S=(__import__("os").environ.get("SCRATCH", ".") + "/")
X=pd.read_pickle(S+"w3.pkl"); D=86400000; s=sys.argv[1]; NM={"DIST":"DISTRIBUTION_SHORT","HT":"FRENZY_WILLY_HT","WILLY":"FRENZY_WILLY","ENCORE":"ENCORE_LONG"}[s]; mult={"DIST":.609375,"ENCORE":.609375,"HT":1.4625,"WILLY":.9140625}[s]
MAP=dict(gap520="entry_gap_5_20_signed_pct",gap520_prev="entry_gap_5_20_prev_signed_pct",gap58="entry_gap_5_8_signed_pct",gap1350px="entry_pair_ema20_ema50_gap_pct",e50slope12="entry_ema50_slope",coin_atrp_5m="entry_atr_pct",coin_adx_5m="entry_adx",coin_rsi_5m="entry_rsi",coin_pdi_5m="entry_pos_di",vol24="entry_pair_volume_24h_usd",btc_rsi_5m="entry_btc_rsi_closed",btc_adx_5m="entry_btc_adx",btc_atrp_5m="entry_btc_atr_pct",btc_off24h="entry_btc_off24h_pct",btc_r72="entry_btc_r72_pct",btc_r24="entry_btc_1d_ret_pct",btc_rsi_1h="entry_btc_rsi_1h")
if s=="DIST": MAP["q15"]="entry_dist_q5_usd"
b=X[X.s==s].reset_index(drop=True).copy(); b["d"]=b.op//D; dt=pd.to_datetime(b.op,unit="ms"); b["hour"]=dt.dt.hour; b["dow"]=dt.dt.dayofweek
b["ndi"]=b.coin_pdi_5m-b.coin_di_5m; MAP["ndi"]="entry_neg_di"; MAP["hour"]="hour"; MAP["dow"]="dow"
m=pd.read_csv("reports/MASTER_POOL_stacked.csv",low_memory=False); m=m[(m.entry_strategy==NM)&m.stack_keep.astype(bool)&m.stack_pct.notna()].reset_index(drop=True); mt=pd.to_datetime(m.opened_at.str[:19]); m=m.assign(hour=mt.dt.hour,dow=mt.dt.dayofweek)
if s in("DIST","HT","ENCORE"): m=m[m.era.isin(["B28","B29"])|(s=="HT")].reset_index(drop=True)
V=[k for k in MAP if k in b and MAP[k] in m]
R=pd.DataFrame({k:pd.to_numeric(m[MAP[k]],errors="coerce") for k in V}); yr=m.stack_pct.values.astype(float); yb=b.y.values
print("medians bt/real",{k:(round(float(b[k].median()),2),round(float(R[k].median()),2)) for k in V if k not in("hour","dow")})
f=lambda y:f"{len(y)}·{(y>0).mean()*100:.0f}%·{y.mean():+.2f}" if len(y) else "0"
yr_=dt.dt.year.values; per=np.where(yr_<2025,"≤24",np.where(yr_==2025,"2025","2026"))
def dcr(mask):
    g=b[mask]; o=[]
    for p in("2025","2026"):
        q=g[per[mask]==p]; a=b.d[per==p]; n=a.max()-a.min()+1; r=(q.y*mult/100).groupby(q.d).sum(); e=np.cumprod(1+np.maximum(r.sort_index().values,-.95)) if len(r) else np.ones(1); pk=np.maximum.accumulate(np.r_[1,e]); o.append(f"{(e[-1]**(1/n)-1)*100:+.2f}/{((np.r_[1,e]/pk).min()-1)*100:.0f}")
    return " ".join(o)
allb=np.ones(len(b),bool)
def show(n,mb,mr):
    e=m.era.values; print(f"{n:44} bt zone {f(yb[mb])} rest {f(yb[~mb])} | "+" ; ".join(f"{p} {f(yb[mb&(per==p)])} v {yb[~mb&(per==p)].mean():+.2f}" for p in("≤24","2025","2026") if (per==p).any())+f" | real zone {f(yr[mr])} rest {f(yr[~mr])} (B29 {f(yr[mr&(e=='B29')])}) | skip zone %/day 25,26 {dcr(allb)} → {dcr(~mb)}")
Q={"DIST":[("gap520",8.4,"<"),("gap1350px",12.4,"<"),("e50slope12",7.7,"<"),("coin_atrp_5m",3.2,"<"),("coin_atrp_5m",2.5,"<"),("coin_atrp_5m",4,"<"),("coin_adx_5m",52,"<"),("btc_off24h",-1.2,"<")],"HT":[("gap520",2.2,">"),("gap520",1.5,">"),("gap520",3,">"),("dow",2.5,"<"),("dow",4.5,"<"),("e50slope12",3,">"),("ndi",14.9,"<")],"WILLY":[("coin_atrp_5m",3,"<"),("e50slope12",4.66,"<"),("btc_r72",.96,"<")],"ENCORE":[("dow",4.5,"<")]}[s]
for k,q,o in Q:
    if k in V: show(f"{k} {o} {q}",(b[k]<q).values if o=="<" else (b[k]>q).values,(R[k]<q).values if o=="<" else (R[k]>q).values)
# joint search
def cells(Z,cu): return [((Z[k]>q).values if o==">" else (Z[k]<=q).values) for k,q,o in cu]
cu=[(k,float(q),o) for k in V for q in np.unique(np.nanpercentile(b[k],[20,33,50,67,80])) for o in "><"]
A=np.array(cells(b,cu)); B=np.array(cells(R,cu)); I,J=np.triu_indices(len(cu)); kv=np.array([hash(c[0]) for c in cu]); ok=(I==J)|(kv[I]!=kv[J]); I,J=I[ok],J[ok]
def T(M,Y):
    n=M.shape[1]; k=M.sum(1).astype(float); s_=Y@M.T; TT=Y.sum(1)[:,None]; a=s_/k; c=(TT-s_)/(n-k); sd=Y.std(1)[:,None]; return (a-c)/(sd*np.sqrt(1/k+1/(n-k))),a
rng=np.random.default_rng(2); ud,inv=np.unique(b.d,return_inverse=True); gi=[np.flatnonzero(inv==i) for i in range(len(ud))]
PB=np.array([yb]+[yb[np.concatenate([gi[i] for i in rng.permutation(len(ud))])] for _ in range(100)]); PR=np.array([yr]+[rng.permutation(yr) for _ in range(100)])
minr=max(3,int(.15*len(yr))); best=np.full(101,-9.); ob=[]; nc=0
for z in range(0,len(I),3000):
    Mb=A[I[z:z+3000]]&A[J[z:z+3000]]; Mr=B[I[z:z+3000]]&B[J[z:z+3000]]; g=(Mb.sum(1)>=.08*len(yb))&(Mb.sum(1)<=.6*len(yb))&(Mr.sum(1)>=minr)&(Mr.sum(1)<=.6*len(yr))
    if not g.any(): continue
    nc+=g.sum(); Mb=Mb[g].astype(float); Mr=Mr[g].astype(float); tb,ab=T(Mb,PB); tr,ar=T(Mr,PR); sc=np.where((ab<0)&(ar<0),-(tb+tr)/np.sqrt(2),-9); sc=np.where((tb<0)&(tr<0),sc,-9); best=np.maximum(best,sc.max(1)); 
    for u in np.argsort(-sc[0])[:8]: ob.append((sc[0][u],I[z:z+3000][g][u],J[z:z+3000][g][u]))
ob.sort(key=lambda x:-x[0]); print(f"JOINT {s}: {nc} zones losing in both; best score {best[0]:.2f}, luck p {(best[1:]>=best[0]).mean():.2f} (luck median {np.median(best[1:]):.2f})")
for q,i,j in ob[:5]:
    if q>0: show(f"{cu[i][0]}{cu[i][2]}{cu[i][1]:.3g} & {cu[j][0]}{cu[j][2]}{cu[j][1]:.3g}",A[i]&A[j],B[i]&B[j])
