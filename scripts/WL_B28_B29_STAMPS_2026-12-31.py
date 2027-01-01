# Study record 2026-12-31 (DECISION_LOG 873): winners vs losers on every entry stamp, B28 + B29. Run from the repo root with SCRATCH = the folder of the cached study files.
import pandas as pd,numpy as np,sys
SL,eras,ncov=sys.argv[1],sys.argv[2],float(sys.argv[3])
b=pd.read_csv("reports/MASTER_POOL_stacked.csv",low_memory=False); b=b[(b.entry_strategy==SL)&b.stack_keep.astype(bool)&b.stack_pct.notna()]
if eras!="ALL": b=b[b.era.isin(eras.split(","))]
b=b.sort_values("opened_at").reset_index(drop=True); y=b.stack_pct.values.astype(float); n=len(y)
b["hour"]=pd.to_datetime(b.opened_at.str[:19]).dt.hour; b["dow"]=pd.to_datetime(b.opened_at.str[:19]).dt.dayofweek
skip={"entry_fee","entry_price","entry_order_type","entry_strategy","entry_exh_decision_price","entry_frenzy_vwap","entry_frenzy_willy_spike_high","entry_desired_notional","entry_liquidity_cap_notional"}
cols=[];low=[]
X={}
for c in [c for c in b.columns if c.startswith("entry_")]+["hour","dow"]:
    if c in skip: continue
    v=b[c]
    if v.dtype==object or str(v.dtype).startswith("str"): v=v.map({"True":1,"False":0,True:1,False:0}) if set(map(str,v.dropna().unique()))<={"True","False"} else pd.to_numeric(v,errors="coerce")
    v=v.astype(float)
    if v.notna().mean()<ncov:
        if v.notna().any(): low.append(c)
        continue
    if v.nunique()<2: continue
    X[c]=v.values
mn=max(3,int(np.ceil(.18*n)))
M=[];N=[]
def cuts(v):
    s=np.unique(v[~np.isnan(v)]); q=set(np.nanpercentile(v,[25,33,50,67,75]))|({0.0} if s[0]<0<s[-1] else set())
    return sorted(q)
for c,v in X.items():
    seen=set()
    for q in cuts(v):
        m=(v>q); k=m.sum()
        if m.tobytes() in seen or k<mn or n-k<mn: continue
        seen.add(m.tobytes()); M.append(m); N.append((c,q))
M=np.array(M)
def tst(M,Y):
    # Y: (R,n)
    k=M.sum(1).astype(float); s=Y@M.T; s2=(Y**2)@M.T; T=Y.sum(1)[:,None]; T2=(Y**2).sum(1)[:,None]
    a=s/k; c=(T-s)/(n-k); va=s2/k-a*a; vc=(T2-s2)/(n-k)-c*c
    pv=((va*k+vc*(n-k))/(n-2)); return (a-c)/np.sqrt(np.maximum(pv,1e-9)*(1/k+1/(n-k))),a,c
rng=np.random.default_rng(1); P=np.array([rng.permutation(y) for _ in range(400)])
t,a,c=tst(M,y[None]); t,a,c=t[0],a[0],c[0]; nul=np.abs(tst(M,P)[0]).max(1)
w=lambda m:f"{int(m.sum())}·{(y[m]>0).mean()*100:.0f}%·{y[m].mean():+.2f}"
e=b.era.values
print(f"### {SL} {eras} n={n} WR {(y>0).mean()*100:.0f}% avg {y.mean():+.2f} · {len(X)} vars, {len(M)} 1D cells, low-coverage {len(low)}")
print(" BEST 1D |t|",round(np.abs(t).max(),2),"luck p",round((nul>=np.abs(t).max()).mean(),2))
o=np.argsort(-np.abs(t)); d=set();r=0
for i in o:
    if N[i][0] in d: continue
    d.add(N[i][0]);m=M[i]; r+=1
    ex="" if len(set(e))<2 else " | "+" ; ".join(f"{g}: >{w(m&(e==g)) if (m&(e==g)).any() else '0'} ≤{w(~m&(e==g)) if (~m&(e==g)).any() else '0'}" for g in ("B28","B29") if (e==g).any())
    print(f"  {N[i][0]} > {N[i][1]:.4g}: {w(m)} vs ≤ {w(~m)} t{t[i]:+.1f}{ex}")
    if r>=14: break
# 2D bad cell = A&B
if n>=20:
    A=np.concatenate([M,~M]); NA=[(x,q,">") for x,q in N]+[(x,q,"≤") for x,q in N]
    med=[i for i,(x,q,s) in enumerate(NA)]
    I,J=np.triu_indices(len(A),1)
    nm=np.array([hash(x[0]) for x in NA]); k=nm[I]!=nm[J]; I,J=I[k],J[k]
    if len(I)>400000: 
        g=np.random.default_rng(0).choice(len(I),400000,replace=False); full=len(I)
    best=np.zeros(60); obs=[]
    Pm=P[:60]; AF=A.astype(np.float32)
    for z in range(0,len(I),20000):
        C=A[I[z:z+20000]]&A[J[z:z+20000]]; kk=C.sum(1); ok=(kk>=mn)&(n-kk>=mn)
        if not ok.any(): continue
        C=C[ok].astype(float); ii=I[z:z+20000][ok]; jj=J[z:z+20000][ok]
        tt,aa,cc=tst(C,y[None]); best=np.maximum(best,(-tst(C,Pm)[0]).max(1))
        f=np.argsort(tt[0])[:15]; obs+= [(tt[0][u],ii[u],jj[u],int(C[u].sum())) for u in f]
    obs.sort(); print(f" 2D pairs {len(I)} best bad-zone t {obs[0][0]:.2f} luck p {(best>=-obs[0][0]).mean():.2f}")
    for q in obs[:6]:
        m=A[q[1]]&A[q[2]]; print("   ",NA[q[1]],NA[q[2]],w(m),"vs",w(~m)," | "+" ; ".join(f"{g}: {w(m&(e==g)) if (m&(e==g)).any() else 0} vs {w(~m&(e==g)) if (~m&(e==g)).any() else 0}" for g in ("B28","B29") if (e==g).any()))
print(" low coverage:",low[:12],len(low))
