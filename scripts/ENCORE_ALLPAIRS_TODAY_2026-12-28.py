# Study record (reports/ENCORE_LEVEL_AGE_2026-12-28.md, Addendum 1): argument = the session scratch folder with the inputs, not kept.
import pandas as pd,numpy as np,sys,io,contextlib
S=sys.argv[1]
src=open("scripts/ENCORE_LEVEL_AGE_2026-12-28.py").read().split('\nshow("AGE>=180"')[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
R0=pd.read_pickle(S+"/room_d.pkl"); drop={"net","TODAY_h","TODAY_how","mfe","giant","n","nm","pair","te","ent_t","era","eyr","yr","y","E","be","atrabs","hi","lo","prev","listed","relist","spot_sym","n_"}
F=R0[["pair","ent_t"]+[c for c in R0 if c not in drop]]; W=pd.read_pickle(S+"/we_F.pkl"); print("we_F s:",W.s.unique(),W.b.unique())
W=W[W.s.astype(str).str.upper().str.startswith("E")]; q=d.merge(F,on=["pair","ent_t"],how="left")
wc=[c for c in W if c[:2] in("b_","c_") or c in("wday",)]
w=W.rename(columns={"te":"ent_t"})[["pair","ent_t"]+wc].drop_duplicates(["pair","ent_t"]); q=q.merge(w,on=["pair","ent_t"],how="left"); print("we_F matched",q.c_adx.notna().sum())
for nm in("btc","eth"):
    b=np.array(pd.read_pickle(f"{S}/room_{nm}.pkl"),float); b=pd.DataFrame(b,columns=list("tohlc")).drop_duplicates("t"); b["t"]=b.t.astype("int64")
    for lab,ms in(("1h",3600000),("4h",4*3600000),("1d",D)):
        g=b.groupby(b.t//ms).c.last(); e=lambda n:g.ewm(span=n,adjust=False).mean(); z=pd.DataFrame({f"{nm}_50v200_{lab}":(e(50)/e(200)-1)*100,f"{nm}_20v50_{lab}":(e(20)/e(50)-1)*100,f"{nm}_pxv200_{lab}":(g/e(200)-1)*100}); z.index=z.index+1
        ix=q.ent_t//ms;
        for c in z: q[c]=z[c].reindex(ix).values
q["lvl_age"]=q.age.replace(np.inf,5000); q["lvl_up"]=q.be
y=q.y.values; era=q.era.values; ERA=["2021-24","2025","2026"]; big=y>=30
f=lambda x:f"{len(x):3d} {(x.y>0).mean() if len(x) else 0:4.0%} {x.y.mean() if len(x) else 0:+6.1f} big{(x.y>=30).sum()}"
A=[("<90d",q.age<90),(">=90d",(q.age>=90)&np.isfinite(q.age)),("never",np.isinf(q.age))]
for v in("btc_50v200_1d","btc_50v200_4h","btc_50v200_1h"):
    print("\n",v,"cover",q[v].notna().sum())
    for l,m in [("ALL",q.y.notna())]+A:
        for s,k in(("UP",q[v]>0),("DOWN",q[v]<=0)): x=q[m&k]; print(f"  {l:6s}{s:5s}",f(x),"|"," / ".join(f(x[x.era==e]) for e in ERA))
V=[c for c in q if c not in("pair","ent_t","era","y","E","age","fin","hist","be") and q[c].dtype!=object and pd.to_numeric(q[c],errors="coerce").notna().sum()>=100 and q[c].nunique()>1]
M=[];L=[]
for c in V:
    x=pd.to_numeric(q[c],errors="coerce").astype(float).values
    for p in sorted(set(np.nanpercentile(x,[20,30,40,50,60,70,80]).round(6))):
        for s in("<=",">"):
            m=(x<=p) if s=="<=" else (x>p); m=m&np.isfinite(x)
            if 10<=m.sum()<=145: M.append(m);L.append((c,s,p))
M=np.array(M,np.float32); E=[(era==e).astype(np.float32) for e in ERA]; print("\nvars",len(V),"masks",len(M))
Ns=[(M*e)@M.T for e in E]; N=sum(Ns); ok=(N>=15)&(N<=90)&np.all([n>=3 for n in Ns],axis=0); ok&=np.triu(np.ones_like(ok),0); same=np.array([[a[0]==b[0] for b in L] for a in L]) if len(L)<100 else None
cn=np.array([V.index(l[0]) for l in L]); print("zones",int(ok.sum())); ag=np.isin(cn,[V.index("lvl_age")]); AG=ag[:,None]|ag[None,:]
def cen(v):
    o=v.astype(np.float32).copy()
    for e in E: o-=e*(v*e).sum()/e.sum()
    return o
def scan(y):
    neg=np.all([((M*(e*y).astype(np.float32))@M.T)<0 for e in E],axis=0)&ok; out={}
    for k,v in(("win",(y>0).astype(float)),("clip",np.minimum(y,30))):
        c=cen(v); s=c.std(); z=((M*c)@M.T)/(s*np.sqrt(np.maximum(N,1)*(1-N/len(y))+1e-9)); z=np.where(neg,z,0); out[k]=z
    return neg,out
neg,O=scan(y); print("loser zones in 3/3 eras:",int(neg.sum())); rng=np.random.default_rng(7); X=[];cnt=[]
for _ in range(300):
    yy=y.copy()
    for e in ERA: i=np.where(era==e)[0]; yy[i]=rng.permutation(yy[i])
    n2,o2=scan(yy); cnt.append(int(n2.sum())); X.append([o2["win"].min(),o2["clip"].min(),np.where(AG,o2["win"],0).min(),np.where(AG,o2["clip"],0).min()])
X=np.array(X); print("luck gives (median, 95th)",np.median(cnt),np.percentile(cnt,95),"P(count)",(np.array(cnt)>=neg.sum()).mean())
def top(z,col,t,n=7):
    print("\nTOP",t); seen=[]
    for i in np.argsort(z,axis=None):
        a,b=np.unravel_index(i,z.shape)
        if z[a,b]>=0 or len(seen)>=n: break
        key=tuple(sorted((L[a][0],L[b][0])))
        if key in seen: continue
        seen.append(key); m=(M[a]*M[b])>0; x=q[m]
        print(f"p {(X[:,col]<=z[a,b]).mean():.2f}",L[a],L[b],f(x),"|"," / ".join(f(x[x.era==e]) for e in ERA),"| %/d"," / ".join(dcr(q[q.era==e],q[q.era==e])+"->"+dcr(q[(q.era==e)&~m],q[q.era==e]) for e in ERA))
top(O["win"],0,"win"); top(O["clip"],1,"clip"); top(np.where(AG,O["win"],0),2,"age win",5); top(np.where(AG,O["clip"],0),3,"age clip",5)
q.to_pickle(S+"/lvl2d_q.pkl")
