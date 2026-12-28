# Study record (DECISION_LOG 867 / 868): BTC strength inside easing: theory table + exhaustive scan. Reads the session's scratch data (SCRATCH); modules bd1 … bd14 are these files under their scratch names.
import os,itertools,numpy as np,pandas as pd,ox2,frenzy_ta_build as TB; S=os.environ["SCRATCH"]; D=86400000; M5=300000; rng=np.random.default_rng(11)
ew=lambda x,n:pd.Series(x).ewm(alpha=1/n,adjust=False).mean().values; em=lambda x,n:pd.Series(x).ewm(span=n,adjust=False).mean().values
def feats(t,o,h,l,c,v,T):  # T = decision times; only bars closed by T
    F={}
    for tf,k in(("5m",1),("15m",3),("1h",12)):
        b=t//(M5*k); u,i=np.unique(b,return_index=True); e=np.r_[i[1:],len(t)]; full=(e-i)==k; H=np.maximum.reduceat(h,i); L=np.minimum.reduceat(l,i); C=c[e-1]; O=o[i]; V=np.add.reduceat(v,i); cl=(u+1)*M5*k
        pc=np.r_[C[0],C[:-1]]; tr=np.maximum.reduce([H-L,abs(H-pc),abs(L-pc)]); up=H-np.r_[H[0],H[:-1]]; dn=np.r_[L[0],L[:-1]]-L; atr=ew(tr,14); pd_=100*ew(np.where((up>dn)&(up>0),up,0),14)/atr; md=100*ew(np.where((dn>up)&(dn>0),dn,0),14)/atr; adx=ew(np.nan_to_num(100*abs(pd_-md)/(pd_+md)),14); di=pd_-md
        d=np.diff(C,prepend=C[0]); rsi=100-100/(1+ew(np.maximum(d,0),14)/np.maximum(ew(np.maximum(-d,0),14),1e-12)); e20,e13,e50=em(C,20),em(C,13),em(C,50); R=lambda x,n,f:getattr(pd.Series(x).rolling(n,min_periods=1),f)().values; lag=lambda x,n:np.r_[np.full(n,np.nan),x[:-n]]
        lo24=R(L,24,"min"); hi24=R(H,24,"max")
        q=dict(adx=adx,dadx=adx-lag(adx,3),di=di,ddi=di-lag(di,3),pdi=pd_,rsi=rsi,drsi=rsi-R(rsi,8,"min"),vs20=(C/e20-1)*100,sl20=(e20/lag(e20,3)-1)*100,x1350=(e13/e50-1)*100,brk=(C/lag(R(H,12,"max"),1)-1)*100,reb=(C-lo24)/atr,off=(hi24-C)/atr,ret1=(C/lag(C,1)-1)*100,ret4=(C/lag(C,4)-1)*100,ret12=(C/lag(C,12)-1)*100,volr=V/lag(R(V,20,"mean"),1),atrp=atr/C*100,turn6=np.where((di>0)&(R(di,6,"min")<0),1.,0.),upv=pd.Series(np.where(C>O,V,0)).rolling(8).sum().values/R(V,8,"sum"))
        j=np.searchsorted(cl,T,side="right")-1; ok=(j>200)&(T-cl[np.maximum(j,0)]<M5*k)
        for n,x in q.items(): F[f"{n}_{tf}"]=np.where(ok,x[np.maximum(j,0)],np.nan)
    return pd.DataFrame(F)
def BT():
    a=np.load("reports/HIGH_ATR_2026-11-18_data/k5m/BTCUSDT.npy"); n=TB.load("BTCUSDT"); n=np.c_[tuple(np.asarray(q,float) for q in n[:6])]; a=a[:,:6].astype(float); x=ox2.ld("BTCUSDT"); r=x[7]; x=np.c_[tuple(np.asarray(q,float)[r] for q in x[:6])]; print("overlap old/npy same close",np.mean(abs(np.array([v for v in pd.merge(pd.DataFrame(x).iloc[:,[0,4]],pd.DataFrame(a).iloc[:,[0,4]],on=0).values[:, 1:].T])[0]/pd.merge(pd.DataFrame(x).iloc[:,[0,4]],pd.DataFrame(a).iloc[:,[0,4]],on=0).values[:,2]-1)<1e-6).round(3)); x=x[x[:,0]<a[0,0]]; a=a[a[:,0]<n[0,0]]; a=np.r_[x,a,n]; a=a[np.unique(a[:,0],return_index=True)[1]]; print("BTC bars",len(a),"gaps",(np.diff(a[:,0])!=M5).sum()); return (a[:,0].astype("int64"),*[a[:,i] for i in range(1,6)])
SG={"DI up":lambda f,t:f["di_"+t]>0,"DI up + ADX rising":lambda f,t:(f["di_"+t]>0)&(f["dadx_"+t]>0),"DI up + ADX>=20":lambda f,t:(f["di_"+t]>0)&(f["adx_"+t]>=20),"DI up + ADX>=25":lambda f,t:(f["di_"+t]>0)&(f["adx_"+t]>=25),"RSI>=50":lambda f,t:f["rsi_"+t]>=50,"RSI +10 off low":lambda f,t:f["drsi_"+t]>=10,"above EMA20":lambda f,t:f["vs20_"+t]>0,"above EMA20, rising":lambda f,t:(f["vs20_"+t]>0)&(f["sl20_"+t]>0),"EMA13>EMA50":lambda f,t:f["x1350_"+t]>0,"above prior 12-bar high":lambda f,t:f["brk_"+t]>0,"rebound>=1 ATR":lambda f,t:f["reb_"+t]>=1,"rebound>=2 ATR":lambda f,t:f["reb_"+t]>=2,"DI turned up <=6 bars":lambda f,t:f["turn6_"+t]>0}
if __name__=="__main__":
    ms=lambda s:pd.Timestamp(s).value//10**6; G=pd.read_pickle(S+"/bd6.pkl"); K=G[G.set=="K"].copy(); K=K[K[[f"b{m}" for m in range(0,121,15)]].notna().all(axis=1)].sort_values("te").reset_index(drop=True); T=K.te.values.astype("int64"); CUT=1717286400000+20*D; f=feats(*BT(),T); print("coverage",f.notna().all(axis=1).mean().round(3)); K["pk"]=K[[f"b{m}" for m in range(0,121,15)]].max(axis=1)
    f["bear"]=K.b0; f["dbear"]=K.b0-K.b60; f["fallpk"]=K.pk-K.b0; f["pk"]=K.pk; per=np.select([T<ms("2023-02-03"),T<ms("2025-02-03")],[0,1],2); y=K.y.values; day=T//D
    pd.to_pickle((K,f,per),S+"/bd10.pkl"); GR={"OFF80":((K.pk>80)&(K.b0<=80)).values,"FALL60":(K.b0-K.b60<=-5).values,"ALL":np.ones(len(K),bool)}
    def P(m):
        s=pd.DataFrame(dict(y=y[m],d=day[m])).groupby("d").y.agg(["sum","count"]).values
        if len(s)<5: return np.nan
        i=rng.integers(0,len(s),(2000,len(s))); return ((s[i,0].sum(1)/s[i,1].sum(1))<0).mean()
    st=lambda m:f"{m.sum()}·{(y[m]>0).mean()*100:.0f}%·{y[m].mean():+.2f}" if m.sum() else "0"
    u,inv=np.unique(day,return_inverse=True); gi=[np.flatnonzero(inv==i) for i in range(len(u))]; up=np.array([per[g[0]] for g in gi]); shuf=lambda:y[np.concatenate([gi[i] for p in(0,1,2) for i in rng.permutation(np.flatnonzero(up==p))])]; Y=np.stack([y]+[shuf() for _ in range(500)])
    print("\nTHEORY TABLE: with the sign -> without, inside the group")
    M=[];N=[]
    for g in("OFF80","FALL60","ALL"):
        for n,fn_ in SG.items():
            for t in("5m","15m","1h"):
                m=GR[g]&fn_(f,t).values; r=GR[g]&~m
                if m.sum()<20: continue
                M.append((m,r)); N.append((g,n,t))
                if g=="OFF80": print(f"{g} {n:26}{t:4} {st(m):18} vs {st(r):18} P<0 {P(m):.2f} | "+" ".join(f"{st(m&(per==p))}" for p in(0,1,2)))
    def zs(Ys,M): return np.stack([(Ys[:,r].mean(1)-Ys[:,m].mean(1))/np.sqrt(y.var()*(1/m.sum()+1/r.sum())) for m,r in M],1)
    Z=zs(Y,M); 
    for g in("OFF80","FALL60","ALL"): ii=[i for i,n in enumerate(N) if n[0]==g]; b=ii[int(Z[0][ii].argmax())]; print(g,"best 'reversal = worse'",N[b],st(M[b][0]),"vs",st(M[b][1]),"by period",[st(M[b][0]&(per==p)) for p in(0,1,2)],"z",Z[0,b].round(2),"luck",(Z[1:,ii].max(1)>=Z[0,b]).mean(),"| cells worse/better",(Z[0][ii]>0).sum(),(Z[0][ii]<0).sum())
    # exhaustive
    for g in("OFF80","FALL60"):
        i0=np.flatnonzero(GR[g]); yy=Y[:,i0]; q=f.values[i0]; cols=list(f.columns); pp=per[i0]; B=[];nm=[]
        for j,cn in enumerate(cols):
            for a in(.2,.33,.5,.67,.8):
                c=np.nanquantile(q[:,j],a)
                for s_ in("<=",">"): B.append(q[:,j]<=c if s_=="<=" else q[:,j]>c); nm.append(f"{cn}{s_}{c:.3g}")
        n1=len(B); tc=[k for k in range(n1) if (k//2)%5 in(1,3) and ((k//2)%5==1)==(k%2==0)]
        for a_,b_ in itertools.combinations(tc,2):
            if nm[a_].split("<")[0].split(">")[0]==nm[b_].split("<")[0].split(">")[0]: continue
            m=B[a_]&B[b_]
            if m.sum()>=40: B.append(m); nm.append(nm[a_]+" & "+nm[b_])
        B=np.array(B); W=B.astype("float32"); n=W.sum(1); tot=yy.sum(1)[:,None]; sm=(yy.astype("float32")@W.T); mu=sm/n; re=(tot-sm)/(len(i0)-n); z=np.nan_to_num((re-mu)/np.sqrt(y.var()*(1/n+1/(len(i0)-n))),nan=-9); neg3=np.ones((len(yy),len(n)),bool)
        for p in(0,1,2): w=W*(pp==p); k=w.sum(1); neg3&=((yy.astype("float32")@w.T)<0)&(k>=5)
        for tag,sl in(("1D",slice(0,n1)),("2D",slice(n1,None))):
            zz=z[:,sl]; o=np.argsort(-zz[0])[:6]; print(f"\n{g} {tag}: {zz.shape[1]} cells, best z {zz[0].max():.2f}, luck {(zz[1:].max(1)>=zz[0].max()).mean():.2f}; negative in all 3 periods: {neg3[0,sl].sum()} vs {np.median(neg3[1:,sl].sum(1)):.0f} by luck (p {(neg3[1:,sl].sum(1)>=neg3[0,sl].sum()).mean():.2f})")
            off=sl.start or 0
            for k in o: m=np.zeros(len(y),bool); m[i0[B[off+k]]]=1; print("   ",nm[off+k],st(m),"vs",st(GR[g]&~m),"| "+" ".join(st(m&(per==p)) for p in(0,1,2)))
