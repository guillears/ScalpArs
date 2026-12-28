# Study record (DECISION_LOG 867 / 868): replacements of BEAR80 on the whole account. Reads the session's scratch data (SCRATCH); modules bd1 … bd14 are these files under their scratch names.
import os,re,numpy as np,pandas as pd,wb1; S=os.environ["SCRATCH"]; D=86400000; M5=300000; ms=lambda s:int(pd.Timestamp(s).value//10**6)
A=wb1.A.copy(); K=pd.read_pickle(S+"/bd3K.pkl"); Z=pd.read_pickle(S+"/bd3Z.pkl"); A=A.reset_index(drop=True)
k={(p,int(t)):(b,pk,d) for p,t,b,pk,d in zip(K.pair,K.te,K.b0,K.pk,K.d30)}; off={(p,int(t)) for p,t,b,pk in zip(K.pair,K.te,K.b0,K.pk) if pk>80 and b<=80}
z=pd.DataFrame(dict(s="EXH",pair=Z.pair.values,op=Z.te.values.astype("int64"),cl=Z.ex.values.astype("int64"),y=Z.y.values,r30=(Z.d30>=5).values,r60=(Z.d60>=5).values,tn=(Z.turn>=5).values)); isoff=np.array([s=="EXH" and (p,int(t)) in off for s,p,t in zip(A.s,A.pair,A.op)])
V={"today: block >80":(A,None),"filter OFF":(A,z),"block >80 rising 30m":(A,z[~z.r30]),"block >80 rising 60m":(A,z[~z.r60]),"block >80 only if off its high (5+)":(A,z[~z.tn]),"no level; block coming off >80":(A[~isoff],z),"both 'coming down' blocks":(A[~isoff],z[~z.tn]),"today + block coming off >80":(A[~isoff],None)}
for a,b in(("2025-02-03","2026-11-14"),("2023-06-30","2025-02-03")):
    print("\n",a,"->",b)
    for n,(q,x) in V.items():
        g=pd.concat([q,x[["s","pair","op","cl","y"]]],ignore_index=True) if x is not None else q; g=g[(g.op>=ms(a))&(g.op<ms(b))]; e=g[g.s=="EXH"]; ke,ee,_=wb1.book(e); ie=wb1.ind(ee,ms(a),ms(b)); kk,ev,_=wb1.book(g); I=wb1.ind(ev,ms(a),ms(b)); print(f"{n:36} EXH {len(ke)} · {(ke.y>0).mean():.0%} · {ke.y.mean():+.2f} · {ie['dcr']:+.2f}%/d DD{ie['dd']:.0f} wd{ie['wd']:.0f} | ACCOUNT {len(kk)} · {I['dcr']:+.2f}%/d DD{I['dd']:.0f} wd{I['wd']:.0f}")
# B28 + live, EXH only
B=pd.read_pickle(S+"/bd5B.pkl"); B=B[B.also=="BEAR80 only"]; R=pd.read_pickle(S+"/ee1b.pkl")["EXHR"]; r=R[R.src=="B28"]; s=lambda y:f"{len(y)} · {(y>0).mean():.0%} · {y.mean():+.2f}"
def ac(y,x): 
    d=(pd.Series(np.asarray(y)*.609375/100)).groupby((np.asarray(x)//D).astype("int64")).sum(); d=d.reindex(range(int(d.index.min()),int(d.index.max())+1),fill_value=0).values; e=np.r_[1,np.cumprod(1+d)]; return f"{(e[-1]**(1/len(d))-1)*100:+.2f}%/d DD{(e/np.maximum.accumulate(e)-1).min()*100:.0f} wd{d.min()*100:.0f}"
print("\nB28 ON",s(r.y),ac(r.y,r.ex)," OFF",s(pd.concat([r.y,B.y])),ac(np.r_[r.y,B.y],np.r_[r.ex.astype(float),B.ex]))
KD="reports/B30_EXH_PARITY_2026-12-14_data/k5m/"; T=np.unique([int(t.value//10**6)//M5*M5-M5-j*3*M5 for t in B.t for j in range(9)]); Q=[];L=[]
for f in os.listdir(KD):
    if not f.endswith("USDT.csv"): continue
    a=pd.read_csv(KD+f).values.astype(float)
    if len(a)<400: continue
    t=a[:,0].astype("int64"); g=np.arange(t[0],t[-1]+1,M5); j=((t-t[0])//M5).astype(int); c=np.full(len(g),np.nan); c[j]=a[:,4]; v=np.zeros(len(g)); v[j]=a[:,6]; e=pd.Series(c).ffill().ewm(span=20,adjust=False).mean().values; sl=np.r_[[np.nan]*3,(e[3:]/e[:-3]-1)*100]; q=pd.Series(v).rolling(288).sum().values; ok=(T>=g[0]+300*M5)&(T<=g[-1]); i=((T[ok]-g[0])//M5).astype(int); x=np.full(len(T),-1.); w=np.full(len(T),np.nan); x[ok]=np.nan_to_num(q[i],nan=-1); w[ok]=sl[i]; Q.append(x);L.append(w)
Q=np.stack(Q);L=np.stack(L); ix=np.argsort(-Q,0)[:50]; o=dict(zip(T,(np.take_along_axis(L,ix,0)<-.02).mean(0)*100)); n=dict(zip(T,(Q>0).sum(0)))
for r_ in B.itertuples():
    t0=int(r_.t.value//10**6)//M5*M5-M5; x=[o[t0-j*3*M5] for j in range(9)]; print(r_.pair,r_.t,r_.y,"now %.0f 30m %.0f 60m %.0f high2h %.0f"%(x[0],x[2],x[4],max(x)),"coins",n[t0])
