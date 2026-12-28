# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,pandas as pd,numpy as np; S=sys.argv[1]; from wb1 import *; rg=np.random.default_rng(7); z,cnt,mu,S_,k=pd.read_pickle(S+"/qe1.pkl"); n=len(z)
# robustness: block length, and clustering of the shorts
def sim(w,h,L,ns=3000):
    ix=(rg.integers(0,n,(ns,365//L+1))[:,:,None]+np.arange(L)).reshape(ns,-1)[:,:365]%n; zz=z-h*np.clip(mu,0,None)*cnt; lw=np.cumsum(np.log1p(np.clip((zz*w).sum(1),-.95,None)[ix]),1); dc=(np.exp(lw[:,-1]/365)-1)*100; pk=np.maximum.accumulate(np.maximum(lw,0),1); dd=(1-np.exp((lw-pk).min(1)))*100; return f"{np.median(dc):+.2f} p5 {np.percentile(dc,5):+.2f} fall {np.median(dd):.0f} P>50 {(dd>50).mean():.0%}"
for L in(1,7,14,30,60): print("block",L,{q:sim(np.full(5,q),.5,L) for q in(.5,1)})
sc=pd.DataFrame(z,columns=S_); print("daily corr DIST/EXH",sc[["DIST","EXH"]].corr().iloc[0,1].round(2)); 
from numpy import sqrt
print("sd day",(z.sum(1).std()*100).round(2),"by sleeve",dict(zip(S_,(z.std(0)*100).round(2))),"independent sum",round(sqrt((z.var(0)).sum())*100,2))
# real book (not linear) at sizes, history itself
a=A[(A.op>=B0)&(A.op<B1)]; o=A[(A.op>=int(pd.Timestamp('2023-07-01').value//10**6))&(A.op<B0)]
for nm,m in dict(today={},half={q:.5 for q in X0},x75={q:.75 for q in X0},noWILLY={"WILLY":0},WILLYhalf={"WILLY":.5},HThalf={"HT":.5},bothhalf={"WILLY":.5,"HT":.5}).items():
    r=[]
    for h in(0,.5):
        for x,b0,b1 in((a,B0,B1),(o,int(pd.Timestamp('2023-07-01').value//10**6),B0)):
            x=x.copy(); x["y"]=x.y-h*x.groupby("s").y.transform("mean").clip(lower=0); xx={q:v*m.get(q,1) for q,v in X0.items()}; x=x[x.s.map(xx)>0]; kk,e,_=book(x,x=xx); i=ind(e,b0,b1); r.append(f"cut{h} {len(kk)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    print(f"{nm:10}"," | ".join(r))
