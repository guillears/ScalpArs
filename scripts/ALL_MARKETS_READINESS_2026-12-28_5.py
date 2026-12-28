# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys; S=sys.argv[1]; sys.path.insert(0,S); from su3 import *; import os,tp1; sys.path.insert(0,os.getcwd())
from services import exhaustion as X; from config import trading_config as tc; th=tc.thresholds; M=60000
z=mk(); ti=q.index.values; qa=q[["o","h","l","c"]].values; dy=q[(q.index+H)%D==0]
def inp(hc):
    i=np.searchsorted(ti,hc); h1=[[int(ti[j]),*qa[j]] for j in range(max(0,i-2190),i)]; x=dy[dy.index<hc]; x=x.iloc[-1000:]
    return X.btc_rally_inputs(h1,[[int(t//D*D),0,0,0,c] for t,c in zip(x.index,x.c)],hc)
def acct(p,T):
    d=sorted({tp1.day(T),tp1.day(T-7200000)}); fs=[tp1.MD+f"{p}-{x}.npy" for x in d]; a=[np.load(f) for f in fs if os.path.exists(f)]; a=[x for x in a if len(x)]
    if not a: return None
    a=np.concatenate(a); k=list(tp1.C).index("tacc"); e=300000 if T>=1714521600000 else 0
    return X.acct_chg30([dict(timestamp=int(r[0])+e,longShortRatio=str(r[k])) for r in a if np.isfinite(r[k]) and r[0]+e<=T],T)
T_=pd.read_pickle(S+"/tp3.pkl"); W=pd.concat([T_["G"],T_["B"]]); W["te"]=W.te.astype("int64"); W=W[W.te>=Q0]; hs=np.unique(W.te.values//H*H)
r=np.random.default_rng(1); hh_=np.unique(np.r_[r.choice(hs,500,replace=False),np.unique(W.te.values[on(z,W.te.values)]//H*H)])
got=[X.rally_on(inp(int(h)),th) for h in hh_]; st_=on(z,hh_); print("rally state hours",len(hh_),"same",sum(bool(a)==bool(b) and a is not None for a,b in zip(got,st_)),"unread",sum(a is None for a in got),"rally",int(np.sum(st_)))
R=W[on(z,W.te.values)]; v=[acct(p,int(t)) for p,t in zip(R.pair.astype(str),R.te)]; v=np.array([np.nan if x is None else x for x in v]); a=R.A30.values.astype(float); o=np.isfinite(v)&np.isfinite(a)
sk=set(zip(R.pair.astype(str)[v>=-.05-1e-9],R.te.values[v>=-.05-1e-9])); E=A[A.s=="EXH"]
def m_(tol=900000):
    o=np.zeros(len(A),bool); 
    d={}
    for p,t in sk: d.setdefault(p,[]).append(t)
    for i,(s,p,t) in enumerate(zip(A.s,A.pair.astype(str),A.op.values)): o[i]= s=="EXH" and any(abs(t-x)<=60000 for x in d.get(p,[]))
    return o
mm=m_(); print("matched",mm.sum(),"of",len(sk))
for n,l in LIM.items():
    a=(A.op>=l[0])&(A.op<l[1])
    for lab,B in(("before",A[a]),("after",A[a&~mm])):
        kk,e_,_=book(B); i=ind(e_,*l); x=B[B.s=="EXH"].y.values; k2,e2,_=book(B[B.s=="EXH"]); i2=ind(e2,*l)
        print(n,lab,"ACCOUNT",len(kk),f"{i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}","EXH",g(x),f"{i2['dcr']:+.2f}/{i2['dd']:.0f}")
    print(n,"skipped",g(A.y.values[a&mm]))
