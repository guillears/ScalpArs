# Study record (DECISION_LOG 867 / 868): on top of EXH_RALLY. Reads the session's scratch data (SCRATCH); modules bd1 … bd14 are these files under their scratch names.
import io,contextlib,sys,os,numpy as np,pandas as pd; S=sys.argv[1]
src=open(S+"/acc865.py").read().split("for n,l in LIM.items():")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
K,f,per=pd.read_pickle(S+"/bd10.pkl"); R=((K.b0-K.b60<=-5)&(f.ret4_1h>=.25)&(f.atrp_1h>=.75)).values; ks={(str(p),int(t)) for p,t in zip(K.pair[R],K.te[R])}; b=np.array([s=="EXH" and (str(p),int(t)) in ks for s,p,t in zip(A.s,A.pair,A.op)]); st=lambda y:f"{len(y)}·{(y>0).mean()*100:.0f}%·{y.mean():+.2f}"
print("865 skips",mm.sum(),"reversal skips",b.sum(),"both",(mm&b).sum(),"| reversal after 865",st(A.y[b&~mm]))
for n,l in LIM.items():
    a=((A.op>=l[0])&(A.op<l[1])).values; print("\n",n,"skipped on top of 865:",st(A.y[a&b&~mm]))
    for lab,B in(("before",A[a&~mm]),("after",A[a&~mm&~b])):
        kk,e_,_=book(B); i=ind(e_,*l); x=B[B.s=="EXH"]; k2,e2,_=book(x); i2=ind(e2,*l); print("  ",lab,"EXH",st(k2.y),f"{i2['dcr']:+.2f}%/d DD{i2['dd']:.0f} wd{i2['wd']:.0f}","| ACCOUNT",len(kk),f"{i['dcr']:+.2f}%/d DD{i['dd']:.0f} wd{i['wd']:.0f}")
r=pd.read_pickle(S+"/bd12r.pkl"); x=pd.read_pickle(S+"/ee1b.pkl")["EXHR"][["pair","te","ex"]]; r=r.merge(x,on=["pair","te"]); r=r[r.src=="B28"]; D=86400000
def ac(q):
    d=(q.y*.609375/100).groupby((q.ex//D).astype("int64")).sum(); d=d.reindex(range(int(r.ex.min()//D),int(r.ex.max()//D)+1),fill_value=0).values; e=np.r_[1,np.cumprod(1+d)]; return f"{(e[-1]**(1/len(d))-1)*100:+.2f}%/d DD{(e/np.maximum.accumulate(e)-1).min()*100:.0f} wd{d.min()*100:.0f}"
print("\nB28 before",st(r.y),ac(r),"after",st(r.y[~r.R]),ac(r[~r.R]))
