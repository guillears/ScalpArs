# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import os,sys; S=os.environ["SCRATCH"]; sys.path.insert(0,S); sys.argv=["x",S]; import numpy as np,pandas as pd; from multiprocessing import Pool; M=60000; DD=86400000
# placebo: same coin, short opened every 15 min from -6h to +6h around the signal, SL 6 / TP 10 (DIST) or TP 6 (EXH), 24h
def pl(a):
    import fe; p,te,tp=a
    try:
        x=fe.C.k1m(p,te-7*3600000,te+31*3600000); t,o,h,l=(np.asarray(x[k]) for k in("t","o","h","l")); out={}
        if len(t)<1500: return None
        for off in range(-360,361,15):
            t0=te//M*M+off*M; i=np.searchsorted(t,t0)
            if i>=len(t) or t[i]-t0>5*M: continue
            j=np.searchsorted(t,t0+DD); E=o[i]; H_,L_=h[i:j],l[i:j]; s=np.nonzero(H_>=E*1.06)[0]; k=np.nonzero(L_<=E*(1-tp/100))[0]; s=s[0] if len(s) else 10**9; k=k[0] if len(k) else 10**9
            if s==k==10**9:
                if t[min(j,len(t)-1)]-t0<DD-30*M: continue
                r=(1-o[min(j,len(o)-1)]/E)*100
            else: r=-6 if s<=k else tp
            out[off]=r-.2
        i=np.searchsorted(t,te); E=o[i]; f=lambda n:(o[min(i+n,len(o)-1)]/E-1)*100
        return out,f(60),f(240),f(720),f(1440),(E/l[max(0,i-360):i].min()-1)*100,(h[i:i+1440].max()/E-1)*100,(1-l[i:i+1440].min()/E)*100
    except Exception as e: return None
if __name__=="__main__":
    A=pd.read_pickle(S+"/wb.pkl"); A=A[A.s.isin(["DIST","EXH"])&(A.op>=int(pd.Timestamp("2023-07-01").value//10**6))].reset_index(drop=True); W0,W1=[int(pd.Timestamp(t).value//10**6) for t in("2025-10-01","2025-10-09")]
    A["w"]=(A.op>=W0)&(A.op<W1); idx=np.r_[np.nonzero(A.w)[0],np.random.default_rng(1).choice(np.nonzero(~A.w)[0],900,False)]; Z=A.iloc[idx].reset_index(drop=True)
    with Pool(6) as P: r=P.map(pl,[(p,int(t),10 if s=="DIST" else 6) for p,t,s in zip(Z.pair.astype(str),Z.op,Z.s)],chunksize=6)
    Z["r"]=r; Z.to_pickle(S+"/od2.pkl"); ok=Z[Z.r.notna()]; print("covered",len(ok),"of",len(Z))
    for s in("DIST","EXH"):
        for w in(True,False):
            x=ok[(ok.s==s)&(ok.w==w)]; b=lambda lo,hi:np.array([v for q in x.r for k,v in q[0].items() if lo<=k<=hi]); sm=lambda v:f"{(v>0).mean():.0%} {v.mean():+.2f}"
            print(s,"WEEK" if w else "other",len(x),"signal booked",sm(x.y.values),"| same coin: -6..-1h",sm(b(-360,-60)),"at signal",sm(b(0,0)),"+15..60m",sm(b(15,60)),"+1..6h",sm(b(75,360)),"| price after 1h/4h/12h/24h (median)",[round(np.median([q[i] for q in x.r]),1) for i in(1,2,3,4)],"24h mean",round(np.mean([q[4] for q in x.r]),1),"max up med",round(np.median([q[6] for q in x.r]),1),"max down med",round(np.median([q[7] for q in x.r]),1))
