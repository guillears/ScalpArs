# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su3 import *; z=mk()
fd=pd.read_pickle(S+"/dq.pkl").rename(columns={"te":"op"}); fd["s"]="DIST"
T=pd.read_pickle(S+"/tp3.pkl"); fe_=pd.concat([T["G"],T["B"]]).rename(columns={"te":"op"}); fe_["s"]="EXH"; fe_=fe_[fe_.op>=Q0].reset_index(drop=True); 
MK=lambda c:c.startswith(("btc","eth","breadth","frz","n_flag","ethbtc","bear","dd30","brsi","bfund")) or c in("y","op","x","w","day","s","pair","hour","weekend","sl","tp","fund","sp","close","top","hy","bull","rk","ret1_o","F24","F72","gap_F24_5","n_newer_above","year")
fd["op"]=fd.op.astype("int64"); fe_["op"]=fe_.op.astype("int64")
sh={"ret1":"ret1h_pct","ret4":"ret4h_pct","ret24":"ret24h_pct","atr15":"atr15_pct","hrs":"hrs_since_spike","oi_vol":"oi_to_vol24","rsi1h":"rsi1h","ssc":"ssc","f_last":"fund_last","vd":"vd","bar":"bar_ret_pct","clv":"close_pos15","upw":"upwick_share","off_top":"dd_peak_pct","oi1h":"oi_chg1h","glob":"glob_ls","q5":"q5","taker_1h":"taker_1h","volx":"vmult15","pump":"run_pct"}
def prep(a):
    C=[c for c in a.select_dtypes("number") if not MK(c)]; return a,C
def shared():
    o=[]
    for a,m in((fe_,{k:k for k in sh}),(fd,sh)):
        b=pd.DataFrame({k:a[v].rank(pct=True) for k,v in m.items() if v in a}); b["y"]=a.y; b["op"]=a.op; b["s"]=a.s; b["pair"]=a.pair; o.append(b)
    return pd.concat(o,ignore_index=True)
QS=(.2,.25,.33,.4,.5,.6,.67,.75,.8)
def cells(V,C,mn=20):
    M=[];nm=[]
    for j,c in enumerate(C):
        v=V[:,j]; ok=np.isfinite(v)
        if ok.mean()<.8: continue
        for qq in dict.fromkeys(np.nanquantile(v,QS).tolist()):
            hi=ok&(v>=qq); lo=ok&(v<qq)
            if hi.sum()>=mn and lo.sum()>=mn: M.append((hi,lo)); nm.append((c,qq))
    return np.array([m[0] for m in M],float),np.array([m[1] for m in M],float),nm
def tt(Hh,Ll,Y):
    a,b=Hh.sum(1)[:,None],Ll.sum(1)[:,None]; s,u=Hh@Y,Ll@Y; s2,u2=Hh@Y**2,Ll@Y**2; return (s/a-u/b)/np.sqrt((s2/a-(s/a)**2)/a+(u2/b-(u/b)**2)/b)
def blockperm(y,day,n):
    u=[np.nonzero(day==d)[0] for d in np.unique(day)]; return np.stack([y[np.concatenate([u[i] for i in rg.permutation(len(u))])] for _ in range(n)],1)
if __name__=="__main__":
    for nm,(a,C) in dict(DIST=prep(fd),EXH=prep(fe_),BOTH=prep(shared())).items():
        a=a.sort_values("op").reset_index(drop=True); m=on(z,a.op.values); r=a[m].reset_index(drop=True); V=r[C].values.astype(float); y=r.y.values; day=r.op.values//D; h,l,N_=cells(V,C); t=tt(h,l,y[:,None])[:,0]; nul=tt(h,l,blockperm(y,day,2000)); mx=np.nanmax(np.abs(nul),0); o1=r.op.values<B0
        print(f"\n### {nm}: rally {g(y)} | vars {len({c for c,_ in N_})} cells {len(N_)} | best |t| {np.nanmax(abs(t)):.2f} luck {(mx>=np.nanmax(abs(t))).mean():.3f}"); seen=set(); out=a[~m]
        for i in np.argsort(-np.abs(t)):
            c,qq=N_[i]
            if c in seen: continue
            seen.add(c); bad=(h[i] if t[i]<0 else l[i])>0; ob=((out[c]>=qq) if t[i]<0 else (out[c]<qq)).values
            print(f"{c:15}{'>=' if t[i]<0 else '<'}{qq:9.3f} t {t[i]:+.1f} | bad {g(y[bad])} [{g(y[bad&o1])} / {g(y[bad&~o1])}] P<0 {pneg(y[bad],r.op.values[bad]):.2f} | kept {g(y[~bad])} [{y[~bad&o1].mean():+.2f}/{y[~bad&~o1].mean():+.2f}] | same cut, no rally {g(out.y.values[ob])} vs {out.y.values[~ob].mean():+.2f}")
            if len(seen)>=9: break
        for A_,B_,n_ in((o1,~o1,"found 23-25 → read 25-26"),(~o1,o1,"found 25-26 → read 23-25")):
            hh_,ll_=h[:,A_],l[:,A_]; ok=(hh_.sum(1)>=12)&(ll_.sum(1)>=12); tA=np.where(ok,tt(hh_,ll_,y[A_][:,None])[:,0],0); tB=tt(h[:,B_],l[:,B_],y[B_][:,None])[:,0]; top=np.argsort(-abs(tA))[:30]; print("  ",n_,"top-30 cells keep direction",np.mean(np.sign(tA[top])==np.sign(tB[top])).round(2),"avg t there",np.nanmean(tB[top]*np.sign(tA[top])).round(2))
