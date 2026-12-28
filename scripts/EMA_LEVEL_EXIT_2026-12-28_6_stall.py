# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
import sys,os,importlib,numpy as np,pandas as pd; from multiprocessing import Pool; S=os.environ["SCRATCH"]; sys.argv=["x",S]; C=importlib.import_module("STATE_EXIT_2026-11-21_common"); MIN,D=60000,86400000; O="reports/EXH_OOS_2026-12-24_data/fund/"
BB,HH,SH,AC=(3,4,4.5),(1,2,3,4,6),("any","side"),("SELL","BE"); CS=[f"{b}|{h}h|{s}|{a}" for b in BB for h in HH for s in SH for a in AC]
def one(r):
    p,te,sg,E,y,ex=r; T0=te//MIN*MIN; a=C.k1m(p,T0,ex+2*MIN); t,o,h,l,c=(a[k] for k in "tohlc"); E=E or o[0]; n=min(int(np.searchsorted(t,ex)),len(t)-1); fav=sg*((h if sg>0 else l)/E-1)*100; adv=sg*((l if sg>0 else h)/E-1)*100; bs=np.maximum.accumulate(fav); new=np.r_[True,bs[1:]>bs[:-1]]; last=np.maximum.accumulate(np.where(new,np.arange(len(t)),0)); ft,fr=C.funding(p)
    if sg<0 and (not len(ft) or ft[0]>te):
        z=[np.load(g) for g in {O+f"{p}-{pd.Timestamp(int(v),unit='ms').strftime('%Y-%m')}.npy" for v in(te,te+D)} if os.path.exists(g)]; z=[v for v in z if len(v)]
        if z: z=np.concatenate(z); ft,fr=z[:,0].astype("int64"),z[:,1]
    F=lambda i:0. if sg>0 or not len(ft) else sum(fr[(ft>te)&(ft<=t[i])])*100
    net=lambda px,i:sg*(px*(1-sg*.001)/E-1)*100-.1+F(i); out={}; idx=np.arange(len(t))
    for hh in HH:
        w=hh*60; rg=((pd.Series(h).rolling(w).max()/pd.Series(l).rolling(w).min()-1)*100).values
        for b in BB:
            for s in SH:
                k=(bs>=b)&(idx-last>=w)&(idx<n)
                if s=="side": k&=rg<=3
                z=np.nonzero(k)[0]; key=f"{b}|{hh}h|{s}"
                if not len(z): out.update({f"{key}|{a_}":0. for a_ in AC}); out.update({f"{key}|{a_}|x":0 for a_ in AC}); continue
                i=z[0]+1; out[key+"|SELL"]=net(o[i],i)-y; out[key+"|SELL|x"]=int(t[i]); out[key+"|now"]=sg*(o[i]/E-1)*100
                if sg*(o[i]/E-1)<=0: out[key+"|BE"]=net(o[i],i)-y; out[key+"|BE|x"]=int(t[i])
                else:
                    q=np.nonzero(adv[i:n]<=0)[0]     # target minute n itself keeps priority
                    if len(q): m=i+q[0]; px=E if sg*(o[m]/E-1)>0 else o[m]; out[key+"|BE"]=net(px,m)-y; out[key+"|BE|x"]=int(t[m])
                    else: out[key+"|BE"]=0.; out[key+"|BE|x"]=0
    return out
if __name__=="__main__":
    import wb1; o=pd.read_pickle(S+"/ee1b.pkl"); X=pd.concat([pd.read_csv(f,low_memory=False,usecols=lambda c:c in("opened_at","pair","direction","entry_price")) for f in __import__("glob").glob("exports_archive/*_2026-1[12]*.csv")]).dropna(); X["te"]=pd.to_datetime(X.opened_at,format="ISO8601").values.astype("datetime64[s]").astype("int64")*1000; ep={(p,t):e for p,t,e in zip(X.pair,X.te,X.entry_price)}
    A=wb1.A; bk=A[(A.op>=wb1.B0)&(A.op<wb1.B1)]; res={}
    with Pool(6) as P:
        for s in("HT","EXH","HTR","EXHR"):
            z=o[s].reset_index(drop=True); R=pd.DataFrame(P.map(one,[(p,int(t),g,ep.get((p,int(t)//1000*1000)) if s[-1]=="R" else None,y,int(x)) for p,t,g,y,x in zip(z.pair,z.te,z.sg,z.y,z.ex)],chunksize=20)); res[s]=pd.concat([z[["pair","te","y","ex","best"]+(["src"] if "src" in z else [])],R],axis=1)
    pd.to_pickle(res,S+"/ee5.pkl"); rng=np.random.default_rng(5); T0,Y=1738540800000,1767225600000
    for s in("EXH","HT"):
        z=res[s]; r=res[s+"R"]; rx=r[r.te<1798400000000]; per=np.where(z.te<T0,"old",np.where(z.te<Y,"25","26")); day=pd.factorize(z.te//D)[0]; CC=np.zeros((day.max()+1,len(CS))); np.add.at(CC,day,z[CS].values); se=np.sqrt((CC**2).sum(0)); se=np.where(se>0,se,np.inf); t=CC.sum(0)/se; mx=np.concatenate([((rng.choice([-1.,1.],(500,len(CC)))@CC)/se).max(1) for _ in range(8)]); U=sorted(set(per))
        print(f"\n### {s} coin-flip check: state | n, reach target, needed, P&L now | later -> sold"); 
        for b in BB:
            for h in HH:
                for sh in SH:
                    k=f"{b}|{h}h|{sh}"; f=z[k+"|SELL|x"]>0; g=z[f]; w=g.y>g[k+"|SELL"]+g.y; W=g.y[g.y>4].mean(); L_=g.y[g.y<=4].mean(); sell=(g.y+g[k+"|SELL"]).mean(); fr=r[k+"|SELL|x"]>0
                    print(f"{k:12} n {len(g):4d} target {np.mean(g.y>4):.0%} needed {(sell-L_)/(W-L_):.0%} now {g[k+'|now'].mean():+.1f} | wait {g.y.mean():+.2f} sell {sell:+.2f} | real n {fr.sum()} wait {r.y[fr].mean():+.2f} sell {(r.y+r[k+'|SELL'])[fr].mean():+.2f}")
        print("cell                  d/all",U,"-3best t p | real(w/o the two) | whole acct | fires saved cut"); rows=[]
        for i,c in enumerate(CS):
            d=z[c]; f=z[c+"|x"]>0; nb=(d.sum()-d.nlargest(3).sum())/len(d); m={(p,q):(v,x) for p,q,v,x in zip(z.pair,z.te,d,z[c+"|x"]) if x>0}; q=[m.get((p,u)) if v==s else None for p,u,v in zip(bk.pair,bk.op,bk.s)]; b2=bk.copy(); b2["y"]=[y+(v[0] if v else 0) for y,v in zip(bk.y,q)]; b2["cl"]=[v[1] if v else x for x,v in zip(bk.cl,q)]; k2,e2,_=wb1.book(b2); I=wb1.ind(e2,wb1.B0,wb1.B1); u=[d[per==p].mean() for p in U]; rows.append((t[i],f"{c:20} {d.mean():+.3f} "+" ".join(f"{v:+.2f}" for v in u)+f" {nb:+.2f} {t[i]:+.1f} {(mx>=t[i]).mean():.2f} | {rx[c].mean():+.2f} | {I['dcr']:+.2f} {I['dd']:.0f} | {f.sum()} {(f&(z.y<-2)).sum()} {(f&(z.y>4)).sum()}"+(" *" if min(u)>0 and nb>0 else "")))
        rows.sort(key=lambda v:-v[0]); print("\n".join(v[1] for v in rows[:14])); print("cells better than today",sum(v[0]>0 for v in rows),"of 60, passing the periods",sum(v[1].endswith("*") for v in rows))
        q=r[r.te>1798400000000]; print("prompting",q.pair.tolist(),{c:round(float((q.y+q[c]).iloc[0]),2) for c in CS if len(q) and q[c+"|x"].iloc[0]>0})
