# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
import sys,os,importlib,glob,numpy as np,pandas as pd; from multiprocessing import Pool; S=os.environ["SCRATCH"]; sys.argv=["x",S]; from ee1 import C,MIN,D; import wb1; O="reports/EXH_OOS_2026-12-24_data/fund/"
AC="SELL S1 S2 S3 L0 L1 L2 T3 T4 TB".split(); HX=dict(EXH=(2,3,4,6),HT=(.5,1,2,4)); RG=("any",3,2,4,5)
def one(r):
    p,te,sg,E,y,ex,hs=r; T0=te//MIN*MIN; a=C.k1m(p,T0,ex+2*MIN); t,o,h,l=(a[k] for k in "tohl"); E=E or o[0]; n=min(int(np.searchsorted(t,ex)),len(t)-1); fav=sg*((h if sg>0 else l)/E-1)*100; adv=sg*((l if sg>0 else h)/E-1)*100; op=sg*(o/E-1)*100; bs=np.maximum.accumulate(fav); idx=np.arange(len(t)); last=np.maximum.accumulate(np.where(np.r_[True,bs[1:]>bs[:-1]],idx,0)); ft,fr=C.funding(p)
    if sg<0 and (not len(ft) or ft[0]>te):
        z=[np.load(g) for g in {O+f"{p}-{pd.Timestamp(int(v),unit='ms').strftime('%Y-%m')}.npy" for v in(te,te+D)} if os.path.exists(g)]; z=[v for v in z if len(v)]
        if z: z=np.concatenate(z); ft,fr=z[:,0].astype("int64"),z[:,1]
    F=lambda i:0. if sg>0 or not len(ft) else sum(fr[(ft>te)&(ft<=t[i])])*100
    mk=lambda g,i:g-.1*(1+sg*g/100)-.1+F(i); q={}
    for hh in hs:
        w=int(hh*60); rg=((pd.Series(h).rolling(w).max()/pd.Series(l).rolling(w).min()-1)*100).values
        for b in(3,4):
            for s in RG:
                k=(bs>=b)&(idx-last>=w)&(idx<n); k=k if s=="any" else k&(rg<=s); z=np.nonzero(k)[0]; K=f"{b}|{hh:g}h|{s}"
                for a_ in AC: q[f"{K}|{a_}"]=0.; q[f"{K}|{a_}|x"]=0
                if not len(z): continue
                i=z[0]+1; now=op[i]; q[K+"|now"]=now; q[K+"|w"]=y-F(n)+F(i); q[K+"|rest"]=(t[n]-t[i])/3.6e6; q[K+"|dip"]=adv[i:n+1].min(); q[K+"|age"]=(t[i]-te)/3.6e6
                def put(a_,v,j): q[f"{K}|{a_}"]=v-y; q[f"{K}|{a_}|x"]=int(t[j])
                put("SELL",mk(now,i),i)
                for v in(1,2,3):
                    if now>=v: put(f"S{v}",mk(now,i),i)
                for v in(0,1,2):
                    if now>v:
                        u=np.nonzero(adv[i:n]<=v)[0]
                        if len(u): m=i+u[0]; put(f"L{v}",mk(min(v,op[m]),m),m)
                for nm,v in(("T3",3),("T4",4),("TB",bs[z[0]])):
                    if now>=v: put(nm,mk(now,i),i); continue
                    u=np.nonzero(fav[i:n]>=v+.05)[0]
                    if len(u): m=i+u[0]; put(nm,v-.07+F(m),m)
                    elif y>4: put(nm,v-.07+F(n),n)
    return q
ms=lambda s:int(pd.Timestamp(s).value//10**6); T0_,Y=1738540800000,1767225600000; A=wb1.A
def st(g,y,x,X,a,b):
    d=pd.Series((y*X/100).values).groupby((x//D).values).sum().reindex(range(ms(a)//D,ms(b)//D+1),fill_value=0).values; e=np.r_[1,np.cumprod(1+d)]; return f"{len(g)}·{(y>0).mean():.0%}·{y.mean():+.2f}·{(e[-1]**(1/len(d))-1)*100:+.2f}%/d DD{(e/np.maximum.accumulate(e)-1).min()*100:.0f} wd{d.min()*100:.0f}"
def ba(z,c,X,a,b): f=z[c+"|x"]>0; return st(z,z.y,z.ex,X,a,b)+" -> "+st(z,z.y+z[c],z.ex.where(~f,z[c+"|x"]),X,a,b)+f" | fired {f.sum()} losers {(f&(z.y<-2)).sum()} winners {(f&(z.y>4)).sum()}"
def whole(s,z,c,a,b):
    m={(p,t):(d,x) for p,t,d,x in zip(z.pair,z.te,z[c],z[c+"|x"]) if x>0}; g=A[(A.op>=a)&(A.op<b)].copy(); v_=[m.get((p,t)) if w==s else None for w,p,t in zip(g.s,g.pair,g.op)]; g["y"]=[y+(v[0] if v else 0) for y,v in zip(g.y,v_)]; g["cl"]=[v[1] if v else x for x,v in zip(g.cl,v_)]; k,e,_=wb1.book(g); I=wb1.ind(e,a,b); return f"{len(k)}·{k.y.mean():+.2f}·{I['dcr']:+.2f}%/d DD{I['dd']:.0f} wd{I['wd']:.0f}"
if __name__=="__main__":
    o=pd.read_pickle(S+"/ee1b.pkl"); X=pd.concat([pd.read_csv(f,low_memory=False,usecols=lambda c:c in("opened_at","pair","entry_price")) for f in glob.glob("exports_archive/*_2026-1[12]*.csv")]).dropna(); X["te"]=pd.to_datetime(X.opened_at,format="ISO8601").values.astype("datetime64[s]").astype("int64")*1000; ep={(p,t):e for p,t,e in zip(X.pair,X.te,X.entry_price)}; res={}
    with Pool(6) as P:
        for s in("HT","EXH","HTR","EXHR"):
            z=o[s].reset_index(drop=True); R=pd.DataFrame(P.map(one,[(p,int(t),g,ep.get((p,int(t)//1000*1000)) if s[-1]=="R" else None,y,int(x),HX[s.rstrip("R") if s!="HTR" else "HT"]) for p,t,g,y,x in zip(z.pair,z.te,z.sg,z.y,z.ex)],chunksize=20)); res[s]=pd.concat([z[["pair","te","y","ex","best"]+(["src"] if "src" in z else [])],R],axis=1)
    pd.to_pickle(res,S+"/ee6.pkl"); rng=np.random.default_rng(6)
    for s,XX,PR in(("EXH",.609375,"4|4h|3|S2"),("HT",1.4625,"4|1h|3|L0")):
        z,r=res[s],res[s+"R"]; per=np.where(z.te<T0_,"old",np.where(z.te<Y,"25","26")); U=sorted(set(per)); CS=[f"{b}|{h:g}h|{g}|{a}" for b in(3,4) for h in HX[s] for g in("any",3) for a in AC]
        print(f"\n### {s}: P&L at the stall -> waiting vs selling")
        for b in(4,3):
            for h in HX[s][(2 if s=="EXH" else 0):(3 if s=="EXH" else 3)]:
                for g in(3,"any"):
                    K=f"{b}|{h:g}h|{g}"; q=z[z[K+"|SELL|x"]>0]; print(f"{K}: n {len(q)} median P&L {q[K+'|now'].median():+.1f} (quartiles {q[K+'|now'].quantile(.25):+.1f}/{q[K+'|now'].quantile(.75):+.1f}) hours since entry {q[K+'|age'].median():.0f} rest {q[K+'|rest'].median():.1f}h")
                    for lo,hi in((-9,0),(0,1),(1,2),(2,3),(3,4),(4,9)):
                        w=q[(q[K+"|now"]>=lo)&(q[K+"|now"]<hi)]
                        if len(w): sl=(w.y+w[K+"|SELL"]); a_=w[per[w.index]=="old"] if "old" in U else w[:0]; print(f"    {lo:+d}..{hi:+d}: n {len(w):3d} target {np.mean(w.y>4):4.0%} stop {np.mean(w.y<-2):4.0%} time {np.mean((w.y<=4)&(w.y>=-2)):4.0%} | wait {w.y.mean():+.2f} sell {sl.mean():+.2f} diff {(sl-w.y).mean():+.2f} se {(sl-w.y).std()/max(len(w),1)**.5:.2f} | 2025-26 diff {(sl-w.y)[per[w.index]!='old'].mean():+.2f}")
        day=pd.factorize(z.te//D)[0]; CC=np.zeros((day.max()+1,len(CS))); np.add.at(CC,day,z[CS].values); se=np.sqrt((CC**2).sum(0)); se=np.where(se>0,se,np.inf); t=CC.sum(0)/se; mx=np.concatenate([((rng.choice([-1.,1.],(500,len(CC)))@CC)/se).max(1) for _ in range(8)])
        rx=r[r.te<1798400000000]; rows=[]
        for i,c in enumerate(CS):
            d=z[c]; f=z[c+"|x"]>0; nb=(d.sum()-d.nlargest(3).sum())/len(d); u=[d[per==p].mean() for p in U]; rows.append((t[i],c,f"{c:14} fires {f.sum():3d} (losers {(f&(z.y<-2)).sum()}, winners {(f&(z.y>4)).sum()}) d {d.mean():+.3f} "+" ".join(f"{p} {v:+.3f}" for p,v in zip(U,u))+f" -3best {nb:+.3f} t {t[i]:+.1f} luck {(mx>=t[i]).mean():.2f} real {rx[c].mean():+.2f} (n {(rx[c+'|x']>0).sum()})"+(" *" if min(u)>0 and nb>0 else "")))
        rows.sort(key=lambda v:-v[0]); print("better than today",sum(v[0]>0 for v in rows),"of",len(rows)," stars",sum(v[2][-1]=="*" for v in rows)); print("\n".join(v[2] for v in rows[:14])); print("4h/1h family:"); print("\n".join(v[2] for v in rows if v[1].startswith("4|4h|3|" if s=="EXH" else "4|1h|3|")))
        P=[("2023-25",z[(z.te>=ms("2023-02-03"))&(z.te<ms("2025-02-03"))],"2023-02-03","2025-02-02"),("2025-26",z[z.te>=T0_],"2025-02-03","2026-11-17"),("B28",r[r.src=="B28"],"2026-11-18","2026-12-22"),("LIVE",r[r.src=="LIVE"],"2026-12-22","2026-12-28")]
        if s=="HT": P.insert(2,("MASTER",r[r.src=="MASTER"],"2026-10-30","2026-11-17"))
        for c in [PR]+[v[1] for v in rows if v[2][-1]=="*" and v[1]!=PR][:3]:
            print("\nBEFORE/AFTER",s,c); [print("  ",n,ba(q,c,XX,a,b)) for n,q,a,b in P if len(q)]
            for a,b in(("2023-02-03","2025-02-03"),("2025-02-03","2026-11-14")): print("   WHOLE",a[:4],whole(s,z,c,ms(a),ms(b)))
        K="4|4h" if s=="EXH" else "4|1h"; print("\nrange neighbours",{g:{a:(int((z[f'{K}|{g}|{a}|x']>0).sum()),round(float(z[f"{K}|{g}|{a}"].mean()),3)) for a in("SELL","S2","L0","L1","L2","TB")} for g in(2,3,4,5,"any")})
