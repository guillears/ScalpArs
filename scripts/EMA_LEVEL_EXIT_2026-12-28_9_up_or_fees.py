# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
from ee6 import *
V=.2
def two(r):
    p,te,sg,E,y,ex,hs=r; T0=te//MIN*MIN; a=C.k1m(p,T0,ex+2*MIN); t,o,h,l=(a[k] for k in "tohl"); E=E or o[0]; n=min(int(np.searchsorted(t,ex)),len(t)-1); fav=sg*((h if sg>0 else l)/E-1)*100; adv=sg*((l if sg>0 else h)/E-1)*100; op=sg*(o/E-1)*100; bs=np.maximum.accumulate(fav); idx=np.arange(len(t)); last=np.maximum.accumulate(np.where(np.r_[True,bs[1:]>bs[:-1]],idx,0)); ft,fr=C.funding(p)
    if sg<0 and (not len(ft) or ft[0]>te):
        z=[np.load(g) for g in {O+f"{p}-{pd.Timestamp(int(v),unit='ms').strftime('%Y-%m')}.npy" for v in(te,te+D)} if os.path.exists(g)]; z=[v for v in z if len(v)]
        if z: z=np.concatenate(z); ft,fr=z[:,0].astype("int64"),z[:,1]
    F=lambda i:0. if sg>0 or not len(ft) else sum(fr[(ft>te)&(ft<=t[i])])*100
    mk=lambda g,i:g-.1*(1+sg*g/100)-.1+F(i); q={}
    def put(k,v=None,j=0): q[k]=0. if v is None else v-y; q[k+"|x"]=0 if v is None else int(t[j])
    def stop(k,i):
        u=np.nonzero(adv[i:n]<=V)[0]; put(k,*((mk(min(V,op[i+u[0]]),i+u[0]),i+u[0]) if len(u) else ()))
    def tgt(k,i):
        u=np.nonzero(fav[i:n]>=V+.05)[0]; put(k,*((V-.07+F(i+u[0]),i+u[0]) if len(u) else ((V-.07+F(n),n) if y>4 else ())))
    for b in(3,4,5):
        z=np.nonzero(fav[:n]>=b)[0]; stop(f"PEAK{b}",z[0]+1) if len(z) and z[0]+1<n else put(f"PEAK{b}")
    for hh in hs:
        w=int(hh*60); rg=((pd.Series(h).rolling(w).max()/pd.Series(l).rolling(w).min()-1)*100).values
        for g in(3,"any"):
            k=(bs>=4)&(idx-last>=w)&(idx<n); k=k if g=="any" else k&(rg<=g); z=np.nonzero(k)[0]; K=f"4|{hh:g}h|{g}"
            if not len(z): [put(f"{K}|{a_}") for a_ in("UP","UPTP","BEF")]; continue
            i=z[0]+1
            if op[i]>=V: put(K+"|UP",mk(op[i],i),i); put(K+"|UPTP",mk(op[i],i),i); stop(K+"|BEF",i)
            else: put(K+"|UP"); tgt(K+"|UPTP",i); tgt(K+"|BEF",i)
    return q
if __name__=="__main__":
    o=pd.read_pickle(S+"/ee1b.pkl"); X=pd.concat([pd.read_csv(f,low_memory=False,usecols=lambda c:c in("opened_at","pair","entry_price")) for f in glob.glob("exports_archive/*_2026-1[12]*.csv")]).dropna(); X["te"]=pd.to_datetime(X.opened_at,format="ISO8601").values.astype("datetime64[s]").astype("int64")*1000; ep={(p,t):e for p,t,e in zip(X.pair,X.te,X.entry_price)}; rng=np.random.default_rng(9)
    for s,XX,PR in(("EXH",.609375,("4|4h|3|UP","4|4h|3|UPTP","4|4h|3|BEF","PEAK4")),("HT",1.4625,("4|1h|3|UP","4|1h|3|UPTP","4|1h|3|BEF","PEAK4"))):
        res=[]
        with Pool(6) as P:
            for k in(s,s+"R"):
                z=o[k].reset_index(drop=True); R=pd.DataFrame(P.map(two,[(p,int(t),g,ep.get((p,int(t)//1000*1000)) if k[-1]=="R" else None,y,int(x),HX[s]) for p,t,g,y,x in zip(z.pair,z.te,z.sg,z.y,z.ex)],chunksize=20)); res.append(pd.concat([z,R],axis=1))
        z,r=res; CS=[f"4|{h:g}h|{g}|{a}" for h in HX[s] for g in(3,"any") for a in("UP","UPTP","BEF")]+["PEAK3","PEAK4","PEAK5"]; per=np.where(z.te<T0_,"old",np.where(z.te<Y,"25","26")); U=sorted(set(per))
        day=pd.factorize(z.te//D)[0]; CC=np.zeros((day.max()+1,len(CS))); np.add.at(CC,day,z[CS].values); se=np.sqrt((CC**2).sum(0)); se=np.where(se>0,se,np.inf); t=CC.sum(0)/se; mx=np.concatenate([((rng.choice([-1.,1.],(500,len(CC)))@CC)/se).max(1) for _ in range(8)]); rx=r[r.te<1798400000000]; print("\n###",s)
        for i,c in enumerate(CS): f=z[c+"|x"]>0; d=z[c]; fr=rx[c+"|x"]>0; print(f"{c:13} fires {f.sum():4d} losers {(f&(z.y<-2)).sum():3d} winners {(f&(z.y>4)).sum():3d} avg change {d.mean():+.3f} "+" ".join(f"{p} {d[per==p].mean():+.3f}" for p in U)+f" -3best {(d.sum()-d.nlargest(3).sum())/len(d):+.3f} luck {(mx>=t[i]).mean():.2f} | real {fr.sum()} {rx[c].mean():+.2f}")
        PP=[("2023-25",z[(z.te>=ms("2023-02-03"))&(z.te<ms("2025-02-03"))],"2023-02-03","2025-02-02"),("2025-26",z[z.te>=T0_],"2025-02-03","2026-11-17"),("MASTER",r[r.src=="MASTER"],"2026-10-30","2026-11-17"),("B28",r[r.src=="B28"],"2026-11-18","2026-12-22"),("LIVE",r[r.src=="LIVE"],"2026-12-22","2026-12-28")]
        for c in PR:
            print("BEFORE/AFTER",s,c); [print("  ",n,ba(q,c,XX,a,b)) for n,q,a,b in PP if len(q)]
            for a,b in(("2023-02-03","2025-02-03"),("2025-02-03","2026-11-14")): print("   WHOLE",a[:4],whole(s,z,c,ms(a),ms(b)))
        q=r[r.te>1798400000000]; print("today's trade",q.pair.tolist(),{c:round(float((q.y+q[c]).iloc[0]),2) for c in CS if q[c+"|x"].iloc[0]>0})
