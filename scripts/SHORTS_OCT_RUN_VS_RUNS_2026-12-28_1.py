# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su3 import *; ms=lambda t:int(pd.Timestamp(t).value//10**6)
RUN=[("24-03","2024-03-05","2024-03-18"),("24-11","2024-11-06","2024-12-21"),("25-05","2025-05-21","2025-05-26"),("25-07","2025-07-09","2025-07-18"),("25-08","2025-08-13","2025-08-17"),("OCT","2025-10-05","2025-10-10")]
o5=pd.read_pickle(S+"/od5.pkl"); T=pd.read_pickle(S+"/tp3.pkl"); E_=pd.concat([T["G"],T["B"]]); D_=pd.read_pickle(S+"/dq.pkl")
z=N["nath"].astype(float).rolling(72,min_periods=1).max()>0; W0,W1=ms("2025-10-01"),ms("2025-10-09")
for s_,X in(("DIST",D_),("EXH",E_)):
    X=X.rename(columns={"te":"op"}).copy(); X["op"]=X.op.astype("int64"); X=X[X.op>=Q0].reset_index(drop=True); X["pair"]=X.pair.astype(str)
    X=X.merge(o5[o5.s==s_][["pair","op","rng1m60","rng1m24","hr1","maxup6h","pull60","Q24","Q1","mcap","turn","turn1h","share1h"]].drop_duplicates(["pair","op"]),on=["pair","op"],how="left")
    # crowding: number of our short signals and pumping coins in the previous 24 h / 72 h
    t=np.sort(A[A.s.isin(["DIST","EXH"])].op.values); X["sig24"]=[np.searchsorted(t,q)-np.searchsorted(t,q-D) for q in X.op]; X["sig72"]=[np.searchsorted(t,q)-np.searchsorted(t,q-3*D) for q in X.op]
    X["btc_ath"]=st(X.op.values)["ath"].values
    C_=[c for c in X.columns if c not in("y","op","w","pair","x","back","day","hy","top") and pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique()>5]
    m=on(z,X.op.values); run=np.full(len(X),"",object)
    for n,a_,b_ in RUN: run[(X.op>=ms(a_))&(X.op<ms(b_))&m]=n
    y=X.y.values; wk=((X.op>=W0)&(X.op<W1)).values; o1=(X.op<B0).values; oc=run=="OCT"
    print(f"\n##### {s_}: {len(C_)} variables; runs",{n:g(y[run==n]) for n,_,_ in RUN})
    R=X[C_].rank(pct=True); L=[]
    for c in C_:
        med={n:R[c][run==n].median() for n,_,_ in RUN if (run==n).sum()>=4 and X[c][run==n].notna().sum()>=3}
        if "OCT" not in med or len(med)<4: continue
        ot=[v for k_,v in med.items() if k_!="OCT"]; q=med["OCT"]; side=1 if q>max(ot) else -1 if q<min(ot) else 0
        if side: L.append((abs(q-(max(ot) if side>0 else min(ot))),c,side,q,X[c][oc].median(),X[c][(run!="")&~oc].median()))
    L.sort(reverse=True); print("outside all other runs:",len(L),"of",len(C_),"| expected by chance for 5 others ~",round(len(C_)*2/6))
    out=~wk&~oc; rows=[]
    for gap,c,side,q,a_,b_ in L:
        v=R[c].values; k=(v>=max(q,.5)) if side>0 else (v<=min(q,.5)); ok=~np.isnan(v); f=lambda s:g(y[s]); rows.append((c,"high" if side>0 else "low",round(q,2),float(f"{a_:.3g}"),float(f"{b_:.3g}"),f(k&ok&out),f(~k&ok&out),round(y[k&ok&out&o1].mean(),2),round(y[k&ok&out&~o1].mean(),2),f(k&ok&oc)))
    print(pd.DataFrame(rows,columns=["var","side","pctile","Oct","other runs","same side, other dates","other side","23-25","25-26","Oct trades there"]).head(45).to_string())
    neg=[r_ for r_ in rows if r_[7]<0 and r_[8]<0]; print("negative in both periods:",neg)
    # luck: shuffled y by week on other dates, best (lowest) mean among the same cells
    ks=[]
    for gap,c,side,q,a_,b_ in L:
        v=R[c].values; k=((v>=max(q,.5)) if side>0 else (v<=min(q,.5)))&out; 
        if k.sum()>=40: ks.append((c,k))
    d=X.op.values//(7*D); u=np.unique(d[out]); yy=y.copy(); ob={c:y[k].mean()-y[out&~k].mean() for c,k in ks}; w=min(ob,key=ob.get); cnt=0; tt_=lambda Y:min((Y[k].mean()-Y[out&~k].mean())/np.sqrt(Y[out].var()*(1/k.sum()+1/(out&~k).sum())) for _,k in ks); o_=tt_(y); nl=[]
    for _ in range(1000): Y=y.copy(); Y[out]=rg.permutation(y[out]); nl.append(tt_(Y))
    print("worst on other dates:",w,round(ob[w],2),"t",round(o_,2),"luck",np.mean(np.array(nl)<=o_).round(3))
