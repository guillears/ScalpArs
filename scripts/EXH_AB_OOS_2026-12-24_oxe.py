# Study record. Its helper modules ran from a scratch folder ($SCRATCH) under short names (ox1, ox2, ox3, alloc = the EXH_AB_OOS_2026-12-24_* files, fsa = EXH_STRUCTURE_2026-12-24, exht not kept); the input pickles are not in the repo.
from alloc import *
A=pd.read_pickle(S+"ox3.pkl"); A["te"]=A.te.astype("int64"); print("rule",len(A),"priced",A.y.notna().sum(),"no funding file",(A.hasf==False).sum())
A=A[A.y.notna()]; U=A[A.te<1717200000000]; T=A[(A.te>=1719792000000)&(A.te<1735603200000)]
def one(G):
    e={};k=[]
    for i,r in zip(G.index,G.sort_values("te").itertuples()): 
        pass
    G=G.sort_values("te"); 
    for r in G.itertuples():
        if r.te>=e.get(r.pair,0): k.append(r.Index); e[r.pair]=r.x
    return G.loc[k]
B["x"]=B.x.astype("int64"); bt=B[(B.te>=1719792000000)&(B.te<1735603200000)]; t=one(T[T.gate==""]); m=bt.merge(t[["pair","te","y"]],on=["pair","te"],suffixes=("","2")); print(f"PARITY 2024-H2: backtest {len(bt)} {fm(bt.y)} | rebuild {len(t)} {fm(t.y)} | matched {len(m)} ({len(m)/len(bt):.0%} of bt, {len(m)/len(t):.0%} of rebuild) same sign {((m.y>0)==(m.y2>0)).mean():.1%} med|d| {(m.y-m.y2).abs().median():.3f}")
print("gates UNSEEN",{g:fm(U.y[U.gate.str.contains(g)]) for g in("BEAR80","EARLY","SSC_OIVOL","CROWDED","E2","DDRSI")},"none",fm(U.y[U.gate==""]))
G=one(U[U.gate==""]).reset_index(drop=True); G["day"]=G.te//D; G["hy"]=pd.to_datetime(G.te,unit="ms").map(lambda t:f"{t.year}-H{1+(t.month>6)}"); G.to_pickle(S+"oxG.pkl")
ru=(int(G.te.min()//D),int(G.x.max()//D)); print("UNSEEN",fm(G.y),"days",G.day.nunique(),np.round(st(G,*ru),3),"\n  by half",{h:fm(g.y) for h,g in G.groupby("hy")})
Z=dict(A=G.dd30<=-30,A20=G.dd30<=-20,B1=G.age>.5,B2=(G.age>.5)&(G.age<=4),B_1h=G.age>1,B1h_4h=(G.age>1)&(G.age<=4))
for n,z in Z.items():
    dl,t,mx=tt(np.array([z.values]),G.y.values,G.day.values,nb=6000); s=(mx>=abs(t[0])).mean()/2; p=s if t[0]<0 else 1-s
    print(f"\n== {n}: diff {dl[0]:+.2f} t {t[0]:+.2f} one-sided p {p:.3f} | half-years worse:",[f"{h} {g.y[z[g.index]].mean():+.1f}/{g.y[~z[g.index]].mean():+.1f}({z[g.index].sum()})" for h,g in G.groupby("hy")]); tab(n+" UNSEEN",G,ru,z)
z=G[Z["A"]].sort_values("te"); e=(z.te.diff()>14*D).cumsum(); print("\nA episodes:"); [print(" ",pd.to_datetime(g.te.min(),unit="ms").date(),pd.to_datetime(g.te.max(),unit="ms").date(),fm(g.y),"| rest within 45d",fm(G.y[~Z["A"]&(G.te>g.te.min()-45*D)&(G.te<g.te.max()+45*D)])) for _,g in z.groupby(e)]
print("dd30 dose UNSEEN",{str(c):fm(g.y) for c,g in G.groupby(pd.cut(G.dd30,[-100,-40,-30,-20,-10,-5,1]))})
print("age dose UNSEEN",{str(c):fm(g.y) for c,g in G.groupby(pd.cut(G.age,[0,.17,.34,.51,.76,1.01,2.01,4.01,8,25]))})
a5=B.h_hi; print("age dose 2024-26",{str(c):fm(g.y) for c,g in B.groupby(pd.cut(a5,[0,.17,.34,.51,.76,1.01,2.01,4.01,8,25]))})
