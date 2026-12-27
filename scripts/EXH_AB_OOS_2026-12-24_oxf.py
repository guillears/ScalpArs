# Study record. Its helper modules ran from a scratch folder ($SCRATCH) under short names (ox1, ox2, ox3, alloc = the EXH_AB_OOS_2026-12-24_* files, fsa = EXH_STRUCTURE_2026-12-24, exht not kept); the input pickles are not in the repo.
from alloc import *
G=pd.read_pickle(S+"oxG.pkl"); ru=(int(G.te.min()//D),int(G.x.max()//D)); print("equiv 2024-26:",((B.h_hi>.76)==(B.hr_top>.5)).mean().round(4))
B["age"]=B.h_hi; B["day"]=B.te//D; C=pd.concat([G[["pair","te","y","x","day","hy","age"]],B[["pair","te","y","x","day","hy","age"]]]).sort_values("te").reset_index(drop=True); rc=(ru[0],rng[1])
for n,g,r in (("UNSEEN 2020-09→2024-05",G,ru),("2024-06→2026-11",B,rng),("ALL",C,rc)):
    z=(g.age>.76)
    dl,t,mx=tt(np.array([z.values]),g.y.values,g.day.values,nb=8000); print(f"\n### {n} t {t[0]:+.2f} one-sided p {(mx>=abs(t[0])).mean()/2:.4f}; halves",[f"{h} {q.y[z[q.index]].mean():+.1f}/{q.y[~z[q.index]].mean():+.1f}({z[q.index].sum()})" for h,q in g.groupby("hy")]); tab(n,g,r,z)
    d=g[z].groupby("day").y.agg(["sum","size"]).values; R_=np.random.default_rng(2); q=d[R_.integers(0,len(d),(6000,len(d)))].sum(1); m=q[:,0]/q[:,1]; print("  zone mean 90% CI",np.percentile(m,[5,95]).round(2),"P(mean<0)",(m<0).mean().round(3),"days",len(d))
    for c in (.5,.67,.85,1.01):
        w=g.age>c; s=st(g[~w],*r); print(f"   neighbour >{c}h: zone {fm(g.y[w])} rest {fm(g.y[~w])} skip {s[0]:+.3f} DD {s[1]:.1f}")
print("\nyears",{y:fm(q.y) for y,q in C.groupby(pd.to_datetime(C.te,unit="ms").dt.year)})
v=V.hr_top>.5; print("B28",fm(V.y[v]),"live zone: TOWNS#1 7.25h, ZIL?, BANK 0.67 no, TOWNS#2 0.17 no")
