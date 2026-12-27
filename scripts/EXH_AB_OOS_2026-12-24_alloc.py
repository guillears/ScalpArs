# Study record. Its helper modules ran from a scratch folder ($SCRATCH) under short names (ox1, ox2, ox3, alloc = the EXH_AB_OOS_2026-12-24_* files, fsa = EXH_STRUCTURE_2026-12-24, exht not kept); the input pickles are not in the repo.
from fsa import *
B=pd.read_pickle(S+"fsaB.pkl"); g=pd.read_csv(R+"reports/EXH_E2_GRID_2026-12-12_bt.csv")[["pair","entry_ms","h_hi"]].rename(columns={"entry_ms":"te"}); B=B.merge(g,on=["pair","te"],how="left"); print("5m age coverage",B.h_hi.notna().mean().round(3),"vs 15m >.5 agree",((B.h_hi>.5)==(B.hr_top>.5)).mean().round(3))
V=pd.read_pickle(S+"fsaV.pkl"); o=pd.read_csv(R+"exports_archive/scalpars_orders_paper_2026-12-22_15-20-27.csv",low_memory=False); o=o[o.entry_strategy=="EXHAUSTION_SHORT"].copy(); o["te"]=pd.to_datetime(o.opened_at,format="ISO8601").values.astype("datetime64[ms]").astype("int64"); V=V.merge(o[["pair","te","entry_btc_off30d_high_pct"]],on=["pair","te"],how="left")
def eqd(g,rng,dd):
    lo,hi=.05,4
    for _ in range(40):
        k=(lo+hi)/2; lo,hi=((k,hi) if st(g.assign(y=g.y*k),*rng)[1]>dd else (lo,k))
    return st(g.assign(y=g.y*k),*rng)[0]
def tab(n,G,rng,z):
    b=st(G,*rng); print(f"\n{n}: zone {fm(G.y[z])} rest {fm(G.y[~z])}")
    for a,k0,k1 in (("today",1,1),("skip",0,1),("half",.5,1),("half + rest x1.25",.5,1.25),("skip + rest x1.25",0,1.25),("skip + rest x1.5",0,1.5)):
        h=G.assign(y=G.y*np.where(z,k0,k1)); s=st(h,*rng); print(f"  {a:20s} {s[0]:+.3f}/day DD {s[1]:.1f} worst {s[2]:.1f} | at today's DD {eqd(h,rng,b[1]):+.3f}")
if __name__=="__main__":
    a5=B.h_hi.where(B.h_hi.notna(),B.hr_top); tab("BT B1 >0.5h",B,rng,a5>.5); tab("BT B2 0.5-4h",B,rng,(a5>.5)&(a5<=4)); tab("B28 B1",V,rv,V.hr_top>.5); tab("B28 A",V,rv,V.entry_btc_off30d_high_pct<=-30)
