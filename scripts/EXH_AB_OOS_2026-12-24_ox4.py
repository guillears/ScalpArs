# Study record. Its helper modules ran from a scratch folder ($SCRATCH) under short names (ox1, ox2, ox3, alloc = the EXH_AB_OOS_2026-12-24_* files, fsa = EXH_STRUCTURE_2026-12-24, exht not kept); the input pickles are not in the repo.
from ox3 import *
from concurrent.futures import ThreadPoolExecutor
if __name__=="__main__":
    C=importlib.import_module("STATE_EXIT_2026-11-21_common"); t0=time.time(); A=pd.read_pickle(S+"ox3.pkl").drop(columns="y x why fund sl tp hasf".split(),errors="ignore")
    J=sorted({(r.pair,d) for r in A.itertuples() for d in C.days_of(r.te,r.te+D)}); M=[j for j in J if not os.path.exists(os.path.join(C.K1,j[0],j[1]+".npz"))]; print("days",len(J),"missing",len(M),flush=True)
    bad=[]
    def f(j):
        try: C.fetch_kday(*j)
        except BaseException as e: bad.append((j,repr(e)[:60]))
    with ThreadPoolExecutor(16) as e: list(e.map(f,M))
    print("fetched; bad",len(bad),bad[:3],"sec",round(time.time()-t0),flush=True)
    with ProcessPoolExecutor(8) as e: Q=pd.DataFrame([z for y in e.map(ex,[(p,list(zip(g.te,g.atrp))) for p,g in A.groupby("pair")]) for z in y],columns="pair te y x why fund sl tp hasf".split())
    A=A.merge(Q,on=["pair","te"],how="left"); A.to_pickle(S+"ox3.pkl"); print("priced",A.y.notna().sum(),"of",len(A),"no fund",(A.hasf==False).sum(),"early TIME",((A.why=="TIME")&(A.x-A.te<D-600000)).sum(),"sec",round(time.time()-t0))
