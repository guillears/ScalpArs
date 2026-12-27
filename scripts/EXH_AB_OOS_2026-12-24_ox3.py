# Study record. Its helper modules ran from a scratch folder ($SCRATCH) under short names (ox1, ox2, ox3, alloc = the EXH_AB_OOS_2026-12-24_* files, fsa = EXH_STRUCTURE_2026-12-24, exht not kept); the input pickles are not in the repo.
# spot share, OI, funding, gates, outcomes
import sys; sys.path.insert(0,__import__("os").environ.get("SCRATCH", "."))
from ox2 import *
import importlib
from exht import walk
def mz(kind,p,m,iv="15m"):
    d=O+kind+"/"; os.makedirs(d,exist_ok=True); f=d+f"{p}-{m}.npy"
    if os.path.exists(f): return np.load(f)
    u={"spot":f"data/spot/monthly/klines/{p}/{iv}/{p}-{iv}-{m}.zip","fund":f"data/futures/um/monthly/fundingRate/{p}/{p}-fundingRate-{m}.zip","met":f"data/futures/um/daily/metrics/{p}/{p}-metrics-{m}.zip"}[kind]; b=get(V+u)
    if b is None: a=np.zeros((0,2))
    elif kind=="met":
        z=zipfile.ZipFile(io.BytesIO(b)); x=pd.read_csv(z.open(z.namelist()[0])); a=np.c_[pd.to_datetime(x.create_time).values.astype("datetime64[ms]").astype("int64"),x.sum_open_interest_value.values.astype(float)]
    elif kind=="fund": a=zipread(b,[0,2])
    else: a=zipread(b,[0,4,7])
    np.save(f,a); return a
SD=[RP+q for q in("LEADS_DEEP_2026-11-18_data/spot/","EXHAUSTION_EXPAND_data/spot/","SPOT_SHARE_DEEP_data/spot/","FRENZY_EARLY_DETECTION_data/spot/","TA_WL_DEEP_2026-11-17_data/spot/")]; MISS=[]
def sp15(p,sy,m):
    for d in SD:
        f=d+f"{p}.{m}.csv"
        if os.path.exists(f):
            try: q=pd.read_csv(f); q=q[["open_time","qv"]].values.astype(float)
            except Exception: continue
            if len(q) and np.median(np.diff(q[:,0]))==900000: return np.c_[q[:,0],q[:,1],q[:,1]]
    return mz("spot",sy,m)
mon=lambda ms:pd.Timestamp(int(ms),unit="ms").strftime("%Y-%m"); day=lambda ms:pd.Timestamp(int(ms),unit="ms").strftime("%Y-%m-%d")
def job(a):
    p,s,sy=a; out=[]
    for r in s:
        T=int(r["te"]); r["spot"]=bool(sy)
        if sy:
            z=[sp15(p,sy,m) for m in sorted({mon(T-26*H),mon(T-1)})]; z=[q for q in z if len(q)]
            if z:
                z=np.concatenate(z); z=z[(z[:,0]>=T-26*H)&(z[:,0]+900000<=T)]; r["ssc"],_,_=X.spot_share_chg([[int(q[0]),q[2]] for q in z],T,r["p1"],r["p24"])
        ss=r.get("ssc"); r["rule"]=bool(ss is not None and ss==ss and ss<P5["ssc_max"])
        if r["rule"]:
            if T>=1638316800000:
                z=mz("met",p,day(T-5*M5//5)); z=z[(z[:,0]>=T-30*60000)&(z[:,0]<=T-5*60000)] if len(z) else z
                r["oi"]=float(z[-1,1]) if len(z) else None
            bf=[mz("fund","BTCUSDT",m) for m in sorted({mon(T-9*H),mon(T)})]; bf=np.concatenate([q for q in bf if len(q)] or [np.zeros((0,2))]); bf=bf[bf[:,0]<=T]; r["bfund"]=float(bf[np.argmax(bf[:,0]),1]) if len(bf) else None
        out.append(r)
    return out
def gates(r):
    g=[]
    if X.regime_block(r.bear,r.te,r.sp,"FRENZY",TH)[0]: g.append(X.regime_block(r.bear,r.te,r.sp,"FRENZY",TH)[0])
    if X.ssc_oivol_block(r.ssc,r.oi if r.oi==r.oi else None,r.vol24,TH)[0]: g.append("SSC_OIVOL")
    if r.bfund==r.bfund and r.bfund<0: g.append("CROWDED")
    if X.e2_block(r.run,r.age,"FRENZY",TH)[0]: g.append("E2")
    if X.ddrsi_block(r.dd30,r.brsi,"FRENZY",TH)[0]: g.append("DDRSI")
    return ",".join(g)
def ex(a):
    p,s=a; C=importlib.import_module("STATE_EXIT_2026-11-21_common"); out=[]
    for te,atr in s:
        k=C.k1m(p,te,te+D)
        if k is None or not len(k["t"]) or k["t"][0]-te>5*60000: continue
        b=tuple(np.asarray(k[z],float) if z!="t" else np.asarray(k[z]) for z in "tohlc"); E=float(b[1][0]); tp,sl=X.exit_levels(atr,TH); w=walk(b,E,sl,tp,te)
        f=[mz("fund",p,m) for m in sorted({mon(te),mon(te+D)})]; f=[q for q in f if len(q)]; fu=0.
        for q in f:
            m=(q[:,0]>te)&(q[:,0]<w[1]-60000)
            for ft,fr in q[m]: fu+=fr*b[1][min(np.searchsorted(b[0],ft),len(b[0])-1)]/E*100
        out.append((p,te,w[0]+fu,w[1],w[2],fu,sl,tp,bool(f)))
    return out
if __name__=="__main__":
    t0=time.time(); G=pd.read_pickle(S+"ox2.pkl"); SS={k.split("/")[-2] for k in ls("delimiter=/&prefix=data/spot/monthly/klines/")}
    J=[(p,g.to_dict("records"),X.spot_symbol_for(p,SS)[0]) for p,g in G.groupby("pair")]
    with ProcessPoolExecutor(12) as e: G=pd.DataFrame([z for y in e.map(job,J) for z in y])
    G["oi"]=G.oi.astype(float); G["bfund"]=G.bfund.astype(float); A=G[G.rule].copy(); A["gate"]=[gates(r) for r in A.itertuples()]; print("signals",len(G),"rule",len(A),"gates",A.gate.value_counts().head(8).to_dict(),"sec",round(time.time()-t0),flush=True)
    J=[(p,list(zip(g.te,g.atrp))) for p,g in A.groupby("pair")]
    with ProcessPoolExecutor(12) as e: Q=pd.DataFrame([z for y in e.map(ex,J) for z in y],columns="pair te y x why fund sl tp hasf".split())
    A=A.merge(Q,on=["pair","te"],how="left"); A.to_pickle(S+"ox3.pkl"); print("priced",A.y.notna().sum(),"of",len(A),"sec",round(time.time()-t0))
