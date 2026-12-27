# Study record. Its helper modules ran from a scratch folder ($SCRATCH) under short names (ox1, ox2, ox3, alloc = the EXH_AB_OOS_2026-12-24_* files, fsa = EXH_STRUCTURE_2026-12-24, exht not kept); the input pickles are not in the repo.
import sys,os,io,re,time,zipfile,urllib.request,urllib.error,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
R=(__import__("os").getcwd() + "/"); O=R+"reports/EXH_OOS_2026-12-24_data/"; V="https://data.binance.vision/"; L="https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?"
def get(u):
    for i in range(5):
        try:
            with urllib.request.urlopen(u,timeout=40) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            if e.code in(403,429,418): time.sleep(20)
        except Exception: pass
        time.sleep(1+i)
    raise RuntimeError(u)
def ls(q):
    out=[];m=""
    while True:
        x=get(L+q+(f"&marker={m}" if m else "")).decode(); k=re.findall(r"<Prefix>([^<]*)</Prefix>",x)[1:] if "delimiter" in q else re.findall(r"<Key>([^<]*)</Key>",x); out+=k
        if "<IsTruncated>true" not in x or not k: return out
        m=k[-1]
def zipread(b,cols):
    z=zipfile.ZipFile(io.BytesIO(b)); x=z.read(z.namelist()[0]); h=0 if x[:1].isalpha() else None; return pd.read_csv(io.BytesIO(x),header=h,usecols=cols).values.astype(float)
def one(p):
    f=O+f"k5m/{p}.npy"
    if os.path.exists(f): return p,-1
    try:
        ks=[k for k in ls(f"prefix=data/futures/um/monthly/klines/{p}/5m/") if k.endswith(".zip") and "2020-12"<=k[-11:-4]<="2025-01"]
        if not ks: return p,0
        with ThreadPoolExecutor(6) as ex: a=[zipread(b,[0,1,2,3,4,5,7]) for b in ex.map(lambda k:get(V+k),ks) if b]
        a=np.concatenate(a); a=a[np.argsort(a[:,0])]; np.save(f,a); return p,len(ks)
    except Exception as e: return p,repr(e)[:80]
if __name__=="__main__":
    t=time.time(); P=[k.split("/")[-2] for k in ls("delimiter=/&prefix=data/futures/um/monthly/klines/")]; P=[p for p in P if p.endswith("USDT") and p.isascii()]; print("pairs",len(P),flush=True)
    n=z=0; bad=[]
    with ProcessPoolExecutor(6) as ex:
        for p,k in ex.map(one,P):
            if isinstance(k,str): bad.append((p,k))
            elif k: n+=1; z+=max(k,0)
    print("with data",n,"zips",z,"bad",bad[:10],len(bad),"sec",round(time.time()-t))
