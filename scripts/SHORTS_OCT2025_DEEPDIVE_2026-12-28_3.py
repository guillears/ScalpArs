# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import json,urllib.request as U,sys,time,pandas as pd; from concurrent.futures import ThreadPoolExecutor as T; S=sys.argv[1]
A=pd.read_pickle(S+"/wb.pkl"); A=A[A.s.isin(["DIST","EXH"])&(A.op>=1688169600000)]; P=sorted(A.pair.astype(str).unique())
def f(p):
    try:
        time.sleep(.15); r=json.load(U.urlopen(f"https://fapi.binance.com/futures/data/openInterestHist?symbol={p}&period=1d&limit=1",timeout=15)); return p,r[-1] if r else None
    except Exception as e: return p,str(e)[:60]
with T(3) as x: o=dict(x.map(f,P))
print(len(P),"with row",sum(isinstance(v,dict) for v in o.values()),[v for v in o.values() if isinstance(v,dict)][:1],[v for v in o.values() if isinstance(v,str)][:2]); pd.to_pickle(o,S+"/supply.pkl")
