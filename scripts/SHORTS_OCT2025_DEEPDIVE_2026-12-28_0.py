# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import json,urllib.request as U,time,pandas as pd,sys; S=sys.argv[1]; H=3600000
for s in("BNB","SOL"):
    t=int(pd.Timestamp("2022-12-01").value//10**6); o=[]
    while True:
        r=U.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol={s}USDT&interval=1h&startTime={t}&limit=1000",timeout=20); w=int(r.headers.get("X-MBX-USED-WEIGHT-1M",0)); a=json.load(r); o+=[[x[0]]+[float(y) for y in x[1:5]] for x in a]
        if len(a)<1000: break
        t=a[-1][0]+H; time.sleep(.25 if w<700 else 20)
    pd.DataFrame(o,columns=list("tohlc")).to_pickle(f"{S}/room_{s.lower()}.pkl"); print(s,len(o),w)
