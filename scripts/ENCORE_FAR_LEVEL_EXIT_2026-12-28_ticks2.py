# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,pandas as pd,urllib.request as U,struct,zlib,time,threading,os,pickle; from concurrent.futures import ThreadPoolExecutor as T
S=sys.argv[1]; MIN=60000; r=pd.read_pickle(S+"/tk.pkl"); r=r[r.ch|r.same_min]; J={}
day=lambda t:pd.Timestamp(t,unit="ms").strftime("%Y-%m-%d")
for x in r.itertuples():
    if x.same_min: J.setdefault((x.pair,day(x.arm_t)),[]).append((x.arm_t-MIN,x.arm_t+2*MIN))
    J.setdefault((x.pair,day(x.ex_t)),[]).append((x.ex_t-MIN,x.ex_t+3*MIN))
out={}; tot=[0]; lk=threading.Lock(); t00=time.time(); RATE=7e6
def go(k):
    f=f"{S}/tk_{k[0]}_{k[1]}.pkl"
    if os.path.exists(f): out[k]=pickle.load(open(f,"rb")); return
    w=J[k]; end=max(b for _,b in w); q=U.urlopen(f"https://data.binance.vision/data/futures/um/daily/aggTrades/{k[0]}/{k[0]}-aggTrades-{k[1]}.zip",timeout=60); h=q.read(30); n,m=struct.unpack("<HH",h[26:30]); q.read(n+m); z=zlib.decompressobj(-15); tail=b""; rows=[]; stop=False
    while not stop:
        b=q.read(262144)
        if not b: break
        with lk: tot[0]+=len(b); wait=tot[0]/RATE-(time.time()-t00)
        if wait>0: time.sleep(min(wait,2))
        s=tail+z.decompress(b); L=s.split(b"\n"); tail=L.pop()
        if not L: continue
        try: last=int(L[-1].split(b",")[5])
        except Exception: continue
        if last<min(a for a,_ in w): continue
        for l in L:
            c=l.split(b",")
            try: t=int(c[5])
            except Exception: continue
            if any(a<=t<e for a,e in w): rows.append((t,float(c[1]),float(c[2])))
            if t>=end: stop=True; break
    q.close(); pickle.dump(rows,open(f,"wb")); out[k]=rows
def safe(k):
    try: go(k)
    except Exception as e: print("ERR",k,repr(e)[:120])
list(T(3).map(safe,J)); print("files",len(J),"ok",len(out),"MB",round(tot[0]/1e6),"s",round(time.time()-t00),{f"{k[0]} {k[1][2:]}":len(v) for k,v in out.items()})
