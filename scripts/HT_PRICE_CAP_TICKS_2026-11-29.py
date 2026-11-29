#!/usr/bin/env python3
"""Fetch the first 70 s of trades after each HT signal bar close (Binance public aggTrades archive; stores only the window). Research only.
Out: $CAP_SCRATCH/ticks/<pair>_<te>.npz (t ms, p). Usage: python HT_PRICE_CAP_TICKS_2026-11-29.py <csv with pair,te>"""
import io, os, sys, urllib.request, zipfile, concurrent.futures as cf
from urllib.parse import quote
import numpy as np, pandas as pd
OUT = os.path.join(os.environ["CAP_SCRATCH"], "ticks"); os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(sys.argv[1]); d["te"] = d.te.astype("int64") // 60000 * 60000; d["ds"] = pd.to_datetime(d.te, unit="ms").dt.strftime("%Y-%m-%d")
def job(k):
    p, ds = k; tes = [int(x) for x in d[(d.pair == p) & (d.ds == ds)].te.unique()]; tes = [t for t in tes if not os.path.exists(f"{OUT}/{p}_{t}.npz")]
    if not tes: return "skip"
    for i in range(3):
        try:
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/daily/aggTrades/{quote(p)}/{quote(p)}-aggTrades-{ds}.zip", timeout=180).read())); break
        except Exception as e:
            if i == 2: return f"FAIL {p} {ds} {e}"
    with z.open(z.namelist()[0]) as f: a = pd.read_csv(f, header=None, usecols=[1, 5], low_memory=False)
    a = a[pd.to_numeric(a[5], errors="coerce").notna()]; t = a[5].astype("int64").values; pr = a[1].astype(float).values
    for te in tes:
        m = (t >= te - 5000) & (t < te + 70000); np.savez_compressed(f"{OUT}/{p}_{te}.npz", t=t[m], p=pr[m])
    return "ok"
K = list(d.groupby(["pair", "ds"], sort=False).groups)   # file order = priority
with cf.ThreadPoolExecutor(8) as ex:
    for i, r in enumerate(ex.map(job, K)):
        if r.startswith("FAIL") or i % 50 == 0: print(i, len(K), r, flush=True)
