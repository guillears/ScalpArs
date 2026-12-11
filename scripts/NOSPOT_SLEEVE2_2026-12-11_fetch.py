#!/usr/bin/env python3
"""NOSPOT_SLEEVE2 (2026-12-11, research only) — FETCH for part A / C: the REAL forward no-spot cohort (scout_exh_nospot_630 PRICED setups,
cache reports/.exh_nospot_630_cache.json) + the 4 SQDUSDT signals the operator priced by hand, joined to the EXHAUSTION journal rows
(exports_archive decisions exports, exh_block EXH_NO_SPOT). Public Binance futures endpoints only, every response cached under
reports/NOSPOT_SLEEVE2_2026-12-11_data/raw/ (a re-run fetches nothing). Budget: ≥ 0.25 s between calls, reads X-MBX-USED-WEIGHT-1M and
sleeps when ≥ 900, stops on 418 / 429.
Per signal T (the journal's exh_signal_at, UTC, the 5m bar close the engine read):
  5m klines T−48 h → T · 1m klines T → T + 26.5 h (path labels) · premiumIndexKlines 5m T−2 h → T · openInterestHist / globalLongShortAccountRatio /
  topLongShortPositionRatio / takerlongshortRatio 5m T−4 h → T (futures/data: last 30 days only) · fundingRate per pair.
BTC: fapi BTCUSDT 1d (2022-01 → now) + 1h (2026-11-10 → now).
Run: venv/bin/python -I scripts/NOSPOT_SLEEVE2_2026-12-11_fetch.py"""
import glob
import json
import os
import sys
import time

import pandas as pd
import requests

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11_data")
RAW = os.path.join(D, "raw")
os.makedirs(RAW, exist_ok=True)
FAPI = "https://fapi.binance.com"
S = requests.Session()
S.headers["User-Agent"] = "research-client"
_last = [0.0]
H, M5, M1 = 3_600_000, 300_000, 60_000
SQD = ["2026-12-09T19:15:00", "2026-12-11T03:15:00", "2026-12-11T16:45:00", "2026-12-11T17:45:00"]


def get(path, params, key):
    fn = os.path.join(RAW, key + ".json")
    if os.path.exists(fn):
        with open(fn) as f:
            return json.load(f)
    wait = 0.25 - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    r = S.get(FAPI + path, params=params, timeout=30)
    _last[0] = time.time()
    if r.status_code in (418, 429):
        sys.exit(f"STOP: HTTP {r.status_code} on {path}")
    used = int(r.headers.get("X-MBX-USED-WEIGHT-1M", 0) or 0)
    if used >= 900:
        print("weight", used, "→ sleep 60", flush=True)
        time.sleep(60)
    if r.status_code != 200:
        print("HTTP", r.status_code, path, params.get("symbol"), r.text[:120], flush=True)
        out = None
    else:
        out = r.json()
    with open(fn, "w") as f:
        json.dump(out, f)
    return out


def journal():
    fr = []
    for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_decisions_paper_*.csv")), key=os.path.getmtime):
        try:
            x = pd.read_csv(f, low_memory=False)
        except Exception:
            continue
        if "e" in x and "exh_block" in x:
            fr.append(x[(x.e.astype(str) == "EXHAUSTION") & (x.exh_block.astype(str) == "EXH_NO_SPOT")])
    J = pd.concat(fr, ignore_index=True).drop_duplicates(["pair", "exh_signal_at"], keep="last")
    J["T"] = pd.to_datetime(J.exh_signal_at).astype("datetime64[ms]").astype("int64")
    return J


def main():
    J = journal()
    cache = json.load(open(os.path.join(R, "reports", ".exh_nospot_630_cache.json")))
    keys = {k for k, v in cache.items() if v.get("status") == "PRICED"}
    sq = J[(J.pair == "SQDUSDT") & J.exh_signal_at.isin(SQD)]
    keys |= {f"SQDUSDT|{t}" for t in sq["T"]}
    J["key"] = J.pair + "|" + J["T"].astype(str)
    C = J[J.key.isin(keys)].copy()
    print("signals", len(C), "of", len(keys), flush=True)
    C.to_pickle(os.path.join(D, "journal_rows.pkl"))
    now = int(time.time() * 1000)
    for i, r in enumerate(C.itertuples()):
        p, T = r.pair, int(r.T)
        get("/fapi/v1/klines", dict(symbol=p, interval="5m", startTime=T - 48 * H, endTime=T - 1, limit=600), f"k5_{p}_{T}")
        for j in range(2):
            a = T + j * 1000 * M1
            if a < now:
                get("/fapi/v1/klines", dict(symbol=p, interval="1m", startTime=a, endTime=a + 1000 * M1 - 1, limit=1000), f"k1_{p}_{T}_{j}")
        get("/fapi/v1/premiumIndexKlines", dict(symbol=p, interval="5m", startTime=T - 2 * H, endTime=T - 1, limit=30), f"pr_{p}_{T}")
        for ep, nm in (("openInterestHist", "oi"), ("globalLongShortAccountRatio", "gl"), ("topLongShortPositionRatio", "tp"),
                       ("takerlongshortRatio", "tk")):
            get("/futures/data/" + ep, dict(symbol=p, period="5m", startTime=T - 4 * H - M5, endTime=T, limit=60), f"{nm}_{p}_{T}")
        if i % 10 == 0:
            print(i, len(C), flush=True)
    for p in sorted(C.pair.unique()):
        get("/fapi/v1/fundingRate", dict(symbol=p, startTime=int(C["T"].min()) - 3 * 24 * H, limit=1000), f"fr_{p}")
    t0 = int(pd.Timestamp("2022-01-01").value // 10**6)
    get("/fapi/v1/klines", dict(symbol="BTCUSDT", interval="1d", startTime=t0, limit=1500), "btc1d_a")
    get("/fapi/v1/klines", dict(symbol="BTCUSDT", interval="1d", startTime=t0 + 1500 * 24 * H, limit=1500), "btc1d_b")
    get("/fapi/v1/klines", dict(symbol="BTCUSDT", interval="1h", startTime=int(pd.Timestamp("2026-11-10").value // 10**6), limit=1000),
        "btc1h")
    print("done", flush=True)


if __name__ == "__main__":
    main()
