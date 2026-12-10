#!/usr/bin/env python3
"""HT_BEAR2D_2026-12-10 data fetch (research only): Binance USDT-M 5m klines for (a) the top-100 USDT perps by CURRENT 24 h quote volume
over 2026-11-14 → 2026-12-10 12:30 (the local 5m store ends ≈ 11-15 for most pairs; needed for the breadth rebuild of B28 + post fills) and
(b) BTCUSDT + every real HT fill's pair over 2026-10-25 → 2026-12-10 12:30 (coin RS / own corr). Budget: ≤ 1,000 weight / min, the
X-MBX-USED-WEIGHT-1M header is read, stop on 418 / 429. Out: reports/HT_BEAR2D_2026-12-10_data/k5m/<PAIR>.csv (TB.load format)."""
import json, os, sys, time, urllib.request
import pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "reports", "HT_BEAR2D_2026-12-10_data", "k5m")
API = "https://fapi.binance.com"
BAR = 300_000
END = int(pd.Timestamp("2026-12-10 12:30").value // 10**6)
STABLE = {"USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "BUSDUSDT", "USDPUSDT", "DAIUSDT"}
used = 0


def get(path):
    global used
    for _ in range(4):
        try:
            with urllib.request.urlopen(API + path, timeout=20) as r:
                used = int(r.headers.get("X-MBX-USED-WEIGHT-1M", 0))
                if used > 1000:
                    time.sleep(60 - time.time() % 60 + 1)
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                sys.exit(f"STOP {e.code} — rate limited")
            if e.code == 400:
                return []
            time.sleep(2)
        except Exception:
            time.sleep(2)
    return []


def fetch(p, t0):
    f = os.path.join(OUT, p + ".csv")
    if os.path.exists(f):
        d = pd.read_csv(f)
        if len(d) and d.open_time.min() <= t0 and d.open_time.max() >= END - 2 * BAR:
            return
    rows, t = [], t0
    while t < END:
        k = get(f"/fapi/v1/klines?symbol={p}&interval=5m&startTime={t}&limit=1000")
        if not k:
            break
        rows += k; t = int(k[-1][0]) + BAR
        if len(k) < 1000:
            break
    if rows:
        d = pd.DataFrame([[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7])] for r in rows],
                         columns=["open_time", "o", "h", "l", "c", "vol", "qvol"]).drop_duplicates("open_time")
        d = d[d.open_time + BAR <= END + BAR]
        d.to_csv(f, index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    tk = get("/fapi/v1/ticker/24hr")
    info = get("/fapi/v1/exchangeInfo")
    perp = {s["symbol"] for s in info["symbols"] if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT"}
    top = [x["symbol"] for x in sorted(tk, key=lambda x: -float(x["quoteVolume"])) if x["symbol"] in perp and x["symbol"] not in STABLE
           and x["symbol"] != "BTCUSDT" and x["symbol"].isascii() and x["symbol"].replace("USDT", "").isalnum()][:100]
    real = sys.argv[1].split(",") if len(sys.argv) > 1 else []
    t_top = int(pd.Timestamp("2026-11-14").value // 10**6); t_real = int(pd.Timestamp("2026-10-25").value // 10**6)
    jobs = [("BTCUSDT", t_real)] + [(p, t_real) for p in real] + [(p, t_top) for p in top if p not in real]
    for i, (p, t0) in enumerate(jobs):
        fetch(p, t0)
        if i % 10 == 0:
            print(i, len(jobs), p, "weight", used, flush=True)
    print("done", len(jobs))


if __name__ == "__main__":
    main()
