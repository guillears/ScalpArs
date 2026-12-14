#!/usr/bin/env python3
"""HT backtest re-audit 2026-12-14 — data extension (research only, no bot change).
5m USD-M klines for every eligible perp of the HT_UNIVERSE meta (reports/HT_UNIVERSE_2026-12-09_data/qualifiers.pkl) from 2026-12-09 to now:
data.binance.vision daily zips (0 API weight) for closed days, fapi /fapi/v1/klines for today (weight read from X-MBX-USED-WEIGHT-1M, pause
above 900, stop on 403 / 418 / 429). Output reports/HT_BACKTEST_REAUDIT_2026-12-14_data/k5m_ext/<PAIR>.csv (open_time,o,h,l,c,vol,qvol)."""
import io, os, sys, time, json, zipfile, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data", "k5m_ext")
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "research-client/1.0"}
VIS = "https://data.binance.vision/data/futures/um/daily/klines"
D0 = pd.Timestamp("2026-12-09")
W = {"used": 0}


def get(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, None
            if e.code in (403, 418, 429):
                raise SystemExit(f"HTTP {e.code} on {url} — stopping")
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return None, None


def rows_csv(raw):
    z = zipfile.ZipFile(io.BytesIO(raw)); ln = z.open(z.namelist()[0]).read().decode().strip().split("\n")
    if ln and not ln[0][:1].isdigit():
        ln = ln[1:]
    return [x.split(",") for x in ln if x]


def one(p):
    f = os.path.join(OUT, p + ".csv")
    if os.path.exists(f):
        return 0
    rows = []
    now = pd.Timestamp.utcnow().tz_localize(None)
    d = D0
    while d < now.normalize():
        raw, _ = get(f"{VIS}/{p}/5m/{p}-5m-{d:%Y-%m-%d}.zip")
        if raw:
            rows += rows_csv(raw)
        d += pd.Timedelta(days=1)
    t = int(now.normalize().value // 10**6)
    if W["used"] > 900:
        time.sleep(61); W["used"] = 0
    raw, h = get(f"https://fapi.binance.com/fapi/v1/klines?symbol={p}&interval=5m&startTime={t}&limit=300")
    if raw:
        W["used"] = int(h.get("X-MBX-USED-WEIGHT-1M") or W["used"] + 2)
        rows += [[str(v) for v in r] for r in json.loads(raw)]
    if not rows:
        open(f, "w").write("open_time,o,h,l,c,vol,qvol\n"); return 0
    df = pd.DataFrame([[int(float(r[0])), r[1], r[2], r[3], r[4], r[5], r[7]] for r in rows],
                      columns=["open_time", "o", "h", "l", "c", "vol", "qvol"])
    df = df[df.open_time + 300_000 <= int(time.time() * 1000)].drop_duplicates("open_time").sort_values("open_time")
    df.to_csv(f, index=False)
    return 1


if __name__ == "__main__":
    Q, VAL, META = pd.read_pickle(os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_data", "qualifiers.pkl"))
    pairs = sorted(META[(META["last"] >= pd.Timestamp("2026-12-08").value // 10**6) & META.elig].pair)
    extra = [x for x in sys.argv[1:]]
    pairs = sorted(set(pairs) | set(extra) | {"BTCUSDT", "ETHUSDT"})
    print(len(pairs), "pairs", flush=True)
    with ThreadPoolExecutor(6) as ex:
        n = sum(ex.map(one, pairs))
    print("fetched", n, "· last fapi weight", W["used"])
