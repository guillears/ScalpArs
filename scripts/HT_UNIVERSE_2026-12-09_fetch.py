#!/usr/bin/env python3
"""HT universe study (12-09) — data step. Fills the gaps of the two existing 5m caches so every USD-M USDT perpetual that traded
2024-12 → 2026-12-08 has 5m klines (quote volume included):
  · reports/backtest_cache_2025/k5m_full  (data.binance.vision, delisted coins included, 2024-06 → 2026-01-12)
  · reports/backtest_cache/k5m_full       (fapi, coins still trading, 2025-12-30 → 2026-11-16 16:00 — delisted-in-2026 coins MISSING)
Added here (data.binance.vision only, no API weight): 2026-01 … 2026-10 monthly 5m for every symbol the 2026 cache lacks, 2026-11 monthly
(daily if the monthly file is not out yet) and 2026-12-01 … 12-08 daily for every symbol. Plus one exchangeInfo read (fapi weight 1) for
onboardDate / underlyingType / underlyingSubType. Output: reports/HT_UNIVERSE_2026-12-09_data/k5m_add/<SYM>.csv, exinfo.json, symbols.txt.
Resumable (a .done marker per symbol)."""
import io, json, os, re, sys, time, zipfile, urllib.request, urllib.error
import concurrent.futures as cf
from urllib.parse import quote
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_data"); ADD = os.path.join(OUT, "k5m_add"); os.makedirs(ADD, exist_ok=True)
C25 = os.path.join(R, "reports", "backtest_cache_2025", "k5m_full"); C26 = os.path.join(R, "reports", "backtest_cache", "k5m_full")
BASE = "https://data.binance.vision/data/futures/um"; S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
COLS = ["open_time", "o", "h", "l", "c", "vol", "qvol"]
M26 = [f"2026-{m:02d}" for m in range(1, 11)]
DEC = [f"2026-12-{d:02d}" for d in range(1, 9)]
NOV_D = [f"2026-11-{d:02d}" for d in range(1, 31)]


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (403, 418, 429):
                raise SystemExit(f"HTTP {e.code} on {url} — stopping (re-run resumes)")
            time.sleep(3 * (i + 1))
        except Exception:
            time.sleep(3 * (i + 1))
    return None


def kl_zip(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1, 2, 3, 4, 5, 7], dtype=str)
    df = df[df[0].str.isdigit()]; df.columns = COLS
    return df.astype({"open_time": "int64", "o": float, "h": float, "l": float, "c": float, "vol": float, "qvol": float})


def listing(prefix):
    out, marker = [], ""
    while True:
        x = get(f"{S3}?delimiter=/&prefix={prefix}&marker={quote(marker)}").decode()
        out += re.findall(rf"<Prefix>{re.escape(prefix)}([^/<]+)/</Prefix>", x)
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", x)
        if "<IsTruncated>true</IsTruncated>" not in x or not m:
            break
        marker = m.group(1)
    return out


def symbols():
    fp = os.path.join(OUT, "symbols.txt")
    if os.path.exists(fp):
        return open(fp).read().split()
    s = set(listing("data/futures/um/monthly/klines/")) | set(listing("data/futures/um/daily/klines/"))
    syms = sorted(x for x in s if x.endswith("USDT") and "_" not in x)
    open(fp, "w").write("\n".join(syms)); print(f"symbols {len(syms)}", flush=True)
    return syms


def exinfo():
    fp = os.path.join(OUT, "exinfo.json")
    if os.path.exists(fp):
        return
    with urllib.request.urlopen("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=60) as r:
        print("exchangeInfo used weight", r.headers.get("X-MBX-USED-WEIGHT-1M"), flush=True)
        j = json.loads(r.read())
    e = {s["symbol"]: {k: s.get(k) for k in ("onboardDate", "underlyingType", "underlyingSubType", "contractType", "status", "deliveryDate")}
         for s in j["symbols"]}
    json.dump(e, open(fp, "w"))


def last_ts(fp):
    with open(fp, "rb") as f:
        f.seek(max(-400, -os.path.getsize(fp)), 2)
        return int(f.read().decode().strip().split("\n")[-1].split(",")[0])


def one(s):
    fp = os.path.join(ADD, f"{s}.csv")
    if os.path.exists(fp + ".done"):
        return s, "skip"
    parts = []
    need26 = not os.path.exists(os.path.join(C26, f"{s}.csv"))
    if need26 and os.path.exists(os.path.join(C25, f"{s}.csv")) and last_ts(os.path.join(C25, f"{s}.csv")) < pd.Timestamp("2025-12-25").value // 10**6:
        need26 = False                                     # delisted before 2026 — the 2025 cache already holds its whole life
    in26 = os.path.exists(os.path.join(C26, f"{s}.csv"))
    if not in26 and not need26:
        open(fp + ".done", "w").close(); return s, "dead<2026"
    for m in (M26 if need26 else []):
        z = get(f"{BASE}/monthly/klines/{quote(s)}/5m/{quote(s)}-5m-{m}.zip")
        if z:
            parts.append(kl_zip(z))
    if need26 and parts and parts[-1].open_time.max() < pd.Timestamp("2026-10-25").value // 10**6:
        df = pd.concat(parts).drop_duplicates("open_time").sort_values("open_time")
        df.to_csv(fp, index=False); open(fp + ".done", "w").close(); return s, len(df)   # delisted during 2026, before November
    z = get(f"{BASE}/monthly/klines/{quote(s)}/5m/{quote(s)}-5m-2026-11.zip")
    days = DEC if z else NOV_D + DEC
    if not z and not in26 and not parts and not get(f"{BASE}/daily/klines/{quote(s)}/5m/{quote(s)}-5m-2026-12-08.zip"):
        open(fp + ".done", "w").close(); return s, "no data 2026"          # dead before 2026 (not in either cache) — skip the 38 daily 404s
    if not z and in26 and not get(f"{BASE}/daily/klines/{quote(s)}/5m/{quote(s)}-5m-2026-11-17.zip"):
        days = DEC                                         # delisted before mid-November: the 2026 cache already ends there
    if z:
        parts.append(kl_zip(z))
    for d in days:
        z = get(f"{BASE}/daily/klines/{quote(s)}/5m/{quote(s)}-5m-{d}.zip")
        if z:
            parts.append(kl_zip(z))
    if parts:
        df = pd.concat(parts).drop_duplicates("open_time").sort_values("open_time")
        tmp = fp + ".tmp"; df.to_csv(tmp, index=False); os.replace(tmp, fp)
    open(fp + ".done", "w").close()
    return s, sum(len(p) for p in parts)


if __name__ == "__main__":
    exinfo()
    syms = symbols()
    # only symbols that could matter: in either cache, or not in the 2025 listing (new in 2026)
    n = 0
    with cf.ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as ex:
        for s, r in ex.map(one, syms):
            n += 1
            if n % 50 == 0:
                print(f"{n}/{len(syms)} {s} {r}", flush=True)
    print("done", flush=True)
