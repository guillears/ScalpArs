#!/usr/bin/env python3
"""ENCORE_CRASH 2026-12-09 — step 2: BTCUSDT / ETHUSDT perp 1h and BTCUSDT 1d klines from 2019-09 (public fapi klines, weight read from
X-MBX-USED-WEIGHT-1M, pause > 900, stop on 418 / 429) → reports/ENCORE_CRASH_2026-12-09_data/macro.pkl. Research only.
Usage: venv/bin/python -I -B scripts/ENCORE_CRASH_2026-12-09_macro.py"""
import json, os, pickle, sys, time, urllib.error, urllib.request
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data"); os.makedirs(W, exist_ok=True)
START = 1567296000000   # 2019-09-01 UTC
STEP = {"1h": 3_600_000, "1d": 86_400_000}


def get(path):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request("https://fapi.binance.com" + path, headers={"User-Agent": "research-client/1.0"}), timeout=30) as r:
                w = int(r.headers.get("X-MBX-USED-WEIGHT-1M") or 0)
                if w > 900: print("weight", w, "→ sleep 61 s", flush=True); time.sleep(61)
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (418, 429, 403): sys.exit(f"HTTP {e.code} — stopping")
            time.sleep(3 * (i + 1))
        except Exception:
            time.sleep(3 * (i + 1))
    raise RuntimeError(path)


def klines(sym, iv):
    out, s, now = [], START, int(time.time() * 1000)
    while s < now:
        x = get(f"/fapi/v1/klines?symbol={sym}&interval={iv}&startTime={s}&limit=1000")   # weight 5
        if not x: break
        out += [[int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])] for k in x]; s = int(x[-1][0]) + STEP[iv]; time.sleep(0.3)
        if len(x) < 1000: break
    d = {r[0]: r for r in out}; return [d[k] for k in sorted(d)]


if __name__ == "__main__":
    M = {"btc_1h": klines("BTCUSDT", "1h"), "eth_1h": klines("ETHUSDT", "1h"), "btc_1d": klines("BTCUSDT", "1d"), "fetched_ms": int(time.time() * 1000)}
    pickle.dump(M, open(os.path.join(W, "macro.pkl"), "wb")); print({k: (len(v) if isinstance(v, list) else v) for k, v in M.items()})
