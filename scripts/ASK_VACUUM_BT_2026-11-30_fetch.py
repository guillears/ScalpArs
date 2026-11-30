#!/usr/bin/env python3
"""ASK_VACUUM_BT: bookDepth (±0.2 / ±1 %, per minute) + 1m klines for the sample days (data.binance.vision, no API weight). Resumable. Research only."""
import io, os, re, sys, time, zipfile, random, datetime as dt, urllib.request, urllib.error
from urllib.parse import quote
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); D = os.path.join(R, "reports", "ASK_VACUUM_BT_2026-11-30_data"); UA = {"User-Agent": "Mozilla/5.0 (research client)"}
V = "https://data.binance.vision/data/futures/um/daily"; S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
EXCL = {"BTCUSDT", "ETHUSDT"}


def get(url):
    for i in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(3 * (i + 1))
        except Exception: time.sleep(3 * (i + 1))
    return b""


def symbols():
    out, marker = [], ""
    while True:
        x = get(f"{S3}?delimiter=/&prefix=data/futures/um/daily/bookDepth/&marker={quote(marker)}").decode(); out += re.findall(r"<Prefix>data/futures/um/daily/bookDepth/([^/<]+)/</Prefix>", x)
        if "<IsTruncated>true</IsTruncated>" not in x: break
        marker = re.findall(r"<NextMarker>([^<]+)</NextMarker>", x)[0]
    return sorted({s for s in out if s.endswith("USDT") and s.isascii()} - EXCL)


def blocks():
    rng = random.Random(20261130); a = dt.date(2026, 1, 20); b = dt.date(2026, 11, 14); n = 47; st = (b - a).days / n
    return [a + dt.timedelta(days=int(i * st + rng.random() * max(st - 3, 0))) for i in range(n)]


def book_day(a):
    s, d = a; f = os.path.join(D, "book", s, d + ".npz")
    if os.path.exists(f): return 0
    os.makedirs(os.path.dirname(f), exist_ok=True); b = get(f"{V}/bookDepth/{s}/{s}-bookDepth-{d}.zip")
    if b == b"": return 0                                         # transient error: retried on the next run
    if not b: np.savez(f, n=0); return 0
    try:
        x = pd.read_csv(io.BytesIO(zipfile.ZipFile(io.BytesIO(b)).read(zipfile.ZipFile(io.BytesIO(b)).namelist()[0])), dtype={"percentage": float})
        t = pd.to_datetime(x.timestamp); mi = (t - pd.Timestamp(d)).dt.total_seconds() // 60; out = {}
        for k, p in (("a02", .2), ("b02", -.2), ("a1", 1.), ("b1", -1.)):
            q = x.percentage == p; g = x.notional[q].groupby(mi[q].astype(int)).mean(); v = np.full(1440, np.nan, np.float32); g = g[(g.index >= 0) & (g.index < 1440)]; v[g.index.values] = g.values; out[k] = v
        np.savez_compressed(f, n=1, **out); return 1
    except Exception as e: print("bad", s, d, e, flush=True); np.savez(f, n=0); return 0


def kline_day(a):
    s, d = a; f = os.path.join(D, "k1m", s, d + ".npz")
    if os.path.exists(f): return 0
    os.makedirs(os.path.dirname(f), exist_ok=True); b = get(f"{V}/klines/{s}/1m/{s}-1m-{d}.zip")
    if b == b"": return 0
    if not b: np.savez(f, n=0); return 0
    try:
        z = zipfile.ZipFile(io.BytesIO(b)); raw = z.read(z.namelist()[0]); hd = raw[:9] == b"open_time"; x = pd.read_csv(io.BytesIO(raw), header=0 if hd else None).iloc[:, [0, 1, 2, 3, 4, 7, 10]].to_numpy(float)
        t = x[:, 0]; t = np.where(t > 1e14, t // 1000, t); day0 = int(pd.Timestamp(d).value // 10**6); i = ((t - day0) // 60000).astype(int); ok = (i >= 0) & (i < 1440); o = {k: np.full(1440, np.nan, np.float64 if k in "ohlc" else np.float32) for k in ("o", "h", "l", "c", "qv", "tb")}
        for k, j in zip(("o", "h", "l", "c", "qv", "tb"), range(1, 7)): o[k][i[ok]] = x[ok, j]
        np.savez_compressed(f, n=1, **o); return 1
    except Exception as e: print("bad k", s, d, e, flush=True); np.savez(f, n=0); return 0


def alive(s, d):
    f = os.path.join(D, "k1m", s, d + ".npz")
    return os.path.exists(f) and int(np.load(f)["n"]) == 1


def main():
    """the parity window first, then the blocks in a fixed shuffled order — each block complete (klines, then the book of listed coins only)."""
    us = symbols(); B = blocks(); random.Random(7).shuffle(B); print("symbols", len(us), "blocks", len(B), flush=True)
    sets = [("SEEN", [dt.date(2026, 11, 19) + dt.timedelta(days=j) for j in range(6)], 6)] + [(b.isoformat(), [b + dt.timedelta(days=j) for j in range(4)], 3) for b in B]
    with ProcessPoolExecutor(32) as ex:
        for k, (nm, days, nb) in enumerate(sets):
            t0 = time.time(); ds = [d.isoformat() for d in days]; list(ex.map(kline_day, [(s, d) for d in ds for s in us], chunksize=20))
            jobs = [(s, d) for d in ds[:nb] for s in us if alive(s, d)]; random.Random(1).shuffle(jobs); n = sum(ex.map(book_day, jobs, chunksize=10)); print("BLOCK", k, nm, "books", n, "of", len(jobs), f"{time.time() - t0:.0f}s", flush=True)
            open(os.path.join(D, "blocks_done.txt"), "a").write(nm + "\n")


if __name__ == "__main__": main()
