#!/usr/bin/env python3
"""ASK_VACUUM_BT: BTC 5m (2026-01 → 11) + BTC 1d, and the hourly cross-section (24 h volume, 24 h and 1 h return per coin) of every block. Research only."""
import importlib.util, io, os, sys, zipfile, datetime as dt, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); D = os.path.join(R, "reports", "ASK_VACUUM_BT_2026-11-30_data")
sp = importlib.util.spec_from_file_location("F", os.path.join(R, "scripts", "ASK_VACUUM_BT_2026-11-30_fetch.py")); F = importlib.util.module_from_spec(sp); sp.loader.exec_module(F)


def kl(url):
    b = F.get(url)
    if not b: return None
    z = zipfile.ZipFile(io.BytesIO(b)); raw = z.read(z.namelist()[0]); hd = raw[:9] == b"open_time"
    return pd.read_csv(io.BytesIO(raw), header=0 if hd else None).iloc[:, [0, 4]].set_axis(["t", "c"], axis=1)


def btc():
    V = "https://data.binance.vision/data/futures/um"; a = []
    for m in pd.period_range("2026-01", "2026-10", freq="M"): a.append(kl(f"{V}/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-{m}.zip"))
    for d in pd.date_range("2026-11-01", "2026-11-16"): a.append(kl(f"{V}/daily/klines/BTCUSDT/5m/BTCUSDT-5m-{d.date()}.zip"))
    x = pd.concat([i for i in a if i is not None]).drop_duplicates("t").sort_values("t"); x["t"] = x.t.where(x.t < 1e14, x.t // 1000).astype("int64"); x.to_pickle(os.path.join(D, "btc5m.pkl"))
    a = [kl(f"{V}/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-{m}.zip") for m in pd.period_range("2024-06", "2026-10", freq="M")] + [kl(f"{V}/daily/klines/BTCUSDT/1d/BTCUSDT-1d-{d.date()}.zip") for d in pd.date_range("2026-11-01", "2026-11-16")]
    x2 = pd.concat([i for i in a if i is not None]).drop_duplicates("t").sort_values("t"); x2["t"] = x2.t.where(x2.t < 1e14, x2.t // 1000).astype("int64"); x2.to_pickle(os.path.join(D, "btc1d.pkl")); print("btc", len(x), len(x2))


def one(a):
    s, starts = a; out = []
    for b in starts:
        c, q = [], []
        for j in range(3):
            f = os.path.join(D, "k1m", s, f"{b + dt.timedelta(days=j)}.npz"); z = np.load(f) if os.path.exists(f) else None; ok = z is not None and int(z["n"]) == 1
            c.append(z["c"].astype(float) if ok else np.full(1440, np.nan)); q.append(z["qv"].astype(float) if ok else np.zeros(1440))
        c, q = np.concatenate(c), np.nancumsum(np.concatenate(q)); t0 = int(pd.Timestamp(b).value // 10**6)
        for h in range(1440, 4320, 60):                               # state at the close of bar h-1, i.e. known at hour h
            if not np.isfinite(c[h - 1]): continue
            out.append((s, t0 + h * 60000, q[h - 1] - (q[h - 1441] if h > 1440 else 0), (c[h - 1] / c[h - 1440] - 1) * 100 if np.isfinite(c[h - 1440]) else np.nan, (c[h - 1] / c[h - 61] - 1) * 100 if np.isfinite(c[h - 61]) else np.nan))
    return out


if __name__ == "__main__":
    btc(); st = [dt.date.fromisoformat(x) for x in sorted(set(open(os.path.join(D, "blocks_done.txt")).read().split()) - {"SEEN"})]; us = sorted(os.listdir(os.path.join(D, "k1m")))
    with ProcessPoolExecutor(6) as ex: r = sum(ex.map(one, [(s, st) for s in us], chunksize=8), [])
    X = pd.DataFrame(r, columns=["pair", "h", "v24", "r24", "r1"]); X["vr"] = X.groupby("h").v24.rank(ascending=False); X.to_pickle(os.path.join(D, "xs.pkl")); print(len(X), X.groupby("h").pair.size().describe())
