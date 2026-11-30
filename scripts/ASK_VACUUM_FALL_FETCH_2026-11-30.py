#!/usr/bin/env python3
"""Download the untouched BTC-fall days (PREREG Addendum 3): klines d−1…d+2, books d−1, d. No outcomes. Resumable."""
import importlib.util, os, random, sys, time, datetime as dt, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sp = importlib.util.spec_from_file_location("F", os.path.join(R, "scripts", "ASK_VACUUM_BT_2026-11-30_fetch.py")); F = importlib.util.module_from_spec(sp); sys.modules["F"] = F; sp.loader.exec_module(F)


def fall_days():
    x = pd.read_pickle(os.path.join(F.D, "btc5m.pkl")); x["r"] = (x.c / x.c.shift(48) - 1) * 100; x["day"] = (x.t + 300_000) // 86400_000; st = sorted(set(open(os.path.join(F.D, "blocks_done.txt")).read().split()) - {"SEEN"}); tr = {(dt.date.fromisoformat(b) + dt.timedelta(days=j)) for b in st for j in (1, 2)}
    d = [dt.date(1970, 1, 1) + dt.timedelta(days=int(k)) for k in sorted(set(x[x.r <= -2].day))]
    return [k for k in d if dt.date(2026, 1, 20) <= k <= dt.date(2026, 11, 12) and k not in tr]


if __name__ == "__main__":
    us = F.symbols(); ds = fall_days(); print("days", len(ds), flush=True)
    with ProcessPoolExecutor(32) as ex:
        for n, d in enumerate(ds):
            t0 = time.time(); k = [(d + dt.timedelta(days=j)).isoformat() for j in (-1, 0, 1, 2)]; list(ex.map(F.kline_day, [(s, q) for q in k for s in us], chunksize=20)); jobs = [(s, q) for q in k[:2] for s in us if F.alive(s, q)]; random.Random(1).shuffle(jobs); m = sum(ex.map(F.book_day, jobs, chunksize=10)); print(n, d, "books", m, "of", len(jobs), f"{time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)
