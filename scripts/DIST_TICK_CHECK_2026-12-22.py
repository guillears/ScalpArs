#!/usr/bin/env python3
"""DIST exits on REAL futures ticks for every kept batch fill (research only): trail exactly as the engine (net = fees .10, price stop, sold at the
next tick through the line) vs fixed TPs (maker, 1 tick through) vs the 1m replica used by DL 792. Data: DIST_EXIT_PARITY tick files, else Binance
aggTrades up to the last exit. Usage: venv/bin/python -I scripts/DIST_TICK_CHECK_2026-12-22.py <orders export>"""
import concurrent.futures as cf
import glob
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
sp = importlib.util.spec_from_file_location("P", os.path.join(R, "scripts", "DIST_EXIT_PARITY_2026-12-14.py"))
P = importlib.util.module_from_spec(sp)
sp.loader.exec_module(P)
OUT = os.path.join(R, "reports", "DIST_REENTRY_2026-12-22_data")
P.TK = os.path.join(OUT, "ticks")
P.ZIPS = os.path.join(OUT, "zips")
[os.makedirs(x, exist_ok=True) for x in (P.TK, P.ZIPS)]
OLD = os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data", "ticks")
H24, SL_X = 86_400_000, .04


def ticks(pair, te):
    for f in glob.glob(os.path.join(OLD, pair + "_*.npz")):
        if abs(int(f.split("_")[-1][:-4]) - te) <= 2000:
            z = np.load(f)
            return z["T"], z["p"]
    return P.ticks_for(pair, te)[:2]


def fixed(T, p, E, te, tp, sl):
    s = np.flatnonzero(p >= E * (1 + sl / 100))
    g = np.flatnonzero(p < E * (1 - tp / 100))
    a, b = (s[0] if len(s) else 1 << 60), (g[0] if len(g) else 1 << 60)
    if a == b:
        return -(p[-1] / E - 1) * 100 - .10, "TIME", int(T[-1])
    return (-(p[a] / E - 1) * 100 - .10 - SL_X, "STOP", int(T[a])) if a < b else (tp - .07, "TP", int(T[b]))


def trail(T, p, E, te, sl, atr):
    net = -(p / E - 1) * 100 - .10
    pk = np.maximum.accumulate(net)
    line = np.where(pk >= .40, np.maximum(pk - atr, .10), -np.inf)
    hit = (p >= E * (1 + sl / 100)) | (net <= line)
    if not hit.any():
        return net[-1], "TIME", int(T[-1])
    i = int(np.argmax(hit))
    return net[i] - SL_X, "STOP" if p[i] >= E * (1 + sl / 100) else "TRAIL", int(T[i])


def main(exp):
    d = pd.read_csv(exp, low_memory=False)
    d = d[(d.entry_strategy == "DISTRIBUTION_SHORT") & (d.status == "CLOSED")].copy()
    d["te"] = pd.to_datetime(d.opened_at, format="ISO8601").values.astype("datetime64[ms]").astype("int64")
    K = pd.read_pickle(os.path.join(R, "reports", "DIST_EXIT_REVIEW_2026-12-22_data", "dist_batch.pkl"))
    kept = {(a, int(b) // 900_000) for a, b in zip(K.pair, K.te)}
    d = d[[((a, b // 900_000) in kept) or b > K.te.max() + 2000 for a, b in zip(d.pair, d.te)]]
    d = d.merge(K.assign(q=K.te // 900_000)[["pair", "q", "M_TRAIL", "M_TRAIL|k"]], left_on=["pair", d.te // 900_000], right_on=["pair", "q"], how="left")
    with cf.ThreadPoolExecutor(3) as ex:
        TK = list(ex.map(lambda r: ticks(r.pair, r.te), d.itertuples()))
    rows = []
    for r, (T, p) in zip(d.itertuples(), TK):
        m = (T >= r.te) & (T < r.te + H24)
        T, p = T[m], p[m]
        E, sl = r.entry_price, r.entry_dist_sl_pct
        rec = dict(pair=r.pair, te=r.te, booked=r.pnl_percentage, why=r.close_reason, live_open=r.te + H24 > time.time() * 1000, rep=r.M_TRAIL)
        for n, x in (("TRAIL", trail(T, p, E, r.te, sl, r.entry_atr_pct)), *((f"TP{c}", fixed(T, p, E, r.te, min(20 * r.entry_dist_atr_pct, c), sl)) for c in (10, 7, 6))):
            rec[n], rec[n + "|k"], rec[n + "|x"] = x
        rows.append(rec)
    G = pd.DataFrame(rows)
    G.to_pickle(os.path.join(OUT, "tick_batch.pkl"))
    pd.set_option("display.width", 220)
    print(G[["pair", "booked", "why", "rep", "TRAIL", "TRAIL|k", "TP10", "TP7", "TP6", "TP6|k", "live_open"]].round(2).to_string())
    d0, d1 = pd.Timestamp("2026-11-18").value // 10**6 // H24, pd.Timestamp("2026-12-22").value // 10**6 // H24
    print("\n| exit (real ticks) | fills | WR | avg % | Σ % | without the best trade Σ | size | %/day | max DD | worst day |\n" + "|---" * 10 + "|")
    for e in ("TRAIL", "TP10", "TP7", "TP6"):
        g, busy = [], {}
        for r in G.sort_values("te").to_dict("records"):       # one position per coin, freed at this exit
            if r["te"] > busy.get(r["pair"], -1):
                g.append(r)
                busy[r["pair"]] = r[e + "|x"]
        g = pd.DataFrame(g)
        for X, n in ((.609375, "0.5 × 5×"), (1.4625, "0.75 × 8×")):
            q = (g[e] * X / 100).groupby(g[e + "|x"] // H24).sum().reindex(range(d0, d1 + 1), fill_value=0.0).values
            c = np.r_[1, np.cumprod(1 + q)]
            print(f"| {e} | {len(g)} | {(g[e] > 0).mean():.0%} | {g[e].mean():+.2f} | {g[e].sum():+.1f} | {g[e].sum() - g[e].max():+.1f} | {n} | {(c[-1] ** (1 / len(q)) - 1) * 100:+.3f} "
                  f"| {(c / np.maximum.accumulate(c) - 1).min() * 100:.1f} | {q.min() * 100:.1f} |")


if __name__ == "__main__":
    main(sys.argv[1])
