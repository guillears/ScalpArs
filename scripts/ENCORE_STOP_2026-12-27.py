#!/usr/bin/env python3
"""ENCORE loss side: stop width · ATR stop · EMA exits · point of no return (PREREG: reports/ENCORE_STOP_2026-12-27_PREREG.md; research only).
Usage: venv/bin/python -B scripts/ENCORE_STOP_2026-12-27.py <rows.pkl: today's 151 rows> <1h.pkl: {(pair, ent_t): 1h bars}> <export.csv> ..."""
import importlib
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS, H1P, EXPORTS = sys.argv[1], sys.argv[2], sys.argv[3:]
_argv = sys.argv
sys.argv = sys.argv[:1]
sys.path[:0] = [os.path.join(R, "scripts"), R]
TC = importlib.import_module("ENCORE_TRAIL_CAP_2026-12-18")
X, S130 = TC.X, TC.S130
C = X.C
sys.argv = _argv                                  # spawned workers re-import this file with the same arguments
MIN, DAY, FEE = X.MIN, X.DAY, X.FEE
D = os.path.join(R, "reports", "ENCORE_STOP_2026-12-27_data")
FIX, ATRK = (5, 6, 7, 8, 12, 15), (1, 1.5, 2, 3)
EM = ("15m<EMA20", "15m<EMA50", "15m EMA20<50", "1h<EMA20", "1h<EMA50")
CELLS = ["TODAY"] + [f"stop -{k}" for k in FIX] + [f"stop {k}xATR" for k in ATRK] + list(EM)


def ema(c, n):
    return pd.Series(c).ewm(span=n, adjust=False).mean().values


def walk(G, q, ft, fr, h1, E=None, nmax=7200):
    t, o, h, l, c, v, tb = (G[k] for k in ("t", "o", "h", "l", "c", "qv", "tb"))
    n = min(len(t), q + nmax)
    N = n - q
    E = o[q] * 1.001 if E is None else E
    px_at = lambda s: E * (100 - s + FEE) / (100 - FEE)          # price whose net result is −s
    atr = S130.atr1h(dict(t=t, h=h, l=l, c=c))
    pk = np.maximum.accumulate(np.r_[E, h[q:n]])[:-1]
    best = np.maximum.accumulate(np.r_[E, h[q:n]])[1:]
    gain = (best / E - 1) * 100
    lo, op, cl = l[q:n], o[q:n], c[q:n]
    raw = pk - 5 * atr[q:n]

    def book(i, px):
        px *= .999
        m = (ft > t[q]) & (ft <= t[q + i] + MIN - 1)
        f = -sum(r * o[min(np.searchsorted(t, x), n - 1)] / E * 100 for x, r in zip(ft[m], fr[m]))
        return (px / E - 1) * 100 - FEE - FEE * px / E + f

    cv, cb = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(tb)]
    net = lambda i, k: 2 * (cb[i + 1] - cb[max(i + 1 - k, 0)]) - (cv[i + 1] - cv[max(i + 1 - k, 0)])
    e = np.nonzero((t[q:n] + MIN) % (15 * MIN) == 0)[0]
    newhi = np.r_[True, best[1:] > best[:-1]]
    last = np.maximum.accumulate(np.where(newhi, np.arange(N), 0))
    fade = 10 ** 9
    for x in e[e >= 29]:
        i = q + x
        if gain[x] >= 30 and x - last[x] < 15 and c[i] > c[max(i - 720, 0)] and net(i, 240) < .5 * (net(i, 480) - net(i, 240)) and net(i, 480) - net(i, 240) > 0:
            fade = int(x)
            break

    def ex(stop, sig=10 ** 9):
        hs = px_at(stop)
        line = np.fmax(raw, hs)
        z = np.nonzero(lo <= line)[0]
        a = z[0] if len(z) else 10 ** 9
        b = min(sig, fade)
        if a < 10 ** 9 and a <= b:
            return book(a, min(line[a], op[a])), a
        return (book(b + 1, op[b + 1]), b + 1) if b + 1 < N else (book(N - 1, c[n - 1]), N - 1)

    A0 = atr[q] / E * 100
    out = {"TODAY": ex(10)}
    for k in FIX:
        out[f"stop -{k}"] = ex(k)
    for k in ATRK:
        out[f"stop {k}xATR"] = ex(float(np.clip(k * A0, 3, 15)) if np.isfinite(A0) else 10)
    # EMA exits: judged on closed bars after the entry, only while the close is under the entry price; sold at the next minute's open
    j = np.nonzero((t[:n] + MIN) % (15 * MIN) == 0)[0]
    c15 = c[j]
    e20, e50 = ema(c15, 20), ema(c15, 50)
    ok = (j >= q) & (c15 < E)
    h1 = [b for b in h1 if b[0] + 3_600_000 > t[q] - 400 * 3_600_000 and b[0] < t[n - 1]]
    k1 = np.nonzero((t[:n] + MIN) % 3_600_000 == 0)[0]
    H = np.array([[b[0], b[4]] for b in h1 if b[0] + 3_600_000 <= t[0]] + [[t[i] + MIN - 3_600_000, c[i]] for i in k1])   # 1h bars before the 1m data, then the 1m data's own hours
    g20, g50 = ema(H[:, 1], 20), ema(H[:, 1], 50)
    jh = np.searchsorted(t, H[:, 0].astype("int64") + 3_600_000 - MIN)
    okh = (jh >= q) & (jh < n) & (H[:, 1] < E)
    sg = {"15m<EMA20": j[ok & (c15 < e20)], "15m<EMA50": j[ok & (c15 < e50)], "15m EMA20<50": j[ok & (e20 < e50)],
          "1h<EMA20": jh[okh & (H[:, 1] < g20)], "1h<EMA50": jh[okh & (H[:, 1] < g50)]}
    for k, z in sg.items():
        out[k] = ex(10, int(z[0]) - q if len(z) else 10 ** 9)
    r = {}
    for k, (a, b) in out.items():
        r[k], r[k + "_h"] = a, b / 60
    # point of no return: first touch of −d before the best ever reached +5
    en = out["TODAY"][1]
    up = np.nonzero(gain[:en + 1] >= 5)[0]
    u = up[0] if len(up) else 10 ** 9
    for k in (3, 5, 7, 8, 9):
        z = np.nonzero(lo[:en + 1] <= E * (1 - k / 100))[0]
        r[f"T{k}"] = bool(len(z) and z[0] < u)
    r["best"], r["A0"] = gain[en], A0
    return r


def job(a):
    p, te, et, h1 = a
    x = C.k1m(p, te - 2 * DAY, te + 10 * DAY)
    x = C.grid(x, max(te - 2 * DAY, int(x["t"][0])), min(te + 10 * DAY, int(x["t"][-1]) + MIN))
    G = dict(t=x["t"], o=x["o"], h=x["h"], l=x["l"], c=x["c"], qv=x["qv"], tb=x["tbq"])
    ft, fr = C.funding(p)
    return dict(pair=p, te=te, ent_t=et, **walk(G, int(np.searchsorted(G["t"], et)), ft, fr, h1))


def main():
    os.makedirs(D, exist_ok=True)
    d, K = pd.read_pickle(ROWS), pd.read_pickle(H1P)
    with mp.Pool(4) as P:
        W = pd.DataFrame(P.map(job, [(r.pair, int(r.te), int(r.ent_t), K[(r.pair, int(r.ent_t))]) for r in d.itertuples()], chunksize=4))
    W = W.merge(d[["pair", "ent_t", "net", "eyr"]], on=["pair", "ent_t"])
    print("parity with today's rows: max |Δ|", (W.TODAY - W.net).abs().max())
    W.to_pickle(os.path.join(D, "bt.pkl"))
    TC.D, TC.EXPORTS = D, EXPORTS
    TC.flat = lambda x, dd: dict(dd, **x)
    TC.walk = lambda G, q, ft, fr, E=None, nmax=7200: walk(G, q, ft, fr, [[float(z) for z in b[:5]] for b in X.api(f"/fapi/v1/klines?symbol={CUR[0]}&interval=1h&startTime={int(G['t'][q]) - 400 * 3_600_000}&limit=600")], E, nmax)
    CUR = [None]
    rd = pd.read_pickle

    def rp(f, *a, **k):
        CUR[0] = os.path.basename(f).split("_")[1] if "real_" in str(f) else None
        return rd(f, *a, **k)
    pd.read_pickle = rp
    tp = pd.to_pickle

    def wp(o, f, *a, **k):
        CUR[0] = os.path.basename(f).split("_")[1]
        return tp(o, f, *a, **k)
    pd.to_pickle = wp
    V = TC.real_rows()
    tp(V, os.path.join(D, "real.pkl"))
    print(V[["pair", "opened", "booked", "TODAY"]].round(2).to_string())


if __name__ == "__main__":
    main()
