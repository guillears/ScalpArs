#!/usr/bin/env python3
"""DIST exit study redone on a tick-true model (pre-registered: reports/DIST_EXIT_REDO_2026-12-22_PREREG.md; research only).
Usage: venv/bin/python -I scripts/DIST_EXIT_REDO_2026-12-22.py <orders export>  (needs DIST_REENTRY + DIST_TICK_CHECK 2026-12-22 data)"""
import importlib
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]


def _mod(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(R, "scripts", f))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


RE, TC = _mod("RE", "DIST_REENTRY_2026-12-22.py"), _mod("TC", "DIST_TICK_CHECK_2026-12-22.py")
H1, DAY, INF, X1 = 3_600_000, 86_400_000, float("inf"), .609375
own = lambda a: min(1.5 * a, 6.0)
C = {f"TP {k}": dict(tp=k) for k in (4, 5, 6, 7, 8, 10, 12, 15, 20)}
C["no TP"] = dict()
C.update({"TP 10 · stop 1×ATR ≤4": dict(tp=10, sl=lambda a: min(a, 4.0)), "TP 10 · stop 4": dict(tp=10, sl=lambda a: 4.0),
          "TP 10 · stop 8": dict(tp=10, sl=lambda a: 8.0), "TP 10 · stop 2×ATR ≤8": dict(tp=10, sl=lambda a: min(2 * a, 8.0)),
          "TP 10 · BE after 3": dict(tp=10, arm=3, d=INF, fl=.1), "TP 10 · BE after 5": dict(tp=10, arm=5, d=INF, fl=.1),
          "TP 10 · lock 2 after 5": dict(tp=10, arm=5, d=INF, fl=2), "TP 10 · lock 4 after 7": dict(tp=10, arm=7, d=INF, fl=4),
          "trail 5 / 3": dict(arm=5, d=3), "trail 7 / 4": dict(arm=7, d=4), "trail 10 / 5": dict(arm=10, d=5),
          "trail 5 / 2×ATR5m": dict(arm=5, ka=2), "trail 10 / 1×ATR5m": dict(arm=10, ka=1),
          "TP 10 · 4 h": dict(tp=10, hold=4), "TP 10 · 12 h": dict(tp=10, hold=12),
          "WILLY exit": dict(tp=1.25, sl=lambda a: 3.8, hold=1.5, late=True), "today's trail": dict(arm=.4, ka=1, fl=.1)})
REF = "TP 10"


def walk(t, o, h, l, E, T, a15, a5, tk, mk, tick, slip, tp=None, sl=own, arm=None, d=None, ka=None, fl=.1, hold=24, late=False, worst=True):
    """vectorised short walk → (net %, exit ms). Order in a bar: time cap at the open · stop · line from earlier bars · TP · line raised by this bar."""
    end = T + int(hold * H1)
    n = int(np.searchsorted(t, end))
    cap = n < len(t)
    m = n + cap
    stop = E * (1 + sl(a15) / 100)
    big = 1 << 60
    f = lambda z: int(np.argmax(z)) if z.any() else big
    hh, ll, oo = h[:n], l[:n], o[:n]
    i_s = f(hh >= stop)
    i_tp, tpn = big, tp
    if tp is not None:
        if late:
            lv = np.where(t[:n] >= T + H1 // 2, .25, tp)
            i_tp = f(ll <= E * (1 - (lv + mk) / 100) - tick)
            tpn = lv[i_tp] if i_tp < big else tp
        else:
            i_tp = f(ll <= E * (1 - min(20 * a15, tp) / 100) - tick)
            tpn = min(20 * a15, tp) - mk
    i_p = i_n = big
    if arm is not None:
        dist = d if d is not None else ka * a5
        now = np.minimum(np.minimum.accumulate(ll), E)
        prev = np.r_[E, now[:-1]]
        net = lambda p: -(p / E - 1) * 100 - tk
        ln = lambda b: np.where(net(b) >= arm, E * (1 - (np.maximum(net(b) - dist, fl) + tk) / 100), np.inf)
        L0, L1 = ln(prev), ln(now)
        i_p = f(hh >= L0)
        if worst:
            i_n = f((hh >= L1) & (now < prev))
    j = min(i_s, i_p, i_tp, i_n)
    if j == big:
        if not m:
            return np.nan, None
        px = o[n] if cap else o[n - 1]
        return -(px / E - 1) * 100 - tk - slip, int(t[m - 1])
    if j == i_s and not (i_p == j and L0[j] < stop):
        return -(max(oo[j], stop) / E - 1) * 100 - tk - slip, int(t[j])
    if j == i_p:
        return -(max(oo[j], L0[j]) / E - 1) * 100 - tk - slip, int(t[j])
    if j == i_tp:
        return tpn, int(t[j])
    return -(L1[j] / E - 1) * 100 - tk - slip, int(t[j])


def chain(G, e):
    keep, lp, busy = [], None, -1
    for i, p, te, x in zip(G.index, G.pair.values, G.te.values, G[e + "|x"].values):
        if p != lp:
            lp, busy = p, -1
        if te > busy:
            keep.append(i)
            busy = x
    return G.loc[keep]


def day_sum(g, e, d0, d1):
    return (g[e] / 100).groupby(g[e + "|x"].astype("int64") // DAY).sum().reindex(range(d0, d1 + 1), fill_value=0.0).values


def st(r, X):
    q = np.r_[1.0, np.cumprod(1 + np.clip(r * X, -.99, None))]
    return (q[-1] ** (1 / len(r)) - 1) * 100, (q / np.maximum.accumulate(q) - 1).min() * 100, r.min() * X * 100


def eq_dd(r, dd=-40.0):
    lo, hi = 0.0, 5.0
    for _ in range(25):
        x = (lo + hi) / 2
        lo, hi = (x, hi) if st(r, x)[1] > dd else (lo, x)
    return lo, st(r, lo)[0]


def main(exp):
    # batch on ticks
    d = pd.read_csv(exp, low_memory=False)
    d = d[d.entry_strategy == "DISTRIBUTION_SHORT"].copy()
    d["te"] = pd.to_datetime(d.opened_at, format="ISO8601").values.astype("datetime64[ms]").astype("int64")
    B = pd.read_pickle(os.path.join(RE.DATA, "tick_batch.pkl"))[["pair", "te", "booked", "why"]].merge(
        d[["pair", "te", "entry_price", "entry_dist_atr_pct", "entry_atr_pct"]], on=["pair", "te"]).sort_values(["pair", "te"]).reset_index(drop=True)
    TK, reach = [], []
    for r in B.itertuples():
        T, p = TC.ticks(r.pair, r.te)
        m = (T >= r.te) & (T < r.te + DAY)
        T, p = T[m], p[m]
        q = pd.DataFrame(dict(m=T // 60000 * 60000, p=p)).groupby("m").p.agg(["first", "max", "min"])
        TK.append((T, p, q))
    B1 = B.copy()
    for e, kw in C.items():
        a, b = [], []
        for r, (T, p, q) in zip(B.itertuples(), TK):
            z = (r.entry_price, r.te, r.entry_dist_atr_pct, r.entry_atr_pct, .10, .07, 1e-12, .04)
            a.append(walk(T, p, p, p, *z, worst=False, **kw))
            b.append(walk(q.index.values, q["first"].values, q["max"].values, q["min"].values, *z, **kw))
        B[e], B[e + "|x"] = zip(*a)
        B1[e] = [v[0] for v in b]
    old = B[~B.why.eq("DIST_TRAIL")]
    print(f"parity TP 10 on ticks vs booked, {len(old)} Exit B fills: median |gap| {(old[REF] - old.booked).abs().median():.2f}")
    # backtest
    f = os.path.join(RE.DATA, "redo_bt.pkl")
    G = pd.read_pickle(os.path.join(RE.DATA, "bt.pkl"))[["pair", "te", "atr"]].merge(
        RE.signals().rename(columns={"entry_ms": "te"})[["pair", "te", "atr15_pct"]], on=["pair", "te"]).dropna()
    DS, NS = importlib.import_module("dist_exit_sim"), importlib.import_module("nospot_exit_sim")
    rec = []
    for pair, sub in G.groupby("pair"):
        t, o, h, l, c = DS.load1m(pair, sorted({int(T) // DAY + k for T in sub.te for k in range(3)}))[0]
        tick = NS.tick_of(o, h, l, c)
        for r in sub.itertuples():
            a, b = np.searchsorted(t, [r.te, r.te + 25 * H1])
            E = float(o[a])
            x = dict(pair=pair, te=r.te)
            for e, kw in C.items():
                x[e], x[e + "|x"] = walk(t[a:b], o[a:b], h[a:b], l[a:b], E, r.te, r.atr15_pct, r.atr, .30, .17, tick, 0.0, **kw)
            hh = np.flatnonzero(h[a:b] >= E * (1 + own(r.atr15_pct) / 100))
            k = hh[0] if len(hh) else b - a
            x["reach"] = max((1 - l[a:a + k].min() / E) * 100, 0) if k else 0.0
            rec.append(x)
    G = pd.DataFrame(rec).dropna().sort_values(["pair", "te"]).reset_index(drop=True)
    G.to_pickle(f)
    print("\nReach before the own stop (backtest, all signals): " + " · ".join(f"≥ +{k}: {(G.reach >= k).mean():.0%}" for k in (1, 2, 3, 4, 6, 8, 10, 12, 15, 20)))
    d0, d1 = int(G.te.min() // DAY), int(max(G[e + "|x"].max() for e in C) // DAY)
    cut = pd.Timestamp("2026-01-01").value // 10**6 // DAY - d0
    b0, b1 = pd.Timestamp("2026-11-18").value // 10**6 // DAY, pd.Timestamp("2026-12-22").value // 10**6 // DAY
    dd_ = pd.to_datetime(np.arange(d0, d1 + 1), unit="D")
    hy = np.array([f"{x.year}-H{1 + (x.month > 6)}" for x in dd_])
    S = {e: day_sum(chain(G, e), e, d0, d1) for e in C}
    rng = np.random.default_rng(22)
    ix = rng.integers(0, d1 - d0 + 1, (4000, d1 - d0 + 1))
    q_ = .05 / (len(C) - 1)
    ref = S[REF]
    r0 = st(ref, X1)
    print("\n| exit | BT fills | WR | avg % | %/day | max DD | worst day | %/day at DD −40: all | DESIGN | HOLDOUT | half-years Σ > TP 10 | Σ diff luck-corrected low | BATCH ticks WR | avg % | %/day | max DD | 1m model avg | verdict |\n" + "|---" * 18 + "|")
    tot = {}
    for e in C:
        g, b = chain(G, e), chain(B, e)
        r = S[e]
        a, z = st(r, X1), st(day_sum(b, e, b0, b1), X1)
        q = [eq_dd(v)[1] for v in (r, r[:cut], r[cut:])]
        tot[e] = q
        win = sum(r[hy == k].sum() > ref[hy == k].sum() for k in np.unique(hy))
        lo = np.quantile((r - ref)[ix].sum(1), q_) * 100
        q0 = tot.get(REF) or [eq_dd(v)[1] for v in (ref, ref[:cut], ref[cut:])]
        c1 = q[1] > q0[1] and q[2] > q0[2]
        ret = win >= 5 and lo > 0
        rsk = a[1] >= r0[1] * .75 and a[0] >= .85 * r0[0]
        v = "reference" if e == REF else "PASS" if c1 and (ret or rsk) and b[e].sum() > 0 else "fail"
        print(f"| {e} | {len(g)} | {(g[e] > 0).mean():.0%} | {g[e].mean():+.2f} | {a[0]:+.3f} | {a[1]:.0f} | {a[2]:.0f} | {q[0]:+.2f} | {q[1]:+.2f} | {q[2]:+.2f} | {win}/{len(np.unique(hy))} | {lo:+.0f} "
              f"| {(b[e] > 0).mean():.0%} | {b[e].mean():+.2f} | {z[0]:+.3f} | {z[1]:.0f} | {B1[e].mean():+.2f} vs {B[e].mean():+.2f} | {v} |")
    print("\nHalf-year avg % per fill")
    for e in ("TP 6", "TP 8", "TP 10", "TP 12", "TP 15", "TP 20", "no TP", "today's trail"):
        g = chain(G, e)
        y = pd.to_datetime(g.te, unit="ms")
        print(f"{e:6s} " + " · ".join(f"{k} {v:+.2f}" for k, v in g[e].groupby(y.dt.year.astype(str) + "-H" + np.where(y.dt.month <= 6, "1", "2")).mean().items()))


if __name__ == "__main__":
    main(sys.argv[1])
