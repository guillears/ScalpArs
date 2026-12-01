#!/usr/bin/env python3
"""ENCORE_LOCK_RISK 2026-12-01 — the +15 → +5 lock as a risk rule: DCR, drawdown, streaks (reports/ENCORE_OOS_2026-12-01_PREREG.md Addendum 6). 0.2 / 0.3 / 0.5 = 24 / 36 / 60 % of the account per trade; closed trades only (no mark to market), no cap on concurrent positions. argv: scratch folder (enc_wl2.pkl, httrend_paths.pkl optional)"""
import importlib, os, sys
import numpy as np, pandas as pd
W = sys.argv[1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; MIN, HR, DAY = 60_000, 3_600_000, 86_400_000; FEE = .05; rng = np.random.default_rng(6)
F = pd.read_pickle(f"{W}/enc_wl2.pkl"); F = F[~((F.taker24h <= .503) & (F.vol24_7d > 1.613)) & ~(F.R < 1)].sort_values("ent_t").reset_index(drop=True); P = f"{W}/enc_lock.pkl"
CELLS = [(x, f) for x in (10, 15, 20, 30) for f in (-5, 0, 5) if not (x == 10 and f == 5)]; KEYS = ["b"] + [f"{x}/{f}" for x, f in CELLS]
if not os.path.exists(P):
    sys.argv = [sys.argv[0], W]; C = importlib.import_module("HT_GOOD_COIN_2026-12-01").C; S = importlib.import_module("scout_ht_encore130_677"); out = []
    for r in F.to_dict("records"):
        a = C.k1m(r["pair"], int(r["te"]) - 9 * DAY, int(r["te"]) + 8 * DAY); a = C.grid(a, int(a["t"][0]), int(a["t"][-1]) + MIN); t, o, h, l, c = (a[k] for k in ("t", "o", "h", "l", "c")); q = int(np.searchsorted(t, r["ent_t"])); n = min(len(t), q + 7200); E = o[q] * 1.001; hs = E * (100 - 10 + FEE) / (100 - FEE); atr = S.atr1h(dict(t=t, h=h, l=l, c=c)); pk = np.maximum.accumulate(np.r_[E, h[q:n]])[:-1]; base = np.fmax(pk - 5 * atr[q:n], hs); lo, op = l[q:n], o[q:n]; ft, fr = C.funding(r["pair"])
        def net(ln):
            z = np.nonzero(lo <= ln)[0]; i = int(z[0]) if len(z) else n - q - 1; px = (min(ln[i], op[i]) if len(z) else c[n - 1]) * .999; m = (ft > t[q]) & (ft <= t[q + i] + MIN - 1); f = -sum(x * o[min(np.searchsorted(t, s), n - 1)] / E * 100 for s, x in zip(ft[m], fr[m])); return ((px / E - 1) * 100 - FEE - FEE * px / E + f, int(t[q + i]))
        d = dict(b=net(base))
        for x, f in CELLS: fl = E * (100 + f + FEE) / (100 - FEE) / .999; d[f"{x}/{f}"] = net(np.where(pk >= E * (1 + x / 100), np.fmax(base, fl), base))
        out.append(d)
    pd.DataFrame(out).to_pickle(P)
L = pd.read_pickle(P); assert len(L) == len(F) and np.abs(L["b"].str[0].values.astype(float) - F.A5.values).max() < .5, "stale enc_lock.pkl"; D = pd.concat([F[["nm", "pair", "te", "ent_t", "R"]], L], axis=1)
def one(d, k):
    end, keep = {}, []
    for i, p, e, x in zip(d.index, d.pair, d.ent_t, d[k]):
        if e >= end.get(p, 0): keep.append(i); end[p] = x[1] + MIN
    return d.loc[keep]
def path(d, k, f, d0, d1):
    r = pd.Series(d[k].str[0].values * f / 100, index=(d[k].str[1] // DAY).values).groupby(level=0).sum().reindex(range(d0, d1 + 1), fill_value=0.); e = np.r_[1, np.cumprod(1 + r.values)]; return (e[-1] ** (1 / len(r)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100, r
def streak(x):
    m = c = 0
    for v in x: c = c + 1 if v <= 0 else 0; m = max(m, c)
    return m
for nm, cn, m in (("DEV", "2025-26 P1", (D.nm == "DEV") & (D.R >= 1)), ("DEV", "2025-26 P2", D.nm == "DEV"), ("OOS", "2021-24 P1", (D.nm == "OOS") & (D.R >= 1)), ("OOS", "2021-24 P2", D.nm == "OOS")):
    d = D[m]; d0, d1 = int(d.te.min() // DAY), int((d.te.max() + 6 * DAY) // DAY); print("\n==", cn); rs = {}
    for k in KEYS:
        o = one(d, k); x = o[k].str[0].values.astype(float); s = np.sort(x)[::-1]; g = [path(o, k, f, d0, d1) for f in (.24, .36, .60)]; rs[k] = g[0][3]
        print(f"{'today' if k == 'b' else '+' + k.replace('/', ' → '):10s} {len(x):3d} · {(x > 0).mean():.0%} · {x.mean():+.2f} w/o1 {s[1:].mean():+.2f} w/o3 {s[3:].mean():+.2f} · streak {streak(x)} | " + " | ".join(f"{z}: DCR {q[0]:+.3f} DD {q[1]:.0f} day {q[2]:.1f}" for z, q in zip((.2, .3, .5), g)) + f" | yrs {pd.Series(x).groupby(pd.to_datetime(o.te.values, unit='ms').year).mean().round(1).to_dict()}")
    a, b = rs["b"].values, rs["15/5"].values; n = len(a); q = []
    for _ in range(2000):
        i = (rng.integers(0, n, n // 10 + 1)[:, None] + np.arange(10)).ravel()[:n] % n; f = lambda v: (np.cumprod(1 + v[i])); ea, eb = f(a), f(b); dd = lambda e: (e / np.maximum.accumulate(np.r_[1, e])[1:] - 1).min(); q.append(((eb[-1] ** (1 / n) - ea[-1] ** (1 / n)) * 100, (dd(eb) - dd(ea)) * 100))
    q = np.array(q); print("  10-day-block bootstrap +15→+5 vs today (0.2): ΔDCR P(>0) %.2f  [%.3f … %.3f] · ΔDD (points, + = shallower) P(>0) %.2f mean %+.1f" % ((q[:, 0] > 0).mean(), *np.percentile(q[:, 0], [5, 95]), (q[:, 1] > 0).mean(), q[:, 1].mean()))
    u = d["15/5"].str[0].values - d["b"].str[0].values; print("  fills changed", int((np.abs(u) > .01).sum()), "of", len(u), "| helped", int((u > .01).sum()), "Σ %+.0f" % u[u > .01].sum(), "| hurt", int((u < -.01).sum()), "Σ %+.0f" % u[u < -.01].sum(), "| biggest giants cut:", sorted(zip(u.round(0), d.pair))[:4])
