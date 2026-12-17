#!/usr/bin/env python3
"""ENCORE — earlier profit lock (best ≥ +3 / 5 / 7 → net floor −3 / 0) and the buyers-fade arm at +10 / 15 / 20 vs +30.
Pre-registered: reports/ENCORE_LOCK_FADE_2026-12-17_PREREG.md. Re-walks the DL 689 / ENCORE_CRASH ≥ $130M UP10 re-buys on their 1m paths with the
ENCORE_EXIT_2026-12-01 run() logic (copied below, cells added); parity: today's exit (cvd_div@30 on 5 × ATR) vs enc_walk.pkl FADE. Research only.
Usage: venv/bin/python -I -B scripts/ENCORE_LOCK_FADE_2026-12-17.py"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data")
sys.path[:0] = [os.path.join(R, "scripts"), R]
sys.argv = [sys.argv[0], "DEV,OOS"]
BLD = importlib.import_module("ENCORE_CRASH_2026-12-09_build")
C = BLD.C
S130 = importlib.import_module("scout_ht_encore130_677")
MIN, HR, DAY, CUT, FEE = 60_000, 3_600_000, 86_400_000, 130e6, .05
GATES = (10, 15, 20, 30)
LOCKS = [(x, f) for x in (3, 5, 7) for f in (-3, 0)]
CELLS = [f"F{g}" for g in GATES if g != 30] + [f"L{x}/{f}" for x, f in LOCKS]
XSIZE = 0.5 * 0.24375 * 5
OUT = os.path.join(R, "reports", "ENCORE_LOCK_FADE_2026-12-17.md")
rng = np.random.default_rng(1217)
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def walk(G, q, ft, fr):
    """= ENCORE_EXIT_2026-12-01 run() for A5 + cvd_div, with the new cells. → {cell: (net, exit bar)}."""
    t, o, h, l, c, v, tb = (G[k] for k in ("t", "o", "h", "l", "c", "qv", "tb"))
    n = min(len(t), q + 7200); E = o[q] * 1.001; hs = E * (100 - 10 + FEE) / (100 - FEE); atr = S130.atr1h(dict(t=t, h=h, l=l, c=c))
    pk = np.maximum.accumulate(np.r_[E, h[q:n]])[:-1]; best = np.maximum.accumulate(np.r_[E, h[q:n]])[1:]; gain = (best / E - 1) * 100
    A = pk - 5 * atr[q:n]; lo, op = l[q:n], o[q:n]; N = n - q; st = np.fmax(A, hs); cv, cb = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(tb)]

    def book(i, px):
        px *= .999
        m = (ft > t[q]) & (ft <= t[q + i] + MIN - 1)
        f = -sum(r * o[min(np.searchsorted(t, x), n - 1)] / E * 100 for x, r in zip(ft[m], fr[m]))
        return ((px / E - 1) * 100 - FEE - FEE * px / E + f, q + i)

    def ex(line, sig=None):
        z = np.nonzero(lo <= line)[0]; a = z[0] if len(z) else 10 ** 9; b = sig if sig is not None else 10 ** 9
        if a <= b and a < 10 ** 9:
            return book(a, min(line[a], op[a]))
        if b + 1 < N:
            return book(b + 1, op[b + 1])
        return book(N - 1, c[n - 1])

    e = np.nonzero((t[q:n] + MIN) % (15 * MIN) == 0)[0]; e = e[e >= 29]
    vs = lambda i, k: cv[i + 1] - cv[max(i + 1 - k, 0)]
    bs = lambda i, k: cb[i + 1] - cb[max(i + 1 - k, 0)]
    net = lambda i, k: 2 * bs(i, k) - vs(i, k)
    newhi = np.r_[True, best[1:] > best[:-1]]; last = np.maximum.accumulate(np.where(newhi, np.arange(N), 0))
    cvd = np.zeros(N, bool)
    for x in e:
        i = q + x
        cvd[x] = x - last[x] < 15 and c[i] > c[max(i - 720, 0)] and net(i, 240) < .5 * (net(i, 480) - net(i, 240)) and net(i, 480) - net(i, 240) > 0
    out = {}
    sig = {}
    for g in GATES:
        z = np.nonzero(cvd & (gain >= g))[0]
        sig[g] = int(z[0]) if len(z) else None
        out[f"F{g}"] = ex(st, sig[g])
    g0 = (pk / E - 1) * 100
    for x, f in LOCKS:
        fl = E * (100 + f + FEE) / (100 - FEE) / .999
        out[f"L{x}/{f}"] = ex(np.fmax(st, np.where(g0 >= x, fl, -np.inf)), sig[30])
    out["peak"] = gain[-1] if N else np.nan
    return out


def build():
    f = os.path.join(R, "reports", "ENCORE_LOCK_FADE_2026-12-17_data", "walk.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    ref = pd.read_pickle(os.path.join(W, "enc_walk.pkl"))[["nm", "pair", "te", "taker24h", "vol24_7d", "FADE", "A5"]]
    rows = []
    for nm in ("DEV", "OOS"):
        U = pd.read_pickle(os.path.join(W, f"enc_{nm}_B.pkl")); U = U[(U.trg == "UP10") & (U.usd24 >= CUT)]
        for r in U.to_dict("records"):
            p, te = r["pair"], int(r["te"]); a = C.k1m(p, te - 2 * DAY, te + 10 * DAY)
            a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN))
            G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"], qv=a["qv"], tb=a["tbq"]); q = int(np.searchsorted(G["t"], r["ent_t"]))
            ft, fr = C.funding(p)
            if q < 1500:
                continue
            x = walk(G, q, ft, fr)
            d = dict(nm=nm, pair=p, te=te, ent_t=int(r["ent_t"]), R=r["R"], peak=x.pop("peak"))
            for k, (nt, b) in x.items():
                d[k], d[k + "_h"] = nt, (b - q) / 60
            rows.append(d)
        print(nm, "walked", sum(1 for z in rows if z["nm"] == nm), flush=True)
    F = pd.DataFrame(rows).merge(ref, on=["nm", "pair", "te"], how="left")
    F.to_pickle(f)
    return F


def one(d, c):
    end, k = {}, []
    for i, r in d.sort_values("ent_t").iterrows():
        if r.ent_t >= end.get(r.pair, 0):
            k.append(i); end[r.pair] = r.ent_t + r[c + "_h"] * 3.6e6
    return d.loc[k]


def path(d, c):
    day = ((d.ent_t + d[c + "_h"] * 3.6e6) // DAY).astype(int)
    if not len(d):
        return np.nan, np.nan, np.nan, 0
    r = (d[c] * XSIZE / 100).groupby(day).sum(); days = np.arange(day.min(), day.max() + 1)
    r = r.reindex(days, fill_value=0.0).clip(lower=-0.99); eq = np.cumprod(1 + r.values)
    s = (d.sort_values("ent_t")[c] <= 0).astype(int).values; streak = mx = 0
    for z in s:
        streak = streak + 1 if z else 0; mx = max(mx, streak)
    return (eq[-1] ** (1 / len(days)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, r.min() * 100, mx


def main():
    F = build()
    par = (F.F30 - F.FADE).abs()
    say(f"rows walked {len(F)} · parity today's exit (cvd_div@30 on 5 × ATR) vs enc_walk FADE: max |Δ| {par.max():.4f} (gate < 0.01)")
    if not par.max() < 0.01:
        say("PARITY FAILED — stop"); return
    F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613)
    F = F[(F.R >= 1) & ~F.zone].reset_index(drop=True)
    F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
    F["yr"] = pd.to_datetime(F.ent_t, unit="ms").dt.year
    T = pd.concat([one(F[F.era == e], "F30") for e in ("2025-26", "2021-24")])   # today's one-position-per-coin set
    say(f"live-rule rows (R ≥ 1, CHURN skip): {len(F)} · today's one-per-coin set: 2025-26 {int((T.era == '2025-26').sum())} · 2021-24 {int((T.era == '2021-24').sum())}")
    say("\n## Today's exit (reference)")
    for e in ("2025-26", "2021-24"):
        x = T[T.era == e]
        d, dd, wd, sk = path(x, "F30")
        say(f"  {e}: N {len(x)} · WR {(x.F30 > 0).mean():.0%} · avg {x.F30.mean():+.2f} · w/o best 3 {x.F30.sort_values().iloc[:-3].mean():+.2f} · "
            f"%/day {d:+.3f} · max DD {dd:.1f} · worst day {wd:.1f} · losing streak {sk} · giants (≥ +100) {int((x.F30 >= 100).sum())}")
    say("\n## Cells — paired Δ vs today on today's trades (winsorised ± 100)")
    say("| cell | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (DEV / OOS) | OOS p (max-null) | WR today → cell (DEV) | giants cut (DEV / OOS) | verdict |")
    say("|---|---|---|---|---|---|---|---|---|")
    O = T[T.era == "2021-24"].copy()
    days = (O.ent_t // DAY).values; ud = np.unique(days)
    D = {c: (O[c] - O.F30).clip(-100, 100).values for c in CELLS}
    obs = {c: D[c].mean() for c in CELLS}
    nul = []
    for _ in range(4000):
        idx = np.concatenate([np.nonzero(days == u)[0] for u in rng.choice(ud, len(ud))])
        nul.append(max(D[c][idx].mean() - obs[c] for c in CELLS))
    nul = np.array(nul)
    for c in CELLS:
        dv = T[T.era == "2025-26"]
        dd_ = (dv[c] - dv.F30).clip(-100, 100)
        y25, y26 = dd_[dv.yr == 2025].mean(), dd_[dv.yr == 2026].mean()
        oo = pd.Series(D[c])
        wob = (dd_.sort_values().iloc[:-3].mean(), oo.sort_values().iloc[:-3].mean())
        p = float((nul >= obs[c]).mean())
        gc = (int(((dv.F30 >= 100) & (dv[c] < 30)).sum()), int(((O.F30 >= 100) & (O[c] < 30)).sum()))
        ok = y25 > 0 and y26 > 0 and obs[c] > 0 and wob[0] > 0 and wob[1] > 0 and p <= 0.10
        say(f"| {c} | {y25:+.2f} | {y26:+.2f} | {obs[c]:+.2f} | {wob[0]:+.2f} / {wob[1]:+.2f} | {p:.3f} | {(dv.F30 > 0).mean():.0%} → {(dv[c] > 0).mean():.0%} | "
            f"{gc[0]} / {gc[1]} | {'PASS' if ok else 'fail'} |")
    say("\n## Risk view (each cell's own one-position-per-coin set, 0.5 × 5×; information)")
    say("| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day | losing streak |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for c in ["F30"] + CELLS:
        for e in ("2025-26", "2021-24"):
            x = one(F[F.era == e], c)
            d, dd, wd, sk = path(x, c)
            say(f"| {c}{' (today)' if c == 'F30' else ''} | {e} | {len(x)} | {(x[c] > 0).mean():.0%} | {x[c].mean():+.2f} | {x[c].sort_values().iloc[:-3].mean():+.2f} | "
                f"{d:+.3f} | {dd:.1f} | {wd:.1f} | {sk} |")
    with open(OUT, "w") as f:
        f.write("# ENCORE — earlier profit lock + buyers-fade arm level (pre-registered: ENCORE_LOCK_FADE_2026-12-17_PREREG.md)\n\n```\n" + "\n".join(L) + "\n```\n")


if __name__ == "__main__":
    main()
