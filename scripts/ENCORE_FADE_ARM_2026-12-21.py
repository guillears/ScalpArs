#!/usr/bin/env python3
"""ENCORE buyers-fade arm at +15 / +20 / +25 vs today's +30 (pre-registered: reports/ENCORE_FADE_ARM_2026-12-21_PREREG.md). Research only.
Re-uses the DL 776 walk (scripts/ENCORE_LOCK_FADE_2026-12-17.py, cells swapped to gates 15 / 20 / 25 / 30, no locks) + the DL 693 crash guard
(reports/ENCORE_CRASH_2026-12-09_blocked.csv) + today's size 0.75 × 5×. 1m klines from the ENCORE_CRASH cache (offline when cached).
Usage: venv/bin/python -I -B scripts/ENCORE_FADE_ARM_2026-12-21.py  → reports/ENCORE_FADE_ARM_2026-12-21_raw.md"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
LF = importlib.import_module("ENCORE_LOCK_FADE_2026-12-17")
LF.GATES, LF.LOCKS = (15, 20, 25, 30), []
CELLS = ["F15", "F20", "F25"]
XSIZE = 0.75 * 0.24375 * 5
LF.XSIZE = XSIZE
D = os.path.join(R, "reports", "ENCORE_FADE_ARM_2026-12-21_data")
OUT = os.path.join(R, "reports", "ENCORE_FADE_ARM_2026-12-21_raw.md")
DAY, MIN = LF.DAY, LF.MIN
rng = np.random.default_rng(1221)
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def build():
    """LF.build with the swapped cells + the entry ATR(1h) % (cached in D/walk.pkl)."""
    f = os.path.join(D, "walk.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    os.makedirs(D, exist_ok=True)
    C, W, S130 = LF.C, LF.W, LF.S130
    ref = pd.read_pickle(os.path.join(W, "enc_walk.pkl"))[["nm", "pair", "te", "taker24h", "vol24_7d", "FADE", "A5"]]
    rows = []
    for nm in ("DEV", "OOS"):
        U = pd.read_pickle(os.path.join(W, f"enc_{nm}_B.pkl")); U = U[(U.trg == "UP10") & (U.usd24 >= LF.CUT)]
        for r in U.to_dict("records"):
            p, te = r["pair"], int(r["te"]); a = C.k1m(p, te - 2 * DAY, te + 10 * DAY)
            a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN))
            G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"], qv=a["qv"], tb=a["tbq"]); q = int(np.searchsorted(G["t"], r["ent_t"]))
            ft, fr = C.funding(p)
            if q < 1500:
                continue
            x = LF.walk(G, q, ft, fr)
            atr = S130.atr1h(dict(t=G["t"], h=G["h"], l=G["l"], c=G["c"]))[q]
            d = dict(nm=nm, pair=p, te=te, ent_t=int(r["ent_t"]), R=r["R"], peak=x.pop("peak"), atrpct=float(atr / (G["o"][q] * 1.001) * 100))
            for k, (nt, b) in x.items():
                d[k], d[k + "_h"] = nt, (b - q) / 60
            rows.append(d)
        print(nm, "walked", sum(1 for z in rows if z["nm"] == nm), flush=True)
    F = pd.DataFrame(rows).merge(ref, on=["nm", "pair", "te"], how="left")
    F.to_pickle(f)
    return F


def path(d, c):
    if not len(d):
        return np.nan, np.nan, np.nan
    day = ((d.ent_t + d[c + "_h"] * 3.6e6) // DAY).astype(int)
    r = (d[c] * XSIZE / 100).groupby(day).sum()
    r = r.reindex(np.arange(day.min(), day.max() + 1), fill_value=0.0).clip(lower=-0.99)
    eq = np.r_[1.0, np.cumprod(1 + r.values)]
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, r.min() * 100


def stats(x, c):
    d, dd, wd = path(x, c)
    s = x[c].sort_values()
    return f"{len(x)} | {(x[c] > 0).mean():.0%} | {x[c].mean():+.2f} | {s.iloc[:-3].mean():+.2f} | {d:+.3f} | {dd:.1f} | {wd:.1f}"


def main():
    F = build()
    par = (F.F30 - F.FADE).abs()
    say(f"rows walked {len(F)} · parity today's exit (cvd_div@30 on 5 × ATR) vs enc_walk FADE: max |Δ| {par.max():.4f} (gate < 0.01)")
    if not par.max() < 0.01:
        say("PARITY FAILED — stop")
        return
    F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613)
    F = F[(F.R >= 1) & ~F.zone].reset_index(drop=True)
    F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
    F["yr"] = pd.to_datetime(F.ent_t, unit="ms").dt.year
    B = pd.read_csv(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_blocked.csv"))
    key = set(zip(B.pair, B.entry))
    F["crash"] = [(p, s) in key for p, s in zip(F.pair, pd.to_datetime(F.ent_t, unit="ms").dt.strftime("%Y-%m-%d %H:%M"))]
    n0 = len(F)
    F = F[~F.crash].reset_index(drop=True)
    say(f"live-rule rows {n0} → crash guard removes {n0 - len(F)} (blocked list {len(key)} unique entries) → {len(F)}")
    T = pd.concat([LF.one(F[F.era == e], "F30") for e in ("2025-26", "2021-24")])
    say(f"today's one-per-coin set: 2025-26 {int((T.era == '2025-26').sum())} · 2021-24 {int((T.era == '2021-24').sum())}")

    say("\n## Each cell on its OWN one-per-coin set (0.75 × 5× one size)")
    say("| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |")
    say("|---|---|---|---|---|---|---|---|---|")
    for c in ["F30"] + CELLS:
        for e in ("2025-26", "2021-24"):
            say(f"| {c}{' (today)' if c == 'F30' else ''} | {e} | " + stats(LF.one(F[F.era == e], c), c) + " |")

    say("\n## Paired Δ vs today on today's trades (winsorised ± 100) — the frozen rule")
    say("| cell | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (25-26 / 21-24) | p raw | p studentised | changed trades (25-26 / 21-24) | Σ saved / Σ cut | giants cut (25-26 / 21-24) | verdict |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    O = T[T.era == "2021-24"].copy()
    days = (O.ent_t // DAY).values; ud = np.unique(days)
    Dl = {c: (O[c] - O.F30).clip(-100, 100).values for c in CELLS}
    obs = {c: Dl[c].mean() for c in CELLS}
    sd = {c: Dl[c].std(ddof=1) / np.sqrt(len(Dl[c])) or 1e-9 for c in CELLS}
    nr, ns = [], []
    for _ in range(4000):
        idx = np.concatenate([np.nonzero(days == u)[0] for u in rng.choice(ud, len(ud))])
        nr.append(max(Dl[c][idx].mean() - obs[c] for c in CELLS))
        ns.append(max((Dl[c][idx].mean() - obs[c]) / (Dl[c][idx].std(ddof=1) / np.sqrt(len(idx)) or 1e-9) for c in CELLS))
    nr, ns = np.array(nr), np.array(ns)
    dv = T[T.era == "2025-26"]
    verdict = {}
    for c in CELLS:
        dd_ = (dv[c] - dv.F30).clip(-100, 100)
        y25, y26 = dd_[dv.yr == 2025].mean(), dd_[dv.yr == 2026].mean()
        oo = pd.Series(Dl[c])
        wob = (dd_.sort_values().iloc[:-3].mean(), oo.sort_values().iloc[:-3].mean())
        pr, ps = float((nr >= obs[c]).mean()), float((ns >= obs[c] / sd[c]).mean())
        allD = pd.concat([dd_, oo])
        ch = (int((dd_.abs() > 1e-9).sum()), int((oo.abs() > 1e-9).sum()))
        gc = (int(((dv.F30 >= 100) & (dv[c] < 30)).sum()), int(((O.F30 >= 100) & (O[c] < 30)).sum()))
        ok = y25 > 0 and y26 > 0 and obs[c] > 0 and wob[0] > 0 and wob[1] > 0 and ps <= 0.10
        verdict[c] = "CANDIDATE" if ok else "NO CHANGE"
        say(f"| {c} | {y25:+.2f} | {y26:+.2f} | {obs[c]:+.2f} | {wob[0]:+.2f} / {wob[1]:+.2f} | {pr:.3f} | {ps:.3f} | {ch[0]} / {ch[1]} | "
            f"{allD[allD > 0].sum():+.1f} / {allD[allD < 0].sum():+.1f} | {gc[0]} / {gc[1]} | {verdict[c]} |")

    say("\n## Paired Δ by ATR(1h) % at entry (terciles of today's set, both eras; information)")
    T["atr_t"] = pd.qcut(T.atrpct, 3, labels=["low", "mid", "high"])
    edges = T.groupby("atr_t", observed=True).atrpct.agg(["min", "max"])
    say("| ATR tercile | range % | N | " + " | ".join(f"{c} Δ avg (Σ)" for c in CELLS) + " |")
    say("|---|---|---|" + "---|" * len(CELLS))
    for t, g in T.groupby("atr_t", observed=True):
        say(f"| {t} | {edges.loc[t, 'min']:.1f}–{edges.loc[t, 'max']:.1f} | {len(g)} | "
            + " | ".join(f"{(g[c] - g.F30).clip(-100, 100).mean():+.2f} ({(g[c] - g.F30).clip(-100, 100).sum():+.1f})" for c in CELLS) + " |")

    say("\n## Today's trades by the best gain within 120 h (where the arms can differ; information)")
    say("| best reached | N | today avg | " + " | ".join(f"{c} avg" for c in CELLS) + " |")
    say("|---|---|---|" + "---|" * len(CELLS))
    for lo, hi in ((15, 20), (20, 25), (25, 30), (30, 60), (60, 1e9)):
        g = T[(T.peak >= lo) & (T.peak < hi)]
        if len(g):
            say(f"| +{lo} … {'+' + str(hi) if hi < 1e9 else 'more'} | {len(g)} | {g.F30.mean():+.2f} | " + " | ".join(f"{g[c].mean():+.2f}" for c in CELLS) + " |")
    say("\nverdict (frozen rule): " + " · ".join(f"{c} {v}" for c, v in verdict.items()))
    T.to_csv(os.path.join(D, "today_set.csv"), index=False)
    with open(OUT, "w") as f:
        f.write("# ENCORE buyers-fade arm +15 / +20 / +25 vs +30 — raw output (PREREG: ENCORE_FADE_ARM_2026-12-21_PREREG.md)\n\n" + "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
