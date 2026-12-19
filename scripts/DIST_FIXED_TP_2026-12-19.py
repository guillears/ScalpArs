#!/usr/bin/env python3
"""DIST fixed TP +1 / +2 / +3 / +4 % and DIST at HT size (pre-registered: reports/DIST_FIXED_TP_2026-12-19_PREREG.md). Research only.
Backtest: DL 752 V0 fills re-walked on 1m with SHORT_TP_DECAY walk_dist / cost_dist (tp = X, own stop, 24 h). Batch: today's-filters
DIST fills, scout walk_x conventions (DIST_EXIT_DEEPDIVE walk_g). Usage: venv/bin/python -I scripts/DIST_FIXED_TP_2026-12-19.py <export>"""
import importlib
import importlib.util
import math
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "DIST_FIXED_TP_2026-12-19.md")
DATA = os.path.join(R, "reports", "DIST_FIXED_TP_2026-12-19_data")
os.makedirs(DATA, exist_ok=True)
TPS = (1.0, 2.0, 3.0, 4.0)
SIZES = {"today 0.5 × 5×": 0.609375, "HT 0.75 × 8×": 1.4625}
DAY, H1 = 86_400_000, 3_600_000
rng = np.random.default_rng(4)
L = []
say = lambda s="": (print(s), L.append(s))


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def bt():
    f = os.path.join(DATA, "bt.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    DS, NS = importlib.import_module("dist_exit_sim"), importlib.import_module("nospot_exit_sim")
    TD = _mod("TD", "SHORT_TP_DECAY_2026-12-19.py")
    M = pd.read_csv(os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data", "bt_fills.csv.gz"))
    rows = []
    for pair, sub in M.groupby("pair"):
        days = sorted({int(T) // DAY + k for T in sub.entry_ms.values for k in range(-1, 3)})
        one, _ = DS.load1m(pair, days)
        if one is None:
            continue
        t, o, h, l, c = one
        tick = NS.tick_of(*one[1:5])
        for r in sub.itertuples():
            T = int(r.entry_ms)
            a = int(np.searchsorted(t, T))
            if a >= len(t) or t[a] != T:
                continue
            b = int(np.searchsorted(t, T + 25 * H1))
            E = float(o[a])
            rec = dict(pair=pair, te=T)
            for nm, tp in [("base", r.tp0)] + [(f"TP{x:g}", min(x, r.tp0)) for x in TPS]:
                k, g, x = TD.walk_dist(t[a:b], o[a:b], h[a:b], l[a:b], c[a:b], E, T, tp, r.sl0, tick)
                rec[nm], rec[nm + "|k"], rec[nm + "|x"] = TD.cost_dist(k, g), k, x
            rows.append(rec)
    B = pd.DataFrame(rows)
    B.to_pickle(f)
    return B


def batch(exp):
    DD = _mod("DD", "DIST_EXIT_DEEPDIVE_2026-12-19.py")
    SH, LSm = DD.SH, importlib.import_module("scout_long_stop4")
    from services.distribution import row_levels
    from services.exhaustion import entry_leg_slip
    o = DD.cohort(exp)
    o = o[o.kept]
    now, bud, rows = int(pd.Timestamp.now(tz="UTC").value // 10**6), LSm.Budget(), []
    for r in o.itertuples():
        E = SH._f(r.entry_price)
        slip = SH._f(getattr(r, "entry_dist_model_slip_pct", None)) or 0.0
        tp0, sl = row_levels(r, SH._TH_NS)
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), SH._f(getattr(r, "entry_depth_walk_pct", None)))
        te = int(r.o.value // 1_000_000)
        bars = SH.fetch_bars(r.pair, te, now, bud)
        if not bars:
            continue
        rec = dict(pair=r.pair, te=te, booked=r.pnl_percentage)
        for nm, tp in [("base", tp0)] + [(f"TP{x:g}", min(x, tp0)) for x in TPS]:
            k, v, x = SH.walk_x(bars, E, te, tp, sl, slip, es)
            rec[nm], rec[nm + "|k"], rec[nm + "|x"] = v, k, x
        rows.append(rec)
    return pd.DataFrame(rows)


def risk(net, xms, d0, d1, X):
    days = np.arange(d0, d1 + 1)
    r = pd.Series(np.asarray(net, float)).groupby(np.asarray(xms, "int64") // DAY).sum().reindex(days, fill_value=0.0).values * X / 100
    eq = np.cumprod(np.maximum(1 + r, 1e-9))
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, r.min() * 100


def wilson_lo(k, n, z=1.645):
    if n == 0:
        return np.nan
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def kelly(w, aw, al):
    """Kelly fraction of the account per 1 % move = (p·W − q·L) / (W·L) on the fill's % returns (×100 → X units)."""
    return (w * aw - (1 - w) * al) / (aw * al) * 100


def interval(d, day, lvl):
    s = pd.DataFrame(dict(d=d, k=day)).groupby("k").d.agg(["sum", "size"])
    S, N = s["sum"].values, s["size"].values
    m = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(3000))]
    a = (1 - lvl) / 2 * 100
    return np.percentile(m, [a, 100 - a])


def table(G, backtest):
    G = G.dropna(subset=["base"] + [f"TP{x:g}" for x in TPS]).reset_index(drop=True)
    d0 = int(G.te.min() // DAY)
    d1 = int(max(pd.to_numeric(G[c + "|x"]).max() for c in ["base"] + [f"TP{x:g}" for x in TPS]) // DAY)
    hy = pd.to_datetime(G.te, unit="ms")
    hy = (hy.dt.year.astype(str) + "-H" + np.where(hy.dt.month <= 6, "1", "2")).values
    say(f"{len(G)} fills · {(G.te // DAY).nunique()} entry days\n")
    say("| exit | WR | breakeven WR | Wilson 95 % floor | avg % | Σ % | Δ / fill vs today | interval | " + ("half-years Δ>0 | " if backtest else "")
        + "%/day · DD · worst day @ today 0.61 | %/day · DD · worst day @ HT 1.46 | Kelly X at floor |")
    say("|---" * (12 if backtest else 11) + "|")
    out = {}
    for c in ["base"] + [f"TP{x:g}" for x in TPS]:
        v = G[c].values
        w, aw, al = (v > 0).mean(), v[v > 0].mean(), -v[v <= 0].mean()
        be = al / (aw + al)
        fl = wilson_lo(int((v > 0).sum()), len(v))
        kf = kelly(fl, aw, al)
        rs = [risk(v, pd.to_numeric(G[c + "|x"]).fillna(G.te).values, d0, d1, X) for X in SIZES.values()]
        if c == "base":
            dtxt, ivt, hyt = "–", "–", "–"
        else:
            d = v - G.base.values
            lo, hi = interval(d, (G.te // DAY).values, 1 - 0.05 / 4 if backtest else 0.90)
            dtxt, ivt = f"{d.mean():+.2f}", f"{lo:+.2f} … {hi:+.2f}"
            hyt = f"{(pd.Series(d).groupby(hy).mean() > 0).sum()}/{len(set(hy))}"
        name = "today (TP 10 / ATR cap)" if c == "base" else f"fixed TP +{c[2:]} %"
        say(f"| {name} | {w * 100:.0f} % | {be * 100:.0f} % | {fl * 100:.0f} % | {v.mean():+.2f} | {v.sum():+.1f} | {dtxt} | {ivt} | "
            + (f"{hyt} | " if backtest else "") + " | ".join(f"{a:+.3f} · {b:.1f} % · {cw:.1f} %" for a, b, cw in rs) + f" | {kf:+.2f} |")
        out[c] = (w, v.mean(), kf, rs)
    say("")
    return out


def main(exp):
    say("# DIST fixed TP +1 / +2 / +3 / +4 % and DIST at HT size (2026-12-19)\n")
    say("Pre-registration: `reports/DIST_FIXED_TP_2026-12-19_PREREG.md` (unchanged). Code: `scripts/DIST_FIXED_TP_2026-12-19.py`. Net % per fill, "
        "own stop −6 % (or the fill's own), 24 h; no funding in the walks. %/day = daily compound; Kelly X = the size (account × per 1 % move, "
        "today 0.61, HT 1.46) that Kelly allows at the 95 % Wilson WR floor with the observed avg win / loss.\n")
    B = batch(exp)
    B.to_pickle(os.path.join(DATA, "batch.pkl"))
    say(f"## Current batch on today's filters (parity today's walk vs booked median |gap| {(B.base - B.booked).abs().median():.2f})\n")
    table(B, False)
    G = bt()
    say("## Backtest (today's stack, 1m)\n")
    res = table(G, True)
    say("## Verdict\n")
    for c, (w, m, kf, rs) in res.items():
        if c == "base":
            continue
        say(f"- TP +{c[2:]}: WR {w * 100:.0f} % · {m:+.2f} / fill vs today {res['base'][1]:+.2f} · Kelly X at floor {kf:+.2f} "
            f"({'≥' if kf >= 1.4625 else '<'} HT size 1.46) · worst day at HT size {rs[1][2]:.1f} %")
    open(OUT, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-19_12-32-13.csv"))
