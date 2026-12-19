#!/usr/bin/env python3
"""EXH TP min(20×ATR, 6) vs today's min(20×ATR, 7) — current batch (today's filters, real 1m path, scout walk_x) and backtest (today's stack,
1m, THEORY6 walk_exh). Prior: DL 603 grid (TP 6 −0.15 vs TP 10), DL 609 (TP 7). Research only.
Usage: venv/bin/python -I scripts/EXH_TP6_2026-12-19.py <orders export>"""
import importlib
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "EXH_TP6_2026-12-19.md")
DATA = os.path.join(R, "reports", "EXH_TP6_2026-12-19_data")
os.makedirs(DATA, exist_ok=True)
DAY, H1, MIN = 86_400_000, 3_600_000, 60_000
rng = np.random.default_rng(6)
L = []
say = lambda s="": (print(s), L.append(s))


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def risk(net, xms, d0, d1, X):
    days = np.arange(d0, d1 + 1)
    r = pd.Series(np.asarray(net, float)).groupby(np.asarray(xms, "int64") // DAY).sum().reindex(days, fill_value=0.0).values * X / 100
    eq = np.cumprod(np.maximum(1 + r, 1e-9))
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, r.min() * 100


def interval(d, day, lvl=0.90):
    s = pd.DataFrame(dict(d=d, k=day)).groupby("k").d.agg(["sum", "size"])
    S, N = s["sum"].values, s["size"].values
    m = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(3000))]
    return np.percentile(m, [(1 - lvl) / 2 * 100, (1 + lvl) / 2 * 100])


def batch(exp):
    DD = _mod("DD", "DIST_EXIT_DEEPDIVE_2026-12-19.py")
    SH, LSm = DD.SH, importlib.import_module("scout_long_stop4")
    from services.exhaustion import entry_leg_slip
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o"])
    P["k"] = P.pair + P.o.dt.strftime("%m-%d %H:%M") + P.s
    blocked = set(P.k[P.blk.fillna("") != ""])
    o = pd.read_csv(exp, low_memory=False)
    o = o[(o.entry_strategy == "EXHAUSTION_SHORT") & (o.status == "CLOSED")].copy()
    o["o"] = pd.to_datetime(o.opened_at)
    o = o[~(o.pair + o.o.dt.strftime("%m-%d %H:%M") + o.entry_strategy).isin(blocked)]
    now, bud, rows = int(pd.Timestamp.now(tz="UTC").value // 10**6), LSm.Budget(), []
    for r in o.sort_values("o").itertuples():
        E, tp0, sl = SH._f(r.entry_price), SH._f(r.entry_exh_tp_pct), SH._f(r.entry_exh_sl_pct)
        slip = SH._f(getattr(r, "entry_exh_model_slip_pct", None)) or 0.0
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), SH._f(getattr(r, "entry_depth_walk_pct", None)))
        te = int(r.o.value // 1_000_000)
        bars = SH.fetch_bars(r.pair, te, now, bud)
        if not bars or not (tp0 and sl):
            continue
        k0, v0, x0 = SH.walk_x(bars, E, te, min(tp0, 7.0), sl, slip, es)
        k6, v6, x6 = SH.walk_x(bars, E, te, min(tp0, 6.0), sl, slip, es)
        rows.append(dict(pair=r.pair, te=te, booked=r.pnl_percentage, base=v0, k=k0, x_base=x0, tp6=v6, k6=k6, x6=x6, tp0=tp0))
    return pd.DataFrame(rows)


def bt():
    f = os.path.join(DATA, "bt.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    TD = _mod("TD", "SHORT_TP_DECAY_2026-12-19.py")
    SB = _mod("SB", "SHORT_AFTER_BTC_DROP_2026-12-17.py")
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    keys = SB.exh_bt()[["pair", "entry_ms"]]
    G = pd.read_csv(os.path.join(R, "reports", "EXH_E2_GRID_2026-12-12_bt.csv"))
    Kp = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl"))
    Kp = Kp[~(Kp.btc_fund < 0)].drop_duplicates(["pair", "entry_ms"])
    G = G.merge(Kp[["pair", "entry_ms", "sl", "atrp"]], on=["pair", "entry_ms"], how="left")
    G = G.merge(keys, on=["pair", "entry_ms"], how="inner").drop_duplicates(["pair", "entry_ms"])
    rows = []
    for r in G.itertuples():
        T = int(r.entry_ms)
        a = C.k1m(r.pair, T, T + DAY)
        if a is None or not len(a["t"]) or int(a["t"][0]) != T or len(a["t"]) < 600:
            continue
        t, o, h, l, c = a["t"], a["o"], a["h"], a["l"], a["c"]
        E, sl = float(o[0]), float(r.sl)
        k0, n0, x0 = TD.walk_exh(t + MIN, o, l, h, c, E, sl, min(20 * float(r.atrp), 7.0), T)
        k6, n6, x6 = TD.walk_exh(t + MIN, o, l, h, c, E, sl, min(20 * float(r.atrp), 6.0), T)
        rows.append(dict(pair=r.pair, te=T, base=n0, k=k0, x_base=x0, ref=r.w7, tp6=n6, k6=k6, x6=x6))
    B = pd.DataFrame(rows)
    B.to_pickle(f)
    return B


def table(G, lab, backtest, d0, d1):
    hy = pd.to_datetime(G.te, unit="ms")
    hy = (hy.dt.year.astype(str) + "-H" + np.where(hy.dt.month <= 6, "1", "2")).values
    d = (G.tp6 - G.base).values
    lo, hi = interval(d, (G.te // DAY).values, 0.95 if backtest else 0.90)
    say(f"### {lab} — {len(G)} fills · changed {int((np.abs(d) > 1e-9).sum())} (saved {int((d > 1e-9).sum())} Σ {d[d > 0].sum():+.1f} · "
        f"cut {int((d < -1e-9).sum())} Σ {d[d < 0].sum():+.1f}) · Δ / fill {d.mean():+.3f} ({'95' if backtest else '90'} % {lo:+.2f} … {hi:+.2f})"
        + (f" · half-years Δ > 0: {(pd.Series(d).groupby(hy).mean() > 0).sum()} / {len(set(hy))}" if backtest else "") + "\n")
    say("| exit | WR | avg % | Σ % | %/day @ today 0.61 | max DD | worst day | %/day @ HT 1.46 | max DD | worst day |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for nm, v, x in (("today TP min(20×ATR, 7)", G.base, G.x_base), ("TP min(20×ATR, 6)", G.tp6, G.x6)):
        a = risk(v, pd.to_numeric(x).fillna(G.te), d0, d1, 0.609375)
        b = risk(v, pd.to_numeric(x).fillna(G.te), d0, d1, 1.4625)
        say(f"| {nm} | {(v > 0).mean() * 100:.0f} % | {v.mean():+.2f} | {v.sum():+.1f} | {a[0]:+.3f} | {a[1]:.1f} % | {a[2]:.1f} % | {b[0]:+.3f} | {b[1]:.1f} % | {b[2]:.1f} % |")
    if backtest:
        say("\nPer half-year avg % / fill (today → TP 6): " + " · ".join(f"{k} {g.base.mean():+.2f} → {g.tp6.mean():+.2f}" for k, g in G.groupby(hy)))
    say("")


def main(exp):
    say("# EXH TP 6 vs today's TP 7 (2026-12-19)\n")
    say("Code: `scripts/EXH_TP6_2026-12-19.py`. TP = min(20 × ATR, cap), stop min(1.5 × ATR, 6 %), 24 h unchanged; net % per fill, no funding in the "
        "walks. Prior: DL 603 grid (TP 6 −0.15 / fill vs TP 10, CI −0.27 … −0.04) · DL 609 (cap 10 → 7, a tie). New: TP 6 vs TP 7 on today's stack + the current batch.\n")
    B = batch(exp)
    B.to_pickle(os.path.join(DATA, "batch.pkl"))
    say(f"Batch parity: today's walk vs booked median |gap| {(B.base - B.booked).abs().median():.2f} (booked carries funding) · fills whose own TP is ≤ 6 (no change possible): {int((B.tp0 <= 6).sum())}\n")
    table(B.dropna(subset=["base", "tp6"]), "Current batch on today's filters", False,
          int(pd.Timestamp("2026-11-18").value // 10**6 // DAY), int(pd.Timestamp("2026-12-19").value // 10**6 // DAY))
    G = bt()
    say(f"Backtest parity: today's walk vs w7 max |gap| {(G.base - G.ref).abs().max():.3f}\n")
    table(G, "Backtest (today's stack, 1m)", True, int(G.te.min() // DAY), int(max(G.x_base.max(), G.x6.max()) // DAY))
    open(OUT, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-19_12-32-13.csv"))
