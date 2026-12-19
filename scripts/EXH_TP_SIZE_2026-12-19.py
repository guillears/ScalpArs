#!/usr/bin/env python3
"""EXH TP cap 7 (today) vs 6 / 5 / 4 at bigger sizes — batch (today's filters, real 1m, scout walk_x) and backtest (today's stack, 1m,
THEORY6 walk_exh). Each exit read at today's size (X 0.61), HT size (X 1.46) and the largest size whose worst day stays ≥ −20 %.
Prior: DL 603 (grid), 609 (cap 7), 728 / 732 / 752 (TP 4 / 5 at today's size: worse). Research only."""
import importlib
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "EXH_TP_SIZE_2026-12-19.md")
DATA = os.path.join(R, "reports", "EXH_TP6_2026-12-19_data")
CAPS = (7.0, 6.0, 5.0, 4.0)
DAY, MIN = 86_400_000, 60_000
L = []
say = lambda s="": (print(s), L.append(s))


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


E6 = _mod("E6", "EXH_TP6_2026-12-19.py")


def bt():
    f = os.path.join(DATA, "bt_caps.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    TD = _mod("TD", "SHORT_TP_DECAY_2026-12-19.py")
    SB = _mod("SB", "SHORT_AFTER_BTC_DROP_2026-12-17.py")
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    keys = SB.exh_bt()[["pair", "entry_ms"]]
    G = pd.read_csv(os.path.join(R, "reports", "EXH_E2_GRID_2026-12-12_bt.csv"))
    Kp = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl"))
    Kp = Kp[~(Kp.btc_fund < 0)].drop_duplicates(["pair", "entry_ms"])
    G = G.merge(Kp[["pair", "entry_ms", "sl", "atrp"]], on=["pair", "entry_ms"], how="left").merge(keys, on=["pair", "entry_ms"], how="inner").drop_duplicates(["pair", "entry_ms"])
    rows = []
    for r in G.itertuples():
        T = int(r.entry_ms)
        a = C.k1m(r.pair, T, T + DAY)
        if a is None or not len(a["t"]) or int(a["t"][0]) != T or len(a["t"]) < 600:
            continue
        t, o, h, l, c = a["t"], a["o"], a["h"], a["l"], a["c"]
        rec = dict(pair=r.pair, te=T, ref=r.w7)
        for cap in CAPS:
            k, n, x = TD.walk_exh(t + MIN, o, l, h, c, float(o[0]), float(r.sl), min(20 * float(r.atrp), cap), T)
            rec[f"c{cap:g}"], rec[f"c{cap:g}|x"] = n, x
        rows.append(rec)
    B = pd.DataFrame(rows)
    B.to_pickle(f)
    return B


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
    for r in o.itertuples():
        E, tp0, sl = SH._f(r.entry_price), SH._f(r.entry_exh_tp_pct), SH._f(r.entry_exh_sl_pct)
        slip = SH._f(getattr(r, "entry_exh_model_slip_pct", None)) or 0.0
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), SH._f(getattr(r, "entry_depth_walk_pct", None)))
        te = int(r.o.value // 1_000_000)
        bars = SH.fetch_bars(r.pair, te, now, bud)
        if not bars or not (tp0 and sl):
            continue
        rec = dict(pair=r.pair, te=te)
        for cap in CAPS:
            k, v, x = SH.walk_x(bars, E, te, min(tp0, cap), sl, slip, es)
            rec[f"c{cap:g}"], rec[f"c{cap:g}|x"] = v, x
        rows.append(rec)
    return pd.DataFrame(rows).dropna()


def xmax(net, x, d0, d1):
    best = None
    for X in np.arange(0.1, 3.01, 0.05):
        if E6.risk(net, x, d0, d1, X)[2] < -20:
            break
        best = X
    return best


def table(G, lab, d0, d1, backtest):
    say(f"### {lab} — {len(G)} fills\n")
    say("| exit | WR | avg % | %/day @ today 0.61 | max DD | worst day | %/day @ HT 1.46 | max DD | worst day | largest size with worst day ≥ −20 % | %/day there | max DD there |")
    say("|---" * 12 + "|")
    hy = pd.to_datetime(G.te, unit="ms")
    hy = (hy.dt.year.astype(str) + "-H" + np.where(hy.dt.month <= 6, "1", "2")).values
    for cap in CAPS:
        v, x = G[f"c{cap:g}"].values, pd.to_numeric(G[f"c{cap:g}|x"]).fillna(G.te).values
        a, b = E6.risk(v, x, d0, d1, 0.609375), E6.risk(v, x, d0, d1, 1.4625)
        xm = xmax(v, x, d0, d1)
        c = E6.risk(v, x, d0, d1, xm) if xm else (np.nan, np.nan, np.nan)
        nm = "**today TP 7**" if cap == 7 else f"TP {cap:g}"
        say(f"| {nm} | {(v > 0).mean() * 100:.0f} % | {v.mean():+.2f} | {a[0]:+.3f} | {a[1]:.1f} % | {a[2]:.1f} % | {b[0]:+.3f} | {b[1]:.1f} % | {b[2]:.1f} % | "
            f"{xm:.2f}{' (cap 3.0)' if xm and xm >= 2.99 else ''} | {c[0]:+.3f} | {c[1]:.1f} % |")
    if backtest:
        say("\nPer half-year avg % / fill: " + " · ".join(f"{k}: " + " / ".join(f"{g[f'c{cap:g}'].mean():+.2f}" for cap in CAPS) for k, g in G.groupby(hy))
            + "  (TP 7 / 6 / 5 / 4)")
    say("")


def main(exp):
    say("# EXH lower TP + bigger size (2026-12-19)\n")
    say("Code: `scripts/EXH_TP_SIZE_2026-12-19.py`. TP = min(20 × ATR, cap); stop min(1.5 × ATR, 6 %); 24 h. Net % per fill, no funding in the walks. "
        "Prior: DL 603 / 609 / 728 / 732 / 752 (lower TP at today's size: worse). New: the same exits at HT size and at the largest size that keeps the worst day ≥ −20 %.\n")
    B = batch(exp)
    table(B, "Current batch on today's filters", int(pd.Timestamp("2026-11-18").value // 10**6 // DAY), int(pd.Timestamp("2026-12-19").value // 10**6 // DAY), False)
    G = bt()
    say(f"Backtest parity: TP 7 walk vs w7 max |gap| {(G.c7 - G.ref).abs().max():.3f}\n")
    table(G, "Backtest (today's stack, 1m)", int(G.te.min() // DAY), int(max(pd.to_numeric(G[f'c{c:g}|x']).max() for c in CAPS) // DAY), True)
    open(OUT, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-19_12-32-13.csv"))
