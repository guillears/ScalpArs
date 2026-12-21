#!/usr/bin/env python3
"""HT_ZONE2D_VARS (2026-12-20, research only) — follow-up of HT_ZONE2D (operator: "check other variables, starting with obvious RSI, ADX,
then all other, ema distance … focus on theory"): each variable in TERCILES (cuts from the whole backtest zone 0.7–1.4 %, 80 fills), per
year, the same cuts on the deeper-dip fills (> 1.4 %) — a true 2D only if the zone reacts differently from the rest — and the real fills.
Run: venv/bin/python -I scripts/HT_ZONE2D_VARS_2026-12-20.py   (no network)"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
import importlib  # noqa: E402
Z = importlib.import_module("HT_ZONE2D_2026-12-20")
ORDER = [("k_rsi", "5m RSI — overheated at entry = buying the top"), ("k_adx", "5m ADX — strong trend still running vs exhausted"),
         ("k_dist13", "price vs EMA13 % — stretched above the short average = no real pull-back"),
         ("k_gap13_50", "EMA13 − EMA50 gap % — how extended the trend is"),
         ("k_atr", "5m ATR % — a −4 stop inside normal noise on a wild coin"), ("k_bar_ret", "signal bar return % — the red candle's size"),
         ("k_prevol1h", "last-hour volume vs 24 h — demand present or exhaustion"), ("k_run24", "run size % — late after a huge run"),
         ("k_hi_age_h", "hours since the 6 h high — flag vs fresh top"), ("k_vwap24", "price vs 24 h VWAP % — far above the day's average cost"),
         ("k_ret1h", "coin 1 h return %"), ("k_ret4h", "coin 4 h return %"), ("k_ret24h", "coin 24 h return %"), ("k_qv24_log", "log 24 h $ volume"),
         ("k_qv24_vs7d", "24 h volume vs 7 d"), ("f_rate", "funding %"), ("w_prevol", "WILLY pre-volume 15 vs 60 min"), ("rs", "coin vs BTC strength"),
         ("own_corr", "coin corr to BTC"), ("b_ret1h", "BTC 1 h %"), ("b_ret4h", "BTC 4 h %"), ("b_ret24h", "BTC 24 h %"), ("b_off24h", "BTC off 24 h high %"),
         ("b_off30d", "BTC off 30 d high %"), ("b_atr", "BTC ATR %"), ("b_rsi1h", "BTC 1 h RSI"), ("bear", "breadth bear %"), ("acorr", "alt correlation")]


def t(x):
    return f"{len(x):3d}·{x.W.mean() if len(x) else 0:3.0%}·{x.net.mean() if len(x) else 0:+5.2f}"


def main():
    B, Rl = Z.load()
    zb = B[(B.w_dip > Z.ZLO) & (B.w_dip <= Z.ZHI)]
    rest = B[B.w_dip > Z.ZHI]
    zr = Rl[(Rl.w_dip > Z.ZLO) & (Rl.w_dip <= Z.ZHI)]
    print("Each row: tercile LOW · MID · HIGH (cuts = the zone's 33rd / 67th pct) → N·WR·avg net %. 'sep' = |HIGH − LOW| avg in each year,"
          " same sign both years; 'zone-only' = the deeper-dip fills do NOT show the same HIGH − LOW sign.\n")
    out = []
    for c, theory in ORDER:
        v = pd.to_numeric(zb[c], errors="coerce")
        if v.notna().mean() < 0.8:
            print(f"{c}: coverage {v.notna().mean():.0%} — not tested"); continue
        q1, q2 = np.nanpercentile(v, [33.3, 66.7])
        lab = lambda x: np.where(x[c] <= q1, "L", np.where(x[c] <= q2, "M", "H"))
        row = {}
        for nm, x in (("25", zb[zb.yr == 2025]), ("26", zb[zb.yr == 2026]), ("rest", rest), ("real", zr)):
            L = lab(x); row[nm] = {k: x[L == k] for k in "LMH"}
        d = {nm: (row[nm]["H"].net.mean() - row[nm]["L"].net.mean()) for nm in row}
        same = np.sign(d["25"]) == np.sign(d["26"])
        zone_only = same and np.sign(d["rest"]) != np.sign(d["25"])
        out.append((c, same, zone_only, min(abs(d["25"]), abs(d["26"])) if same else 0))
        print(f"■ {c} ({theory}) — cuts {q1:.3g} / {q2:.3g}")
        for nm, txt in (("25", "zone 2025"), ("26", "zone 2026"), ("rest", "dip > 1.4 (both yrs)"), ("real", "real zone (rebuilt dip)")):
            print(f"   {txt:24s} L {t(row[nm]['L'])}  M {t(row[nm]['M'])}  H {t(row[nm]['H'])}   H−L {d[nm]:+.2f}")
        print(f"   → both years same sign: {'YES' if same else 'no'}{' · zone-only (rest differs)' if zone_only else ''}\n")
    print("SUMMARY — variables with the same H−L sign in 2025 and 2026 (min |H−L| across the years):")
    for c, same, zo, m in sorted(out, key=lambda r: -r[3]):
        if same:
            print(f"  {c:12s} min |H−L| {m:.2f}{'  zone-only' if zo else '  (rest shows it too → not a zone 2D)'}")
    print(f"  ({sum(1 for r in out if r[1])} of {len(out)} same-sign; by chance ≈ half would be)")


if __name__ == "__main__":
    main()
