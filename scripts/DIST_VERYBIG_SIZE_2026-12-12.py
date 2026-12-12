#!/usr/bin/env python3
"""DIST very-big-red-candle SIZING study (operator 12-12: "show me the sizing study for very big red candles"). Research only, DECISION_LOG 748.
Bucket frozen in DL 639: VERY BIG = signal 15m candle ≤ −7.1 %. Question: should those signals trade at a LARGER size?
Judged by ① the locked Pattern-W multiplier gate (N ≥ 30 ∧ WR ≥ 70 % ∧ avg ≥ +0.10 ∧ total > 0) and ② size by edge (DL 547): the log-optimal
(Kelly) notional ÷ equity per bucket on its fills, at the observed WR and at the one-sided 95 % Wilson WR floor (wins re-weighted down), vs
today's 0.609. Then before → after on the 3-year backtest (1,493 kept, net_LIVE, entry day) and this batch (18 today's-filter fills, close
day) for VERY BIG at × 1.5 / × 2.0: total, DCR, max DD, worst day. Usage: venv/bin/python -I scripts/DIST_VERYBIG_SIZE_2026-12-12.py"""
import os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = 0.5 * 0.24375 * 5


def stats(day, pct, size):
    r = pd.Series(np.asarray(pct) * np.asarray(size) / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(r.index.min(), r.index.max()); v = np.array([r.get(d, 0.0) for d in days]); eq = np.cumprod(1 + v)
    return (eq[-1] ** (1 / len(days)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1, eq])[1:] - 1).min() * 100, v.min() * 100


def kelly(ret, w=None):
    """log-optimal s (notional / equity) on per-trade returns ret (fractions), optional weights. Grid search 0 … 5."""
    w = np.ones(len(ret)) if w is None else w
    best = (0.0, -1e9)
    for s in np.arange(0.0, 5.0001, 0.01):
        g = 1 + s * ret
        if (g <= 0).any():
            break
        v = np.sum(w * np.log(g)) / w.sum()
        if v > best[1]:
            best = (s, v)
    return best[0]


def wilson_low(p, n, z=1.645):
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def main():
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False, usecols=["pair", "entry_ms", "bar_ret_pct", "net_LIVE"])
    k = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    B = k.merge(T, on=["pair", "entry_ms"]); B["d"] = pd.to_datetime(B.entry_ms, unit="ms"); B["vb"] = B.bar_ret_pct <= -7.1
    B["hl"] = B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")
    c = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv")); b = c[c.sleeve == "DIST"].copy()
    b["cd"] = pd.to_datetime(b.closed_at, format="mixed"); b["vb"] = b.entry_dist_bar_ret_pct <= -7.1
    L = ["## ① Locked Pattern-W multiplier gate (N ≥ 30 ∧ WR ≥ 70 % ∧ avg ≥ +0.10 ∧ total > 0)"]
    for nm, g in (("VERY BIG", B[B.vb]), ("rest", B[~B.vb])):
        L.append(f"  {nm}: N {len(g)} · WR {(g.net_LIVE > 0).mean() * 100:.0f} % · avg {g.net_LIVE.mean():+.2f} · total {g.net_LIVE.sum():+.0f} · "
                 f"avg win {g.net_LIVE[g.net_LIVE > 0].mean():+.2f} / loss {g.net_LIVE[g.net_LIVE <= 0].mean():+.2f}")
    L.append("  per half-year VERY BIG vs rest: " + " · ".join(f"{h} {g[g.vb].net_LIVE.mean():+.2f}/{g[~g.vb].net_LIVE.mean():+.2f} ({int(g.vb.sum())})"
                                                          for h, g in B.groupby("hl")))
    L.append("\n## ② Size by edge — log-optimal notional ÷ equity (today 0.609)")
    for nm, g in (("VERY BIG", B[B.vb]), ("rest", B[~B.vb]), ("all DIST", B)):
        r = g.net_LIVE.values / 100; p = (r > 0).mean(); n = len(r); pf = wilson_low(p, n)
        w = np.where(r > 0, pf / p, (1 - pf) / (1 - p))          # re-weight wins down to the WR floor
        L.append(f"  {nm}: WR {p * 100:.0f} % (95 % floor {pf * 100:.0f} %) · Kelly s* {kelly(r):.2f} at observed · {kelly(r, w):.2f} at the floor")
    L.append("\n## ③ Before → after (VERY BIG size × m, everything else unchanged)")
    for nm, g, pnl, day in (("backtest 2023–26", B, "net_LIVE", "d"), ("this batch (18)", b, "pnl_percentage", "cd")):
        base = stats(g[day], g[pnl], np.full(len(g), X))
        for m in (1.0, 1.5, 2.0):
            sz = np.where(g.vb, X * m, X); s_ = stats(g[day], g[pnl], sz)
            L.append(f"  {nm} · VERY BIG ×{m:g}: total (one-size Σ %) {(g[pnl] * sz / X).sum():+.0f} · DCR {s_[0]:+.3f} %/day · max DD {s_[1]:.1f} % · worst day {s_[2]:.1f} %")
        for era, m_ in (("DESIGN", B.d < "2025-07-01"), ("HOLDOUT", B.d >= "2025-07-01")) if nm.startswith("backtest") else ():
            g2 = B[m_]
            for m in (1.0, 1.5, 2.0):
                s_ = stats(g2.d, g2.net_LIVE, np.where(g2.vb, X * m, X))
                L.append(f"     {era} ×{m:g}: DCR {s_[0]:+.3f} · max DD {s_[1]:.1f}")
    L.append(f"\n  batch VERY BIG fills: {int(b.vb.sum())} · {b[b.vb].pnl_percentage.round(2).tolist()}")
    print("\n".join(L)); open(os.path.join(R, "reports", "DIST_VERYBIG_SIZE_2026-12-12.txt"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()
