#!/usr/bin/env python3
"""DIST streak-switch robustness grid (operator 12-12: "60.3 is too fitted"). Research only, DECISION_LOG 743.
Rule: block a DIST signal in group G when ≥ k of the last 5 CLOSED fills of group G lost. G = DIST fills with 5m RSI ≤ cut, cut ∈ {50, 55, 60,
65, 70} (round numbers, none from the batch) and G = ALL DIST fills (no RSI condition); k ∈ {3, 4, 5}. Backtest 1,493 kept (today's stack),
same size and at the equal-drawdown size; batch 18 today's-filter fills. The whole grid is shown — a real effect is a PLATEAU, not one cell.
Usage: venv/bin/python -I scripts/DIST_STREAK_GRID_2026-12-12.py"""
import os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X, DAY = 0.5 * 0.24375 * 5, 86_400_000


def blocks(df, grp, te, xt, pnl, k):
    g = df[grp]; out = np.zeros(len(df), bool)
    for i in np.where(grp.values)[0]:
        prev = g[g[xt] <= df[te].iloc[i]].tail(5)
        out[i] = len(prev) == 5 and (prev[pnl] <= 0).sum() >= k
    return out


def path(day, pct, x):
    r = pd.Series(np.asarray(pct) * x / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(r.index.min(), r.index.max()); eq = np.cumprod([1 + r.get(d, 0.0) for d in days])
    return (eq[-1] ** (1 / len(days)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1, eq])[1:] - 1).min() * 100


def eq_dd(day, v, target):
    lo, hi = 0.05, 4 * X
    for _ in range(45):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if path(day, v, mid)[1] > target else (lo, mid)
    return lo, path(day, v, lo)[0]


def main():
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False, usecols=["pair", "entry_ms", "rsi5", "net_LIVE", "LIVE_x"])
    k0 = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    B = k0.merge(T, on=["pair", "entry_ms"]).sort_values("entry_ms").reset_index(drop=True)
    B["xt"] = B.LIVE_x.fillna(B.entry_ms + DAY); B["d"] = pd.to_datetime(B.entry_ms, unit="ms")
    c = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv"))
    b = c[c.sleeve == "DIST"].sort_values("opened_at").reset_index(drop=True)
    b["te"] = (pd.to_datetime(b.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    b["xt"] = (pd.to_datetime(b.closed_at, format="mixed") - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    d0, m0 = path(B.d, B.net_LIVE, X)
    rows = []
    for cut in (50, 55, 60, 65, 70, None):
        gB = (B.rsi5 <= cut) if cut else pd.Series(True, index=B.index)
        gb = (b.entry_rsi <= cut) if cut else pd.Series(True, index=b.index)
        for k in (3, 4, 5):
            z = blocks(B, gB, "entry_ms", "xt", "net_LIVE", k); v = np.where(z, 0, B.net_LIVE)
            d1, m1 = path(B.d, v, X); s, de = eq_dd(B.d, v, m0)
            zb = blocks(b, gb, "te", "xt", "pnl_percentage", k)
            rows.append(dict(group=f"RSI ≤ {cut}" if cut else "ALL DIST", k=k, group_n=int(gB.sum()), blocked=int(z.sum()),
                             blocked_avg=B.net_LIVE[z].mean() if z.any() else np.nan, total=f"{B.net_LIVE.sum():+.0f} → {v.sum():+.0f}",
                             dcr=f"{d0:+.3f} → {d1:+.3f}", maxdd=f"{m0:.1f} → {m1:.1f}", dcr_eq_dd=f"{de:+.3f} ({s / X:.2f}×)",
                             batch=f"{int(zb.sum())} blocked · {b.pnl_percentage.sum():+.1f} → {b.pnl_percentage[~zb].sum():+.1f}"))
    O = pd.DataFrame(rows); O.to_csv(os.path.join(R, "reports", "DIST_STREAK_GRID_2026-12-12.csv"), index=False)
    pd.set_option("display.width", 250); print(O.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
