#!/usr/bin/env python3
"""The two best-looking 12-12 splits as FILTERS, before → after (operator 12-12: "show me better this two filters, effect in current batch
(with current filters) and in backtest · theory makes sense?"). Research only, DECISION_LOG 736. Thresholds frozen from the batch, never re-fit:
EXH  block when the coin rose ≤ 7.09 % in the 3 h before entry (pre3h; the batch's lowest-tercile cut; futures 1m).
DIST block when the coin's 5m RSI(14) at entry (entry_rsi; engine 5m indicators) ≤ the batch median (backtest column rsi5).
Batch = today's filters (EXH 52 · DIST 18, reports/EXH_DIST_WL_1212_2026-12-12_data/cohort.csv), booked %. Backtest = EXH 1,830
(bt_tp_state w7, pre3h from local 1m) · DIST 1,493 kept (net_LIVE, rsi5). One size; DCR calendar-day compound; 90 % day-block CI on the
blocked cohort's mean. Usage: venv/bin/python -I scripts/EXH_DIST_TWO_FILTERS_2026-12-12.py"""
import importlib, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
X = 0.5 * 0.24375 * 5; H = 3_600_000
rng = np.random.default_rng(736)


def dcr(day, pct, d0, d1):
    r = pd.Series(np.asarray(pct, float) * X / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize())
    return (np.prod([1 + r.get(x, 0.0) for x in days]) ** (1 / len(days)) - 1) * 100


def ci(v, day):
    v = np.asarray(v, float); u, inv = np.unique(np.asarray(day), return_inverse=True)
    if len(u) < 2:
        return np.nan, np.nan
    s, n = np.bincount(inv, v), np.bincount(inv)
    m = [s[k].sum() / n[k].sum() for k in (rng.integers(0, len(u), len(u)) for _ in range(4000))]
    return np.percentile(m, [5, 95])


def rows(name, g, pnl, block, day, d0, d1):
    b, k = g[block], g[~block]
    lo, hi = ci(b[pnl], b[day])
    f = lambda s: f"{len(s)} · {(s[pnl] > 0).mean() * 100:.0f}% · {s[pnl].mean():+.2f}" if len(s) else "0"
    return dict(block=name, before=f(g), blocked=f(b), blocked_ci90=f"{lo:+.2f} … {hi:+.2f}", kept=f(k), total_before=round(g[pnl].sum(), 1),
                total_after=round(k[pnl].sum(), 1), dcr_before=round(dcr(g[day], g[pnl], d0, d1), 3), dcr_after=round(dcr(k[day], k[pnl], d0, d1), 3))


def main():
    c = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv"))
    c["cday"] = pd.to_datetime(c.closed_at, format="mixed").dt.normalize()
    out = []
    e = c[c.sleeve == "EXH"].copy(); cutE = 7.09
    out.append(rows(f"EXH batch (today's filters) · block pre3h ≤ {cutE}", e, "pnl_percentage", (e.pre3h <= cutE).values, "cday", "2026-11-18", "2026-12-12"))
    d = c[c.sleeve == "DIST"].copy(); cutD = float(d.entry_rsi.median())
    out.append(rows(f"DIST batch (today's filters) · block 5m RSI ≤ {cutD:.1f}", d, "pnl_percentage", (d.entry_rsi <= cutD).values, "cday", "2026-11-18", "2026-12-12"))
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    b = pd.read_csv(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "bt_tp_state.csv"))
    pre = []
    for r in b.itertuples():
        a = C.k1m(r.pair, int(r.entry_ms) - 3 * H, int(r.entry_ms))
        pre.append((a["c"][-1] / a["o"][0] - 1) * 100 if a is not None and len(a["t"]) > 150 else np.nan)
    b["pre3h"] = pre; b = b[b.pre3h.notna()].copy(); b["d"] = pd.to_datetime(b.entry_ms, unit="ms")
    bl = (b.pre3h <= cutE).values
    out.append(rows("EXH backtest ALL", b, "w7", bl, "d", b.d.min(), b.d.max()))
    for nm, m in (("DESIGN", b.d < "2025-07-01"), ("HOLDOUT", b.d >= "2025-07-01")):
        g = b[m]; out.append(rows(f"EXH backtest {nm}", g, "w7", (g.pre3h <= cutE).values, "d", g.d.min(), g.d.max()))
    for h, g in b.groupby("hl"):
        out.append(rows(f"EXH backtest {h}", g, "w7", (g.pre3h <= cutE).values, "d", g.d.min(), g.d.max()))
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False, usecols=["pair", "entry_ms", "rsi5", "net_LIVE"])
    k = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    B = k.merge(T, on=["pair", "entry_ms"], how="left"); B = B[B.rsi5.notna()].copy(); B["d"] = pd.to_datetime(B.entry_ms, unit="ms")
    B["hl"] = B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")
    out.append(rows("DIST backtest ALL", B, "net_LIVE", (B.rsi5 <= cutD).values, "d", B.d.min(), B.d.max()))
    for nm, m in (("DESIGN", B.d < "2025-07-01"), ("HOLDOUT", B.d >= "2025-07-01")):
        g = B[m]; out.append(rows(f"DIST backtest {nm}", g, "net_LIVE", (g.rsi5 <= cutD).values, "d", g.d.min(), g.d.max()))
    for h, g in B.groupby("hl"):
        out.append(rows(f"DIST backtest {h}", g, "net_LIVE", (g.rsi5 <= cutD).values, "d", g.d.min(), g.d.max()))
    print(f"DIST 5m RSI: batch median {cutD:.1f} · batch range {d.entry_rsi.min():.1f}–{d.entry_rsi.max():.1f} · backtest rsi5 median {B.rsi5.median():.1f} "
          f"(share ≤ cut {np.mean(B.rsi5 <= cutD) * 100:.0f} %) · EXH pre3h backtest share ≤ cut {np.mean(bl) * 100:.0f} %")
    O = pd.DataFrame(out); O.to_csv(os.path.join(R, "reports", "EXH_DIST_TWO_FILTERS_2026-12-12.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 60); print(O.to_string(index=False))


if __name__ == "__main__":
    main()
