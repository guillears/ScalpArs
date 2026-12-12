#!/usr/bin/env python3
"""DIST × BTC 1h RSI at entry — would "block DIST when BTC 1h RSI ≥ X" help? (operator 12-12). Research only, DECISION_LOG 734.
Cuts shown: 55 / 60 / 65 (60 = the cut quoted in the 12-12 read; all three shown, none re-fit).
Current batch = today's DIST filters (B29 kept set + every later fill; reports/TP45_RECHECK_2026-12-12_fills.csv), P&L = booked % and the
futures walk; BTC RSI = the engine stamp entry_btc_rsi_1h. Backtest = 1,493 kept fills (today's stack, reports/DIST_WL_2026-11-18_trades.csv.gz
`btc_rsi1h`, net_LIVE), split by the DL 724 crash state; per half-year and per crash episode. One size; DCR calendar-day compound.
Usage: venv/bin/python -I scripts/DIST_BTCRSI_2026-12-12.py"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
import scout_dist_thin_crash_724 as TC   # noqa: E402
X = 0.5 * 0.24375 * 5; DAY = 86_400_000; BE = 35.6
rng = np.random.default_rng(734)


def dcr(day, pct, d0, d1):
    r = pd.Series(np.asarray(pct, float) * X / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize())
    return (np.prod([1 + r.get(x, 0.0) for x in days]) ** (1 / len(days)) - 1) * 100


def p_neg(v, day, B=4000):
    v = np.asarray(v, float); u, inv = np.unique(np.asarray(day), return_inverse=True)
    if len(u) < 2:
        return np.nan
    s, n = np.bincount(inv, v), np.bincount(inv)
    return float(np.mean([s[k].sum() / n[k].sum() < 0 for k in (rng.integers(0, len(u), len(u)) for _ in range(B))]))


def row(name, g, pnl, cut, dayc, closec, d0, d1):
    z = g[g.rsi >= cut]; k = g[~(g.rsi >= cut)]
    f = lambda s: f"{len(s)} · {(s[pnl] > 0).mean() * 100:.0f}% · {s[pnl].mean():+.2f} · Σ {s[pnl].sum():+.1f}" if len(s) else "0"
    return dict(block=name, cut=cut, all=f(g), blocked=f(z), kept=f(k), p_blocked_neg=p_neg(z[pnl], z[dayc]) if len(z) > 1 else np.nan,
                blocked_days=z[dayc].nunique(), total_before=g[pnl].sum(), total_after=k[pnl].sum(),
                dcr_before=dcr(g[closec], g[pnl], d0, d1), dcr_after=dcr(k[closec], k[pnl], d0, d1))


def main():
    out = []
    f = pd.read_csv(os.path.join(R, "reports", "TP45_RECHECK_2026-12-12_fills.csv"))
    f = f[(f.sleeve == "DIST")].copy()
    o = pd.read_csv(os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-12_18-16-53.csv"), low_memory=False,
                    usecols=["opened_at", "pair", "entry_btc_rsi_1h"])
    f = f.merge(o, on=["opened_at", "pair"], how="left").rename(columns={"entry_btc_rsi_1h": "rsi"})
    f["day"] = pd.to_datetime(f.o).dt.normalize()
    for coh, g in (("batch · today's filters", f[f.kept]), ("batch · as traded", f)):
        for cut in (55, 60, 65):
            for pnl in ("booked", "today"):
                out.append(row(f"{coh} · {pnl}", g, pnl, cut, "day", "c", "2026-11-18", "2026-12-12"))
    rows = [[int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4])] for k in
            json.load(open(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "btc_1d.json")))]
    st = TC.day_states(rows); runs = TC.episodes({a: b[2] for a, b in st.items()})
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False,
                    usecols=["pair", "entry_ms", "btc_rsi1h", "net_LIVE", "rsi1h"])
    bt = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    B = bt.merge(T, on=["pair", "entry_ms"], how="left").rename(columns={"btc_rsi1h": "rsi", "net_LIVE": "net"})
    B["d"] = pd.to_datetime(B.entry_ms, unit="ms"); B["day"] = B.d.dt.normalize()
    B["crash"] = [st.get(int(t) // DAY, (0, 0, None))[2] for t in B.entry_ms]
    B["ep"] = [TC.episode_of(int(t) // DAY, runs) for t in B.entry_ms]
    B["hl"] = B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")
    print(f"backtest rows {len(B)} · rsi read {B.rsi.notna().sum()} · crash {int((B.crash == True).sum())}")   # noqa: E712
    for cut in (55, 60, 65):
        for nm, g in (("backtest ALL", B), ("backtest IN crash", B[B.crash == True]), ("backtest outside crash", B[B.crash == False])):  # noqa: E712
            out.append(row(nm, g, "net", cut, "day", "d", B.d.min(), B.d.max()))
        for h, g in B.groupby("hl"):
            out.append(row(f"backtest {h}", g, "net", cut, "day", "d", g.d.min(), g.d.max()))
        for ep, g in B[B.crash == True].groupby("ep"):                                                       # noqa: E712
            out.append(row(f"crash episode {pd.to_datetime(ep * DAY, unit='ms'):%Y-%m-%d}", g, "net", cut, "day", "d", g.d.min(), g.d.max()))
    Tt = pd.DataFrame(out); Tt.to_csv(os.path.join(R, "reports", "DIST_BTCRSI_2026-12-12.csv"), index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 40)
    print(Tt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
