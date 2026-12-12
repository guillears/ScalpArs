#!/usr/bin/env python3
"""DIST low-RSI THEORY 2D (operator 12-12: "Theory first of what is the trade about for the 2D of DIST"). Research only, DECISION_LOG 739.
THE TRADE: DIST shorts a pumped coin (FRENZY spike ≤ 72 h) when a high-volume red 15m candle prints while top traders cut longs and the 1h RSI
is still ≥ 74 — the pump is being distributed. A LOW 5m RSI at entry (≤ 60.3) means the dump is already under way on the 5m chart.
Two endings: CONTINUATION (real supply keeps coming; history: low-RSI is DIST's better half, +1.61) or FLUSH-AND-BOUNCE (the drop exhausted
the sellers; a V-bounce runs through the 1.5 × ATR stop — the batch's 9 / 9). Mechanisms that should decide between them, cuts FIXED
before any outcome from the DESIGN (< 2025-07) low-RSI quantiles:
 L1 downside used up — far off the peak AND near the pre-pump base: dd_peak_pct ≤ −9.171 ∧ dist_base_pct ≤ 14.706          → WORSE
 L2 absorption — the red candle closed well off its low: close_pos15 > 0.194 (upper tercile)                               → WORSE
 L3 new shorts piling in — open interest up a lot in the last hour while price falls: oi_chg1h > 27.4 (upper tercile)       → WORSE
 L4 capitulation volume — climax bar: vmult15 > 8.058 (upper tercile)                                                      → WORSE
 L5 buyers absorbing — taker buy/sell over the last hour buy-heavy: taker_1h > 1.086 (upper tercile)                        → WORSE
Read inside the low-RSI cohort: cell vs the low-RSI rest, DESIGN / HOLDOUT / half-years, 90 % day-block CI of Δ, Bonferroni (5): a
hypothesis needs HOLDOUT Δ < 0 with the CI below 0 AND DESIGN Δ < 0. Batch = the live low-RSI fills, variables from the backtest's own row
(B29 parity run; close_pos15 rebuilt from futures 1m for the batch since the parity rows lack it).
Usage: venv/bin/python -I scripts/DIST_LOWRSI_THEORY_2026-12-12.py"""
import os, sys
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(R, "scripts"), R):
    p in sys.path or sys.path.insert(0, p)
import scout_dist_tp_shadow as DT, scout_long_stop4 as LS   # noqa: E402
rng = np.random.default_rng(739)
HYP = [("L1 downside used up", lambda d: (d.dd_peak_pct <= -9.171) & (d.dist_base_pct <= 14.706)),
       ("L2 absorption (closed off the low)", lambda d: d.close_pos15 > 0.194),
       ("L3 new shorts piling in (OI 1h)", lambda d: d.oi_chg1h > 27.4),
       ("L4 capitulation volume", lambda d: d.vmult15 > 8.058),
       ("L5 buyers absorbing (taker 1h)", lambda d: d.taker_1h > 1.086)]


def ci(dl_cell, dl_rest, day_c, day_r, B=3000):
    uc, ur = np.unique(day_c), np.unique(day_r)
    out = []
    for _ in range(B):
        a = np.concatenate([dl_cell[day_c == x] for x in rng.choice(uc, len(uc))])
        b = np.concatenate([dl_rest[day_r == x] for x in rng.choice(ur, len(ur))])
        out.append(a.mean() - b.mean())
    return np.percentile(out, [5, 95])


def main():
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False)
    k = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    H = k.merge(T, on=["pair", "entry_ms"]); H["d"] = pd.to_datetime(H.entry_ms, unit="ms"); H["day"] = H.d.dt.normalize()
    H["hl"] = H.d.dt.year.astype(str) + "-H" + np.where(H.d.dt.month <= 6, "1", "2")
    L = H[H.rsi5 <= 60.3].copy()
    N = pd.read_csv(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "new_rows.csv"), low_memory=False)
    c = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv")); b = c[(c.sleeve == "DIST") & (c.entry_rsi <= 60.3)].copy()
    b["entry_ms"] = (pd.to_datetime(b.opened_at).dt.floor("15min") - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    b = b.merge(N[["pair", "entry_ms", "dd_peak_pct", "dist_base_pct", "oi_chg1h", "vmult15", "taker_1h"]], on=["pair", "entry_ms"], how="left")
    now = int(pd.Timestamp.now("UTC").value // 10**6); bud = LS.Budget(); cp = []
    for r in b.itertuples():
        bars = [q for q in (DT.fetch_bars(r.pair, int(r.entry_ms) - 15 * 60000, now, bud) or []) if int(r.entry_ms) - 900000 <= q[0] < int(r.entry_ms)]
        hi, lo, cl = max(q[2] for q in bars), min(q[3] for q in bars), bars[-1][4]
        cp.append((cl - lo) / (hi - lo) if hi > lo and len(bars) == 15 else np.nan)
    b["close_pos15"] = cp
    print(f"history low-RSI {len(L)} · {(L.net_LIVE > 0).mean() * 100:.0f} % · {L.net_LIVE.mean():+.2f} | batch low-RSI {len(b)} · all lost · {b.pnl_percentage.mean():+.2f}")
    rows = []
    for name, f in HYP:
        z = f(L).fillna(False).values
        r = dict(hypothesis=name)
        for era, m in (("DESIGN", (L.d < "2025-07-01").values), ("HOLDOUT", (L.d >= "2025-07-01").values)):
            cz, rz = L[m & z], L[m & ~z]
            lo, hi = ci(cz.net_LIVE.values, rz.net_LIVE.values, cz.day.values, rz.day.values)
            r[era] = f"{len(cz)} · {(cz.net_LIVE > 0).mean() * 100:.0f}% · {cz.net_LIVE.mean():+.2f} vs {rz.net_LIVE.mean():+.2f} · Δ CI {lo:+.2f} … {hi:+.2f}"
        hy = L.assign(z=z).groupby(["hl", "z"]).net_LIVE.agg(["size", "mean"]).unstack()
        ok = hy[(hy["size"][True] >= 5) & (hy["size"][False] >= 5)]
        r["halves_worse"] = f"{int((ok['mean'][True] < ok['mean'][False]).sum())} / {len(ok)}"
        zb = f(b).fillna(False).values
        r["batch_in_cell"] = f"{int(zb.sum())} of {len(b)} ({b[zb].pnl_percentage.mean():+.2f})" if zb.any() else f"0 of {len(b)}"
        r["batch_unscored"] = int(b[[c_ for c_ in ("dd_peak_pct", "dist_base_pct", "close_pos15", "oi_chg1h", "vmult15", "taker_1h")]].isna().any(axis=1).sum())
        rows.append(r)
    O = pd.DataFrame(rows); O.to_csv(os.path.join(R, "reports", "DIST_LOWRSI_THEORY_2026-12-12.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 80); print(O.to_string(index=False))
    print(b[["pair", "pnl_percentage", "dd_peak_pct", "dist_base_pct", "close_pos15", "oi_chg1h", "vmult15", "taker_1h"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
