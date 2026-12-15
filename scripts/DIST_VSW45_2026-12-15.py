#!/usr/bin/env python3
"""DIST — red 15m candles at 4–5 × volume vs ≥ 5 × (research only; reports/DIST_VSW45_2026-12-15_PREREG.md, frozen before the run).
Pool: reports/UNIFIED_SHORT_data/pool.pkl (every 15m close of the DIST universe), today's DIST stack except the volume multiple; net = LIVE
exit (DIST Exit B) with the rows.pkl cost model (net = LIVE_r − 0.30 + LIVE_f, checked against rows.pkl net_LIVE). Validation: the ≥ 5 ×
band vs the canonical bt_dist (THEORY6_ADD1, 1,493). Usage: venv/bin/python -I scripts/DIST_VSW45_2026-12-15.py"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
TH = json.load(open(os.path.join(R, "trading_config.json")))["thresholds"]
X1 = TH["distribution_invest_mult"] * 0.24375 * TH["distribution_lev_mult"] * 20
DAY = 86_400_000
OUT = os.path.join(R, "reports", "DIST_VSW45_2026-12-15_data")
rng = np.random.default_rng(15)


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


Z = _mod("Z", "DIST_NOSPOT_DD_BTCRSI_2D_2026-12-14.py")       # btc_prev_dd30 (the DL 651 read)


def one_pos(df):
    df = df.sort_values(["pair", "entry_ms"])
    keep, lp, busy = [], None, -1
    for i, p, t, x in zip(df.index, df.pair.values, df.entry_ms.values, df.LIVE_x.values):
        if p != lp:
            lp, busy = p, -1
        if t < busy:
            continue
        keep.append(i)
        busy = x
    return df.loc[keep]


def s(y):
    y = np.asarray(y, float)
    return f"{len(y)} · {(y > 0).mean():.0%} · {y.mean():+.2f} · Σ {y.sum():+.1f}" if len(y) else "0"


def lb95(y, day):
    y = np.asarray(y, float)
    g = pd.Series(y).groupby(np.asarray(day)).apply(list).tolist()
    if len(g) < 2:
        return np.nan
    r = np.random.default_rng(15)                      # fixed per call: the same band always gets the same bound
    m = [np.concatenate([g[i] for i in r.integers(0, len(g), len(g))]).mean() for _ in range(4000)]
    return float(np.quantile(m, 0.05))


def path(df, d0, d1):
    days = pd.date_range(d0, d1)
    r = (pd.Series(df.net.values * X1 / 100).groupby(pd.to_datetime(df.LIVE_x.values.astype("int64"), unit="ms").normalize()).sum()
         .reindex(days).fillna(0.0))
    e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def main():
    X = pd.read_pickle(os.path.join(R, "reports", "UNIFIED_SHORT_data", "pool.pkl"))
    S = pd.read_pickle(os.path.join(R, "reports", "DIST_WL_2026-11-18_data", "rows.pkl"))
    # cost model check on the ≥ 5 × rows
    m = S[["pair", "entry_ms", "net_LIVE", "LIVE_r", "LIVE_f"]].copy()
    model = m.LIVE_r - 0.30 + m.LIVE_f
    print(f"cost model net = LIVE_r − 0.30 + LIVE_f vs rows.pkl net_LIVE: |Δ| ≤ 0.05 on {((model - m.net_LIVE).abs() <= 0.05).mean():.1%} "
          f"· median {(model - m.net_LIVE).median():+.3f}")
    prev = Z.btc_prev_dd30()
    C = X[(X.is15.astype(bool)) & (X.bar_ret_pct < 0) & (X.top_pos_chg4h <= TH["distribution_pos_chg_4h_max"])
          & (X.vol24 >= TH["distribution_min_vol_usd"]) & (X.rsi1h >= TH["distribution_rsi1h_min"]) & (X.vmult15 >= 3) & (X.LIVE_k != 3)].copy()
    C["dd"] = pd.to_datetime(C.entry_ms, unit="ms").dt.normalize().map(prev)
    crash = (C.dd <= TH["distribution_crash_btc_dd_pct"]) & (C.fund_last >= TH["distribution_crash_funding_min"] * 100 - 1e-9)   # pool fund_last is in % (unified_short_build ×100)
    C = C[~crash.fillna(False)]
    C["net"] = C.LIVE_r - 0.30 + C.LIVE_f
    C["band"] = np.where(C.vmult15 >= 5, "≥ 5 ×", np.where(C.vmult15 >= 4, "4 – 5 ×", "3 – 4 ×"))
    C["day"] = C.entry_ms // DAY
    C["era"] = np.where(pd.to_datetime(C.entry_ms, unit="ms").dt.year < 2026, "DESIGN", "HOLDOUT")
    C["hy"] = pd.to_datetime(C.entry_ms, unit="ms").dt.year.astype(str) + "-H" + (pd.to_datetime(C.entry_ms, unit="ms").dt.month > 6).map({False: "1", True: "2"})
    T5 = one_pos(C[C.band == "≥ 5 ×"].copy())
    # validation vs the canonical today's-stack DIST backtest
    B = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_dist.csv.gz"), usecols=["pair", "te", "net0"])
    j = T5.merge(B.rename(columns={"te": "entry_ms"}), on=["pair", "entry_ms"], how="outer", indicator=True)
    both = j[j._merge == "both"]
    print(f"validation ≥ 5 × band: {len(T5)} here vs {len(B)} canonical · matched {len(both)} · only here {int((j._merge == 'left_only').sum())} · "
          f"only canonical {int((j._merge == 'right_only').sum())} · matched |net − net0| ≤ 0.10 on {((both.net - both.net0).abs() <= 0.10).mean():.1%} "
          f"(median {(both.net - both.net0).median():+.3f}) · matched avg here {both.net.mean():+.2f} vs canonical {both.net0.mean():+.2f}")
    print("\n## Bands (today's DIST stack except the volume multiple; one position per coin inside each band)\n")
    print("| band | N · WR · avg · Σ | days | 95 % day LB | DESIGN (< 2026) | HOLDOUT (2026) |\n|---|---|---|---|---|---|")
    bands = {}
    for b in ("≥ 5 ×", "4 – 5 ×", "3 – 4 ×"):
        g = one_pos(C[C.band == b].copy())
        bands[b] = g
        print(f"| {b} | {s(g.net)} | {g.day.nunique()} | {lb95(g.net.values, g.day.values):+.2f} | {s(g.net[g.era == 'DESIGN'])} | {s(g.net[g.era == 'HOLDOUT'])} |")
    g45 = bands["4 – 5 ×"]
    print("\n4 – 5 × by half-year: " + " · ".join(f"{h} {len(x)} · {x.net.mean():+.2f}" for h, x in g45.groupby("hy")))
    print("≥ 5 × by half-year: " + " · ".join(f"{h} {len(x)} · {x.net.mean():+.2f}" for h, x in bands["≥ 5 ×"].groupby("hy")))
    # rule at 4 ×: one position per coin across both bands
    A4 = one_pos(C[C.vmult15 >= 4].copy())
    d0 = pd.to_datetime(C.entry_ms.min(), unit="ms").normalize()
    d1 = pd.to_datetime(C.LIVE_x.max(), unit="ms").normalize()
    pb, pa = path(T5, d0, d1), path(A4, d0, d1)
    print(f"\n## Before → after (one size X {X1:.3f}, every calendar day {d0:%Y-%m-%d} → {d1:%Y-%m-%d})\n")
    print("| rule | fills · WR · avg · Σ | %/day | max DD % | worst day % |\n|---|---|---|---|---|")
    print(f"| today (≥ 5 ×) | {s(T5.net)} | {pb[0]:+.3f} | {pb[1]:.1f} | {pb[2]:.2f} |")
    print(f"| at 4 × | {s(A4.net)} | {pa[0]:+.3f} | {pa[1]:.1f} | {pa[2]:.2f} |")
    lb = lb95(g45.net.values, g45.day.values)
    legs = {"1 avg > 0 ∧ 95 % LB > 0": g45.net.mean() > 0 and lb > 0,
            "2 DESIGN and HOLDOUT positive": g45.net[g45.era == "DESIGN"].mean() > 0 and g45.net[g45.era == "HOLDOUT"].mean() > 0,
            "3 %/day up, max DD and worst day not worse": pa[0] > pb[0] and pa[1] >= pb[1] and pa[2] >= pb[2],
            "4 N ≥ 30 on ≥ 15 days": len(g45) >= 30 and g45.day.nunique() >= 15}
    print("\n" + "\n".join(f"- {'✅' if v else '❌'} {k}" for k, v in legs.items()))
    print(f"\n**VERDICT: {'LOWER TO 4 × CANDIDATE (operator decides)' if all(legs.values()) else 'NO CHANGE — 5 × stays'}**")
    # ── Addendum 1 (operator: "what about 4.5?"; post-hoc → information / observe at most)
    print("\n## Addendum 1 — 4.5 × split (post-hoc, information)\n")
    print("| band | N · WR · avg · Σ | days | 95 % day LB | DESIGN | HOLDOUT |\n|---|---|---|---|---|---|")
    for lab, lo, hi in (("4.0 – 4.5 ×", 4.0, 4.5), ("4.5 – 5.0 ×", 4.5, 5.0)):
        g = one_pos(C[(C.vmult15 >= lo) & (C.vmult15 < hi)].copy())
        print(f"| {lab} | {s(g.net)} | {g.day.nunique()} | {lb95(g.net.values, g.day.values):+.2f} | {s(g.net[g.era == 'DESIGN'])} | "
              f"{s(g.net[g.era == 'HOLDOUT'])} |")
        print(f"|  by half-year | {' · '.join(f'{h} {len(x)} · {x.net.mean():+.2f}' for h, x in g.groupby('hy'))} | | | | |")
    A45 = one_pos(C[C.vmult15 >= 4.5].copy())
    p45 = path(A45, d0, d1)
    print(f"\nrule at 4.5 ×: {s(A45.net)} · %/day {pb[0]:+.3f} → {p45[0]:+.3f} · max DD {pb[1]:.1f} → {p45[1]:.1f} · worst day {pb[2]:.2f} → {p45[2]:.2f}")
    # ── exploratory (after the results; information only): finer volume bins + volume × red-candle size
    print("\n## Exploratory (information only)\n\n| volume bin | N · WR · avg · Σ | 95 % day LB |\n|---|---|---|")
    for lo, hi in ((3, 4), (4, 4.5), (4.5, 5), (5, 6), (6, 8), (8, 12), (12, np.inf)):
        g = one_pos(C[(C.vmult15 >= lo) & (C.vmult15 < hi)].copy())
        print(f"| {lo:g} – {hi:g} × | {s(g.net)} | {lb95(g.net.values, g.day.values):+.2f} |")
    AA = one_pos(C.copy())
    AA["vb"] = pd.cut(AA.vmult15, [3, 4, 5, 8, np.inf], right=False, labels=["3–4 ×", "4–5 ×", "5–8 ×", "8 × +"])
    AA["rb"] = pd.cut(AA.bar_ret_pct, [-100, -7.1, -4, -2, 0], labels=["≤ −7.1 %", "−7.1 … −4 %", "−4 … −2 %", "−2 … 0 %"])
    pv = AA.pivot_table(index="rb", columns="vb", values="net", aggfunc=["mean", "size"], observed=False)
    print("\nvolume band × red-candle size (avg % (N)):\n")
    print("| red candle | " + " | ".join(str(c) for c in pv["mean"].columns) + " |\n|---|" + "---|" * len(pv["mean"].columns))
    for rb in pv.index:
        print(f"| {rb} | " + " | ".join(f"{pv['mean'].loc[rb, c]:+.2f} ({int(pv['size'].loc[rb, c])})" for c in pv["mean"].columns) + " |")
    os.makedirs(OUT, exist_ok=True)
    pd.concat(bands.values()).to_csv(os.path.join(OUT, "bands.csv.gz"), index=False,
                                     columns=["pair", "entry_ms", "vmult15", "band", "net", "LIVE_k", "LIVE_x", "era"])


if __name__ == "__main__":
    main()
