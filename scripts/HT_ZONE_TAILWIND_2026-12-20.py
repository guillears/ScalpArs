#!/usr/bin/env python3
"""HT_ZONE_TAILWIND (2026-12-20, research only) — "a shallow dip needs BTC rising": refuse HT zone fills (0.7–1.4 % under the spike high)
unless BTC rose > +0.10 % over the hour before the fill. Pre-registration: Addendum 2 of reports/HT_CROWD2D_2026-12-20_PREREG.md (the idea
is POST-HOC — it came from the Z4 tercile table). P1 dose · P2 zone vs deeper dips · P3 30 min / 4 h · P4 cuts 0.05–0.20 · P5 day bootstrap
+ the locked expectancy bar · P6 unseen data (12-14 independent rebuild after 11-17 + real fills) · before → after (master, current batch,
backtest per year and whole; DCR one size 1.46, max DD, worst day). Run: venv/bin/python -I scripts/HT_ZONE_TAILWIND_2026-12-20.py"""
import importlib
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
import scout_b1h_negflank as NF  # noqa: E402
import scout_ht_dip_zone_678 as HZ  # noqa: E402
import sweep_separators as S  # noqa: E402
Z = importlib.import_module("HT_ZONE2D_2026-12-20")
Q = importlib.import_module("HT_ZONE_BTC1H_2026-12-20")
CUT, CUTS, M5 = 0.10, (0.05, 0.10, 0.15, 0.20), 300_000
rng = np.random.default_rng(1220)


def s(x):
    return f"{len(x):3d} · {x.W.mean() if len(x) else 0:4.0%} · {x.net.mean() if len(x) else 0:+5.2f}" if len(x) else "  0"


def btc_ret(o_ms, ser, bars):
    b0 = (int(o_ms) // M5) * M5 - M5
    a, b = ser.get(b0), ser.get(b0 - bars * M5)
    return float((a / b - 1) * 100) if a is not None and b is not None and b > 0 else np.nan


def zone(x):
    return ((x.dip > Z.ZLO) & (x.dip <= Z.ZHI)).values


def main():
    B, Rl = Z.load()
    B = B.assign(dip=B.w_dip, c=pd.to_datetime(B.tc, unit="ms"))
    now = int(time.time() * 1000)
    m5, _d1, _n = NF.load_btc(now - 3600_000, now, fetch=True)
    ser = pd.Series(m5.c.values.astype(float), index=m5.open_time.values.astype("int64"))
    # 1 h / 4 h = the backtest's own BTC reads (complete both years); 30 min only from the scout 5m cache (it starts in 2026 — 2025 → NaN, shown as such)
    cache1 = np.array([btc_ret(t, ser, 12) for t in B.te])
    B["b30"] = [btc_ret(t, ser, 6) for t in B.te]
    B["b1"], B["b4"] = B.b_ret1h, B.b_ret4h
    ov = np.isfinite(cache1) & np.isfinite(B.b1.values)
    print(f"BTC 1 h: backtest read unreadable {B.b1.isna().sum()} · parity with the scout cache on the {ov.sum()} overlapping fills: corr {np.corrcoef(cache1[ov], B.b1.values[ov])[0, 1]:.3f}"
          f" · 30 min readable {B.b30.notna().sum()} of {len(B)} (cache starts {pd.Timestamp(int(ser.index.min()), unit='ms'):%Y-%m-%d})")
    zb = B[zone(B)]
    print("\nP1 DOSE — zone fills by BTC 1 h return (both years · 2025 · 2026)")
    edges = [-9, -0.2, -0.05, 0.05, 0.10, 0.20, 9]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (zb.b1 > lo) & (zb.b1 <= hi)
        print(f"  ({lo:+.2f}, {hi:+.2f}]  all {s(zb[m])} · 2025 {s(zb[m & (zb.yr == 2025)])} · 2026 {s(zb[m & (zb.yr == 2026)])}")
    print("\nP2 ZONE vs DEEPER DIPS — tailwind (BTC 1 h > +0.10) minus not, avg net")
    for yr in (2025, 2026):
        b = B[B.yr == yr]
        for nm, x in (("zone", b[zone(b)]), ("dip > 1.4", b[b.dip > Z.ZHI])):
            t, n = x[x.b1 > CUT], x[~(x.b1 > CUT)]
            print(f"  {yr} {nm:9s} tailwind {s(t)} | not {s(n)} | Δ {t.net.mean() - n.net.mean():+.2f}")
    print("\nP3 / P4 HORIZONS × CUTS inside the zone — Δ = BTC above the cut minus not (2025 / 2026)")
    stats = []
    for h, lab in (("b30", "30 min"), ("b1", "1 h"), ("b4", "4 h")):
        row = []
        for c in CUTS:
            d = [zb[(zb.yr == y) & (zb[h] > c)].net.mean() - zb[(zb.yr == y) & ~(zb[h] > c)].net.mean() for y in (2025, 2026)]
            row.append(f"{c:+.2f}: {d[0]:+.2f} / {d[1]:+.2f}")
            stats.append((h, c))
        print(f"  {lab:6s} " + " · ".join(row))
    y = zb.net.values
    masks = [(zb[h] > c).values for h, c in stats]
    obs = abs(y[(zb.b1 > CUT).values].mean() - y[~(zb.b1 > CUT).values].mean())
    def mx(yy):
        return max(abs(yy[m].mean() - yy[~m].mean()) for m in masks if 0 < m.sum() < len(m))
    null = np.array([mx(rng.permutation(y)) for _ in range(2000)])
    print(f"  luck test incl. the cut / horizon search (12 splits, outcomes shuffled in the zone): frozen candidate |Δ| {obs:.2f} · family-wise p {np.mean(null >= obs):.3f}")
    print("\nP5 THE REFUSED COHORT (zone, BTC 1 h ≤ +0.10) on the locked expectancy bar — backtest 2 years")
    rf = zb[~(zb.b1 > CUT)].copy(); rf["day"] = pd.to_datetime(rf.te, unit="ms").dt.strftime("%Y-%m-%d")
    days = rf.day.unique()
    bs = np.array([np.concatenate([rf[rf.day == q].net.values for q in rng.choice(days, len(days))]).mean() for _ in range(4000)])
    loss = rf[rf.net < 0]
    top = loss.groupby("day").net.sum().min() / loss.net.sum() if len(loss) else 0
    print(f"  N {len(rf)} · {rf.day.nunique()} days · WR {rf.W.mean():.0%} (breakeven 40 %) · avg {rf.net.mean():+.2f} · P(mean < 0) {np.mean(bs < 0):.3f} · top day {top:.0%} of the loss")
    print("\nP6 UNSEEN — the 12-14 independent rebuild (filt_keep, not crash) after 2026-11-17")
    G = pd.read_pickle(os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data", "g_priced.pkl"))
    G = G[(G.filt_keep == True) & (G.crash != True) & G.net.notna()].copy()  # noqa: E712
    G = G[pd.to_datetime(G.te, unit="ms") > pd.Timestamp("2026-11-17 23:59")]
    G = G.assign(W=G.net > 0, b1=[btc_ret(t, ser, 12) for t in G.te])
    print(f"  dip scale check: median {G.dip.median():.3g} (expected % under the high)")
    gz = G[(G.dip > Z.ZLO) & (G.dip <= Z.ZHI)]
    print(f"  all {s(G)} · zone {s(gz)} → zone tailwind {s(gz[gz.b1 > CUT])} | zone not {s(gz[~(gz.b1 > CUT)])} · deeper dips {s(G[G.dip > Z.ZHI])}")
    # real
    Rl = Rl.assign(dip=Rl.w_dip, c=pd.to_datetime(Rl.tc, unit="ms"), grp=np.where(Rl.src == "master", "master", "batch"))
    Rl["b1"] = Rl.b_ret1h.fillna(pd.Series([btc_ret(t, ser, 12) for t in Rl.te], index=Rl.index))
    d = S.load_real("FRENZY_WILLY_HT"); d = d[d.opened_at > Q.NEW_AFTER].copy()
    o_ms = (pd.to_datetime(d.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    d = d.assign(net=d.pnl_percentage, W=d.pnl_percentage > 0, dip=[HZ.dip_of(r) for r in d.itertuples()], b1=[btc_ret(m, ser, 12) for m in o_ms],
                 c=pd.to_datetime(d.closed_at.astype(str).str[:19]), grp="batch", pair=d.pair)
    A = pd.concat([Rl[["pair", "net", "W", "dip", "b1", "c", "grp"]].assign(o=pd.to_datetime(Rl.te, unit="ms")),
                   d[["pair", "net", "W", "dip", "b1", "c", "grp"]].assign(o=pd.to_datetime(d.opened_at))], ignore_index=True)
    print(f"\nREAL zone fills (crash-kept, today's exit; BTC 1 h unreadable {A.b1.isna().sum()})")
    for r in A[zone(A)].sort_values("o").itertuples():
        print(f"  {r.grp:6s} {r.o:%m-%d %H:%M} {r.pair:12s} dip {r.dip:.2f} · BTC 1 h {r.b1:+.2f} % → {'KEEP (tailwind)' if r.b1 > CUT else 'REFUSE'} · net {r.net:+.2f}")
    print("\nBEFORE → AFTER (one size 1.46: DCR %/day over every calendar day · max DD · worst day)")
    sets = [("backtest 2025", B[B.yr == 2025], "2025-01-01", "2025-12-31"), ("backtest 2026", B[B.yr == 2026], "2026-01-01", "2026-11-17"),
            ("backtest 2 years", B, "2025-01-01", "2026-11-17"), ("master B25–B27", A[A.grp == "master"], "2026-10-30", "2026-11-15"),
            ("current batch", A[A.grp == "batch"], "2026-11-18", "2026-12-20")]
    for nm, x, a, e in sets:
        z = zone(x)
        rules = (("today", np.zeros(len(x), bool)), ("watch line: refuse zone if BTC 1 h ≤ 0", z & ~(x.b1 > 0).values),
                 ("TAILWIND: refuse zone unless BTC 1 h > +0.10", z & ~(x.b1 > CUT).values), ("refuse the whole zone (cut 1.4)", z))
        print(f"  {nm}")
        for rn, ref in rules:
            k = ~ref; kept = x[k]
            print(f"    {rn:46s} {k.sum():3d} fills · WR {kept.W.mean():4.0%} · avg {kept.net.mean():+5.2f} · {Q.path(x, a, e, k)}")


if __name__ == "__main__":
    main()
