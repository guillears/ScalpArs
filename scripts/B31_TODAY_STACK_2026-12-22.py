#!/usr/bin/env python3
"""B31 batch (11-18 → 12-21) per sleeve on TODAY's filters + TODAY's sizes (research only; joins already-reviewed re-pricers, no new walk).
⚠ Superseded for DIST (DL 807: Exit B, 0.5 × 5×) and for the batch totals: use scripts/build_b28_today_stack.py, which imports build() from here.

Sources per sleeve (each the latest reviewed today's-stack set; fills after it = booked, the live engine already ran today's rules):
  HT      reports/HT_GAP_ENTRY_2026-12-21_data/fills.csv (block 'batch': today's stack incl. MARKET_CRASH, HT exit +6 / −4 / 24 h net-exact walk)
          minus WILLY_HT_PREMIUM_GAP (DL 804: premium at entry in (−1.0, −0.5] %).
  DIST    the 12-21 DIST exit read (SHORT_WILLY_EXIT batch() on the 12-22 export, 29 kept fills): today's exit = the DL 792 trail walk (M_TRAIL).
  EXH     reports/EXH_TP6_2026-12-19_data/batch.pkl (61 kept on today's filters incl. DL 760, walked at TP 6) + later EXH fills booked.
  WILLY · FLATBASE · ENCORE   reports/B30_TODAY_STACK_2026-12-15_data/today_stack.csv kept rows (blk empty) + later fills booked.
  NOSPOT  OFF since DL 779 → no fills on today's config.
Sizes (trading_config.json): X = invest × 0.24375 × lev — HT 0.75 × 8× · WILLY 0.75 × 5× · EXH 0.5 × 5× · DIST 0.75 × 8× (DL 792) ·
FLATBASE 0.2 × 1× (DL 780) · ENCORE 0.75 × 5× (DL 783). %/day = calendar-day compound over EVERY day 11-18 → 12-21, r_d = Σ net × X ÷ 100 on
the close day (open day for re-priced sets). Slots / shared book not re-simulated. Operator-closed fills out.
Usage: venv/bin/python -I scripts/B31_TODAY_STACK_2026-12-22.py <orders export> [dist_batch.pkl]"""
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = .24375
X = dict(FRENZY_WILLY_HT=.75 * B * 8, FRENZY_WILLY=.75 * B * 5, EXHAUSTION_SHORT=.5 * B * 5, DISTRIBUTION_SHORT=.75 * B * 8,
         FLATBASE_SHORT=.2 * B * 1, ENCORE_LONG=.75 * B * 5)
ORDER = list(X)
D0, D1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-21")
MANUAL = ("MANUAL", "EXTERNAL_CLOSE")


def booked_after(o, s, after):
    g = o[(o.entry_strategy == s) & (o.status == "CLOSED") & (o.o > after)]
    g = g[~g.close_reason.astype(str).str.startswith(MANUAL)]
    return pd.DataFrame(dict(s=s, pair=g.pair, o=g.o, net=pd.to_numeric(g.pnl_percentage, errors="coerce"), src="booked"))


def build(exp, dist_pkl):
    o = pd.read_csv(exp, low_memory=False)
    o["o"] = pd.to_datetime(o.opened_at.astype(str).str[:19])
    parts = []
    h = pd.read_csv(os.path.join(R, "reports", "HT_GAP_ENTRY_2026-12-21_data", "fills.csv"))
    h = h[h.block == "batch"]
    blk = (h.P0 > -1.0) & (h.P0 <= -0.5)
    parts.append(pd.DataFrame(dict(s="FRENZY_WILLY_HT", pair=h.pair, o=pd.to_datetime(h.t, unit="ms"), net=h.today, src="re-priced", blk=np.where(blk, "PREMIUM_GAP", ""))))
    d = pd.read_pickle(dist_pkl)
    d = d[d.s == "DISTRIBUTION_SHORT"]
    parts.append(pd.DataFrame(dict(s="DISTRIBUTION_SHORT", pair=d.pair, o=d.o, net=d.M_TRAIL, src="re-priced (trail)")))
    e = pd.read_pickle(os.path.join(R, "reports", "EXH_TP6_2026-12-19_data", "batch.pkl"))
    eo = pd.to_datetime(e.te, unit="ms")
    parts.append(pd.DataFrame(dict(s="EXHAUSTION_SHORT", pair=e.pair, o=eo, net=e.tp6, src="re-priced (TP 6)")))
    parts.append(booked_after(o, "EXHAUSTION_SHORT", eo.max()))
    t = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-15_data", "today_stack.csv"), parse_dates=["o"])
    t = t[t.blk.fillna("") == ""]
    cut = pd.Timestamp("2026-12-15 11:00")
    for s in ("FRENZY_WILLY", "FLATBASE_SHORT", "ENCORE_LONG"):
        k = t[t.s == s]
        parts.append(pd.DataFrame(dict(s=s, pair=k.pair, o=k.o, net=k.net, src="B30 today's stack")))
        parts.append(booked_after(o, s, max(cut, k.o.max() if len(k) else cut)))
    a = pd.concat(parts, ignore_index=True)
    a["blk"] = a.blk.fillna("")
    a = a[(a.o >= D0) & (a.o < D1 + pd.Timedelta(days=1))]
    return a, o


def risk(g, X_):
    days = pd.date_range(D0, D1, freq="D")
    r = pd.Series(g.net.values * X_ / 100, index=g.o.dt.floor("D")).groupby(level=0).sum().reindex(days, fill_value=0.0)
    e = np.r_[1.0, (1 + r.values).cumprod()]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100, e[-1]


def main(exp, dist_pkl):
    a, o = build(exp, dist_pkl)
    L = [f"# B31 per sleeve on today's filters + sizes — {D0:%m-%d} → {D1:%m-%d} ({(D1 - D0).days + 1} calendar days) · export {os.path.basename(exp)}", "",
         "| sleeve | size (X) | fills kept (blocked today) | WR | avg %/fill | Σ % | %/day | max DD | worst day | sources |", "|---|---|---|---|---|---|---|---|---|---|"]
    book = []
    for s in ORDER:
        g = a[a.s == s]
        k = g[g.blk == ""]
        z = risk(k, X[s])
        book.append(k.assign(acct=k.net * X[s] / 100))
        L.append(f"| {s} | {X[s]:.3f} | {len(k)} ({int((g.blk != '').sum())}) | {np.mean(k.net > 0):.0%} | {k.net.mean():+.2f} | {k.net.sum():+.1f} | "
                 f"{z[0]:+.2f} | {z[1]:.1f} | {z[2]:.1f} | {', '.join(f'{x} {n}' for x, n in k.src.value_counts().items())} |")
    bk = pd.concat(book)
    days = pd.date_range(D0, D1, freq="D")
    r = bk.groupby(bk.o.dt.floor("D")).acct.sum().reindex(days, fill_value=0.0)
    e = np.r_[1.0, (1 + r.values).cumprod()]
    L.append(f"| **BOOK** | — | {len(bk)} | {np.mean(bk.net > 0):.0%} | — | — | **{(e[-1] ** (1 / len(days)) - 1) * 100:+.2f}** | "
             f"{(e / np.maximum.accumulate(e) - 1).min() * 100:.1f} | {r.min() * 100:.1f} | $5,000 → ${5000 * e[-1]:,.0f} |")
    L += ["", "Share of the book's gain by sleeve (Σ account %): " + " · ".join(f"{s} {g.acct.sum() * 100:+.1f}" for s, g in bk.groupby("s")), "",
          "NOSPOT_SHORT: OFF on today's config (DL 779) — not counted. Blocked today: " +
          "; ".join(f"{r.s} {r.pair} {r.o:%m-%d} ({r.blk}, {r.net:+.2f})" for r in a[a.blk != ""].itertuples())]
    out = os.path.join(R, "reports", "B31_TODAY_STACK_2026-12-22_data")
    os.makedirs(out, exist_ok=True)
    a.to_csv(os.path.join(out, "today_stack.csv"), index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
