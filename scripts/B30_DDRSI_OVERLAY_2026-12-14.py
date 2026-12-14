#!/usr/bin/env python3
"""B30 batch + the operator's local day, BEFORE → AFTER the BTC drawdown × BTC 5m RSI block (EXH DL 760 + NOSPOT DL 761). Research only.
Input: reports/B30_TODAY_STACK_2026-12-14_data/today_stack.csv (scripts/B30_TODAY_STACK_2026-12-14.py on the same export) + the export's stamps.
Zone = BTC's LAST CLOSED daily close ≤ −20 % under its 30-day high (futures 1d) ∧ the fill's entry_btc_rsi_closed ≥ 60 (EXH: FRENZY universe only,
as the engine; NOSPOT: both). DCR = calendar-day compound (UTC close day), today's sizes. 'Today' = the operator's local day (UTC−3).
Usage: venv/bin/python -I scripts/B30_DDRSI_OVERLAY_2026-12-14.py <orders export>"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DD, RSI = -20.0, 60.0
ORDER = ["FRENZY_WILLY_HT", "FRENZY_WILLY", "EXHAUSTION_SHORT", "DISTRIBUTION_SHORT", "FLATBASE_SHORT", "ENCORE_LONG", "NOSPOT_SHORT"]


def btc_prev_dd30():
    k = pd.DataFrame(json.load(urllib.request.urlopen("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=120", timeout=30))).iloc[:, :5].astype(float)
    k.columns = ["t", "o", "h", "l", "c"]
    k.index = pd.to_datetime(k.t, unit="ms")
    return ((k.c / k.h.rolling(30).max() - 1) * 100).shift(1)


def stats(d, d0, d1):
    if not len(d):
        return dict(N=0, WR="—", avg=np.nan, sum=0.0, DCR=0.0, maxDD=0.0, worst=0.0)
    days = pd.date_range(d0, d1)
    r = (d.net * d.X / 100).groupby(pd.to_datetime(d.cl).dt.normalize()).sum().reindex(days).fillna(0.0)
    e = np.r_[1.0, (1 + r).cumprod().values]
    return dict(N=len(d), WR=f"{(d.net > 0).mean() * 100:.0f}%", avg=round(d.net.mean(), 2), sum=round(d.net.sum(), 1),
                DCR=round((e[-1] ** (1 / len(days)) - 1) * 100, 3), maxDD=round((e / np.maximum.accumulate(e) - 1).min() * 100, 1),
                worst=round(min(r.min(), 0) * 100, 1))


def main(export):
    t = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"))
    t = t[t.blk.isna()].copy()                                         # kept on today's stack
    o = pd.read_csv(export, low_memory=False)
    o["o"] = pd.to_datetime(o.opened_at).dt.strftime("%Y-%m-%d %H:%M:%S")
    st = o[["pair", "o", "entry_btc_rsi_closed", "entry_btc_off30d_high_pct", "entry_exh_universe"]].drop_duplicates(["pair", "o"])
    t["o"] = pd.to_datetime(t.o).dt.strftime("%Y-%m-%d %H:%M:%S")
    t = t.merge(st, on=["pair", "o"], how="left")
    dd = btc_prev_dd30()
    t["dd"] = pd.to_datetime(t.o).dt.normalize().map(dd)
    sl = t.s.isin(["EXHAUSTION_SHORT", "NOSPOT_SHORT"])
    uni_ok = (t.s == "NOSPOT_SHORT") | (t.entry_exh_universe.fillna("FRENZY").astype(str).str.upper() == "FRENZY")
    t["zone"] = sl & uni_ok & (t.dd <= DD + 1e-9) & (t.entry_btc_rsi_closed >= RSI - 1e-9)
    t["unread"] = sl & (t.dd.isna() | t.entry_btc_rsi_closed.isna())
    d0, d1 = pd.to_datetime(t.cl).min().normalize(), pd.to_datetime(t.cl).max().normalize()
    print(f"export {os.path.basename(export)} · kept fills {len(t)} · closes {d0:%m-%d} → {d1:%m-%d} UTC · EXH/NOSPOT unscored (fail-open, kept) {int(t.unread.sum())}")
    loc = pd.to_datetime(t.cl) - pd.Timedelta(hours=3)
    today = loc.dt.normalize().max()
    for name, part, a, b in (("BATCH 11-18 → 12-14", t, d0, d1), (f"TODAY (local {today:%m-%d}, UTC−3)", t[loc.dt.normalize() == today], None, None)):
        rows = []
        for s in ORDER + ["ALL"]:
            p = part if s == "ALL" else part[part.s == s]
            if not len(p) and s != "ALL":
                continue
            aa = a if a is not None else pd.to_datetime(p.cl).min().normalize() if len(p) else today
            bb = b if b is not None else aa
            be, af = stats(p, aa, bb), stats(p[~p.zone], aa, bb)
            rows.append(dict(sleeve=s, blocked=int(p.zone.sum()), blocked_sum=round(p[p.zone].net.sum(), 1),
                             before=f"{be['N']} · {be['WR']} · {be['avg']:+.2f} · Σ {be['sum']:+.1f}",
                             after=f"{af['N']} · {af['WR']} · {af['avg']:+.2f} · Σ {af['sum']:+.1f}" if af['N'] else "0",
                             DCR=f"{be['DCR']:+.3f} → {af['DCR']:+.3f}", maxDD=f"{be['maxDD']} → {af['maxDD']}", worst_day=f"{be['worst']} → {af['worst']}"))
        print(f"\n== {name} (N · WR · avg %/fill · Σ %; DCR / maxDD / worst day at today's sizes) ==")
        print(pd.DataFrame(rows).to_string(index=False))
    z = t[t.zone]
    print("\nblocked fills by sleeve × UTC day (N · Σ %):")
    print(z.assign(day=pd.to_datetime(z.o).dt.strftime("%m-%d")).groupby(["s", "day"]).net.agg(["count", "sum"]).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
