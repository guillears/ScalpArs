#!/usr/bin/env python3
"""HT_ZONE_BTC1H (2026-12-20, research only, DECISION_LOG 799) — the shallow-dip zone (0.7–1.4 % under the spike high) × BTC's return over the
hour before the fill (DOWN = ≤ 0): its effect in the master, the current batch and the backtest, and HT before → after if the zone-DOWN fills
were refused (one size, today's HT 0.75 × 8× ≈ 1.46 of the account per 1 % fill; DCR over every calendar day, max DD, worst day).
Real = the 12-10 cohort (real_feats.pkl, crash-kept, re-priced at today's exit; master B25–B27 / batch B28 + post) + the HT fills after 12-10
as traded (newest orders export via sweep_separators.load_real; BTC 1 h from the scout BTC 5m cache, scout_b1h_negflank.load_btc).
Run: venv/bin/python -I scripts/HT_ZONE_BTC1H_2026-12-20.py"""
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
X = 0.75 * 8 * 0.9140625 / (0.75 * 5)          # account % per 1 % fill at HT 0.75 × 8× (0.75 × 5× = 0.914)
NEW_AFTER = "2026-12-10T08:56"


def s(x):
    return f"{len(x):3d} · {x.W.mean() if len(x) else 0:4.0%} · {x.net.mean() if len(x) else 0:+5.2f}" if len(x) else "  0"


def path(x, start, end, keep):
    days = pd.date_range(start, end, freq="D")
    r = pd.Series(0.0, index=days)
    for c, p in zip(x[keep].c, x[keep].net):
        c = pd.Timestamp(c).floor("D")
        if c in r.index:
            r[c] += p * X / 100
    e = np.cumprod(1 + r.values)
    return f"DCR {(e[-1] ** (1 / len(r)) - 1) * 100:+.3f} %/d · max DD {(e / np.maximum.accumulate(e) - 1).min() * 100:5.1f} % · worst day {r.min() * 100:5.1f} %"


def block(nm, x, start, end):
    zd = ((x.dip > Z.ZLO) & (x.dip <= Z.ZHI) & (x.b <= 0)).values
    print(f"  {nm}: all {len(x)} · {path(x, start, end, np.ones(len(x), bool))}\n  {'':{len(nm)}}  refuse zone-DOWN ({zd.sum()}): {len(x) - zd.sum()} · {path(x, start, end, ~zd)}")


def main():
    B, Rl = Z.load()
    B = B.assign(dip=B.w_dip, b=B.b_ret1h, c=pd.to_datetime(B.tc, unit="ms"))
    print("BACKTEST (12-10, today's stack + exit, crash-kept) — zone 0.7–1.4 % split by BTC 1 h")
    for yr in (2025, 2026):
        b = B[B.yr == yr]; z = b[(b.dip > Z.ZLO) & (b.dip <= Z.ZHI)]
        print(f"  {yr}: zone DOWN {s(z[z.b <= 0])} | zone UP {s(z[z.b > 0])} | dip > 1.4 DOWN {s(b[(b.dip > Z.ZHI) & (b.b <= 0)])} | dip > 1.4 UP {s(b[(b.dip > Z.ZHI) & (b.b > 0)])}")
    for yr, a, e in ((2025, "2025-01-01", "2025-12-31"), (2026, "2026-01-01", "2026-11-17")):
        block(f"HT {yr}", B[B.yr == yr], a, e)
    # real
    Rl = Rl.assign(dip=Rl.w_dip, b=Rl.b_ret1h, c=pd.to_datetime(Rl.tc, unit="ms"), grp=np.where(Rl.src == "master", "master", "batch"))
    d = S.load_real("FRENZY_WILLY_HT")
    d = d[d.opened_at > NEW_AFTER].copy()
    o_ms = (pd.to_datetime(d.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    m5, _d1, notes = NF.load_btc(int(o_ms.max()) if len(d) else None, int(time.time() * 1000), fetch=True)
    d = d.assign(net=d.pnl_percentage, W=d.pnl_percentage > 0, dip=[HZ.dip_of(r) for r in d.itertuples()], b=[HZ.btc_ret1h(m, m5) for m in o_ms],
                 c=pd.to_datetime(d.closed_at.astype(str).str[:19]), grp="batch")
    a = pd.concat([Rl[["pair", "net", "W", "dip", "b", "c", "grp"]].assign(o=pd.to_datetime(Rl.te, unit="ms")),
                   d[["pair", "net", "W", "dip", "b", "c", "grp"]].assign(o=pd.to_datetime(d.opened_at))], ignore_index=True)
    print(f"\nREAL (crash-kept, today's exit) — {len(a)} fills · BTC 1 h unreadable {a.b.isna().sum()}" + (f" · notes: {'; '.join(notes)}" if notes else ""))
    for nm, x in (("master B25–B27", a[a.grp == "master"]), ("current batch (B28 → 12-20)", a[a.grp == "batch"])):
        z = x[(x.dip > Z.ZLO) & (x.dip <= Z.ZHI)]
        print(f"  {nm}: zone DOWN {s(z[z.b <= 0])} | zone UP {s(z[z.b > 0])} | dip > 1.4 {s(x[x.dip > Z.ZHI])}")
        for r in z.sort_values("o").itertuples():
            print(f"     {r.o:%m-%d %H:%M} {r.pair:12s} dip {r.dip:.2f} · BTC 1 h {r.b:+.2f} % · net {r.net:+.2f}")
    block("master", a[a.grp == "master"], "2026-10-30", "2026-11-15")
    block("batch", a[a.grp == "batch"], "2026-11-18", "2026-12-20")


if __name__ == "__main__":
    main()
