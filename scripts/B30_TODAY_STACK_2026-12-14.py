#!/usr/bin/env python3
"""B30 batch (11-18 → 12-14) per sleeve on TODAY's filters + TODAY's sizes (research only, no bot change).

Per sleeve, each closed fill of the 12-14 11:43 orders export (exports_archive/) is judged with the filters armed today; a fill whose rules
did not change since it opened keeps its booked %. Sources (all built and reviewed earlier; this script only joins them):
  EXH    fills ≤ the 12-12 18:16 export: reports/TP45_RECHECK_2026-12-12_fills.csv (kept = the B29_EXH_WL today's-stack set incl. DL 650 / 694,
         'today' = re-priced on today's TP 7 exit) · E2 (DL 747) re-judged on EVERY fill opened before its deploy (2026-12-12 20:46 UTC) with the
         engine's own services.exhaustion.e2_features / e2_block on futures 5m klines (FRENZY universe only; unreadable → kept, fail-open)
         · later fills: booked (the live engine already ran every filter).
  DIST   reports/TP45_RECHECK_2026-12-12_fills.csv (kept = B29_DIST_WL set incl. DL 586 RSI1h / DL 651) · later fills: booked (Exit B unchanged).
  HT / WILLY  fills ≤ the 12-11 13:20 export: reports/B29_HT_WILLY_QUICKTP_2026-12-11_data/cohort.csv (B28 today's stack + MARKET_CRASH DL 693
         removed; HT exit re-walked at +6 / −4) · later fills booked.
  FB     scripts/today_stack_723.fb_today_stack (FUNDING_ABOVE_BASE live cut, every fill re-walked on today's net TP +5 / price stop +10,
         the 3 HH re-admits of DL 692 from the pin).
  ENCORE reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv (fade exit DL 689) minus MARKET_CRASH (DL 693, crash_multi_state.pkl) · later booked.
  NOSPOT booked (paper since 12-11, its rules unchanged).
Sizes (today, trading_config.json): X = invest × 0.24375 × lev — EXH / DIST / NOSPOT 0.5 × 5× · WILLY 0.75 × 5× · HT 0.75 × 8× (DL 717) ·
FB 0.2 × 5× · ENCORE 0.3 × 5×. DCR = calendar-day compound over every day 11-18 → 12-14 (r_d = Σ net × X ÷ 100 on the close day).
Slots / the shared book are not re-simulated.  Usage: venv/bin/python -I scripts/B30_TODAY_STACK_2026-12-14.py <orders export>"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
from services import exhaustion as EX  # noqa: E402

OUT = os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data")
os.makedirs(OUT, exist_ok=True)
HR = 3_600_000
X = dict(EXHAUSTION_SHORT=.5 * .24375 * 5, DISTRIBUTION_SHORT=.5 * .24375 * 5, NOSPOT_SHORT=.5 * .24375 * 5, FRENZY_WILLY=.75 * .24375 * 5,
         FRENZY_WILLY_HT=.75 * .24375 * 8, FLATBASE_SHORT=.2 * .24375 * 5, ENCORE_LONG=.3 * .24375 * 5)
ORDER = ["FRENZY_WILLY_HT", "FRENZY_WILLY", "EXHAUSTION_SHORT", "DISTRIBUTION_SHORT", "FLATBASE_SHORT", "ENCORE_LONG", "NOSPOT_SHORT"]
E2_DEPLOY = pd.Timestamp("2026-12-12 20:46")
CUT_TP45 = pd.Timestamp("2026-12-12 18:16")
CUT_HT = pd.Timestamp("2026-12-11 13:20")
CUT_B28 = pd.Timestamp("2026-12-09 12:00")
D0, D1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-14")
key = lambda p, o: f"{p}|{str(o).replace('T', ' ')[:16]}"


def dcr(net, cl, x):
    days = pd.date_range(D0, D1)
    r = pd.Series(np.asarray(net, float) * x / 100).groupby(pd.to_datetime(pd.Series(list(cl))).dt.normalize().values).sum()
    r = r.reindex(days).fillna(0.0)
    e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100, r


def e2_judge(rows):
    """E2 zone for EXH fills opened before the DL 747 deploy (engine functions, futures 5m)."""
    import scout_long_stop4 as LS
    import json
    from types import SimpleNamespace
    th = SimpleNamespace(**json.load(open(os.path.join(R, "trading_config.json"))))
    bud, now, out = LS.Budget(), int(time.time() * 1000), {}
    cache = os.path.join(OUT, "k5m")
    os.makedirs(cache, exist_ok=True)
    for r in rows.itertuples():
        T = int(pd.Timestamp(r.o).value // 10**6) // 300_000 * 300_000
        bars = LS.fapi_klines(r.pair, "5m", T - 24 * HR - 300_000, 300, bud, cache, now, fetch=True) or []
        bars = [b for b in bars if b[0] + 300_000 <= T]
        run, age = EX.e2_features(bars, T)
        uni = getattr(r, "entry_exh_universe", None)
        uni = "FRENZY" if (uni is None or (isinstance(uni, float) and np.isnan(uni)) or str(uni).strip() == "") else str(uni).upper()
        blk = EX.e2_block(run, age, "WIDE" if "WIDE" in uni else "FRENZY", th)
        out[r.k] = (run, age, blk)
    return out


def main(path):
    o = pd.read_csv(path, low_memory=False)
    o = o[o.status == "CLOSED"].copy()
    o["o"] = pd.to_datetime(o.opened_at.str[:19]); o["cl"] = pd.to_datetime(o.closed_at.str[:19])
    o["s"] = o.entry_strategy; o["booked"] = pd.to_numeric(o.pnl_percentage, errors="coerce")
    o["k"] = [key(p, t) for p, t in zip(o.pair, o.o)]
    rows, blocked = [], []

    # ── EXH / DIST
    T45 = pd.read_csv(os.path.join(R, "reports", "TP45_RECHECK_2026-12-12_fills.csv"))
    T45["k"] = [key(p, t) for p, t in zip(T45.pair, T45.opened_at)]
    t45 = T45.set_index("k")
    ex = o[o.s == "EXHAUSTION_SHORT"].copy()
    e2 = e2_judge(ex[ex.o < E2_DEPLOY])
    for r in o[o.s.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT"])].itertuples():
        net, blk = r.booked, ""
        if r.o <= CUT_TP45:
            if r.k in t45.index:
                q = t45.loc[r.k]
                net = q.today if pd.notna(q.today) else r.booked
                blk = "" if bool(q.kept) else "TODAY_FILTERS_B29"
            else:
                blk = "UNMATCHED"
        if r.s == "EXHAUSTION_SHORT" and not blk and r.k in e2 and e2[r.k][2][0]:
            blk = "E2"
        rows.append(dict(s=r.s, pair=r.pair, o=r.o, cl=r.cl, booked=r.booked, net=net, blk=blk))

    # ── HT / WILLY
    H = pd.read_csv(os.path.join(R, "reports", "B29_HT_WILLY_QUICKTP_2026-12-11_data", "cohort.csv"))
    H = H[H.blk.isin(["B28", "B29"])]
    H["k"] = [key(p, t) for p, t in zip(H.pair, H.op)]
    hk = H.set_index("k")
    for r in o[o.s.isin(["FRENZY_WILLY", "FRENZY_WILLY_HT"])].itertuples():
        net, blk = r.booked, ""
        if r.o <= CUT_HT:
            if r.k in hk.index:
                net = float(hk.loc[r.k].net) if pd.notna(hk.loc[r.k].net) else r.booked
            else:
                blk = "TODAY_FILTERS_B28/CRASH"
        rows.append(dict(s=r.s, pair=r.pair, o=r.o, cl=r.cl, booked=r.booked, net=net, blk=blk))
    adm = H[(H.src != "fill")]
    for r in adm.itertuples():
        rows.append(dict(s=r.s, pair=r.pair, o=pd.Timestamp(r.op), cl=pd.Timestamp(r.cl), booked=np.nan, net=r.net, blk="", note="admitted"))

    # ── ENCORE
    B = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "today_stack.csv"))
    B["k"] = [key(p, t) for p, t in zip(B.pair, B.op)]
    bk = B.set_index("k")
    CR = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "crash_multi_state.pkl"))
    crt = np.asarray(CR.index.values, "int64"); crv = CR.crash.values.astype(bool)

    def crash(t):
        h = (int(t) // HR) * HR - HR
        return False if (h > crt[-1] or h < crt[0]) else bool(crv[np.searchsorted(crt, h, side="right") - 1])
    for r in o[o.s == "ENCORE_LONG"].itertuples():
        net, blk = r.booked, ""
        if r.o <= CUT_B28 and r.k in bk.index:
            q = bk.loc[r.k]; net = q.net
            blk = q.blk if isinstance(q.blk, str) else ""
            if not blk and crash(pd.Timestamp(r.o).value // 10**6):
                blk = "MARKET_CRASH"
        rows.append(dict(s=r.s, pair=r.pair, o=r.o, cl=r.cl, booked=r.booked, net=net, blk=blk))

    # ── FLATBASE
    import today_stack_723 as TS
    fb = o[o.s == "FLATBASE_SHORT"].copy()
    fb["pct"] = fb.booked
    T, info = TS.fb_today_stack(fb)
    Tb = T[T.block == "batch"]
    for r in Tb.itertuples():
        cl = pd.to_datetime(r.tx, unit="ms") if pd.notna(r.tx) else pd.NaT
        rows.append(dict(s="FLATBASE_SHORT", pair=r.pair, o=pd.Timestamp(r.o), cl=cl, booked=np.nan, net=r.net, blk="",
                         note="HH re-admit" if pd.isna(getattr(r, "ro", pd.NaT)) else ""))
    for p, t, why in info["blocked"]:
        rows.append(dict(s="FLATBASE_SHORT", pair=p, o=pd.Timestamp(t), cl=pd.NaT, booked=np.nan, net=np.nan, blk=str(why)))
    fb_pending = info["pending"]

    # ── NOSPOT
    for r in o[o.s == "NOSPOT_SHORT"].itertuples():
        rows.append(dict(s=r.s, pair=r.pair, o=r.o, cl=r.cl, booked=r.booked, net=r.booked, blk=""))

    P = pd.DataFrame(rows)
    P["X"] = P.s.map(X)
    P.to_csv(os.path.join(OUT, "today_stack.csv"), index=False)
    # booked (as traded) for every real fill, by sleeve
    out = []
    for s in ORDER + ["ALL"]:
        g = o if s == "ALL" else o[o.s == s]
        k = P[(P.blk.fillna("") == "") & P.net.notna()] if s == "ALL" else P[(P.s == s) & (P.blk.fillna("") == "") & P.net.notna()]
        for lab, net, cl, x in (("as traded", g.booked, g.cl, g.s.map(X)), ("today's filters + size", k.net, k.cl, k.X)):
            net = np.asarray(net, float)
            if not len(net):
                out.append(dict(sleeve=s, step=lab, N=0)); continue
            r = pd.Series(net * np.asarray(x, float) / 100).groupby(pd.to_datetime(pd.Series(list(cl))).dt.normalize().values).sum()
            r = r.reindex(pd.date_range(D0, D1)).fillna(0.0)
            e = np.r_[1.0, (1 + r).cumprod().values]
            out.append(dict(sleeve=s, step=lab, N=len(net), WR=f"{(net > 0).mean():.0%}", avg=round(net.mean(), 2), sum_pct=round(net.sum(), 1),
                            acct_pct=round((net * np.asarray(x, float)).sum(), 1),
                            DCR=round((e[-1] ** (1 / len(r)) - 1) * 100, 3), maxDD=round((e / np.maximum.accumulate(e) - 1).min() * 100, 1),
                            worst_day=round(r.min() * 100, 1)))
    Tt = pd.DataFrame(out)
    Tt.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(Tt.to_string(index=False))
    print("\nblocked by today's filters:")
    print(P[P.blk.fillna("") != ""].groupby(["s", "blk"]).agg(N=("pair", "size"), avg=("net", "mean"), sum=("net", "sum")).round(2).to_string())
    print("\nE2 judged:", len(e2), "· blocked", sum(1 for v in e2.values() if v[2][0]), "· unread", sum(1 for v in e2.values() if v[0] is None))
    print("FB pending:", fb_pending)
    print("unmatched:", P[P.blk == "UNMATCHED"][["s", "pair", "o"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
