#!/usr/bin/env python3
"""B30 (11-18 → 12-14) TP 4 % / TP 5 % for EXH and DIST — the DL 732 re-check re-run on the 12-14 export, kept = B30 today's stack (reports/B30_TODAY_STACK_2026-12-14_data/today_stack.csv), totals added (operator 12-14: "the gave back is huge … what would have been the results with TP 4 % or 5 %? before and after in current batch"). Original (operator 12-12 18:16: "re evaluate EXH and DIST TP levels of 4% and 5% … something is wrong
… re check it again"). Research only. ONE independent walker for both sleeves and every cohort: scout_dist_tp_shadow.walk_x (1m bars from
the minute after the fill, the REAL fill price, the fill's own stamped stop first on a bar touching both, maker TP ≥ 0.05 % through, 24 h,
modelled slip, entry leg per DL 584, no funding). TODAY = today's TP for every fill (row_levels: EXH stamps above today's cap 7 — 9 TP-10-era fills — are walked at 7; DIST min(20 × ATR, 10)); TP X only when X < it. Parity = today-walk vs booked.
Cohorts: ① ALL fills as traded (no filter re-applied) · ② today's filters (EXH: the B29_EXH_WL kept set + every later fill; DIST: the
B29_DIST_WL kept set + every later fill) · each for B28 (opened ≤ 2026-12-09 12:29) and the whole batch.
Usage: venv/bin/python -I scripts/TP45_RECHECK_2026-12-12.py <orders export csv>"""
import os, sys
from types import SimpleNamespace
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
import scout_dist_tp_shadow as DT          # noqa: E402
import scout_long_stop4 as LS              # noqa: E402
from services import exhaustion as EX      # noqa: E402
from services import distribution as DI    # noqa: E402

B28_END = pd.Timestamp("2026-12-09 12:29")
X1 = 0.5 * 0.24375 * 5
TH = SimpleNamespace(**DT._thresholds())
rng = np.random.default_rng(45)


def boot(dl, day, B=4000):
    dl = np.asarray(dl, float); u, inv = np.unique(np.asarray(day), return_inverse=True)
    s, n = np.bincount(inv, dl), np.bincount(inv)
    m = [s[k].sum() / n[k].sum() for k in (rng.integers(0, len(u), len(u)) for _ in range(B))]
    return np.percentile(m, [5, 95])


def dcr(closeday, pct, d0, d1):
    r = pd.Series(np.asarray(pct, float) * X1 / 100).groupby(pd.to_datetime(pd.Series(closeday).values).normalize()).sum()
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize())
    return (np.prod([1 + r.get(d, 0.0) for d in days]) ** (1 / len(days)) - 1) * 100


def main(path):
    a = pd.read_csv(path, low_memory=False)
    a = a[(a.status == "CLOSED") & a.entry_strategy.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT"])].copy()
    a["o"] = pd.to_datetime(a.opened_at); a["c"] = pd.to_datetime(a.closed_at, format="mixed")
    now = int(pd.Timestamp.now("UTC").value // 10**6); bud = LS.Budget(); rows = []
    for r in a.sort_values("o").itertuples():
        exh = r.entry_strategy == "EXHAUSTION_SHORT"
        tp0, sl = (EX.row_levels(r, TH) if exh else DI.row_levels(r, TH))
        slip = DT._f(getattr(r, "entry_exh_model_slip_pct" if exh else "entry_dist_model_slip_pct", None)) or 0.0
        es = EX.entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), DT._f(getattr(r, "entry_depth_walk_pct", None)))
        te = int((r.o - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)); E = float(r.entry_price)
        bars = DT.fetch_bars(r.pair, te, now, bud)
        w0, v0, _ = DT.walk_x(bars, E, te, tp0, sl, slip, es) if bars else ("UNPRICED", np.nan, None)
        rec = dict(sleeve="EXH" if exh else "DIST", pair=r.pair, opened_at=r.opened_at, o=r.o, c=r.c, booked=r.pnl_percentage,
                   reason=r.close_reason, tp0=tp0, sl=sl, today_why=w0, today=v0)
        for x in (4.0, 5.0):
            wx, vx, _ = DT.walk_x(bars, E, te, x, sl, slip, es) if (bars and x < tp0) else (w0, v0, None)
            rec[f"tp{x:g}"], rec[f"tp{x:g}_why"] = vx, wx
        rows.append(rec)
    D = pd.DataFrame(rows)
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"))
    P = P[P.s.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT"])]
    blk = set(zip(P[P.blk.fillna("") != ""].pair, P[P.blk.fillna("") != ""].o.astype(str).str[:16]))
    D["kept"] = [(p, str(o)[:16]) not in blk for p, o in zip(D.pair, D.o)]
    D.to_csv(os.path.join(R, "reports", "TP45_B30_2026-12-14_fills.csv"), index=False)
    out = []
    for s in ("EXH", "DIST"):
        for coh, cm in (("all as traded", None), ("today's filters", "kept")):
            for span, sm in (("B28", D.o <= B28_END), ("whole batch", D.o == D.o)):
                m = (D.sleeve == s) & sm & (D[cm] if cm else True) & D.today.notna()
                g = D[m]
                if not len(g):
                    continue
                d0, d1 = "2026-11-18", ("2026-12-09" if span == "B28" else "2026-12-14")
                base = dict(sleeve=s, cohort=coh, span=span, N=len(g), parity=float(np.median(np.abs(g.today - g.booked))),
                            booked_avg=g.booked.mean(), WR_today=(g.today > 0).mean() * 100, avg_today=g.today.mean(),
                            dcr_today=dcr(g.c, g.today, d0, d1), total_today=g.today.sum())
                for x in (4, 5):
                    dl = (g[f"tp{x}"] - g.today).values
                    lo, hi = boot(dl, g.o.dt.normalize().values)
                    out.append({**base, "TP": x, "WR_after": (g[f"tp{x}"] > 0).mean() * 100, "avg_after": g[f"tp{x}"].mean(),
                                "dcr_after": dcr(g.c, g[f"tp{x}"], d0, d1), "total_after": g[f"tp{x}"].sum(), "d_avg": dl.mean(), "ci90": f"{lo:+.2f} … {hi:+.2f}",
                                "saved": int(((g.today < 0) & (dl > 1e-9)).sum()), "saved_sum": dl[(g.today < 0).values & (dl > 1e-9)].sum(),
                                "cut": int(((g.today > 0) & (dl < -1e-9)).sum()), "cut_sum": dl[(g.today > 0).values & (dl < -1e-9)].sum()})
    T = pd.DataFrame(out); T.to_csv(os.path.join(R, "reports", "TP45_B30_2026-12-14_summary.csv"), index=False)
    pd.set_option("display.width", 260)
    print(T.round(2).to_string(index=False))
    print("\nunpriced:", int(D.today.isna().sum()), "· kept EXH", int(D[(D.sleeve == "EXH")].kept.sum()), "of", int((D.sleeve == "EXH").sum()),
          "· kept DIST", int(D[(D.sleeve == "DIST")].kept.sum()), "of", int((D.sleeve == "DIST").sum()))


if __name__ == "__main__":
    main(sys.argv[1])
