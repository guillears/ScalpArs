#!/usr/bin/env python3
"""DIST momentum trail at HT size — whole-account before → after (pre-registered: reports/DIST_TRAIL_HT_2026-12-19_PREREG.md). Research only.
Usage: venv/bin/python -I scripts/DIST_TRAIL_HT_2026-12-19.py <orders export>"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
O = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
W = os.path.join(R, "reports", "SHORT_WILLY_EXIT_2026-12-19_data")
OUT = os.path.join(R, "reports", "DIST_TRAIL_HT_2026-12-19.md")
DAY = 86_400_000
SLOT, BOOK = 0.24375, 4
CFG = {"FRENZY_WILLY_HT": (0.75, 8), "FRENZY_WILLY": (0.75, 5), "EXHAUSTION_SHORT": (0.5, 5), "DISTRIBUTION_SHORT": (0.5, 5),
       "ENCORE_LONG": (0.75, 5), "FLATBASE_SHORT": (0.2, 1)}
X0 = {s: i * SLOT * l for s, (i, l) in CFG.items()}
XD_AFTER = 0.75 * SLOT * 8
NAME = {"FRENZY_WILLY_HT": "HT", "FRENZY_WILLY": "WILLY", "EXHAUSTION_SHORT": "EXH", "DISTRIBUTION_SHORT": "DIST", "ENCORE_LONG": "ENCORE", "FLATBASE_SHORT": "Flatbase"}
L = []
say = lambda s="": (print(s), L.append(s))


def stats(r):
    e = np.r_[1, np.cumprod(1 + np.clip(r, -0.99, None))]
    return (e[-1] ** (1 / len(r)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100, e[-1]


def daily(cl_ms, net, x, d0, d1):
    day = pd.to_datetime(np.asarray(cl_ms, "int64"), unit="ms").normalize()
    s = pd.Series(np.asarray(net, float) * np.asarray(x, float) / 100, index=day).groupby(level=0).sum()
    return s.reindex(pd.date_range(d0, d1), fill_value=0.0)


def book_cap(op, cl):
    keep, open_ = [], []
    for i in np.argsort(op, kind="stable"):
        open_ = [c for c in open_ if c > op[i]]
        if len(open_) < BOOK:
            keep.append(i)
            open_.append(cl[i])
    return np.array(sorted(keep), int)


def row(lab, r):
    a, dd, wd, e = stats(r.values)
    return f"| {lab} | {a:+.3f} | {dd:.1f} % | {wd:.1f} % | ${5000 * e:,.0f} |"


def batch(exp):
    P = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"), parse_dates=["o", "cl"])
    o = pd.read_csv(exp, low_memory=False)
    o = o[o.status == "CLOSED"].copy()
    o["o"], o["cl"] = pd.to_datetime(o.opened_at), pd.to_datetime(o.closed_at)
    new = o[o.o > P.o.max()]
    A = pd.concat([P, pd.DataFrame(dict(s=new.entry_strategy, pair=new.pair, o=new.o, cl=new.cl, net=new.pnl_percentage, blk=np.nan))], ignore_index=True)
    A = A[(A.blk.fillna("") == "") & A.s.isin(CFG)].copy()
    A["te"] = A.o.values.astype("datetime64[ms]").astype("int64")
    A["clm"] = A.cl.values.astype("datetime64[ms]").astype("int64")
    Bw = pd.read_pickle(os.path.join(W, "batch.pkl"))
    Bw = Bw[Bw.s == "DISTRIBUTION_SHORT"][["pair", "te", "base", "M_TRAIL", "M_TRAIL|x", "x_base"]]
    A = A.merge(Bw, on=["pair", "te"], how="left")
    D = A.s == "DISTRIBUTION_SHORT"
    say(f"Batch DIST fills {int(D.sum())} · with a trail walk {int(A.M_TRAIL[D].notna().sum())}")
    d0, d1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-19")
    bef = daily(A.clm, A.net, A.s.map(X0), d0, d1)
    net_a = np.where(D, A.M_TRAIL, A.net)
    cl_a = np.where(D, pd.to_numeric(A["M_TRAIL|x"]).fillna(A.clm), A.clm)
    x_a = np.where(D, XD_AFTER, A.s.map(X0))
    aft = daily(cl_a, net_a, x_a, d0, d1)
    say("\n## ① Current batch 11-18 → 12-19 on today's filters (whole account, compounded from $5,000)\n")
    say("| book | %/day | max DD | worst day | $5,000 → |\n|---|---|---|---|---|")
    say(row("BEFORE (today's config)", bef))
    say(row("AFTER (DIST trail at HT size)", aft))
    dd = A[D]
    say(row("DIST alone · before (today's exit, 0.61)", daily(dd.clm, dd.net, X0["DISTRIBUTION_SHORT"], d0, d1)))
    say(row("DIST alone · after (trail, 1.46)", daily(pd.to_numeric(dd["M_TRAIL|x"]).fillna(dd.clm), dd.M_TRAIL, XD_AFTER, d0, d1)))
    say(f"\n12-19 (today) account day: before {bef[pd.Timestamp('2026-12-19')] * 100:+.1f} % → after {aft[pd.Timestamp('2026-12-19')] * 100:+.1f} %")
    w = pd.concat([bef, aft], axis=1, keys=["b", "a"])
    worst = w.b.nsmallest(4)
    say("worst 4 BEFORE days → AFTER: " + " · ".join(f"{d:%m-%d} {w.b[d] * 100:+.1f} → {w.a[d] * 100:+.1f}" for d in worst.index))
    return A



def bt_sleeves():
    b = pd.read_pickle(os.path.join(O, "crash_multi_state.pkl"))
    bt = b.index.values

    def crash_at(ms):
        ms = np.asarray(ms, np.int64)
        i = np.clip(np.searchsorted(bt, (ms // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(bt) - 1)
        return b.crash.values[i] & (ms >= bt[0])
    BT = {}
    h = pd.read_csv(os.path.join(O, "ht_bt_btc.csv"))
    h = h[~crash_at(h.te.values)]
    BT["FRENZY_WILLY_HT"] = (h.te.values, h.xt.values, h.net.values)
    w = pd.read_csv(os.path.join(R, "reports", "BASELINE_TRADES_WILLY_HT_2026-11-18.csv"))
    w = w[(w.sleeve == "FRENZY_WILLY") & ~crash_at(w.entry_ms.values)]
    BT["FRENZY_WILLY"] = (w.entry_ms.values, w.exit_ms.values, w.net.values)
    e = pd.read_csv(os.path.join(O, "exh_combo_bt.csv"))
    e = e[~e.crowd]
    BT["EXHAUSTION_SHORT"] = (e.entry_ms.values, e.xm.values, e.net.values)
    SE = importlib.import_module("ENCORE_EXIT_SEARCH_2026-12-18")
    hi = pd.read_pickle(os.path.join(R, "reports", "ENCORE_PRESS_WINNER_2026-12-18_data", "hi.pkl"))
    hi["era"] = np.where(hi.nm == "OOS", "2021-24", "2025-26")
    en = pd.concat([SE.one(hi[hi.era == x], "TODAY") for x in ("2025-26", "2021-24")])
    BT["ENCORE_LONG"] = (en.ent_t.values, (en.ent_t + en.TODAY_h * 3.6e6).values.astype(np.int64), en.TODAY.values)
    G = pd.read_pickle(os.path.join(W, "bt_DIST.pkl")).dropna(subset=["base", "M_TRAIL"])
    return BT, G


def main(exp):
    say("# DIST momentum trail at HT size — whole account, before → after (2026-12-19)\n")
    say("Pre-registration: `reports/DIST_TRAIL_HT_2026-12-19_PREREG.md` (unchanged). Code: `scripts/DIST_TRAIL_HT_2026-12-19.py`. "
        "BEFORE = today's config · AFTER = DIST exit = momentum trail (arm +0.40 → best − 1 × ATR5m, floor +0.10, own stop, 24 h) at 0.75 × 8× (X 1.46). "
        "Daily compound over every calendar day; $ compounded from $5,000.\n")
    A = batch(exp)
    BT, G = bt_sleeves()
    B0, B1 = pd.Timestamp("2025-02-03"), pd.Timestamp("2026-11-13")
    b0, b1 = B0.value // 10**6, (B1 + pd.Timedelta(days=1)).value // 10**6
    rows = []
    for s, (op, cl, net) in BT.items():
        k = (op >= b0) & (op < b1)
        rows.append(pd.DataFrame(dict(s=s, op=op[k], cl=cl[k], net=net[k], X=X0[s])))
    O_ = pd.concat(rows, ignore_index=True)
    g = G[(G.te >= b0) & (G.te < b1)]
    Db = pd.DataFrame(dict(s="DISTRIBUTION_SHORT", op=g.te.values, cl=g.x_base.values, net=g.base.values, X=X0["DISTRIBUTION_SHORT"]))
    Da = pd.DataFrame(dict(s="DISTRIBUTION_SHORT", op=g.te.values, cl=pd.to_numeric(g["M_TRAIL|x"]).fillna(g.x_base).values, net=g.M_TRAIL.values, X=XD_AFTER))
    say(f"\n## ② Backtest combined book 2025-02-03 → 2026-11-13 (HT · WILLY · EXH · ENCORE · DIST; DIST {len(g)} fills on 1m paths)\n")
    say("| book | %/day | max DD | worst day | $5,000 → |\n|---|---|---|---|---|")
    res = {}
    for lab, D in (("BEFORE", Db), ("AFTER", Da)):
        Aa = pd.concat([O_, D], ignore_index=True)
        unc = daily(Aa.cl, Aa.net, Aa.X, B0, B1)
        K = Aa.iloc[book_cap(Aa.op.values, Aa.cl.values)]
        cap = daily(K.cl, K.net, K.X, B0, B1)
        res[lab] = (stats(unc.values), stats(cap.values), K)
        say(row(f"{lab} · uncapped (every fill)", unc))
        say(row(f"{lab} · live 4-position book", cap))
    for lab, (u, c, K) in res.items():
        dk = K[K.s == "DISTRIBUTION_SHORT"]
        say(f"{lab}: DIST fills kept in the 4-position book {len(dk)} of {len(g)} · share of book fills {len(dk) / len(K) * 100:.0f} %")
    # half-years at equal worst day (DIST alone)
    say("\n## ③ DIST alone per half-year — %/day at the size that keeps that half-year's worst day ≥ −20 % (before vs after)\n")
    h = pd.to_datetime(G.te, unit="ms")
    hy = (h.dt.year.astype(str) + "-H" + np.where(h.dt.month <= 6, "1", "2")).values
    win = 0
    say("| half-year | fills | today: X · %/day | trail: X · %/day |\n|---|---|---|---|")
    for k in sorted(set(hy)):
        gg = G[hy == k]
        d0, d1 = pd.to_datetime(gg.te.min(), unit="ms").normalize(), pd.to_datetime(max(gg.x_base.max(), pd.to_numeric(gg["M_TRAIL|x"]).max()), unit="ms").normalize()
        out = []
        for net, cl in ((gg.base, gg.x_base), (gg.M_TRAIL, pd.to_numeric(gg["M_TRAIL|x"]).fillna(gg.x_base))):
            best = (0.1, -9)
            for X in np.arange(0.1, 3.01, 0.05):
                a, dd, wd, _ = stats(daily(cl, net, X, d0, d1).values)
                if wd < -20:
                    break
                best = (X, a)
            out.append(best)
        win += out[1][1] >= out[0][1]
        say(f"| {k} | {len(gg)} | {out[0][0]:.2f} · {out[0][1]:+.3f} | {out[1][0]:.2f} · {out[1][1]:+.3f} |")
    say(f"trail ≥ today at equal worst day in {win} of {len(set(hy))} half-years")
    # capacity
    o = pd.read_csv(exp, low_memory=False)
    d = o[(o.entry_strategy == "DISTRIBUTION_SHORT") & (o.status == "CLOSED")]
    fill = np.minimum(pd.to_numeric(d.entry_depth_fillable_usd, errors="coerce"), pd.to_numeric(d.entry_depth_exit_fillable_usd, errors="coerce"))
    say("\n## ④ Capacity — DIST fills' stamped book depth (min of entry / exit side) vs the HT-size notional\n")
    for acct in (6000, 10000, 20000, 35000):
        need = acct * XD_AFTER
        say(f"- account ${acct:,}: notional ${need:,.0f} · fillable in full on {(fill >= need).mean() * 100:.0f} % of {fill.notna().sum()} fills "
            f"(median fillable ${fill.median():,.0f})")
    ub, ua = res["BEFORE"], res["AFTER"]
    legs = dict(book_dcr=ua[1][0] >= ub[1][0], book_dd=ua[1][1] >= ub[1][1], book_worst=ua[1][2] >= -20 or ua[1][2] >= ub[1][2],
                unc_all=ua[0][0] >= ub[0][0] and ua[0][1] >= ub[0][1] and (ua[0][2] >= -20 or ua[0][2] >= ub[0][2]),
                halfyears=win >= 4, capacity10k=(fill >= 10000 * XD_AFTER).mean() >= 0.8)
    say("\n## Verdict legs\n" + " · ".join(f"{k} {'✓' if v else '✗'}" for k, v in legs.items()))
    say(f"\n**{'SHIP CANDIDATE (operator decides)' if all(legs.values()) else 'NOT A SHIP CANDIDATE on the pre-registered bar'}**")
    open(OUT, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-19_12-32-13.csv"))
