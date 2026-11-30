#!/usr/bin/env python3
"""H4 ask vacuum, second theory pass (Route B, research only, PREREG Addendum 14) — path decomposition + 10 NEW theory lines.
Only signals <= 2026-11-24 16:00 UTC (the rows already seen in DL 640 / 641) with the hold over by 2026-11-24 20:00 UTC.
DL 641's 12 lines / 63 variables / 2D / exit grid are not re-screened (two of its variables re-appear in `followup` as controls). Run: venv/bin/python -I <this file>"""
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "route_b_signals"))
import exits as X  # noqa: E402
import sources as SRC  # noqa: E402

TRIG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "reports/ROUTE_B_SIGNALS_data/triggers_H.pkl.gz")
FEAT = os.path.join(ROOT, "reports/ROUTE_B_REPORT_2026-11-28_data/features_all.pkl.gz")
CUT = pd.Timestamp("2026-11-24 16:00", tz="UTC")
END_MS = int(pd.Timestamp("2026-11-24 20:00", tz="UTC").value // 1_000_000)
MIN = 60_000
TP, SL = 5, 3
# (name, column, predicted WINNING side for the long, why) — frozen before the numbers
LINES = [
    ("N1 the vacuum persists one more minute", "persist", "HIGH", "a real gap stays open; a flicker refills at once (minute m+1, known before the m+2 entry)"),
    ("N2 asks eaten: 5-min buy $ / missing ask $", "eaten", "HIGH", "buyers consumed the sellers, not makers pulling quotes"),
    ("N3 no wall above: ask 1 % / ask 0.5 %", "wall", "LOW", "a wall just above caps the move"),
    ("N4 bids building: bid vs its own norm", "bid_norm", "HIGH", "support under the price, real demand"),
    ("N5 sudden: ask now / ask 4-6 min ago", "sudden", "LOW", "an event, not a slow fade of liquidity"),
    ("N6 depth of the hole: ask / own norm", "hole", "LOW", "the emptier, the easier"),
    ("N7 normally thick book (own ask norm $)", "ask_norm", "HIGH", "on thick coins the hole is information; on thin coins it is noise"),
    ("N8 near the 24 h high", "near_high", "HIGH", "no trapped sellers overhead"),
    ("N9 calm coin (60-min range)", "range60", "LOW", "makers step away when it is volatile: noise"),
    ("N10 coin-specific: few other vacuums in the last 15 min", "others", "LOW", "many at once = market-wide withdrawal of quotes"),
]


def tst(a, b):
    if len(a) < 8 or len(b) < 8:
        return math.nan
    return (a.mean() - b.mean()) / math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b) + 1e-12)


def followup(z):
    """stress test of N2 (eaten) — written AFTER the first run; descriptive."""
    print("\n#### N2 stress")
    for o in ("net24", "net4"):
        v = z[z[o].notna() & z.eaten.notna()].copy()
        v["q"] = pd.qcut(v.eaten, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
        print(o, v.groupby("q", observed=True).agg(N=(o, "size"), WR=(o, lambda s: (s > 0).mean()), avg=(o, "mean"), d=("d" + o, "mean"),
                                                   cut=("eaten", "median"), ask=("rb_ask_usd_05", "median"), rng=("range60", "median")).round(2).to_string())
        for c in ("eaten", "sold", "netbuy", "buyshare", "buy5", "rb_traded_usd_15", "rb_traded_vs_norm_15", "rb_taker_buy_share_15"):
            u = v[v[c].notna()]
            hi = u[c] > u[c].median()
            print(f"  {o:6s} {c:22s} hi {u[o][hi].mean():+.2f} lo {u[o][~hi].mean():+.2f} N {len(u)} t {tst(u[o][hi], u[o][~hi]):+.2f} | market removed t "
                  f"{tst(u['d'+o][hi], u['d'+o][~hi]):+.2f} | corr with eaten {u[c].rank().corr(u.eaten.rank()):+.2f}")
        hi = v.eaten > v.eaten.median()
        g = v[hi]
        x = g.groupby("pair")[o].sum().sort_values(ascending=False)
        print("  top coins", x.head(3).round(1).to_dict(), "total", round(g[o].sum(), 1), "coins", g.pair.nunique())
        print("  without BR: good", round(g[g.pair != "BRUSDT"][o].mean(), 2), "bad", round(v[~hi & (v.pair != "BRUSDT")][o].mean(), 2))
        print("  without top 5 coins:", round(g[~g.pair.isin(x.index[:5])][o].mean(), 2))
        for q in sorted(g.day.unique()):
            print("   day", q, "good", (g.day == q).sum(), round(g[g.day == q][o].mean(), 2), "bad", (v[~hi].day == q).sum(), round(v[~hi & (v.day == q)][o].mean(), 2))
        print("  without 11-21:", round(g[g.day != "11-21"][o].mean(), 2), "| H4-T (ask >= $12k) good", (g.rb_ask_usd_05 >= 12000).sum(), round(g[g.rb_ask_usd_05 >= 12000][o].mean(), 2))
        k = g[g.h_cost_src == "route_b_book"]
        print("  real book walk only: N", len(k), round(k[o].mean(), 2))
        vb = v[~hi]
        xb = vb.groupby("pair")[o].sum().sort_values(ascending=False)
        xa = v.groupby("pair")[o].sum().sort_values(ascending=False)
        print("  bad without ITS top 5:", round(vb[~vb.pair.isin(xb.index[:5])][o].mean(), 2), "| best 5 coins of ALL removed: good",
              round(g[~g.pair.isin(xa.index[:5])][o].mean(), 2), "bad", round(vb[~vb.pair.isin(xa.index[:5])][o].mean(), 2),
              "| without 11-21 bad", round(vb[vb.day != "11-21"][o].mean(), 2), "| book walk bad", round(vb[vb.h_cost_src == "route_b_book"][o].mean(), 2))
        one = (g.minute // 3600000).nunique()
        dd = g.groupby("day")[o].size()
        print("  per day:", dd.to_dict(), "| hours with a trade", one, "| median ask $ 0.5 %", round(g.rb_ask_usd_05.median()), "| >= $6k", int((g.rb_ask_usd_05 >= 6000).sum()),
              "| >= $12k", int((g.rb_ask_usd_05 >= 12000).sum()), "| coins", g.pair.nunique())
        ev = sorted([(m, 1) for m in g.h_entry_ms] + [(m + d * MIN, -1) for m, d in zip(g.h_entry_ms, g["dur" + o[3:]])])
        n = mxo = 0
        for _, e in sorted(ev, key=lambda q: (q[0], q[1])):
            n += e
            mxo = max(mxo, n)
        print("  max open at once (good side):", mxo)
        rng = np.random.default_rng(5)
        w4 = g.groupby(g.minute // (4 * 3600000))[o].apply(list).tolist()
        b4 = [np.mean(np.concatenate([w4[i] for i in rng.integers(0, len(w4), len(w4))])) for _ in range(3000)]
        print("  good side 4 h window CI", np.percentile(b4, [2.5, 97.5]).round(2))
        hrs = g.groupby(g.minute // 3600000)[o].apply(list).tolist()
        bs = [np.mean(np.concatenate([hrs[i] for i in rng.integers(0, len(hrs), len(hrs))])) for _ in range(3000)]
        print("  good side avg", round(g[o].mean(), 2), "hour CI", np.percentile(bs, [2.5, 97.5]).round(2))


def main(write=True):
    t = pd.read_pickle(TRIG)
    t = t[(t.trigger == "H4_ask_vacuum") & (t.signal_time <= CUT) & (t.h_final == True) & (t.h_cost_src != "no_book")].copy()  # noqa: E712
    t = t.reset_index(drop=True)
    now = int(pd.Timestamp.now("UTC").value // 1_000_000)
    fe = pd.read_pickle(FEAT)[["sym", "minute", "n_book", "ask_usd_05", "bid_usd_05", "ask_usd_1", "buy_usd", "sell_usd", "mid"]]
    fe = fe[fe.sym.isin(set(t.pair)) & (fe.minute <= int(CUT.value // 1_000_000) + 2 * MIN)].sort_values(["sym", "minute", "n_book"])
    print("duplicate coin-minutes (hour boundary: fuller book kept, trades summed):", int(fe.duplicated(["sym", "minute"]).sum()))
    fe[["buy_usd", "sell_usd"]] = fe.groupby(["sym", "minute"])[["buy_usd", "sell_usd"]].transform("sum")
    fe = fe.drop_duplicates(["sym", "minute"], keep="last")
    by = {s: g.set_index("minute") for s, g in fe.groupby("sym")}
    rows = []
    for r in t.itertuples():
        g, m = by[r.pair], int(r.minute)
        bk = g[g.n_book > 0]
        prior = bk[bk.index < m]
        cur = bk.loc[m] if m in bk.index else None
        d = dict(i=r.Index)
        if cur is not None and len(prior) >= 60:
            am, bm = prior.ask_usd_05.median(), prior.bid_usd_05.median()
            d.update(ask_norm=am, hole=cur.ask_usd_05 / am, bid_norm=cur.bid_usd_05 / bm, wall=cur.ask_usd_1 / max(cur.ask_usd_05, 1))
            if m + MIN in bk.index:
                d["persist"] = float(bk.loc[m + MIN].ask_usd_05 < 0.35 * am)
            p5 = bk[(bk.index >= m - 6 * MIN) & (bk.index <= m - 4 * MIN)]
            if len(p5):
                d["sudden"] = cur.ask_usd_05 / max(p5.ask_usd_05.iloc[-1], 1)
            w = g[(g.index > m - 5 * MIN) & (g.index <= m)]
            d["eaten"] = w.buy_usd.sum() / max(am - cur.ask_usd_05, 1)
            d["sold"] = w.sell_usd.sum() / max(am - cur.ask_usd_05, 1)
            d["netbuy"] = (w.buy_usd.sum() - w.sell_usd.sum()) / max(am - cur.ask_usd_05, 1)
            d["buyshare"] = w.buy_usd.sum() / max(w.buy_usd.sum() + w.sell_usd.sum(), 1)
            d["buy5"] = w.buy_usd.sum()
        d["others"] = int(((t.minute - m).abs() <= 15 * MIN).sum() - ((t.minute - m > 0) & (t.minute - m <= 15 * MIN)).sum() - 1)  # <= m only
        e = int(r.h_entry_ms)
        k = SRC.klines(r.pair, m - 1440 * MIN, e + 1445 * MIN, now)
        pre = k[(k.open_ms <= m)]
        if len(pre) >= 600:
            d["near_high"] = pre.c.iloc[-1] / pre.h.max() * 100 - 100
            p60 = pre.iloc[-60:]
            d["range60"] = (p60.h.max() / p60.l.min() - 1) * 100
        for hold, tag, tp, sl in ((1440, "24", TP, SL), (240, "4", 5, 5)):
            p = k[(k.open_ms >= e)].iloc[:hold]
            if len(p) < hold or int(p.open_ms.iloc[0]) != e or e + hold * MIN > END_MS:
                continue
            fund, ok = SRC.funding_history(r.pair, e, e + hold * MIN, now)
            o, h, l, c, ts = (p[x].to_numpy(float) for x in ("o", "h", "l", "c", "open_ms"))
            w = X.walk(o, h, l, c, ts, float(o[0]), 1, tp, sl, hold, funding=fund, entry_slip_pct=max(float(r.h_slip_entry_pct), 0),
                       exit_slip_pct=max(float(r.h_slip_exit_pct), 0), entry_ms=e)
            if not (w["final"] and ok):
                continue
            d["net" + tag], d["reason" + tag], d["dur" + tag] = w["net_pct"], w["reason"], w["minutes"]
            px = (h / o[0] - 1) * 100, (l / o[0] - 1) * 100
            hit = np.argmax(px[1] <= -sl) if (px[1] <= -sl).any() else len(o) - 1
            d["best" + tag] = px[0][:hit].max() if hit > 0 else 0.0
            d["after" + tag] = px[0][hit:].max()
            d["tmfe" + tag] = int(np.argmax(px[0][:hit])) if hit > 0 else 0
        rows.append(d)
    z = t.join(pd.DataFrame(rows).set_index("i"))
    z["day"] = z.signal_time.dt.strftime("%m-%d")
    z["h4"] = z.minute // (4 * 60 * MIN)
    a = z[z.net24.notna()].copy()
    print(f"cohort 24 h: {len(a)} trades · {a.pair.nunique()} coins · WR {(a.net24 > 0).mean():.0%} · avg {a.net24.mean():+.2f} | 4 h: "
          f"{z.net4.notna().sum()} · {(z.net4.dropna() > 0).mean():.0%} · {z.net4.mean():+.2f}")
    print("\nPATH (TP 5 / stop 3 / 24 h)")

    def lab(r):
        if r.net24 > 0 and r.reason24 in ("TP",):
            return "1 TP"
        if r.net24 > 0:
            return "2 small win (time)"
        s = "stop" if "S" in str(r.reason24) and "TIME" not in str(r.reason24) else "time"
        if r.best24 < 1:
            return f"3 never worked (<+1) -> {s}"
        if r.best24 < 3:
            return f"4 +1..+3 then lost -> {s}"
        return f"5 gave back (>=+3) -> {s}"
    print(a.reason24.value_counts().to_dict())
    a["lab"] = a.apply(lab, axis=1)
    print(a.groupby("lab").agg(N=("net24", "size"), avg=("net24", "mean"), tot=("net24", "sum"), best=("best24", "median"),
                               best_min=("tmfe24", "median"), dur=("dur24", "median"), recovered5=("after24", lambda s: (s >= 5).mean())).round(2))
    # theory lines: raw, and within the same 4 h window (market removed: outcome minus the mean of the window, itself included; descriptive, uses other trades' outcomes)
    z["dnet24"] = a.net24 - a.groupby("h4").net24.transform("mean")
    b = z[z.net4.notna()]
    z["dnet4"] = b.net4 - b.groupby("h4").net4.transform("mean")
    rng = np.random.default_rng(30)
    res = []
    outs = ["net24", "dnet24", "net4", "dnet4"]
    cols = [c for _, c, _, _ in LINES]
    nullmax = {o: np.zeros(1000) for o in outs}
    zz = z.sort_values("minute").reset_index(drop=True)

    def split(x):
        cut = x.median()
        return x > 0.5 if set(x.dropna().unique()) <= {0.0, 1.0} else x > cut
    for o in outs:
        y = zz[o]
        for name, col, side, _ in LINES:
            ok = y.notna() & zz[col].notna()
            hi = split(zz.loc[ok, col])
            yy = y[ok]
            tt = tst(yy[hi], yy[~hi]) * (1 if side == "HIGH" else -1)
            good, bad = (yy[hi], yy[~hi]) if side == "HIGH" else (yy[~hi], yy[hi])
            dd = zz.loc[ok, "day"]
            per = [(good[dd[good.index] == q].mean() - bad[dd[bad.index] == q].mean()) for q in sorted(dd.unique())]
            res.append(dict(o=o, line=name, N=int(ok.sum()), goodN=len(good), badN=len(bad), good=good.mean(), bad=bad.mean(), WRg=(good > 0).mean(),
                            WRb=(bad > 0).mean(), t_pred=tt, days="/".join(f"{p:+.1f}" for p in per)))
        yv = y.to_numpy()
        idx = np.where(~np.isnan(yv))[0]
        for q in range(1000):
            s = rng.integers(20, len(idx) - 20)
            yr = pd.Series(np.nan, index=zz.index)
            yr.iloc[idx] = np.roll(yv[idx], s)
            mx = 0
            for col in cols:
                ok = yr.notna() & zz[col].notna()
                hi = split(zz.loc[ok, col])
                v = tst(yr[ok][hi], yr[ok][~hi])
                if v == v:
                    mx = max(mx, abs(v))
            nullmax[o][q] = mx
    R = pd.DataFrame(res)
    R["family_p"] = [float((nullmax[o] >= abs(v)).mean()) if v == v else math.nan for o, v in zip(R.o, R.t_pred)]
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for o in outs:
        print(f"\n== {o}  (null 95 % family |t| {np.percentile(nullmax[o], 95):.2f}; t_pred > 0 = the predicted way)")
        print(R[R.o == o].drop(columns="o").round(2).to_string(index=False))
    print("\nby 4 h window: share of net24 variance between windows",
          round(float(1 - (z.dnet24.dropna() ** 2).sum() / ((a.net24 - a.net24.mean()) ** 2).sum()), 2), "windows", a.h4.nunique())
    followup(z)
    if write:
        R.to_csv(os.path.join(ROOT, "reports/H4_ASK_VACUUM_THEORY2_2026-11-30.csv"), index=False)
    return z


if __name__ == "__main__":
    main()
