#!/usr/bin/env python3
"""B28 (PAPER 2026-11-18 → 12-22) on TODAY's filters, exits and sizes → reports/B28_TODAY_STACK_CF.csv (one row per real fill; the master
builder reads it) + reports/B28_TODAY_STACK_2026-12-22.md (per sleeve + account).

Kept fills and their re-priced % come from the already reviewed studies, matched to the real fill by pair + open second:
  HT 12-21 gap study (+6 / −4 / 24 h, minus WILLY_HT_PREMIUM_GAP) · DIST exit redo on real ticks (Exit B: TP 10 / own stop / 24 h; a second
  fill opened while the first would still be open is out) · EXH at TP 6 · WILLY / ENCORE / FLATBASE 12-15 today's stack, later fills booked.
FLATBASE (off, DL 810) and NOSPOT (off, DL 779) keep their rows (sleeve_on = False) so a later read of either is not missing its losers; they
are out of the batch totals. Size: cell_multiplier × cell_lev_multiplier stamped on the fill → today's invest × leverage (size_factor); the
exchange bracket caps and the shared slots are not re-simulated.
Funding: booked % carries it; the re-priced EXH / DIST / ENCORE walks do not → the settled rates between the fill and the modelled exit are added
(funding_pct). Re-priced HT closes within hours at a price-only −4 / a net +6 → none added. Day = the close day (re-priced HT: the open day).
Needs the local study data (reports/*_data, not in git) + public Binance reads (funding rates; klines for the MIRA DIST fill of 12-22).
⚠ This writes the 12-22 rules. After any re-run, run scripts/build_b29_today_stack.py (rules up to 12-31), then scripts/build_master_pool.py.
Usage: venv/bin/python -I scripts/build_b28_today_stack.py [orders export]"""
import concurrent.futures as cf
import glob
import importlib.util
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
TODAY = dict(FRENZY_WILLY_HT=(.75, 8), FRENZY_WILLY=(.75, 5), EXHAUSTION_SHORT=(.5, 5), DISTRIBUTION_SHORT=(.5, 5), ENCORE_LONG=(.5, 5),
             FLATBASE_SHORT=(.2, 1), NOSPOT_SHORT=(.2, 5))      # invest × leverage in trading_config.json (DL 717 / 718 / 853 / 807 / 780 / 761)
ON = [s for s in TODAY if s not in ("FLATBASE_SHORT", "NOSPOT_SHORT")]
B = .24375                                                       # share of the account behind an invest of 1 (4 slots)
D0, D1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-22")
CF, MD = os.path.join(R, "reports", "B28_TODAY_STACK_CF.csv"), os.path.join(R, "reports", "B28_TODAY_STACK_2026-12-22.md")


def check_sizes():
    t = json.load(open(os.path.join(R, "trading_config.json")))["thresholds"]
    k = dict(FRENZY_WILLY_HT="frenzy_willy_ht", FRENZY_WILLY="frenzy_willy", EXHAUSTION_SHORT="exhaustion", DISTRIBUTION_SHORT="distribution",
             ENCORE_LONG="encore", FLATBASE_SHORT="flatbase", NOSPOT_SHORT="nospot")
    for s, p in k.items():
        got = (t[p + "_invest_mult"], round(20 * t[p + "_lev_mult"]))
        assert got == TODAY[s], f"{s}: config {got} vs {TODAY[s]}"


def funding(pair, direction, a, b):
    """settled funding between two times, % of notional, + = received"""
    a, b = int(pd.Timestamp(a).value // 10**6), int(pd.Timestamp(b).value // 10**6)
    u = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={pair}&startTime={a + 1}&endTime={b}&limit=1000"
    r = json.loads(urllib.request.urlopen(u, timeout=20).read()) if b > a else []
    return sum(float(x["fundingRate"]) for x in r) * 100 * (1 if direction == "SHORT" else -1)


def dist_exit_b(o):
    G = pd.read_pickle(os.path.join(R, "reports", "DIST_REENTRY_2026-12-22_data", "tick_batch.pkl")).sort_values("te")
    f = o[o.entry_strategy == "DISTRIBUTION_SHORT"]
    ms = dict(zip(zip(f.pair, f.o.astype("datetime64[ms]").astype("int64")), zip(f.entry_price, f.entry_dist_sl_pct)))
    out, busy = [], {}
    for r in G.to_dict("records"):
        if r["te"] <= busy.get(r["pair"], -1):
            continue
        note = "ticks"
        if pd.Timestamp(r["te"], unit="ms") >= pd.Timestamp("2026-12-22"):      # its 24 h are not over → 1m bars to now
            e, sl = next(v for k, v in ms.items() if k[0] == r["pair"] and abs(k[1] - r["te"]) < 2000)
            u = f"https://fapi.binance.com/fapi/v1/klines?symbol={r['pair']}&interval=1m&startTime={r['te'] // 60000 * 60000 + 60000}&limit=1440"
            k = json.loads(urllib.request.urlopen(u, timeout=20).read())
            r["TP10"], r["TP10|x"] = -(float(k[-1][4]) / e - 1) * 100 - .14, k[-1][0]
            note = f"OPEN at {pd.Timestamp(k[-1][0], unit='ms'):%m-%d %H:%M}, marked to market" if len(k) < 1440 else "1m bars, 24 h exit"
            for q in k:
                if float(q[2]) >= e * (1 + sl / 100):
                    r["TP10"], r["TP10|x"], note = -sl - .14, q[0], "1m bars"
                    break
                if float(q[3]) < e * .9:
                    r["TP10"], r["TP10|x"], note = 9.93, q[0], "1m bars"
                    break
        out.append(dict(s="DISTRIBUTION_SHORT", pair=r["pair"], o=pd.Timestamp(r["te"], unit="ms"), net=r["TP10"], src="Exit B, " + note,
                        x=pd.Timestamp(r["TP10|x"], unit="ms")))
        busy[r["pair"]] = r["TP10|x"]
    return pd.DataFrame(out)


def rows(exp):
    sp = importlib.util.spec_from_file_location("B31", os.path.join(R, "scripts", "B31_TODAY_STACK_2026-12-22.py"))
    B31 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(B31)
    B31.D1 = D1
    a, o = B31.build(exp, os.path.join(R, "reports", "DIST_EXIT_REVIEW_2026-12-22_data", "dist_batch.pkl"))
    h = pd.read_csv(os.path.join(R, "reports", "HT_GAP_ENTRY_2026-12-21_data", "fills.csv"))
    last = pd.to_datetime(h[h.block == "batch"].t.max(), unit="ms")
    late = B31.booked_after(o, "FRENZY_WILLY_HT", last + pd.Timedelta(seconds=30))
    a = pd.concat([a[a.s != "DISTRIBUTION_SHORT"], late, dist_exit_b(o)], ignore_index=True)
    a["blk"] = a.blk.fillna("")
    st = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-15_data", "today_stack.csv"), parse_dates=["o"])
    why = {(s, p, t): b for s, p, t, b in zip(st.s, st.pair, st.o, st.blk) if isinstance(b, str) and b}
    key = {(s, p, t): i for i, (s, p, t) in enumerate(zip(a.s, a.pair, a.o.dt.floor("s")))}
    ex = pd.read_pickle(os.path.join(R, "reports", "EXH_TP6_2026-12-19_data", "batch.pkl"))
    x6 = {(p, pd.Timestamp(t, unit="ms").floor("s")): pd.Timestamp(x, unit="ms") for p, t, x in zip(ex.pair, ex.te, ex.x6)}
    dist = a[a.s == "DISTRIBUTION_SHORT"]
    out, used = [], set()
    for r in o[o.status == "CLOSED"].itertuples():
        s = r.entry_strategy
        i = key.get((s, r.pair, r.o))
        q = a.iloc[i] if i is not None else None
        used.add(i)
        keep, net, src, reason, x = False, np.nan, "", "", pd.Timestamp(str(r.closed_at)[:19])
        if q is not None and q.blk == "":
            keep, net, src = True, float(q.net), q.src
            if s == "DISTRIBUTION_SHORT":
                x = q.x
            elif s == "EXHAUSTION_SHORT" and src != "booked":
                x = x6[(r.pair, r.o)]
            elif s == "FRENZY_WILLY_HT" and src != "booked":
                x = r.o
            elif abs(net - float(r.pnl_percentage)) > .01 and s == "ENCORE_LONG":           # RIVER 12-02, the buyers-fade exit (price there 12-03 01:45 → 02:30)
                x = pd.Timestamp("2026-12-03 02:30")
            if ((dist.pair == r.pair) & (dist.o < r.o) & (dist.x > r.o)).any():              # one position per coin
                keep, net, src, reason = False, np.nan, "", "PAIR_HELD_BY_DIST"
        elif q is not None:
            reason = q.blk
        elif s == "NOSPOT_SHORT" or (s == "FLATBASE_SHORT" and str(r.close_reason).startswith("MANUAL")):
            keep, net, src = True, float(r.pnl_percentage), "booked" + (" (closed by the operator)" if s == "FLATBASE_SHORT" else "")
        else:
            reason = why.get((s, r.pair, r.o)) or ("DIST_REENTRY_WHILE_OPEN" if s == "DISTRIBUTION_SHORT" else "TODAY_FILTERS")
        inv, lev = TODAY[s]
        walk = keep and (s in ("EXHAUSTION_SHORT", "DISTRIBUTION_SHORT") and src != "booked" or s == "ENCORE_LONG" and abs(net - float(r.pnl_percentage)) > .01)
        out.append(dict(t0=r.o, t1=x, walk=walk, opened_at=str(r.opened_at)[:19], pair=r.pair, direction=r.direction, entry_strategy=s, keep=keep, reason=reason,
                        sleeve_on=s in ON, booked_pct=round(float(r.pnl_percentage), 6), today_pct=round(net, 6) if keep else np.nan,
                        size_factor=round(inv * lev / (float(r.cell_multiplier) * max(1, round(20 * float(r.cell_lev_multiplier)))), 6),
                        acct_x=round(inv * lev * B, 6), day=f"{x:%Y-%m-%d}", source=src, usd=round(float(r.pnl), 2)))
    left = [f"{a.s[i]} {a.pair[i]} {a.o[i]}" for i in range(len(a)) if i not in used]
    t = pd.DataFrame(out)
    w = t[t.walk]
    with cf.ThreadPoolExecutor(4) as e:
        fr = list(e.map(lambda q: funding(q.pair, q.direction, q.t0, q.t1), w.itertuples()))
    t["funding_pct"] = 0.0
    t.loc[w.index, "funding_pct"] = np.round(fr, 6)
    t["today_pct"] = (t.today_pct + t.funding_pct).round(6)
    return t.drop(columns=["t0", "t1", "walk"]), left


def path(g, x=None):
    days = pd.date_range(D0, D1)
    v = pd.Series((g.today_pct * (g.acct_x if x is None else x) / 100).values, index=pd.to_datetime(g.day)).groupby(level=0).sum().reindex(days, fill_value=0.0)
    e = np.r_[1.0, (1 + v.values).cumprod()]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, v.min() * 100, e[-1]


def main(exp):
    check_sizes()
    t, left = rows(exp)
    assert not t.duplicated(["opened_at", "pair", "direction"]).any() and all(x.startswith("FLATBASE") for x in left), left
    t.drop(columns="usd").to_csv(CF, index=False)
    L = ["# B28 per sleeve on today's filters, exits and sizes — PAPER 2026-11-18 → 12-22 (35 calendar days)", "",
         f"Script scripts/build_b28_today_stack.py · per-fill file B28_TODAY_STACK_CF.csv · export {os.path.basename(exp)} ({len(t)} closed, 0 open).",
         "In-sample: most of today's rules were chosen on these fills. Slots, exchange brackets and the shared balance are not re-simulated.", "",
         "| sleeve | size | as traded N · WR · avg % · $ | today: kept N | WR | avg % | avg without best | %/day | max DD | worst day |", "|---|---|---|---|---|---|---|---|---|---|"]

    def line(n, sz, g):
        k = g[g.keep]
        p = path(k)
        nb = k.today_pct.sort_values()[:-1].mean()
        L.append(f"| {n} | {sz} | {len(g)} · {(g.booked_pct > 0).mean():.0%} · {g.booked_pct.mean():+.2f} · {g.usd.sum():+,.0f} | {len(k)} | "
                 f"{(k.today_pct > 0).mean():.0%} | {k.today_pct.mean():+.2f} | {nb:+.2f} | {p[0]:+.2f} | {p[1]:.1f} | {p[2]:.1f} |")

    for s in ON:
        line(s, "%g × %d×" % TODAY[s], t[t.entry_strategy == s])
    act = t[t.sleeve_on]
    line("**TOTAL (sleeves on today)**", "—", act)
    for s in ("FLATBASE_SHORT", "NOSPOT_SHORT"):
        line(s + " (off)", "%g × %d×" % TODAY[s], t[t.entry_strategy == s])
    p = path(act[act.keep])
    L += ["", f"Total account: × {p[3]:.2f} over the 35 days. As traded, all sleeves: {len(t)} fills · {(t.booked_pct > 0).mean():.0%} · avg {t.booked_pct.mean():+.2f} % · ${t.usd.sum():+,.0f}."]
    k = act[act.keep]
    top = k.loc[k.today_pct.idxmax()]
    L.append(f"Without the best trade ({top.entry_strategy} {top.pair} {top.opened_at[5:10]}, {top.today_pct:+.1f} %): {path(k.drop(top.name))[0]:+.2f} %/day. Funding added to the re-priced EXH / DIST / ENCORE fills: "
             + " · ".join(f"{s} {g.funding_pct.sum():+.1f} pts" for s, g in k[k.funding_pct != 0].groupby("entry_strategy")) + ".")
    op = t[t.source.str.contains("OPEN", na=False)]
    if len(op):
        L.append("Still open on today's DIST exit (24 h not over): " + ", ".join(f"{r.pair} {r.today_pct:+.2f} % ({r.source})" for r in op.itertuples()) + ".")
    open(MD, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("re-priced setups with no real fill (left out):", left)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else glob.glob(os.path.join(R, "reports", "BASELINE28_*_orders.csv"))[0])
