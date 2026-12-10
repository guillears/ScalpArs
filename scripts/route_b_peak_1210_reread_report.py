#!/usr/bin/env python3
"""ROUTE_B_PEAK RE-READ 2026-12-10 — the pre-registered read (plan ②u2, DL 626) on the KEPT REAL fills: per sleeve × rule table (N · WR · avg % ·
$ at one size · hold · fired · TP winners cut · stops saved), ALL fills and NEW-only (opened after 2026-11-22 01:00 UTC = after the 11-22 read's
data end), day-block bootstrap 90 % CI of Δ avg (rule − today), leave-one-out, distinct days. Reuses the FROZEN re-read copies:
route_b_peak_1210_eval (variables) · _vs_real_exit (controls) · _reprice_today (walk_today: TODAY_TP EXH 7 / HT 6.063 gross → net − 0.09).
Also a SENSITIVITY (not the frozen read): EXH TP = each fill's own recorded entry_exh_tp_pct (min(20 × ATR, 7)), HT TP booked at net 6.00 (the
engine's net TP; frozen walk books 5.973). Research only, UNVERIFIED.
Usage: venv/bin/python -I scripts/route_b_peak_1210_reread_report.py  (after the data → kept → vs_real_exit → reprice_today chain)"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "route_b_signals"))
import route_b_peak_1210_eval as EV  # noqa: E402
import route_b_peak_1210_vs_real_exit as VR  # noqa: E402
import route_b_peak_1210_reprice_today as RP  # noqa: E402
import sources as S  # noqa: E402

NEW_FROM = pd.Timestamp("2026-11-22 01:00", tz="UTC").value // 10**6
ONE_SIZE = 6000.0                       # $ notional per fill (common.NOTIONAL_USD ≈ today's ticket)
RULES = ["today", "CAPITULATION_LIQ", "C_HALF_TP", "BOOK_FLIP", "LH2", "TAKER_FADE", "AGAINST_BURST", "SPREAD_WIDE", "OI_NO_NEW_MONEY",
         "BIG_AGAINST", "PREMIUM_FADE", "RSI_ROLL", "CLIMAX", "C_NEWEXT15", "C_FASTMOVE", "C_OI_FALL", "C_CAPLIQ_NOT_FAST"]
RNG = np.random.default_rng(1210)
OUT = os.path.join(EV.REP, "ROUTE_B_PEAK_REREAD_2026-12-10")


def per_fill(sens=False, exh_tp=None):
    D = pd.read_pickle(os.path.join(EV.DATA, "panels.pkl"))
    pans = [pn for pn in D["panels"] if pn.get("ok")]
    T = [(EV.build_trade(pn), pn["P"]) for pn in pans]
    T = [(tr, P) for tr, P in T if tr is not None and tr["m"]["cohort"] == "REAL" and tr["m"]["sleeve"] in RP.TODAY_TP]
    rows = []
    base_tp, base_fee = dict(RP.TODAY_TP), RP.FEE
    for sl in RP.TODAY_TP:
        G = [x for x in T if x[0]["m"]["sleeve"] == sl]
        VR.controls([g[0] for g in G])
        for tr, P in G:
            m = tr["m"]
            if sens:
                k = m["key"].split("|")[0][:19].replace("T", " ") + "|" + m["pair"]
                RP.TODAY_TP = dict(base_tp)
                if sl == "EXHAUSTION_SHORT" and exh_tp.get(k) == exh_tp.get(k):
                    RP.TODAY_TP[sl] = min(float(exh_tp[k]), base_tp[sl])   # recorded min(20 × ATR, cap at entry) under today’s 7 cap
                RP.FEE = (0.063 if sl == "FRENZY_WILLY_HT" else base_fee)    # HT: gross 6.063 − 0.063 = net 6.00 as the engine books
            tnet, ti, tkind = RP.walk_today(tr, P)
            RP.TODAY_TP, RP.FEE = dict(base_tp), base_fee
            t_ms = P.t.values[ti]
            row = dict(sleeve=sl, pair=m["pair"], entry_ms=m["entry_ms"], new=m["entry_ms"] >= NEW_FROM,
                       day=pd.Timestamp(m["entry_ms"], unit="ms").date(), booked=float(m["net_pct"]), booked_exit=m["exit_reason"],
                       today=tnet, today_kind=tkind, today_hold=(t_ms + EV.MIN - m["entry_ms"]) / EV.MIN)
            X = base_tp[sl] / 2                                            # arming frozen at ½ of the frozen TP (EXH 3.5, HT 3.03)
            di = np.where(tr["dec"])[0]
            for v in RULES[1:]:
                f = tr["V"][v] & tr["avail"][v]
                k = [i for i in di if tr["cpl"][i] >= X and f[i] and tr["t"][i] < t_ms]
                if k:
                    i = k[0]
                    slip = tr["exitslip"][i] if tr["exitslip"][i] == tr["exitslip"][i] else RP.SLIP
                    row[v] = tr["cpl"][i] - 2 * EV.TAKER - slip
                    row[v + "_hold"] = (tr["t"][i] + EV.MIN - m["entry_ms"]) / EV.MIN
                    row[v + "_fired"] = True
                else:
                    row[v], row[v + "_hold"], row[v + "_fired"] = tnet, row["today_hold"], False
                # coverage: was the variable readable on any armed decision minute before today's exit?
                row[v + "_cov"] = bool(any(tr["avail"][v][i] for i in di if tr["cpl"][i] >= X and tr["t"][i] < t_ms))
            row["armed"] = bool(any(tr["cpl"][i] >= X and tr["t"][i] < t_ms for i in di))
            rows.append(row)
    return pd.DataFrame(rows)


def boot(F, v, n=4000):
    d = (F[v] - F["today"]).values
    days = F.day.values
    u = np.unique(days)
    if len(u) < 2:
        return np.nan, np.nan
    idx = {x: np.where(days == x)[0] for x in u}
    s = [d[np.concatenate([idx[x] for x in RNG.choice(u, len(u))])].mean() for _ in range(n)]
    return np.quantile(s, 0.05), np.quantile(s, 0.95)


def table(F):
    out = []
    for sl, G in F.groupby("sleeve"):
        for scope, g in (("ALL", G), ("NEW", G[G.new])):
            if not len(g):
                continue
            for v in RULES:
                x = g[v]
                h = g["today_hold"] if v == "today" else g[v + "_hold"]
                fired = g[v + "_fired"] if v != "today" else pd.Series(False, index=g.index)
                tpw = g.today_kind == "TP"
                stop = g.today < 0
                d = x - g.today
                lo, hi = boot(g, v) if v != "today" else (np.nan, np.nan)
                loo = [d.drop(i).mean() for i in d.index] if len(d) > 1 else [np.nan]
                out.append(dict(sleeve=sl, scope=scope, rule=v, N=len(g), days=g.day.nunique(), WR=(x > 0).mean() * 100, avg=x.mean(),
                                usd=(x * ONE_SIZE / 100).sum(), hold_h=h.mean() / 60, fired=int(fired.sum()),
                                cov=int(g[v + "_cov"].sum()) if v != "today" else np.nan,
                                tp_cut=int((fired & tpw).sum()), stops_saved=int((fired & stop & (x > g.today)).sum()),
                                d_avg=d.mean(), ci90_lo=lo, ci90_hi=hi, loo_min=np.nanmin(loo), loo_max=np.nanmax(loo),
                                top_fill_share=(d.abs().max() / d.abs().sum()) if d.abs().sum() else np.nan))
    return pd.DataFrame(out)


def main():
    F = per_fill()
    O, _ = S.load_orders(since=pd.Timestamp("2026-11-19", tz="UTC"))
    exh_tp = {str(r.opened_at)[:19].replace("T", " ") + "|" + r.pair: r.entry_exh_tp_pct for r in O.itertuples()
              if r.entry_strategy == "EXHAUSTION_SHORT"}
    FS = per_fill(sens=True, exh_tp=exh_tp)
    F.to_csv(OUT + "_fills.csv", index=False)
    FS.to_csv(OUT + "_fills_sensitivity.csv", index=False)
    TB, TS = table(F), table(FS)
    TB.to_csv(OUT + "_table.csv", index=False)
    TS.to_csv(OUT + "_table_sensitivity.csv", index=False)
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 30)
    print("orders newest export:", O.src_file.iloc[-1] if len(O) else None)
    print(F.groupby(["sleeve", "new"]).agg(n=("pair", "size"), days=("day", "nunique"), armed=("armed", "sum"),
                                          tp=("today_kind", lambda x: (x == "TP").sum())).to_string())
    print(F.groupby(["sleeve", "today_kind"]).size().to_string())
    print("booked≠today:", F.groupby("sleeve").apply(lambda g: int((g.booked.round(2) != g.today.round(2)).sum())).to_dict())
    print(TB.round(2).to_string(index=False))
    print("\nSENSITIVITY")
    print(TS[TS.rule.isin(["today", "CAPITULATION_LIQ", "C_HALF_TP", "BOOK_FLIP", "LH2"])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
