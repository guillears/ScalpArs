#!/usr/bin/env python3
"""DL 616 time-stop re-run on the NEW real EXH / NOSPOT fills (research only, no bot change).

Operator 12-17 (after BARD #175: price +2.3 % our way, 24 h time exit, funding −6.6 % of notional → booked −4.43): "yes re-run the DL 616
time-stop test on new fills". FROZEN before any number (the DL 616 rule, unchanged): force-close a still-open short at the close of the 1m bar
at hold = 6 / 8 / 12 h (taker fee + 0.10 % slip), else today's exit (TP min(20×ATR, 7) resting maker · stop min(1.5×ATR, 6) · 24 h), real
funding settled on the bars (hourly coins hourly). Δ = time-stop net − today's net per fill (Δ = 0 where today exits first).
Cohort: CLOSED EXHAUSTION_SHORT / NOSPOT_SHORT fills opened ≥ 2026-11-21 21:10 UTC (the TP-7 era; DL 616 had 8 real fills, all before it).
Read: mean Δ per fill · day-block 95 % CI · saved (Δ > 0) vs cut (Δ < 0) · leave-best-day-out. RE-OPEN DL 616 only if a cell's CI lower
bound > 0 AND it holds without the best day; else DL 616 stands. Parity first: today's walk vs booked net (median |diff| < 0.3 pts).
Walker: scripts/FUNDING_STUDY_ALL_2026-11-21_bt.walk_all (the DL 616 machinery); bars / funding: scripts/STATE_EXIT_2026-11-21_common.
Usage: venv/bin/python -I scripts/EXH_FUNDING_TIMESTOP_RERUN_2026-12-17.py [orders export]"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]


def _imp(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


BT = _imp("FSB", "FUNDING_STUDY_ALL_2026-11-21_bt.py")
FS = BT.C                                              # FUNDING_STOP common: settle_on_bars
C = _imp("SEC", "STATE_EXIT_2026-11-21_common.py")     # 1m days + funding history (fixed cache, DL 772)
HR, MIN, DAY = 3_600_000, 60_000, 86_400_000
FLOOR = pd.Timestamp("2026-11-21 21:10")
OUT = os.path.join(R, "reports", "EXH_FUNDING_TIMESTOP_RERUN_2026-12-17.md")
rng = np.random.default_rng(616)
L = []


def say(s=""):
    print(s)
    L.append(s)


def main(exp):
    o = pd.read_csv(exp, low_memory=False)
    e = o[o.entry_strategy.isin(["EXHAUSTION_SHORT", "NOSPOT_SHORT"]) & (o.status == "CLOSED")].copy()
    e["o"] = pd.to_datetime(e.opened_at.str[:19])
    e = e[e.o >= FLOOR].sort_values("o").reset_index(drop=True)
    # fetch what the walk needs (1m days, funding months)
    for r in e.itertuples():
        te = int(r.o.value // 10**6)
        for ds in C.days_of(te - HR, te + DAY + 2 * MIN):
            C.fetch_kday(r.pair, ds)
        C.fetch_funding(r.pair, sorted({pd.Timestamp(te, unit="ms").strftime("%Y-%m"), pd.Timestamp(te + DAY, unit="ms").strftime("%Y-%m")}))
        C._FC.pop(r.pair, None)
    rows = []
    for r in e.itertuples():
        te = int(r.o.value // 10**6)
        a = C.k1m(r.pair, te // MIN * MIN, te + DAY + 2 * MIN)
        if a is None or not len(a["t"]):
            rows.append(dict(pair=r.pair, s=r.entry_strategy, o=r.o, booked=r.pnl_percentage, ok=False)); continue
        t = a["t"].astype("int64")
        i0 = int(np.searchsorted(t, (te // MIN + 1) * MIN, "left"))
        ft, fr = C.funding(r.pair)
        E = float(r.entry_price)
        F = FS.settle_on_bars(t, a["o"], E, te, ft, fr, 1, markscale=True)
        tp, sl = float(r.entry_exh_tp_pct), float(r.entry_exh_sl_pct)
        w = BT.walk_all(t, a["o"], a["h"], a["l"], a["c"], i0, E, tp, sl, min(te + 24 * HR, int(t[-1]) + MIN), F, 0.10, 0.05, 0.05, 0.02,
                        False, time_cells=True)
        if w is None:
            rows.append(dict(pair=r.pair, s=r.entry_strategy, o=r.o, booked=r.pnl_percentage, ok=False)); continue
        d = dict(pair=r.pair, s=r.entry_strategy, o=r.o, booked=r.pnl_percentage, ok=True, today=w["base_net"], why=w["base_why"],
                 fund=w["base_fund"], hold=w["base_hold"], booked_fund=r.funding_fee_usd / (r.investment * r.leverage) * 100)
        for h in BT.T_GRID:
            d[f"T{h}"] = w[f"T{h}_net"]
        rows.append(d)
    D = pd.DataFrame(rows)
    D.to_csv(OUT.replace(".md", "_fills.csv"), index=False)
    k = D[D.ok].copy()
    say(f"cohort: {len(D)} CLOSED EXH / NOSPOT fills opened ≥ {FLOOR} UTC · walked {len(k)} (EXH {int((k.s == 'EXHAUSTION_SHORT').sum())} · "
        f"NOSPOT {int((k.s == 'NOSPOT_SHORT').sum())}) · unwalked {int((~D.ok).sum())}")
    dif = (k.today - k.booked).abs()
    say(f"parity today's walk vs booked net: median |diff| {dif.median():.2f} pts · within 0.5 pts {np.mean(dif < 0.5):.0%} (gate median < 0.3)")
    say(f"funding in the walk: mean {k.fund.mean():+.2f} % of notional per fill · fills paying > 1 %: {int((k.fund < -1).sum())} "
        f"(booked funding mean {k.booked_fund.mean():+.2f} %)")
    if not dif.median() < 0.3:
        say("PARITY FAILED — stop"); return
    k["day"] = k.o.dt.strftime("%Y-%m-%d")
    say("\n| time stop | fires (still open at T) | saved | cut | mean Δ / fill | day-block 95 % CI | without the best day | today → rule avg net |")
    say("|---|---|---|---|---|---|---|---|")
    verdict = []
    for h in BT.T_GRID:
        dl = (k[f"T{h}"] - k.today).values
        fire = np.abs(dl) > 1e-9
        days = k.day.values
        ud = np.unique(days)
        sums = pd.Series(dl).groupby(days).sum().reindex(ud).values
        cnt = pd.Series(np.ones(len(dl))).groupby(days).sum().reindex(ud).values
        bs = []
        for _ in range(4000):
            i = rng.integers(0, len(ud), len(ud))
            bs.append(sums[i].sum() / cnt[i].sum())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        best = pd.Series(dl).groupby(days).sum().idxmax()
        wob = dl[days != best].mean()
        say(f"| {h} h | {int(fire.sum())} | {int((dl > 1e-9).sum())} | {int((dl < -1e-9).sum())} | {dl.mean():+.3f} | {lo:+.3f} … {hi:+.3f} | "
            f"{wob:+.3f} | {k.today.mean():+.2f} → {k[f'T{h}'].mean():+.2f} |")
        verdict.append(lo > 0 and wob > 0)
        for s_ in ("EXHAUSTION_SHORT", "NOSPOT_SHORT"):
            m = k.s.values == s_
            if m.sum():
                say(f"|  ↳ {s_} | {int(fire[m].sum())} | {int((dl[m] > 1e-9).sum())} | {int((dl[m] < -1e-9).sum())} | {dl[m].mean():+.3f} | | | |")
    say("\nVERDICT: " + ("RE-OPEN DL 616 (a time-stop cell clears CI > 0 without the best day) — next: the 2-year backtest re-run" if any(verdict)
                        else "DL 616 STANDS — no time stop helps on the new fills"))
    with open(OUT, "w") as f:
        f.write("# DL 616 time-stop re-run on the new real EXH / NOSPOT fills (2026-12-17)\n\nRule and read frozen in the script header "
                "(scripts/EXH_FUNDING_TIMESTOP_RERUN_2026-12-17.py). Research only.\n\n```\n" + "\n".join(L) + "\n```\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-17_14-20-11.csv"))
