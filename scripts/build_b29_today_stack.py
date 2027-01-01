#!/usr/bin/env python3
"""B29 (LIVE 2026-12-22 → 12-31) and B28 (PAPER 2026-11-18 → 12-22) on TODAY's filters, exits and sizes (rules up to DECISION_LOG 872).

Reads reports/TODAY_RULES_2026-12-31.csv: one row per real fill whose result changes under a rule shipped after it opened (BLOCK = today's
filter refuses it, REPRICE = today's exit books another %), taken from the reviewed studies DL 829 / 832 / 835 / 838 / 848 / 849 / 850 / 868.
EXH_RALLY (865) and ENCORE_SHORT (870) change no real fill of either batch. A fill not listed keeps its booked % (B29) or its DL 811 % (B28).
  · writes reports/B28_TODAY_STACK_CF.csv (updated in place; running it twice changes nothing) and reports/B29_TODAY_STACK_CF.csv — the master
    builder reads both — and reports/B29_TODAY_STACK_2026-12-31.md (as traded → today, per sleeve + account).
  · older HT fills (era OLD in the rules file) are read by scripts/build_master_pool.py directly.
ENCORE is priced at 0.5 × 5× (DL 853). Manual trades are out. Slots, exchange brackets and the shared balance are not re-simulated.
⚠ scripts/build_b28_today_stack.py rewrites the B28 file on the 12-22 rules → always run this script after it.
Usage: venv/bin/python -I scripts/build_b29_today_stack.py"""
import glob
import json
import os

import numpy as np
import pandas as pd

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
TODAY = dict(FRENZY_WILLY_HT=(.75, 8), FRENZY_WILLY=(.75, 5), EXHAUSTION_SHORT=(.5, 5), DISTRIBUTION_SHORT=(.5, 5), ENCORE_LONG=(.5, 5),
             FLATBASE_SHORT=(.2, 1), NOSPOT_SHORT=(.2, 5))      # invest × leverage on 2026-12-31
CONFIG = dict(FRENZY_WILLY_HT="frenzy_willy_ht", FRENZY_WILLY="frenzy_willy", EXHAUSTION_SHORT="exhaustion", DISTRIBUTION_SHORT="distribution",
              ENCORE_LONG="encore", FLATBASE_SHORT="flatbase", NOSPOT_SHORT="nospot")
OFF = ("FLATBASE_SHORT", "NOSPOT_SHORT")
NAME = dict(FRENZY_WILLY_HT="HT", FRENZY_WILLY="WILLY", EXHAUSTION_SHORT="EXH", DISTRIBUTION_SHORT="DIST", ENCORE_LONG="ENCORE")
B = .24375                                                       # share of the account behind an invest of 1 (4 slots)
SPAN = dict(B28=("2026-11-18", "2026-12-22"), B29=("2026-12-22", "2026-12-31"))
KEY = ["opened_at", "pair", "entry_strategy"]


def check_sizes():
    t = json.load(open(os.path.join(os.path.dirname(R), "trading_config.json")))["thresholds"]
    for s, p in CONFIG.items():
        got = (t[p + "_invest_mult"], round(20 * t[p + "_lev_mult"]))
        assert got == TODAY[s], f"{s}: config {got} vs {TODAY[s]}"


def orders(era):
    f = glob.glob(os.path.join(R, f"BASELINE{era[1:]}_*_orders.csv"))
    assert len(f) == 1, f
    o = pd.read_csv(f[0], low_memory=False)
    o = o[(o.status == "CLOSED") & (o.entry_strategy != "MANUAL")].copy()
    o["opened_at"] = o.opened_at.astype(str).str[:19]
    assert o.entry_strategy.isin(TODAY).all() and not o.duplicated(KEY).any()
    return o


def b29_rows(o):
    return pd.DataFrame(dict(opened_at=o.opened_at, pair=o.pair, direction=o.direction, entry_strategy=o.entry_strategy, keep=True, reason="",
                             sleeve_on=~o.entry_strategy.isin(OFF), booked_pct=o.pnl_percentage.astype(float).round(6),
                             today_pct=o.pnl_percentage.astype(float).round(6), day=o.closed_at.astype(str).str[:10], source="booked", funding_pct=0.0))


def apply(t, rules, o):
    t = t.reset_index(drop=True)
    at = {k: i for i, k in enumerate(zip(*[t[c] for c in KEY]))}
    for r in rules.itertuples():
        i = at[(r.opened_at, r.pair, r.entry_strategy)]          # KeyError = the rule names no real fill
        if r.action == "BLOCK":
            t.loc[i, ["keep", "reason", "today_pct", "source", "funding_pct"]] = [False, r.why, np.nan, "", 0.0]
        else:
            assert t.keep[i], (r.opened_at, r.pair)
            t.loc[i, ["today_pct", "source", "funding_pct"]] = [float(r.pct), r.why, 0.0]
    m = t[KEY].merge(o[KEY + ["cell_multiplier", "cell_lev_multiplier"]], on=KEY, how="left", validate="1:1")
    x = t.entry_strategy.map(lambda s: TODAY[s][0] * TODAY[s][1])
    t["size_factor"] = (x / (m.cell_multiplier.astype(float) * np.maximum(1, (20 * m.cell_lev_multiplier.astype(float)).round()))).round(6)
    t["acct_x"] = (x * B).round(6)
    return t


def path(g, col, span):
    days = pd.date_range(*span)
    v = pd.Series((g[col] * g.acct_x / 100).values, index=pd.to_datetime(g.day)).groupby(level=0).sum().reindex(days, fill_value=0.0)
    e = np.r_[1.0, (1 + v.values).cumprod()]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, v.min() * 100


def cell(g, col, span):
    if not len(g):
        return "0"
    p = path(g, col, span)
    return f"{len(g)} · {(g[col] > 0).mean():.0%} · {g[col].mean():+.2f} % · {p[0]:+.2f} %/day · DD {p[1]:.0f} · worst day {p[2]:.0f}"


def table(era, t):
    span, L = SPAN[era], ["| sleeve | as traded (at today's size) | today's filters and exits |", "|---|---|---|"]
    on = t[t.sleeve_on.astype(bool)]
    for s in NAME:
        g = on[on.entry_strategy == s]
        L.append(f"| {NAME[s]} | {cell(g, 'booked_pct', span)} | {cell(g[g.keep.astype(bool)], 'today_pct', span)} |")
    k = on[on.keep.astype(bool)]
    top = (k.today_pct * k.acct_x).idxmax()
    L.append(f"| **Total** | {cell(on, 'booked_pct', span)} | {cell(k, 'today_pct', span)} |")
    L += ["", f"Without the best trade ({NAME[k.entry_strategy[top]]} {k.pair[top]} {k.today_pct[top]:+.1f} %): {cell(k.drop(top), 'today_pct', span)}.",
          "Blocked by today's filters: " + " · ".join(f"{n} {len(g)} (booked avg {g.booked_pct.mean():+.2f} %)" for n, g in on[~on.keep.astype(bool)].groupby("reason")) + "."]
    return L


def main():
    check_sizes()
    rules = pd.read_csv(os.path.join(R, "TODAY_RULES_2026-12-31.csv"))
    assert not rules.duplicated(KEY).any()
    p28, o28, o29 = os.path.join(R, "B28_TODAY_STACK_CF.csv"), orders("B28"), orders("B29")
    t28 = pd.read_csv(p28)
    cols = list(t28.columns)
    t28["reason"], t28["source"] = t28.reason.fillna(""), t28.source.fillna("")
    r28 = rules[rules.era == "B28"]
    t28 = apply(t28, r28, o28)
    t29 = apply(b29_rows(o29), rules[rules.era == "B29"], o29)
    assert len(t28) == len(o28) and len(t29) == len(o29)
    t28[cols].to_csv(p28, index=False)
    t29[cols].to_csv(os.path.join(R, "B29_TODAY_STACK_CF.csv"), index=False)
    L = ["# B29 (LIVE 2026-12-22 → 12-31) and B28 (PAPER 2026-11-18 → 12-22) on today's filters, exits and sizes", "",
         "Script scripts/build_b29_today_stack.py · per-fill files B28_ / B29_TODAY_STACK_CF.csv · changes TODAY_RULES_2026-12-31.csv.",
         "Cells: trades · win rate · average per trade · compound per calendar day · max drawdown · worst day, all at today's sizes. Bot trades only.",
         "In-sample: most of the rules shipped in December were chosen on these trades. Expect less from new trades.", "", "## B29", ""]
    L += table("B29", t29) + ["", "## B28", ""] + table("B28", t28)
    open(os.path.join(R, "B29_TODAY_STACK_2026-12-31.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
