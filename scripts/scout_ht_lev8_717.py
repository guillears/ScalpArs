#!/usr/bin/env python3
"""🎚🔒 Scout — WILLY_HT at 8× revert gate (DECISION_LOG 717, operator 2026-12-10 "set HT to 8x, keep the rest at 5x", DECLARED OVERRIDE,
PAPER; ALERT-only — never changes config; no network).

CHANGE     frenzy_willy_ht_lev_mult 0 (HT followed WILLY's 5×) → 0.4 = HT at its OWN 8×; HT's margin unchanged by DL 717 (WILLY's 0.75 × the
           size fraction 1.0; since DL 718 HT's own invest mult, 0.75 at deploy — any margin is fine here, the gate reads net %). One HT stop ≈ 3.8 % → 6.1 % of the account. WILLY / EXH / ENCORE / DIST / Flatbase unchanged (5×).
           Evidence (B28): HT 19 kept fills · 74 % WR · PF 4.03 · +3.32 %/fill; book +5.70 → +7.11 %/day, worst day −11.1 % unchanged;
           liquidation limit ≈ 14× (reports/SIZING_THREE_LIMITS_2026-12-10). Caveat: the 2-year backtest is −0.12 %/trade.
COHORT     CLOSED FRENZY_WILLY_HT fills OPENED ≥ DEPLOY_UTC (below; until it is set: the DL 717 commit + 10 min from git, else NOT EVALUABLE),
           orders exports (paper + live, dedup (opened_at, pair, direction), CLOSED wins, newest export wins), operator-closed out
           (scout_gatekit). P&L = booked pnl_percentage (net, price %; the same at any leverage). Fills the exchange brackets opened below 8× are
           counted (the rule is on HT after the change) and shown apart.
🔒 GATE    (frozen 2026-12-10, never re-fit) ① the FIRST 15 counted fills in open-time order: avg net % < 0 → REVERT · ② any UTC day (close day,
           per book) on which the bot's realised loss across ALL sleeves (MANUAL out) > 20 % of start-of-day equity → REVERT. The exports carry no
           balance column → start-of-day equity is APPROXIMATED as the stated ACCOUNT (ACCOUNT_AT_DEPLOY_USD pinned at the deploy, --account overrides)
           + Σ realised $ of that book closed since the deploy before that day (deposits / withdrawals not seen — stated in the output); the
           HT-only day $ vs the stated account is shown beside it and also flags REVERT above 20 %.
           REVERT = frenzy_willy_ht_lev_mult 0.4 → 0 (HT back to WILLY's 5×) — operator decides. Else KEEP / collecting n/15.
           ① is decided on the first 15 only: it waits while an HT fill opened before the 15th is still open (stateless and deterministic —
           a later fill never moves it).
Usage      venv/bin/python -I scripts/scout_ht_lev8_717.py [--account USD] [export.csv …]"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
import export_glob as _EG          # noqa: E402
import scout_gatekit as _GK        # noqa: E402

DL = 717
# ⚠⚠ PLACEHOLDER — set to the DECISION_LOG 717 deploy (the push / commit time, UTC), e.g. "2026-12-10 18:30". None = the DL 717 commit + 10 min
# read from git (NOT EVALUABLE until that commit exists).
DEPLOY_UTC = None
# 🔒 the account the day-loss leg is judged against (deep review 12-10: never the config's paper_balance — the paper book had drifted far from it):
# the dashboard's Sleeve Sizing "sizing equity" at the DL 717 deploy (operator screen 2026-12-10 ≈ 21:30 UTC: $5,225). --account overrides.
ACCOUNT_AT_DEPLOY_USD = 5225.0
N_GATE = 15
DAY_LOSS_FRAC = 0.20
NEW_LEV = 8
HT = "FRENZY_WILLY_HT"
REVERT_TXT = "frenzy_willy_ht_lev_mult 0.4 → 0 (HT back to WILLY's 5×; margin unchanged) — operator decides, log it in DECISION_LOG"
EXPORT_GLOB = os.path.expanduser("~/Downloads/scalpars_orders_paper_*.csv")
COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl", "pnl_percentage", "close_reason", "is_paper", "leverage")


def _ts(s):
    return pd.to_datetime(pd.Series(s).astype(str).str[:19].str.replace(" ", "T"), errors="coerce", format="%Y-%m-%dT%H:%M:%S")


def load(paths=None):
    """every export row (paper + live), dedup (opened_at[:19], pair, direction) — a CLOSED row wins, then the newest export."""
    paths = paths if paths is not None else sorted(_EG.glob_exports(EXPORT_GLOB), key=os.path.getmtime)
    fr = []
    for k, f in enumerate(paths):
        try:
            fr.append(pd.read_csv(f, low_memory=False, usecols=lambda c: c in COLS).assign(_m=k))
        except Exception:
            continue
    if not fr:
        return pd.DataFrame(columns=list(COLS) + ["o", "c", "pct", "usd", "es", "paper"])
    a = pd.concat(fr, ignore_index=True)
    for c in COLS:
        if c not in a:
            a[c] = None
    a["_k"] = a.opened_at.astype(str).str.replace(" ", "T").str[:19]
    a["_c"] = (a.status.astype(str).str.upper() == "CLOSED").astype(int)
    a = a.sort_values(["_c", "_m"], kind="stable").drop_duplicates(["_k", "pair", "direction"], keep="last")
    a["o"] = _ts(a.opened_at).values
    a["c"] = _ts(a.closed_at).values
    a["pct"] = pd.to_numeric(a.pnl_percentage, errors="coerce")
    a["usd"] = pd.to_numeric(a.pnl, errors="coerce")
    a["es"] = a.entry_strategy.astype(str)
    a["paper"] = a.is_paper.astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))
    return a[a.o.notna()].drop(columns=["_c", "_k"]).sort_values("o").reset_index(drop=True)


def stated_account():
    """the account the day-loss leg is judged against when no balance is in the exports: ACCOUNT_AT_DEPLOY_USD (pinned at the deploy); unset →
    None → the leg reads NOT EVALUABLE (never a silent default)."""
    try:
        v = float(ACCOUNT_AT_DEPLOY_USD) if ACCOUNT_AT_DEPLOY_USD is not None else 0.0
        return v if v > 0 else None
    except Exception:
        return None


def deploy_ms():
    if DEPLOY_UTC:
        return int(pd.Timestamp(DEPLOY_UTC).value // 1_000_000)
    return _GK.dl_deploy_ms(DL, lag_min=10, label="HT_LEV8_717")


def gate_fills(a, since):
    """→ (counted HT fills: CLOSED, opened ≥ since, finite pct, operator-closed out; operator-closed excluded; HT rows still OPEN)."""
    ht = a[(a.es == HT) & (a.o >= since)]
    op = ht[ht.status.astype(str).str.upper() != "CLOSED"]
    c = ht[(ht.status.astype(str).str.upper() == "CLOSED") & np.isfinite(ht.pct.astype(float))]
    c, ox = _GK.split_operator_closed(c) if len(c) else (c, c.iloc[0:0])
    return c.sort_values("o").reset_index(drop=True), ox, op


def verdict_15(pcts):
    """① the frozen rule on the first 15 booked % → (verdict, text). Pure."""
    x = np.asarray(pcts, float)
    if len(x) < N_GATE:
        return "COLLECTING", f"{len(x)}/{N_GATE}" + (f" · WR {np.mean(x > 0):.0%} · avg {x.mean():+.2f} %" if len(x) else "")
    y = x[:N_GATE]
    return ("REVERT" if float(y.mean()) < 0 else "KEEP"), f"first {N_GATE}: WR {np.mean(y > 0):.0%} · avg {y.mean():+.2f} % · Σ {y.sum():+.1f} pts"


def day_rows(a, since, account):
    """② per (UTC close day, book) since the deploy: bot $ (all sleeves, MANUAL out), HT $, approximated start-of-day equity → list of dicts.
    Equity = account + Σ realised $ of that book (every closed row, MANUAL included — account money) closed since the deploy before the day."""
    out = []
    if account is None or not len(a):
        return out
    cl = a[(a.status.astype(str).str.upper() == "CLOSED") & a.c.notna() & (a.c >= since)].copy()
    if not len(cl):
        return out
    cl["usd"] = cl.usd.fillna(0.0)
    cl["day"] = cl.c.dt.normalize()
    for paper, g in cl.groupby("paper"):
        eq = float(account)
        for day, d in g.sort_values("c").groupby("day"):
            bot = d[d.es != "MANUAL"]
            usd_bot, usd_ht = float(bot.usd.sum()), float(d[d.es == HT].usd.sum())
            out.append(dict(day=f"{day:%Y-%m-%d}", book=("paper" if paper else "live"), eq=eq, bot=usd_bot, ht=usd_ht, n=len(bot),
                            bot_pct=(usd_bot / eq * 100.0 if eq > 0 else float("nan")), ht_pct=usd_ht / float(account) * 100.0,
                            alert=(eq > 0 and usd_bot < -DAY_LOSS_FRAC * eq) or (usd_ht < -DAY_LOSS_FRAC * float(account))))
            eq += float(d.usd.sum())
    return out


def lines(a, floor_ms, account):
    """→ printed lines. Never raises."""
    try:
        if floor_ms is None:
            return [f"⚠ NOT EVALUABLE — DEPLOY_UTC is not set and the DECISION_LOG {DL} commit is not in git yet; nothing is counted."]
        if a is None or not len(a):
            return ["no exports"]
        since = pd.Timestamp(int(floor_ms), unit="ms")
        c, ox, op = gate_fills(a, since)
        L = [f"Cohort: FRENZY_WILLY_HT fills opened ≥ {since:%Y-%m-%d %H:%M} UTC" + (" (DEPLOY_UTC)" if DEPLOY_UTC else " (DL 717 commit + 10 min — set DEPLOY_UTC)")
             + f" · {_GK.operator_closed_line(ox)}"]
        lev = pd.to_numeric(c.leverage, errors="coerce") if len(c) else pd.Series(dtype=float)
        if len(c) and (lev < NEW_LEV - 1e-9).any():
            L.append(f"  {int((lev < NEW_LEV - 1e-9).sum())} of them opened below {NEW_LEV}× (exchange brackets / DL 535 keep) — counted, the rule is on HT after the change")
        v, txt = verdict_15(c.pct.tolist())
        if v != "COLLECTING" and len(op) and op.o.min() < c.o.iloc[N_GATE - 1]:
            v, txt = "WAITING", txt + f" · ⏳ {len(op)} HT fill(s) opened before the 15th still open — decided once they close"
        fired = []
        L.append(f"① first {N_GATE} fills avg net % < 0 → REVERT: **{v}** — {txt}")
        if v == "REVERT":
            fired.append(f"⛔ ① first {N_GATE} HT fills at 8× average below 0 → REVERT: {REVERT_TXT}.")
        rows = day_rows(a, since, account)
        if account is None:
            L.append("② day-loss leg: NOT EVALUABLE — no balance column in the exports and no stated account (ACCOUNT_AT_DEPLOY_USD / --account).")
        else:
            L.append(f"② a UTC day losing > {DAY_LOSS_FRAC:.0%} of start-of-day equity → REVERT. ⚠ The orders exports carry no balance: equity = the stated "
                     f"account ${account:,.0f} + realised $ since the deploy (deposits / withdrawals unseen) — and the HT-only day $ is checked vs ${account:,.0f} too.")
            worst = sorted(rows, key=lambda r: r["bot_pct"])[:3]
            if not rows:
                L.append("  no closed fill since the deploy yet")
            for r in worst:
                L.append(f"  - worst {r['day']} ({r['book']}): bot ${r['bot']:+,.2f} = {r['bot_pct']:+.1f} % of ≈ ${r['eq']:,.0f} · HT ${r['ht']:+,.2f} = "
                         f"{r['ht_pct']:+.1f} % of the account" + (" → 🛑 REVERT" if r["alert"] else ""))
            for r in rows:
                if r["alert"]:
                    fired.append(f"⛔ ② {r['day']} ({r['book']}): bot {r['bot_pct']:+.1f} % of ≈ start-of-day equity / HT {r['ht_pct']:+.1f} % of the account "
                                 f"→ REVERT: {REVERT_TXT}.")
        L.append("Verdict: " + ("🛑 REVERT" if fired else ("✅ KEEP 8×" if v == "KEEP" else (f"⏳ waiting ({N_GATE} closed, an earlier HT still open)" if v == "WAITING" else f"⏳ collecting {min(len(c), N_GATE)}/{N_GATE}"))) + " (alert only)")
        return L + ([""] + fired if fired else [])
    except Exception as e:
        return [f"unreadable ({str(e)[:100]})"]


def run(now_ms=None, paths=None, floor_ms=None, account=None):
    floor = floor_ms if floor_ms is not None else deploy_ms()
    acct = account if account is not None else stated_account()
    return [f"## 🎚🔒 WILLY_HT at 8× — revert gate (DECISION_LOG {DL}, declared override, paper; alert only)", ""] \
        + lines(load(paths), floor, acct) + [""]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--account", type=float, default=None)
    p.add_argument("paths", nargs="*")
    a = p.parse_args(argv)
    print("\n".join(run(paths=(a.paths or None), account=a.account)))


if __name__ == "__main__":
    main()
