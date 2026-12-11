#!/usr/bin/env python3
"""⚡👁 Scout — FB_QUICK_TP: FLATBASE_SHORT quick take profit "+1.5 % within 2 min" (DECISION_LOG 721, operator 2026-12-11 "yes register both
watch lines"; OBSERVE only — alert-only, never changes config; public Binance ticks only).

QUESTION   reports/B29_FB_WL_2026-12-11.md §9 (scripts/B29_FB_FASTTP_2026-12-11.py): exit at +1.5 % if it trades within 2 min of entry, else
           today's exit. Best cell of the grid, IN-SAMPLE and split: batch +22.1 pts (3 fires: 2 give-back losers saved, 1 winner cut) ·
           master −10.5 · backtest −0.11 %/fill → observe on fresh fills, never armed on this evidence.
COHORT     every CLOSED real FLATBASE_SHORT fill opened ≥ DEPLOY_UTC (None → the DL 721 commit + 10 min from git, else NOT EVALUABLE), orders
           exports (paper + live, SHORT, dedup (opened_at, pair, direction), CLOSED wins, then the newest export), operator-closed out (scout_gatekit).
RULE       ticks (scripts/quick_tp_ticks.py: fapi aggTrades < 1.9 days old, else the data.binance.vision daily archive) from the recorded entry
           (opened_at, entry_price): the first trade through entry × (1 − 1.5 %) ≤ 2 min after entry and not after the booked close → shadow
           = +1.5 − 0.07 fees (resting maker, trade-through only); else the booked pnl_percentage. Δ = shadow − booked, two-sided.
           Unreadable ticks → unpriced (listed, never counted); not yet published → pending (later fills wait).
🔒 GATE    (frozen 2026-12-11, alert only, never auto) on the FIRST 15 priced fresh fills: CANDIDATE iff Σ Δ > 0 ∧ Σ Δ without the top fill > 0
           ∧ losers saved ≥ winners cut (counts) → operator decides a ship; else RETIRE (0 fires in the first 15 → Σ 0 → RETIRE). Before 15:
           COLLECTING n/15. Fills counted in open-time order; a still-open fill ends the prefix. The verdict is written once to
           reports/.fb_quick_tp_gate.json and never re-read.
           Shown beside it: daily compound at ONE size 0.2 × 0.24375 × 5 (DL 503), booked vs shadow.
Usage      venv/bin/python -I scripts/scout_fb_quick_tp_721.py [--since ISO (DRY-RUN, in-sample, gate not read)] [export.csv …]"""
import os
import sys

import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import quick_tp_ticks as Q          # noqa: E402
import scout_gatekit as _GK         # noqa: E402

DL = 721
# ⚠ PLACEHOLDER — set to the DECISION_LOG 721 deploy (push time, UTC), e.g. "2026-12-11 18:30". None = the DL 721 commit + 10 min from git.
DEPLOY_UTC = None
CFG = dict(key="FB_QUICK_TP", dl=DL, sleeve="FLATBASE_SHORT", strategy="FLATBASE_SHORT", X=1.5, T=2.0, thru=0.0, n_gate=15,
           one_size=0.2 * 0.24375 * 5, own_tp_col=False,
           exit_txt="net TP +5 (DL 653) · price stop +10 (DL 685) · hold 72 h",
           evidence="batch +22.1 pts (2 losers saved, 1 winner cut) · master −10.5 · backtest −0.11 %/fill (B29_FB_WL §9)")


def deploy_ms():
    if DEPLOY_UTC:
        return int(pd.Timestamp(DEPLOY_UTC).value // 1_000_000)
    return _GK.dl_deploy_ms(DL, lag_min=10, label="FB_QUICK_TP_721")


def run(now_ms=None, paths=None, floor_ms=None):
    return Q.report(dict(CFG, deploy_set=bool(DEPLOY_UTC)), floor_ms if floor_ms is not None else deploy_ms(), paths=paths, now_ms=now_ms)


if __name__ == "__main__":
    Q.main(dict(CFG, deploy_set=bool(DEPLOY_UTC)), deploy_ms)
