#!/usr/bin/env python3
"""⚡👁 Scout — DIST_QUICK_TP: DISTRIBUTION_SHORT quick take profit "+4 % within 5 min" (DECISION_LOG 721, operator 2026-12-11 "yes register
both watch lines"; OBSERVE only — alert-only, never changes config; public Binance ticks only). Rides alongside DIST_TP_SHADOW (DL 605,
scripts/scout_dist_tp_shadow.py — its own frozen gate / numbers untouched).

QUESTION   reports/B29_DIST_WL_2026-12-11.md "Addendum: speed test" (scripts/B29_DIST_QUICKTP_2026-12-11.py): exit at +4 % if it trades within
           5 min of the fill, else today's Exit B. Best real cell, IN-SAMPLE: batch 17 fills +28.3 pts, all from 3 give-back losers (daily
           compound −0.058 → +0.661 %/day) · backtest −0.15 %/fill (84 saved vs 174 cut) → observe on fresh fills, never armed on this evidence.
COHORT     every CLOSED real DISTRIBUTION_SHORT fill opened ≥ DEPLOY_UTC (None → the DL 721 commit + 10 min from git, else NOT EVALUABLE),
           orders exports (paper + live, SHORT, dedup, CLOSED wins, then the newest export), operator-closed out (scout_gatekit).
RULE       ticks (scripts/quick_tp_ticks.py) from the recorded entry (opened_at, entry_price): the first trade ≥ 0.05 % THROUGH +4 % our way
           (price < entry × (1 − 4.05 %), the DIST_TP_SHADOW / study convention) ≤ 5 min after entry, not after the booked close (the fill's
           own stop came first otherwise) and +4 below the fill's own TP (entry_dist_tp_pct) → shadow = +4 − 0.07 fees (resting maker); else
           the booked pnl_percentage. Δ = shadow − booked, two-sided. Unreadable → unpriced (never counted); not published → pending.
🔒 GATE    (frozen 2026-12-11, alert only, never auto) on the FIRST 30 priced fresh fills (paced with DIST_TP_SHADOW's 30): CANDIDATE iff
           Σ Δ > 0 ∧ Σ Δ without the top fill > 0 ∧ losers saved ≥ winners cut (counts) → operator decides; else RETIRE (0 fires in the
           first 30 → Σ 0 → RETIRE). Before 30: COLLECTING. Open-time order; a still-open fill ends the prefix. The verdict is written once
           to reports/.dist_quick_tp_gate.json and never re-read.
           Shown beside it: daily compound at ONE size 0.5 × 0.24375 × 5 (DL 503, the B29 DIST study size), booked vs shadow.
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): DIST Exit B → the trail (DL 792) → the cohort = TRAIL fills only (distribution_trail_k > 0) opened
           ≥ the LATER of DEPLOY_UTC / the DL 721 commit + 10 min and the DL 792 commit + 10 min (either missing → NOT EVALUABLE); a non-fired fill
           keeps its booked % (= the live trail exit); no own-TP check any more (the trail has no TP); fresh gate key DIST_QUICK_TP_RB792@721 in
           reports/.dist_quick_tp_rb792_gate.json (the Exit B-era file is kept, never read).
Usage      venv/bin/python -I scripts/scout_dist_quick_tp_721.py [--since ISO (DRY-RUN, in-sample, gate not read)] [export.csv …]"""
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
REBASE_DL = 792   # 🔁 (DECISION_LOG 794) DIST Exit B → the trail → fresh count from the DL 792 deploy + 10 min (fresh gate key / file)
# ⚠ PLACEHOLDER — set to the DECISION_LOG 721 deploy (push time, UTC), e.g. "2026-12-11 18:30". None = the DL 721 commit + 10 min from git.
DEPLOY_UTC = None
CFG = dict(key="DIST_QUICK_TP_RB792", dl=DL, sleeve="DISTRIBUTION_SHORT", strategy="DISTRIBUTION_SHORT", X=4.0, T=5.0, thru=0.05, n_gate=30,
           one_size=0.5 * 0.24375 * 5, own_tp_col=False, require_col="distribution_trail_k", rebase_note="DL 794: the DL 792 trail rows",
           exit_txt="the DL 792 trail: no TP · arms at best net ≥ +0.40 · exit max(best − 1.0 × entry ATR, +0.10) net · own stop min(1.5 × ATR, 6 %) · hold 24 h",
           evidence="batch 17 fills +28.3 pts (3 give-back losers) · DCR −0.058 → +0.661 %/day · backtest −0.15 %/fill, 84 saved / 174 cut (B29_DIST_WL addendum)")


def deploy_ms():
    if DEPLOY_UTC:
        return _GK.rebased_floor_ms(int(pd.Timestamp(DEPLOY_UTC).value // 1_000_000), REBASE_DL)   # 🔁 (794)
    return _GK.rebased_floor_ms(_GK.dl_deploy_ms(DL, lag_min=10, label="DIST_QUICK_TP_721"), REBASE_DL)   # 🔁 (794) the later of both


def run(now_ms=None, paths=None, floor_ms=None):
    return Q.report(dict(CFG, deploy_set=bool(DEPLOY_UTC)), floor_ms if floor_ms is not None else deploy_ms(), paths=paths, now_ms=now_ms)


if __name__ == "__main__":
    Q.main(dict(CFG, deploy_set=bool(DEPLOY_UTC)), deploy_ms)
