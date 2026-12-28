#!/usr/bin/env python3
"""🔄 Scout — EXH_REVERSAL alert (DECISION_LOG 868, operator 2026-12-28 "yes, build the EXH reversal filter"; declared override, LIVE; ALERT-only).

RULE (engine)   services/exhaustion.reversal_block, the last EXH rule gate: a FRENZY-universe EXHAUSTION_SHORT signal is skipped while the market turns
                up with force: bearish share down ≥ 5 points in 60 min ∧ BTC ≥ +0.25 % over 4 closed 1h bars ∧ BTC 1h ATR(14) ≥ 0.75 %. Unreadable
                never blocks.
EVIDENCE        reports/EXH_BEAR_DIRECTION_2026-12-28.md — skipped 132 · 34 % · −1.09 vs +1.09; B28 8 · 38 % · −1.45 vs +1.69.
COHORT / PRICE  as scout_exh_squeeze_838.py (its price / gate / fetch are used unchanged; funding included).
ALERT (frozen)  read ONCE at the first 5 priced skips: Σ net > 0 → REVERT ALERT (the operator decides on exhaustion_reversal_block_enabled) · else KEEP.
Usage: venv/bin/python -I scripts/scout_exh_reversal_868.py"""
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
import scout_exh_squeeze_838 as SQ8            # noqa: E402  report (cohort, pricing with funding, first-5 gate, freeze)

DL, LINE = 868, "EXH_REVERSAL"
STATE = os.path.join(_R, "reports", "SCOUT_EXH_REVERSAL_868.json")
CACHE = os.path.join(_R, "reports", ".exh_reversal_868_cache.json")
CUTS = dict(rev_drop_min=5.0, rev_btc4h_min=0.25, rev_atr1h_min=0.75)   # the study's cuts, frozen here
SPEC = dict(dl=DL, line=LINE, key="FIRST5@868", cuts=CUTS, cuts_txt="5 points / +0.25 % / 0.75 %",
            head="🔄 EXH_REVERSAL alert (DECISION_LOG 868, declared override) — skipped = bearish share falling ∧ BTC up over 4 h ∧ BTC volatile · evidence: "
                 "2020–23 54 · 33 % · −0.98, 2023–25 52 · 33 % · −1.07, 2025–26 26 · 38 % · −1.32, B28 8 · 38 % · −1.45, live 0 of 7")


def report(journal, state_path=STATE, cache_path=CACHE, **kw):
    return SQ8.report(journal, state_path=state_path, cache_path=cache_path, spec=SPEC, **kw)


def run(now_ms=None):
    import scout_exhaustion_short as SC
    return [f"## 🔄 EXH_REVERSAL (DL {DL})", "", "```", report(SC.load_journal(), now_ms=now_ms), "```", ""]


if __name__ == "__main__":
    print("\n".join(run()))
