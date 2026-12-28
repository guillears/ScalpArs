#!/usr/bin/env python3
"""🐂 Scout — EXH_RALLY alert (DECISION_LOG 865, operator 2026-12-28 "yes, build the EXH rally filter"; declared override, LIVE; ALERT-only).

RULE (engine)   services/exhaustion.rally_block, judged before EXH_REVERSAL: a FRENZY-universe EXHAUSTION_SHORT signal is skipped while BTC is in a rally
                (7 days ≥ +5 % ∧ ≤ 5 % under its 90-day high ∧ 1h close > EMA50 ∧ daily EMA50 > EMA200) AND the coin's top-trader account ratio did
                not fall more than 0.05 in 30 min. Unreadable never blocks.
EVIDENCE        reports/ALL_MARKETS_READINESS_2026-12-28.md — skipped 142 · 39 % · −0.64 (2023-25 −0.44, 2025-26 −1.16).
COHORT / PRICE  as scout_exh_squeeze_838.py (its price / gate / fetch are used unchanged; funding included).
ALERT (frozen)  read ONCE at the first 5 priced skips: Σ net > 0 → REVERT ALERT (the operator decides on exhaustion_rally_block_enabled) · else KEEP.
Usage: venv/bin/python -I scripts/scout_exh_rally_865.py"""
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
import scout_exh_squeeze_838 as SQ8            # noqa: E402  report (cohort, pricing with funding, first-5 gate, freeze)

DL, LINE = 865, "EXH_RALLY"
STATE = os.path.join(_R, "reports", "SCOUT_EXH_RALLY_865.json")
CACHE = os.path.join(_R, "reports", ".exh_rally_865_cache.json")
CUTS = dict(rally_r7_min=5.0, rally_off90_max=5.0, rally_acct_min=-0.05)   # the study's cuts, frozen here
SPEC = dict(dl=DL, line=LINE, key="FIRST5@865", cuts=CUTS, cuts_txt="+5 % / 5 % / −0.05",
            head="🐂 EXH_RALLY alert (DECISION_LOG 865, declared override) — skipped = BTC rally ∧ top-trader account ratio not falling · evidence: "
                 "2023–25 103 · 40 % · −0.44, 2025–26 39 · 36 % · −1.16, B28 and live 0")


def report(journal, state_path=STATE, cache_path=CACHE, **kw):
    return SQ8.report(journal, state_path=state_path, cache_path=cache_path, spec=SPEC, **kw)


def run(now_ms=None):
    import scout_exhaustion_short as SC
    return [f"## 🐂 EXH_RALLY (DL {DL})", "", "```", report(SC.load_journal(), now_ms=now_ms), "```", ""]


if __name__ == "__main__":
    print("\n".join(run()))
