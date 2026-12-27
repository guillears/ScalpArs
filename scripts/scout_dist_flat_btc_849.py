#!/usr/bin/env python3
"""🫥 Scout — DIST_FLAT_BTC alert (DECISION_LOG 849, 2026-12-27, operator "yes, build the DIST filter"; ALERT-only, never changes config).

RULE (engine)   services/distribution.flat_btc_block: a DISTRIBUTION_SHORT signal that passed every other rule is BLOCKED when BTC's 1h ADX(14) ≤ 20
                AND ETH's 24 h move ≤ −0.5 % (last closed hour). An unreadable value never blocks.
EVIDENCE        reports/DIST_BTC_ADX_2026-12-27.md (Addendum): backtest 130 of 1,431 fills · 28 % · −1.20 (all 3 periods negative); B28 2 and live 2, all
                lost. Found after looking at the data → a declared override, not a proven filter.
COHORT · PRICE  as scout_dist_hot_small_835: BLOCKED journal rows ≥ the DL 849 commit + 10 min, one per coin per 24 h, the row's OWN target and
                stop on the 1m path; funding not priced (leans toward the alert).
ALERT (frozen)  read ONCE at the first 5 priced blocked signals: Σ net > 0 → REVERT ALERT (the operator decides on
                distribution_flat_btc_block_enabled) · else KEEP. State reports/SCOUT_DIST_FLAT_BTC_849.json.
Usage: venv/bin/python scripts/scout_dist_flat_btc_849.py"""
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)

import scout_dist_crash_funding_651 as CF      # noqa: E402  one_per_coin
import scout_distribution_586 as DS            # noqa: E402  load_journal / price_blocked / _freeze / _W
import scout_dist_hot_small_835 as HS       # noqa: E402  gate
import scout_gatekit as GK                     # noqa: E402

DL = 849
BLOCK = "DIST_FLAT_BTC"
GATE_N, gate = HS.GATE_N, HS.gate      # the same alert: first 5 priced, Σ net > 0 → REVERT
STATE = os.path.join(_R, "reports", "SCOUT_DIST_FLAT_BTC_849.json")
CACHE = os.path.join(_R, "reports", ".dist_flat_btc_cache.json")


def report(journal=None, frame=None, now_ms=None, state_path=STATE, floor_ms="auto", pricer=None, cache_path=CACHE):
    out = [f"## 🫥 DIST_FLAT_BTC (DECISION_LOG {DL}) — revert alert (alert only)",
           "blocked = BTC 1h ADX ≤ 20 ∧ ETH 24 h ≤ −0.5 % · evidence: backtest 130 · 28 % · −1.20 %/fill (3 of 3 periods negative) · B28 + live 4 of 4 lost"]
    if floor_ms == "auto":
        floor_ms = GK.dl_deploy_ms(DL, lag_min=10, label=f"DIST_FLAT_BTC (DECISION_LOG {DL})")
    if floor_ms is None:
        out.append(f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.")
        return "\n".join(out)
    j = DS.load_journal() if journal is None else journal
    a = DS._W.load(sleeve=DS.DISTRIBUTION_SHORT, cols=DS.COLS) if frame is None else frame
    nots = sorted(x for x in (DS._W._f(v) for v in (a.notional_value.tolist() if len(a) and "notional_value" in a.columns else [])) if x)
    med = nots[len(nots) // 2] if nots else None
    j = CF.one_per_coin(j, block=BLOCK)
    rows, lines, halted = DS.price_blocked(j, floor_ms, med, now_ms, pricer, cache_path, block=BLOCK)
    g = gate(rows)
    st = DS._freeze(state_path, g if med is not None else (g[0], g[1], None), now_ms) if state_path else None
    if st and st.get("verdict"):
        out.append(f"FROZEN ({st.get('run_at')}): {st['verdict']} — {st.get('detail')}")
    else:
        out.append(f"now: {g[0]} — {g[1]}" + (" (⚠ state file unreadable — nothing frozen)" if state_path and st is None else ""))
    if rows:
        out.append(f"  all blocked so far: N {len(rows)} · {sum(x > 0 for _, x in rows)} won · Σ {sum(x for _, x in rows):+.2f} %")
    if med is None:
        out.append("  ⚠ no DIST fill notional yet: blocked signals priced at 0 slip (flatters them) — not frozen until one exists")
    if halted:
        out.append(f"  ⏸ pricing halted at {halted} — later signals wait for the next run")
    out.append("  ⚠ funding not priced — a short on a pumped coin usually pays it → the blocked side looks a little better than it was")
    out.extend(lines[-20:])
    return "\n".join(out)


if __name__ == "__main__":
    print(report())
