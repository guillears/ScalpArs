#!/usr/bin/env python3
"""🔥 Scout — DIST_HOT_SMALL alert (DECISION_LOG 835, 2026-12-25, operator "yes, build it"; ALERT-only, never changes config).

RULE (engine)   services/distribution.hot_small_block: a DISTRIBUTION_SHORT signal that passed every other rule is BLOCKED when its 1h RSI is
                ≥ 95 AND the red signal candle fell less than 3 % (exactly −3 % trades). An unreadable value never blocks.
EVIDENCE        backtest 19 of 1,456 fills · 26 % · −1.96 %/fill (before 2026 7 · +0.58, 2026 12 · −3.44); B28 1 fill, −6.2. The same RSI with
                a bigger candle: 17 · +2.30. Found after looking at the data → a declared override, not a proven filter.
COHORT          BLOCKED DIST_HOT_SMALL journal rows (decisions exports, e = DISTRIBUTION), signal time ≥ the DL 835 commit + 10 min, one per
                coin per 24 h hold.
SHADOW PRICE    scout_distribution_586.price_blocked: the row's OWN target and stop (incl. the 24 h floor target, DL 829) on the 1m path from
                the decision price, modelled slip, fees. Funding NOT priced (usually paid by a short on a pumped coin → flatters the blocked side →
                leans toward the alert, the safe side).
ALERT (frozen)  read ONCE at the first 5 priced blocked signals: Σ net > 0 → REVERT ALERT (the operator decides on
                distribution_hot_small_block_enabled) · else KEEP. The running total goes on after the read.
                State reports/SCOUT_DIST_HOT_SMALL_835.json.
Usage: venv/bin/python scripts/scout_dist_hot_small_835.py"""
import os
import sys

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)

import scout_dist_crash_funding_651 as CF      # noqa: E402  one_per_coin
import scout_distribution_586 as DS            # noqa: E402  load_journal / price_blocked / _freeze / _W
import scout_gatekit as GK                     # noqa: E402

DL = 835
BLOCK = "DIST_HOT_SMALL"
GATE_N = 5
STATE = os.path.join(_R, "reports", "SCOUT_DIST_HOT_SMALL_835.json")
CACHE = os.path.join(_R, "reports", ".dist_hot_small_cache.json")


def gate(rows):
    """rows = [(utc day, net %)] in signal-time order → (verdict, text, n). Pure."""
    xs = [x for _, x in rows if x is not None]
    if len(xs) < GATE_N:
        return "COLLECTING", f"⏳ {len(xs)}/{GATE_N} priced — alert: the first {GATE_N} blocked signals, Σ net > 0 → REVERT · else KEEP — read once, frozen", None
    xs = xs[:GATE_N]
    s = sum(xs)
    info = f"first {GATE_N} blocked signals: Σ {s:+.2f} % · mean {s / GATE_N:+.2f} % · {sum(x > 0 for x in xs)} won (ex-funding)"
    if s > 0:
        return "REVERT", f"🔴 {info} → the filter removed trades that made money: tell the operator, who decides", GATE_N
    return "KEEP", f"🟢 {info} → the blocked trades did not make money: keep the filter", GATE_N


def report(journal=None, frame=None, now_ms=None, state_path=STATE, floor_ms="auto", pricer=None, cache_path=CACHE):
    out = [f"## 🔥 DIST_HOT_SMALL (DECISION_LOG {DL}) — revert alert (alert only)",
           "blocked = 1h RSI ≥ 95 ∧ red candle under 3 % · evidence: backtest 19 · 26 % · −1.96 %/fill (almost all in 2026) · B28 1 · −6.2"]
    if floor_ms == "auto":
        floor_ms = GK.dl_deploy_ms(DL, lag_min=10, label=f"DIST_HOT_SMALL (DECISION_LOG {DL})")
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
