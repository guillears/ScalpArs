#!/usr/bin/env python3
"""🏔 Scout — EXH_OLD_TOP revert alert + the fresh-top count (DECISION_LOG 832, operator 2026-12-24 "yes, build it"; declared override, LIVE;
ALERT-only — never changes config).

WHAT       services/exhaustion.old_top_block refuses a FRENZY-universe EXHAUSTION_SHORT signal whose 24 h high is older than
           exhaustion_old_top_max_age_h (0.75 h) — judged after EXH_DD_BTCRSI. Each refusal is journaled BLOCKED (exh_block EXH_OLD_TOP) with the shadow fields.
COHORT     BLOCKED EXH_OLD_TOP journal rows with a signal at / after the DECISION_LOG 832 commit + 10 min (forward only), one per (pair, signal bar);
           a skip on a coin < 24 h after a counted skip on the same coin is left out (the bot and the study hold one position per coin).
PRICE      scout_exh_ssc_oivol.price_signal: entry = the decision price, 1m path, the journaled TP / SL, 24 h, fees and the modelled slip. No funding.
🔒 GATE    frozen, read ONCE at the first prefix of ≥ 20 priced refusals on ≥ 8 UTC days, once the kept fills of that window could have closed (+ 48 h)
           AND an orders export downloaded after that exists (else the kept side would be cut short):
           mean > 0 AND ≥ the kept EXH fills' mean (same window, same slip model; < 5 kept fills → +0.89, the fresh-top mean of the study) → REVERT ALERT
           · else KEEP. The running total is shown at every run — a positive one is money the filter did not make so far.
           Bias: skips are priced without funding, kept fills include it → leans toward REVERT. Skips under a top > 3 h old are shown apart (information
           only: they were good in 2024-26, 60 · +1.27, and flat on the unseen years, 23 · +0.07 — too few to split the rule).
FRESH      the booked LIVE EXH fills since the deploy with a 24 h high ≤ the cut (entry_exh_high_age_h): N · WR · mean · Σ. The 1.25× size switch
           (exhaustion_fresh_top_size_enabled, OFF) is brought to the operator at 20 of them, if positive overall.
EVIDENCE   reports/EXH_AB_OOS_2026-12-24.md — old vs fresh tops, %/fill: unseen 2020-09 → 2024-05 233 · −0.16 vs +0.48 · 2024-06 → 2026-11
           429 · +0.26 vs +1.15 · B28 13 · +0.46 vs +1.31. Breakeven trades, not losers → below the locked filter bar.
NETWORK    fapi 1m klines via scout_exh_exit_override (weight-capped, stops on 418 / 429); cache shared with the DL 582 gate.
Usage: venv/bin/python -I scripts/scout_exh_old_top_832.py"""
import math
import os
import sys
import time
import urllib.error

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_exh_ssc_oivol as SO               # noqa: E402  price_signal / row_levels / _load / _save / _ms / _f / cache
import scout_exh_regime_650 as RG              # noqa: E402  kept_ref (the kept fills on the same slip model) · _save
XO = SO.XO                                      # NetStop

DL, LINE = 832, "EXH_OLD_TOP"
GATE_N, GATE_DAYS, REF_MIN_FILLS, REF_FALLBACK = 20, 8, 5, 0.89
HOLD_MS = 24 * 3_600_000
SETTLE_MS = 48 * 3_600_000                      # freeze only once the last kept fill of the window could have closed (24 h window + 24 h hold)
FRESH_N, FRESH_MAX_H = 20, 0.75                 # the study's cut, frozen here — a later change of the live cut never re-labels these fills
STATE = os.path.join(_R, "reports", "SCOUT_EXH_OLD_TOP_832.json")
KEY = "FIRST20@832"


def cohort(journal, floor_ms, line=LINE):
    """the BLOCKED rows of one block code (EXH_OLD_TOP; 🧨 838 passes its own) at / after floor_ms, signal-time order, one per (pair, signal bar). floor_ms None → []."""
    if floor_ms is None or journal is None or not len(journal):
        return []
    out = []
    for r in journal.to_dict("records"):
        t = SO._ms(r.get("exh_signal_at")) if str(r.get("exh_block") or "") == line else None
        if t is not None and t >= floor_ms:
            r["_t"] = t
            out.append(r)
    out.sort(key=lambda r: (r["_t"], str(r.get("pair"))))
    seen, uniq = set(), []
    for r in out:                                   # the journal can repeat a signal across exports
        k = (str(r.get("pair")), r["_t"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def one_per_coin(coh):
    """drops a skip < 24 h (the max hold) after the last COUNTED skip on the same coin. → (kept rows, n dropped). Pure."""
    last, out = {}, []
    for r in coh:
        k = str(r.get("pair"))
        if k in last and r["_t"] - last[k] < HOLD_MS:
            continue
        last[k] = r["_t"]
        out.append(r)
    return out, len(coh) - len(out)


def orders_ms(paths=None):
    """the download time (ms) of the newest orders export; none → None."""
    import scout_exhaustion_short as SC
    st = [t for t in (SO._ms(SC._EG.export_stamp(p)) for p in (SC._EG.glob_exports(SC.ORDER_PATTERN) if paths is None else paths)) if t is not None]
    return max(st) if st else None


def _day(t_ms):
    return time.strftime("%Y-%m-%d", time.gmtime(t_ms / 1000))


def kept_ref(fills, a_ms, b_ms):
    """(mean, source) of the kept fills opened in [a, b + 24 h]; fewer than REF_MIN_FILLS → the study's fresh-top mean."""
    ref, n, src = RG.kept_ref(fills, a_ms, b_ms)
    return (ref, f"{n} {src}") if n >= REF_MIN_FILLS else (REF_FALLBACK, f"the study's fresh-top mean; only {n} kept fills in the window")


def verdict(rows, ref_fn):
    """rows = [(t_ms, net %)] in signal-time order; ref_fn(a_ms, b_ms) → (mean, source). → (state, text, last counted t_ms or None)."""
    for n in range(GATE_N, len(rows) + 1):
        days = {_day(t) for t, _ in rows[:n]}
        if len(days) < GATE_DAYS:
            continue
        xs = [x for _, x in rows[:n]]
        m = sum(xs) / n
        ref, src = ref_fn(rows[0][0], rows[n - 1][0])
        info = f"first {n} skipped signals ({len(days)} days): mean {m:+.2f} % · WR {100.0 * sum(x > 0 for x in xs) / n:.0f} % vs kept {ref:+.2f} % ({src})"
        if m > 0 and m >= ref:
            return "REVERT ALERT", f"{info} → skipping cost money: switch EXH_OLD_TOP off (operator decides; never automatic)", rows[n - 1][0]
        return "KEEP", f"{info} → keep the block", rows[n - 1][0]
    return "COLLECTING", f"{len(rows)}/{GATE_N} priced on {len({_day(t) for t, _ in rows})}/{GATE_DAYS} days", None


def fresh_line(fills, floor_ms):
    """the 20-trade count behind the 1.25× size switch: booked LIVE fills since the deploy on a top ≤ FRESH_MAX_H old."""
    import pandas as pd
    head = f"  fresh tops (≤ {FRESH_MAX_H * 60:.0f} min), live fills since the deploy: "
    if fills is None or not len(fills) or "entry_exh_high_age_h" not in fills or "is_paper" not in fills:
        return head + f"0/{FRESH_N}"
    o = pd.to_datetime(fills.opened_at.astype(str).str[:19], errors="coerce")
    age = pd.to_numeric(fills.entry_exh_high_age_h, errors="coerce")
    live = fills.is_paper.astype(str).str.lower().isin(("false", "0", "0.0"))
    x = pd.to_numeric(fills.pnl_percentage[(o >= pd.Timestamp(int(floor_ms), unit="ms")) & (age <= FRESH_MAX_H + 1e-9) & live], errors="coerce").dropna()
    if not len(x):
        return head + f"0/{FRESH_N}"
    out = head + f"{len(x)}/{FRESH_N} · WR {100.0 * (x > 0).mean():.0f} % · mean {x.mean():+.2f} % · Σ {x.sum():+.2f} %"
    if len(x) >= FRESH_N:
        out += (" → 🔔 READY: bring the 1.25× size switch to the operator" if x.sum() > 0 else " → not positive: keep the 1.25× size off")
    return out


def report(journal, fills=None, now_ms=None, state_path=STATE, floor_ms="auto", fills_ms="auto"):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    out = [f"🏔 EXH_OLD_TOP revert alert (DECISION_LOG {DL}, declared override) — skipped = 24 h high > 45 min old (FRENZY universe) · evidence: "
           "unseen 2020–24 −0.16 vs +0.48 %/fill, 2024–26 +0.26 vs +1.15; all years +0.420 → +0.420 %/day, max DD −49.4 → −44.8 %"]
    if floor_ms == "auto":
        import scout_gatekit as GK
        floor_ms = GK.dl_deploy_ms(DL, label=f"EXH_OLD_TOP (DECISION_LOG {DL})")
    if floor_ms is None:
        return "\n".join(out + [f"  ⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet: nothing counted"])
    try:
        from config import trading_config as _tc
        cut = float(_tc.thresholds.exhaustion_old_top_max_age_h)
        if abs(cut - FRESH_MAX_H) > 1e-9:
            out.append(f"  ⚠ the live cut is {cut:g} h, not {FRESH_MAX_H:g} h: skips made under different cuts are mixed here — read by hand")
    except Exception:
        out.append("  ⚠ the live cut could not be read")
    full = cohort(journal, floor_ms)
    coh, rep = one_per_coin(full)
    ages = {}
    cache = SO._load(SO.CACHE) or {}
    rows, nodata, halted = [], [], None
    for r in coh:
        lv = SO.row_levels(r.get("exh_tp_pct"), r.get("exh_sl_pct"), r.get("exh_atr_pct"))
        tag = f"{r.get('pair')} {str(r.get('exh_signal_at'))[:16]}"
        if lv is None:
            nodata.append(tag + " (no TP / SL / ATR)")
            continue
        try:
            p = SO.price_signal(str(r.get("pair")), r["_t"], SO._f(r.get("exh_decision_price")), lv[0], lv[1], SO._f(r.get("exh_model_slip_pct")),
                                cache, now_ms)
        except XO.NetStop as e:
            halted = f"{tag}: {e}"
            break
        except (urllib.error.URLError, OSError, ValueError, TypeError) as e:
            halted = f"{tag}: {type(e).__name__}"
            break
        if p is None:
            halted = f"{tag}: path not complete yet"
            break
        if p == "NO_DATA" or not math.isfinite(float(p[0])):
            nodata.append(tag)
            continue
        rows.append((r["_t"], float(p[0])))
        ages.setdefault((SO._f(r.get("exh_high_age_h")) or 0.0) > 3.0, []).append(float(p[0]))
    SO._save(cache, SO.CACHE)                       # keep the priced paths — never re-fetch the whole cohort every run
    tot = sum(x for _, x in rows)
    out.append(f"  skipped signals {len(full)}" + (f" ({rep} repeats on the same coin within 24 h left out)" if rep else "") + f" · priced {len(rows)}"
               + (f" · WR {100.0 * sum(x > 0 for _, x in rows) / len(rows):.0f} % · mean {tot / len(rows):+.2f} % · Σ {tot:+.2f} % "
                  f"({'missed so far' if tot > 0 else 'avoided so far'})" if rows else "")
               + (f" · no data {len(nodata)}" if nodata else "") + (f" · pricing paused at {halted}" if halted else ""))
    if ages.get(True):
        out.append(f"  of them under a top > 3 h old: {len(ages[True])} · mean {sum(ages[True]) / len(ages[True]):+.2f} % (information only)")
    st = SO._load(state_path) if state_path else {}
    rec = (st or {}).get(KEY) if st is not None else None
    v, txt, last = (None, None, None) if rec else verdict(rows, lambda a, b: kept_ref(fills, a, b))
    if fills_ms == "auto":
        fills_ms = orders_ms()
    settling = last is not None and (now_ms < last + SETTLE_MS or fills_ms is None or fills_ms < last + SETTLE_MS)
    if last is not None and not settling and st is not None and state_path:   # the counted rows are a complete prefix (a pause stops the walk)
        rec = dict(verdict=v, detail=txt, run_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(now_ms / 1000)))
        st[KEY] = rec
        if not RG._save(st, state_path):
            rec = None
            out.append("  ⚠ state not saved — not frozen, re-read next run")
    if rec:
        out.append(f"  FROZEN ({rec.get('run_at')}): {rec.get('verdict')} — {rec.get('detail')} (alert only · operator switches)")
    else:
        out.append(f"  {v} — {txt} · gate: first {GATE_N}+ priced skips on ≥ {GATE_DAYS} days, mean > 0 ∧ ≥ the kept EXH fills' mean → REVERT ALERT, "
                   "else KEEP (read once, frozen)" + (" (⏳ settling: frozen once an orders export ≥ 48 h newer than the last counted skip exists)" if settling else "")
                   + (" (⚠ state file unreadable — nothing frozen this run)" if st is None else ""))
    out.append(fresh_line(fills, floor_ms))
    if nodata:
        out.append(f"  NO_DATA for good (left out): {', '.join(nodata)}")
    out.append("  ⚠ skipped signals: funding not priced · slip = the modelled upper bound · old tops EXH_E2 refuses first are counted there, not here")
    return "\n".join(out)


def load():
    import scout_exhaustion_short as SC
    return SC.load_journal(), SC.load_fills(extra=("entry_exh_high_age_h", "is_paper"))


def run(now_ms=None):
    j, f = load()
    return [f"## 🏔 EXH_OLD_TOP (DL {DL})", "", "```", report(j, f, now_ms=now_ms), "```", ""]


def main():
    print(report(*load()))


if __name__ == "__main__":
    main()
