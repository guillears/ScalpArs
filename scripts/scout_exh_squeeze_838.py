#!/usr/bin/env python3
"""🧨 Scout — EXH_SQUEEZE alert (DECISION_LOG 838, operator 2026-12-26 "yes, build it"; declared override, LIVE; ALERT-only — never changes config).

RULE (engine)   services/exhaustion.squeeze_block, judged before EXH_RALLY: a FRENZY-universe EXHAUSTION_SHORT signal is skipped when the coin's last
                SETTLED funding ≤ −1.5 % AND its open interest ÷ 24 h volume ≤ 0.075 AND it rose over the last hour. Unreadable never blocks.
EVIDENCE        reports/EXH_WATCH_COMBO_2026-12-26.md — 2024-06 → 2026-11 18 · 28 % · −3.14 vs +1.21 %/fill; 2020-09 → 2024-05 9 · 22 % · −2.69
                vs +0.51; B28 2, both won at today's exit. About 7 a year.
COHORT          BLOCKED EXH_SQUEEZE journal rows, signal at / after the DL 838 commit + 10 min, one per (pair, signal bar) and per coin per 24 h.
PRICE           from the decision price on 1m bars: the journaled TP / SL, 24 h, fees, the modelled slip AND the settled funding paid until the exit
                (these coins pay 1.5 % or more per settlement — leaving it out would flatter the skipped side).
ALERT (frozen)  read ONCE at the first 5 priced skips: Σ net > 0 → REVERT ALERT (the operator decides on exhaustion_squeeze_block_enabled) · else
                KEEP. The running total goes on. State reports/SCOUT_EXH_SQUEEZE_838.json.
Usage: venv/bin/python -I scripts/scout_exh_squeeze_838.py"""
import math
import os
import sys
import time

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_dist_tp_shadow as DT              # noqa: E402  walk_x · fetch_bars
import scout_exh_old_top_832 as OT             # noqa: E402  cohort · one_per_coin
import scout_exh_regime_650 as RG              # noqa: E402  _save (says when a write failed)
import scout_exh_squeeze_674 as SQ             # noqa: E402  Net (budgeted public reads)
import scout_exh_ssc_oivol as SO               # noqa: E402  row_levels / _load / _save / _f

DL, LINE, GATE_N = 838, "EXH_SQUEEZE", 5
STATE = os.path.join(_R, "reports", "SCOUT_EXH_SQUEEZE_838.json")
CACHE = os.path.join(_R, "reports", ".exh_squeeze_838_cache.json")
KEY = "FIRST5@838"
SETTLE_LAG_MS = 5_000
CUTS = dict(squeeze_fund_max=-1.5, squeeze_oivol_max=0.075)   # the study's cuts, frozen here
SPEC = dict(dl=DL, line=LINE, key=KEY, cuts=CUTS, cuts_txt="−1.5 % / 0.075",
            head="🧨 EXH_SQUEEZE alert (DECISION_LOG 838, declared override) — skipped = settled funding ≤ −1.5 % ∧ OI ÷ volume ≤ 0.075 ∧ coin up 1 h · evidence: "
                 "2024–26 18 · 28 % · −3.14, 2020–24 9 · 22 % · −2.69, B28 2 winners")


def price(entry, t_ms, tp, sl, slip, bars, funding):
    """(net % incl. funding, why) · (None, why) while the path or the funding list does not reach past the exit. funding = [(ms, rate, mark or 0)].
    A short pays a negative rate: net += rate × mark ÷ entry. Pure."""
    why, net, x = DT.walk_x(bars, entry, int(t_ms) - 1, tp, sl, slip or 0.0)   # − 1 ms: the walk starts ON the decision minute's bar, not the one after
    if x is None or not math.isfinite(net):
        return None, why
    if funding is None or not any(t > x + SETTLE_LAG_MS for t, _, _ in funding):
        return None, "FUNDING NOT KNOWN"
    lo, hi = t_ms + SETTLE_LAG_MS, x + (SETTLE_LAG_MS if why == "TIME" else 60_000)   # Binance stamps a settlement a few ms late: the one at the
    # signal itself was paid before the bot could open; the one at the 24 h limit is still paid (the live row opened seconds after the signal)
    return net + sum(100.0 * r * ((m or entry) / entry) for t, r, m in funding if lo < t < hi), why


def gate(xs):
    """xs = the priced skips' net %, signal-time order → (verdict, text). Pure."""
    if len(xs) < GATE_N:
        return "COLLECTING", f"{len(xs)}/{GATE_N} priced — alert: the first {GATE_N} skipped signals, Σ net > 0 → REVERT ALERT · else KEEP (read once, frozen)"
    s = sum(xs[:GATE_N])
    info = f"first {GATE_N} skipped signals: Σ {s:+.2f} % · {sum(x > 0 for x in xs[:GATE_N])} won (funding included)"
    return ("REVERT ALERT", info + " → the filter skipped trades that made money: tell the operator, who decides") if s > 0 else \
           ("KEEP", info + " → the skipped trades did not make money: keep the filter")


def fetch(pair, t_ms, now_ms):
    """→ (1m bars, funding rows) · ([], []) = Binance answered and has no candles (delisted) · (None, None) on a budget / network stop."""
    bud = SQ.LS.Budget()
    bars = DT.fetch_bars(pair, t_ms, now_ms, bud)
    fr = SQ.Net(bud, True).get(f"/fapi/v1/fundingRate?symbol={pair}&startTime={int(t_ms)}&limit=200") if bars else None
    if bars == []:
        return [], []
    if bars is None or not isinstance(fr, list):
        return None, None
    return bars, [(int(q["fundingTime"]), float(q["fundingRate"]), float(q.get("markPrice") or 0)) for q in fr]


def report(journal, now_ms=None, state_path=STATE, floor_ms="auto", fetch_fn=None, cache_path=CACHE, spec=None):
    """spec: another rule read the same way (scout_exh_rally_865.SPEC); None = EXH_SQUEEZE."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    sp = spec or SPEC
    out = [sp["head"]]
    if floor_ms == "auto":
        import scout_gatekit as GK
        floor_ms = GK.dl_deploy_ms(sp["dl"], lag_min=10, label=f"{sp['line']} (DECISION_LOG {sp['dl']})")
    if floor_ms is None:
        return "\n".join(out + [f"  ⚠ NOT EVALUABLE — the DECISION_LOG {sp['dl']} commit is not in git yet: nothing counted"])
    try:
        from config import trading_config as _tc
        from services.exhaustion import exhaustion_params
        live = exhaustion_params(_tc.thresholds)
        if any(abs(live[k] - v) > 1e-9 for k, v in sp["cuts"].items()):
            out.append(f"  ⚠ the live cuts are not {sp['cuts_txt']}: skips made under different cuts are mixed here — read by hand")
    except Exception:
        out.append("  ⚠ the live cuts could not be read")
    full = OT.cohort(journal, floor_ms, line=sp["line"])
    coh, rep = OT.one_per_coin(full)
    cache = (SO._load(cache_path) or {}) if cache_path else {}
    xs, nodata, halted = [], [], None
    for r in coh:
        tag, E = f"{r.get('pair')} {str(r.get('exh_signal_at'))[:16]}", SO._f(r.get("exh_decision_price"))
        lv = SO.row_levels(r.get("exh_tp_pct"), r.get("exh_sl_pct"), r.get("exh_atr_pct"))
        if lv is None or not E or E <= 0:
            nodata.append(tag)
            continue
        k = f"{r.get('pair')}|{r['_t']}|{lv[0]:g}|{lv[1]:g}"
        if k not in cache:
            bars, fr = (fetch_fn or fetch)(str(r.get("pair")), r["_t"], now_ms)
            net, why = price(E, r["_t"], lv[0], lv[1], SO._f(r.get("exh_model_slip_pct")), bars, fr) if bars else (None, "unreadable")
            if net is None:
                if bars is not None and now_ms > r["_t"] + 48 * 3_600_000:      # the 24 h path is over and still not priceable (delisted / gaps)
                    nodata.append(tag)
                    continue
                halted = f"{tag} ({why})"
                break
            cache[k] = round(net, 4)
        xs.append(float(cache[k]))
    if cache_path:
        SO._save(cache, cache_path)
    out.append(f"  skipped signals {len(full)}" + (f" ({rep} repeats on the same coin within 24 h left out)" if rep else "") + f" · priced {len(xs)}"
               + (f" · {sum(x > 0 for x in xs)} won · Σ {sum(xs):+.2f} % ({'missed so far' if sum(xs) > 0 else 'avoided so far'})" if xs else "")
               + (f" · no data {len(nodata)}" if nodata else "") + (f" · pricing paused at {halted}" if halted else ""))
    v, txt = gate(xs)
    st = SO._load(state_path) if state_path else {}
    rec = (st or {}).get(sp["key"])
    if rec is None and v != "COLLECTING" and st is not None and state_path:
        rec = dict(verdict=v, detail=txt, run_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(now_ms / 1000)))
        if not RG._save(dict(st, **{sp["key"]: rec}), state_path):
            rec = None
            out.append("  ⚠ state not saved — not frozen, re-read next run")
    out.append(f"  FROZEN ({rec.get('run_at')}): {rec.get('verdict')} — {rec.get('detail')} (alert only · operator switches)" if rec else
               f"  {v} — {txt}" + (" (⚠ state file unreadable — nothing frozen this run)" if st is None else ""))
    return "\n".join(out)


def run(now_ms=None):
    import scout_exhaustion_short as SC
    return [f"## 🧨 EXH_SQUEEZE (DL {DL})", "", "```", report(SC.load_journal(), now_ms=now_ms), "```", ""]


if __name__ == "__main__":
    print("\n".join(run()))
