#!/usr/bin/env python3
"""🫂 Scout — EXH_CROWDED_SHORTS revert alert (DECISION_LOG 694, operator 2026-12-09 at the B28 review; declared override, PAPER; ALERT-only — never
changes config).

WHAT       services/exhaustion.crowded_block refuses every EXHAUSTION_SHORT signal (every universe) while BTCUSDT's last SETTLED funding rate is below
           exhaustion_crowded_shorts_btc_funding_max (0): the whole market is crowded short. Each refusal is journaled BLOCKED (exh_block EXH_CROWDED_SHORTS)
           with the shadow fields the DL 582 / 650 gates price.
PRICE      scout_exh_ssc_oivol.price_signal (the same machinery as the DL 582 / 650 gates): the journaled decision price, 1m path, the signal's own
           TP / SL, modelled slip on entry and a taker exit, 24 h. Funding NOT priced (biased toward REVIEW: a short in a crowded-short market would
           RECEIVE funding — stated).
WINDOWS    a market-wide switch → evidence counts in WINDOWS (refusals closer than 6 h = one window; the window-units rule).
🔒 ALERT   at the first 8 windows with a priced refusal (read once, frozen in reports/SCOUT_EXH_CROWDED_694_rb793.json, gitignored): Σ of the windows' mean
           priced % > 0 AND more than half the windows positive → REVIEW (the block cost money — operator decides) · else KEEP.
EVIDENCE   backtest 2024–26 (today's exit): zone 426 · 46 % · +0.03 vs 1,876 · +1.01 (CI −1.50 … −0.48, 5 / 5 half-years); DCR +1.119 → +1.142 %/day,
           max DD −55.3 → −39.7 %; B28 5 · 0 W · −4.92 (in-sample).
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (the later of the line's own
                commit and the re-base commit; either not in git → NOT EVALUABLE) · fresh state file (the old verdict file is kept, never read).
Usage: venv/bin/python -I scripts/scout_exh_crowded_694.py"""
import os
import sys
import time
import urllib.error

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_exh_ssc_oivol as SO               # noqa: E402  price_signal / row_levels / _load / _save / _ms / _f / cache / load
XO = SO.XO                                      # NetStop

DL, LINE = 694, "EXH_CROWDED_SHORTS"
GAP_MS, N_WIN = 6 * 3_600_000, 8
STATE = os.path.join(_R, "reports", "SCOUT_EXH_CROWDED_694_rb793.json")
REBASE_DL = 793   # 🔁 (DECISION_LOG 794) EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (fresh _rb793 state file)
KEY = "WINDOWS@694"


def cohort(journal, floor_ms):
    """the BLOCKED EXH_CROWDED_SHORTS rows at / after floor_ms (every universe), signal-time order. floor_ms None → []."""
    if floor_ms is None or journal is None or not len(journal):
        return []
    out = []
    for r in journal.to_dict("records"):
        if str(r.get("exh_block") or "") != LINE:
            continue
        t = SO._ms(r.get("exh_signal_at"))
        if t is None or t < floor_ms:
            continue
        r["_t"] = t
        out.append(r)
    out.sort(key=lambda r: (r["_t"], str(r.get("pair"))))
    seen, uniq = set(), []
    for r in out:                                   # one row per (pair, signal bar) — the journal can repeat a signal across exports
        k = (str(r.get("pair")), r["_t"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def windows(t_ms) -> list:
    """window id per signal (time order; a gap > 6 h opens a new window). Pure."""
    out, w, last = [], -1, None
    for t in t_ms:
        if last is None or int(t) - last > GAP_MS:
            w += 1
        out.append(w)
        last = int(t)
    return out


def verdict(win_means) -> tuple:
    """(state, detail) on the first N_WIN window means (time order). Pure."""
    s = list(win_means)[:N_WIN]
    if len(s) < N_WIN:
        return "COLLECTING", f"{len(s)}/{N_WIN} windows priced"
    tot, pos = sum(s), sum(1 for x in s if x > 0)
    if tot > 0 and pos > N_WIN / 2:
        return "REVIEW", f"{N_WIN} windows · Σ {tot:+.2f} % · {pos} positive → the block refused profitable shorts (operator decides)"
    return "KEEP", f"{N_WIN} windows · Σ {tot:+.2f} % · {pos} positive"


def report(journal, now_ms=None, state_path=STATE, floor_ms="auto"):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    out = [f"🫂 EXH_CROWDED_SHORTS revert alert (DECISION_LOG {DL}, declared override) — blocked = BTC's last settled funding < the cut (0) · "
           "evidence: backtest 426 · +0.03 vs +1.01, DCR +1.119 → +1.142 %/day, max DD −55.3 → −39.7 %"]
    if floor_ms == "auto":
        import scout_gatekit as GK
        floor_ms = GK.rebased_floor_ms(GK.dl_deploy_ms(DL, label=f"EXH_CROWDED_SHORTS (DECISION_LOG {DL})"), REBASE_DL)   # 🔁 (794) the later of both
    if floor_ms is None:
        return "\n".join(out + [f"  ⚠ NOT EVALUABLE — the DECISION_LOG {DL} / {REBASE_DL} commit is not in git yet: nothing counted"])
    coh = cohort(journal, floor_ms)
    cache = SO._load(SO.CACHE) or {}
    rows, nodata, halted = [], [], None
    for r in coh:
        lv = SO.row_levels(r.get("exh_tp_pct"), r.get("exh_sl_pct"), r.get("exh_atr_pct"))
        tag = f"{r.get('pair')} {str(r.get('exh_signal_at'))[:16]}"
        if lv is None:
            nodata.append(tag + " (no TP / SL / ATR)")
            continue
        try:
            p = SO.price_signal(str(r.get("pair")), r["_t"], SO._f(r.get("exh_decision_price")), lv[0], lv[1], SO._f(r.get("exh_model_slip_pct")), cache, now_ms)
        except XO.NetStop as e:
            halted = f"{tag}: {e}"
            break
        except (urllib.error.URLError, OSError, ValueError, TypeError) as e:
            halted = f"{tag}: {type(e).__name__}"
            break
        if p is None:
            halted = f"{tag}: path not complete yet"
            break
        if p == "NO_DATA":
            nodata.append(tag)
            continue
        rows.append((r["_t"], float(p[0])))
    SO._save(cache, SO.CACHE)   # (694 deep review) keep the priced paths — never re-fetch the whole cohort every run
    w = windows([t for t, _ in rows])
    means = {}
    for (t, v), k in zip(rows, w):
        means.setdefault(k, []).append(v)
    wm = [sum(v) / len(v) for _, v in sorted(means.items())]
    out.append(f"  blocked signals {len(coh)} · priced {len(rows)} in {len(wm)} windows" + (f" · mean {sum(v for _, v in rows) / len(rows):+.2f} %" if rows else "")
               + (f" · no data {len(nodata)}" if nodata else "") + (f" · pricing paused at {halted}" if halted else ""))
    st = SO._load(state_path) if state_path else {}
    rec = (st or {}).get(KEY) if st is not None else None
    if st is not None and not rec:
        v, txt = verdict(wm)
        # (694 deep review) freeze only once window N_WIN is CLOSED: a later window exists, or its last priced signal is > GAP + 24 h old
        _w8 = [t for (t, _), k in zip(rows, w) if k == N_WIN - 1]
        closed = len(wm) > N_WIN or (bool(_w8) and now_ms > max(_w8) + GAP_MS + 86_400_000)
        if v != "COLLECTING" and not halted and closed and state_path:
            rec = dict(verdict=v, detail=txt, run_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(now_ms / 1000)))
            st[KEY] = rec
            import scout_exh_regime_650 as _RG     # its _save returns True / False (SO._save returns None)
            if not _RG._save(st, state_path):
                st.pop(KEY, None)
                rec = None
                out.append("  ⚠ state not saved — not frozen, re-read next run")
    if rec:
        out.append(f"  FROZEN ({rec.get('run_at')}): {rec.get('verdict')} — {rec.get('detail')} (alert only · operator switches)")
    else:
        v, txt = verdict(wm)
        out.append(f"  {v} — {txt} · gate: the first {N_WIN} windows Σ > 0 ∧ > half positive → REVIEW, else KEEP (read once, frozen)")
    out.append("  ⚠ funding not priced (a crowded-short market PAYS the short — biased toward REVIEW) · slip = the modelled upper bound")
    return "\n".join(out)


def run(now_ms=None):
    j, _f = SO.load()
    return [f"## 🫂 EXH_CROWDED_SHORTS (DL {DL})", "", "```", report(j, now_ms=now_ms), "```", ""]


def main():
    j, _f = SO.load()
    print(report(j))


if __name__ == "__main__":
    main()
