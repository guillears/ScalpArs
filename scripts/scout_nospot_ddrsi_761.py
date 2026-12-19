#!/usr/bin/env python3
"""📉 Scout — NOSPOT_DD_BTCRSI revert alert (DECISION_LOG 761, operator 2026-12-14 "apply it to non spot too !"; declared override, PAPER;
ALERT-only — never changes config).

WHAT       services/nospot.ddrsi_block refuses a NOSPOT_SHORT signal (both universes) while BTC is ≤ exhaustion_ddrsi_btc_dd_max_pct (−20 %) under
           its 30-day high AND BTC's closed-bar 5m RSI ≥ exhaustion_ddrsi_btc_rsi_min (60) — EXH's DL 760 zone, same cuts. Judged after every NOSPOT
           rule gate (crowd included). Each refusal is journaled BLOCKED (e=NOSPOT, nsp_block NOSPOT_DD_BTCRSI) with the shadow fields.
PRICE      scout_exh_ssc_oivol.price_signal on the NOSPOT journal row (decision price, its TP / SL = EXH's exit, modelled slip), 24 h. Funding NOT priced.
COHORT     BLOCKED NOSPOT_DD_BTCRSI rows (decisions exports, e=NOSPOT) at / after the DECISION_LOG 761 commit, one per (pair, signal bar).
🔒 ALERT   read ONCE, frozen in reports/SCOUT_NOSPOT_DDRSI_761_rb793.json (gitignored): the first 10 PRICED blocked signals Σ net % > 0 → REVERT ALERT
           (operator decides; never automatic) · else KEEP.
EVIDENCE   BELOW the bar (reports/DIST_NOSPOT_DD_BTCRSI_2D_2026-12-14.md): backtest 543 NOSPOT fills, zone 14 · 43 % · −0.31 vs +0.94 (15 needed),
           DCR +0.244 → +0.247, 3 / 6 legs; RSI ≥ 55 sensitivity 24 · −1.04; B30 2 zone fills both lost (−4.86).
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (the later of the line's own
                commit and the re-base commit; either not in git → NOT EVALUABLE) · fresh state file (the old verdict file is kept, never read).
Usage: venv/bin/python -I scripts/scout_nospot_ddrsi_761.py"""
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

DL, LINE = 761, "NOSPOT_DD_BTCRSI"
N_GATE = 10
STATE = os.path.join(_R, "reports", "SCOUT_NOSPOT_DDRSI_761_rb793.json")
REBASE_DL = 793   # 🔁 (DECISION_LOG 794) EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (fresh _rb793 state file)
KEY = "FIRST10@761"


def cohort(journal, floor_ms):
    """the BLOCKED NOSPOT_DD_BTCRSI rows (exh_* names — see journal()) at / after floor_ms, signal-time order, one per (pair, signal bar). floor_ms None → []."""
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
    for r in out:                                   # the journal can repeat a signal across exports
        k = (str(r.get("pair")), r["_t"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq


def verdict(nets) -> tuple:
    """(state, detail) on the first N_GATE priced nets (time order). Pure."""
    s = list(nets)[:N_GATE]
    if len(s) < N_GATE:
        return "COLLECTING", f"{len(s)}/{N_GATE} blocked signals priced"
    tot, pos = sum(s), sum(1 for x in s if x > 0)
    if tot > 0:
        return "REVERT ALERT", (f"first {N_GATE} blocked signals Σ {tot:+.2f} % ({pos} positive) > 0 → the block refused profitable shorts: "
                                "flag NOSPOT_DD_BTCRSI off (operator decides; never automatic)")
    return "KEEP", f"first {N_GATE} blocked signals Σ {tot:+.2f} % ({pos} positive) ≤ 0 → keep the block"


def report(journal, now_ms=None, state_path=STATE, floor_ms="auto"):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    out = [f"📉 NOSPOT_DD_BTCRSI revert alert (DECISION_LOG {DL}, declared override) — blocked = BTC ≤ −20 % under its 30-day high ∧ BTC 5m RSI ≥ 60 (both universes) · "
           "evidence BELOW the bar: backtest zone 14 · 43 % · −0.31 vs +0.94 (15 needed), DCR +0.244 → +0.247"]
    if floor_ms == "auto":
        import scout_gatekit as GK
        floor_ms = GK.rebased_floor_ms(GK.dl_deploy_ms(DL, label=f"NOSPOT_DD_BTCRSI (DECISION_LOG {DL})"), REBASE_DL)   # 🔁 (794) the later of both
    if floor_ms is None:
        return "\n".join(out + [f"  ⚠ NOT EVALUABLE — the DECISION_LOG {DL} / {REBASE_DL} commit is not in git yet: nothing counted"])
    coh = cohort(journal, floor_ms)
    cache = SO._load(SO.CACHE) or {}
    nets, nodata, halted = [], [], None
    for r in coh:
        if len(nets) >= N_GATE:
            break                                   # only the first N_GATE decide; later signals are never fetched for the gate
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
        if p == "NO_DATA":
            nodata.append(tag)
            continue
        nets.append(float(p[0]))
    SO._save(cache, SO.CACHE)                       # keep the priced paths — never re-fetch the whole cohort every run
    out.append(f"  blocked signals {len(coh)} · priced {len(nets)}" + (f" · Σ {sum(nets):+.2f} % · mean {sum(nets) / len(nets):+.2f} %" if nets else "")
               + (f" · no data {len(nodata)}" if nodata else "") + (f" · pricing paused at {halted}" if halted else ""))
    st = SO._load(state_path) if state_path else {}
    rec = (st or {}).get(KEY) if st is not None else None
    if st is not None and not rec:
        v, txt = verdict(nets)
        if v != "COLLECTING" and state_path:        # the first N_GATE are a complete prefix (a pause stops the walk) → safe to freeze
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
        v, txt = verdict(nets)
        out.append(f"  {v} — {txt} · gate: the first {N_GATE} priced blocked signals Σ net > 0 → REVERT ALERT, else KEEP (read once, frozen)"
                   + (" (⚠ state file unreadable — nothing frozen this run)" if st is None else ""))
    if nodata:
        out.append(f"  NO_DATA for good (left out): {', '.join(nodata)}")
    out.append("  ⚠ funding not priced · slip = the modelled upper bound (the shadow notional skips the depth / liquidity caps)")
    return "\n".join(out)


NSP_COLS = ("e", "pair", "nsp_signal_at", "nsp_block", "nsp_decision_price", "nsp_tp_pct", "nsp_sl_pct", "nsp_atr_pct", "nsp_model_slip_pct")


def journal(paths=None):
    """the NOSPOT journal rows (decisions exports, e=NOSPOT; newest export wins per (pair, signal)) with nsp_* renamed to the exh_* names the EXH
    pricer reads. Never raises on a bad file."""
    import pandas as pd
    import export_glob as EG
    import scout_blocked_filters as BF
    fr = []
    for k, f in enumerate(paths if paths is not None else sorted(EG.glob_exports(BF.DEC_GLOB), key=lambda f: str(EG.export_stamp(f) or ""))):
        try:
            d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in NSP_COLS)
        except Exception:
            continue
        if "e" in d and "nsp_block" in d:
            fr.append(d[d.e.astype(str) == "NOSPOT"])
    if not fr:
        return pd.DataFrame(columns=["pair"] + ["exh_" + c[4:] for c in NSP_COLS if c.startswith("nsp_")])
    n = pd.concat(fr, ignore_index=True).drop_duplicates(["pair", "nsp_signal_at"], keep="last").drop(columns=["e"])
    return n.rename(columns={c: "exh_" + c[4:] for c in n.columns if str(c).startswith("nsp_")})


def run(now_ms=None):
    j = journal()
    return [f"## 📉 NOSPOT_DD_BTCRSI (DL {DL})", "", "```", report(j, now_ms=now_ms), "```", ""]


def main():
    j = journal()
    print(report(j))


if __name__ == "__main__":
    main()
