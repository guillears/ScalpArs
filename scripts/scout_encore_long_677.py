#!/usr/bin/env python3
"""🔁💰 Scout — ENCORE_LONG booked fills (DECISION_LOG 677): the revert alert (services.encore.revert_gate: average ≤ 0 at 15 fills, or Σ ≤ −60 % earlier → operator
review, alert only), HT sold at +6 vs HT's filters refused, with / without the best fill; the setups tally from the decisions exports (why setups did not trade: volume,
CHURN, held, late …); and the 20 % trail as a SHADOW on the same fills (the watch line's walk, public 1m klines) beside what was booked — never deciding.
Booked % = the bot's own result (fees + funding). Operator-closed fills are out.
Usage: venv/bin/python -I scripts/scout_encore_long_677.py"""
import os
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_exh_wide_585 as _W              # noqa: E402  (shared orders loader)
import scout_ht_encore130_677 as _L          # noqa: E402  (the 20 % trail walk)
import scout_ht_encore_668 as _E6            # noqa: E402
import scout_long_stop4 as LS                # noqa: E402
import scout_blocked_filters as _BF          # noqa: E402
import export_glob as _EG                    # noqa: E402
from services.encore import ENCORE_LONG, R_FADE, revert_gate     # noqa: E402

# 🫗 (DL 689) the exit changed 2026-12-03 (buyers-fade exit on top of the 5 × ATR trail): the revert alert counts fills opened from the deploy (re-based, DL 406);
# earlier fills are history (5 × ATR only). FADE gate: first 5 fade sales Σ (booked − today's trail walked on the same path) < 0, or one sale cutting > 30 points
# → operator review (alert only).
ERA_689_MS = 1796335200000               # 2026-12-03 22:00 UTC (the DL 689 deploy is after it; no ENCORE fill opened in between)
FADE_N, FADE_CUT = 5, -30.0

COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "entry_price", "entry_enc_kind", "encore_oi_shadow_pnl")


def txt(x):
    x = [float(v) for v in x]
    if not x:
        return "none yet"
    wo = (sum(x) - max(x)) / (len(x) - 1) if len(x) > 1 else float("nan")
    return f"{len(x)} · {np.mean([v > 0 for v in x]) * 100:.0f} % wins · avg {np.mean(x):+.2f} % · without best {wo:+.2f} · Σ {sum(x):+.1f}"


def setups(paths=None):
    """e=ENCORE rows of the decisions exports → the last state of every setup."""
    fr = []
    for f in (paths if paths is not None else sorted(_EG.glob_exports(_BF.DEC_GLOB), key=lambda f: str(_EG.export_stamp(f) or ""))):
        try:
            d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("e", "pair", "enc_kind", "enc_setup_at", "enc_status", "enc_block"))
        except Exception:
            continue
        if "enc_status" in d and "e" in d:
            fr.append(d[d.e == "ENCORE"])
    return pd.concat(fr).drop_duplicates(["pair", "enc_kind", "enc_setup_at"], keep="last") if fr else pd.DataFrame(columns=["enc_kind", "enc_status", "enc_block"])


def shadow20(frame, now_ms, bars_fn=None):
    """the 20 % trail (−10 net stop, 5 days; ex funding) bought at each fill's own minute → list aligned to frame (None = path not finished / unreadable)."""
    bud = LS.Budget()
    out = []
    for r in frame.itertuples():
        t = int(r.o.value // 1_000_000) // _L.MIN1 * _L.MIN1
        b = None if now_ms < t + (_L.HOLD_H + 1) * _L.HOUR else (bars_fn or (lambda p, a, z: _E6._bars(p, a, z, now_ms, bud)))(r.pair, t, t + (_L.HOLD_H + 1) * _L.HOUR)
        w = _L.walk(_L.arrays(b), t, "pct", 20.0) if b else None
        out.append(None if w is None else w["net"])
    return out


def fade_vs_trail(frame, now_ms, bars_fn=None):
    """each fade sale priced like-for-like on its own 1m path (689 deep review): the SAME entry (the fill minute's open + slip) and costs (_L.walk: slip + both
    fees, ex funding) for the fade sale (the open of the minute after closed_at) and for today's 5 × ATR(1h) trail without the fade (−10 net stop, 5 days)
    → list of (fade − trail) aligned to frame (None = the trail's path is not finished / unreadable)."""
    bud = LS.Budget()
    out = []
    for r in frame.itertuples():
        t = int(r.o.value // 1_000_000) // _L.MIN1 * _L.MIN1
        tc = int(pd.Timestamp(r.closed_at).value // 1_000_000) // _L.MIN1 * _L.MIN1 + _L.MIN1 if pd.notna(getattr(r, "closed_at", None)) else None
        b = None if (tc is None or now_ms < t + (_L.HOLD_H + 1) * _L.HOUR) else (bars_fn or (lambda p, a, z: _E6._bars(p, a, z, now_ms, bud)))(r.pair, t - 16 * _L.HOUR, t + (_L.HOLD_H + 1) * _L.HOUR)
        if not b:
            out.append(None)
            continue
        A = _L.arrays(b)
        w = _L.walk(A, t, "atr", 5.0, _L.atr1h(A))
        j = int(np.searchsorted(A["t"], tc))
        if w is None or j >= len(A["t"]) or int(A["t"][j]) != tc:
            out.append(None)
            continue
        px = float(A["o"][j]) * (1 - _E6.SLIP / 100)
        fade = (px / w["E"] - 1) * 100 - _E6.FEE - _E6.FEE * px / w["E"]
        out.append(fade - w["net"])
    return out


def fade_gate(deltas):
    """deltas = [fade − today's trail] of the fade sales in close order (None = pending). The first FADE_N are judged only once all of them are priced. → (state, text). Pure."""
    d = [x for x in deltas if x is not None]
    if any(x < FADE_CUT for x in d):
        return "REVIEW", f"⚠ a fade sale cut {min(d):+.1f} points vs the trail (< {FADE_CUT:g}) → operator review (alert only)"
    first = list(deltas[:FADE_N])
    if len(first) == FADE_N and all(x is not None for x in first):
        s = sum(first)
        return ("KEEP" if s >= 0 else "REVIEW"), (f"{'✅' if s >= 0 else '⚠'} first {FADE_N} fade sales Σ vs the trail {s:+.1f} points"
                                                  + ("" if s >= 0 else " → operator review, back to the trail alone (alert only)"))
    return "COLLECTING", f"⏳ {len(d)}/{FADE_N} priced fade sales" + (f" · Σ vs the trail {sum(d):+.1f}" if d else "") + (f" · {len(deltas) - len(d)} pending (path < 5 days)" if len(deltas) > len(d) else "")


def report(frame=None, dec=None, now_ms=None, bars_fn=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    f = _W.load(sleeve=ENCORE_LONG, cols=COLS) if frame is None else frame
    L = ["## 🔁💰 DL 677 ENCORE_LONG — booked fills (paper, declared override; exit = 5 × ATR trail + 🫗 buyers-fade exit from +30, DL 689; the alerts never switch anything)", ""]
    fa = f                                                                    # (689 deep) the shadow lines keep the whole history
    if len(f):
        _oms = pd.to_datetime(f.o).map(lambda x: x.value // 1_000_000)        # ms whatever the frame's unit
        old = f[(_oms < ERA_689_MS).values]
        if len(old):
            L.append(f"     history before the DL 689 exit (5 × ATR only, not counted): {txt(pd.to_numeric(old.pnl_percentage, errors='coerce').dropna())}")
        f = f[(_oms >= ERA_689_MS).values].reset_index(drop=True)
    p = pd.to_numeric(f.pnl_percentage, errors="coerce") if len(f) else pd.Series([], dtype=float)
    g = revert_gate(list(zip(f.o, p))) if len(f) else revert_gate([])
    L.append(f"  **{g[0]}** — {g[1]} (fills from the DL 689 exit)")
    fm = (f.close_reason.astype(str) == R_FADE).values if (len(f) and "close_reason" in f) else np.zeros(len(f), bool)
    if fm.any():
        ff = f[fm].sort_values("closed_at") if "closed_at" in f else f[fm]
        fg = fade_gate(fade_vs_trail(ff, now_ms, bars_fn))
    else:
        fg = fade_gate([])
    L.append(f"  🫗 FADE (DL 689): **{fg[0]}** — {fg[1]} · {int(fm.sum())} fade sales of {len(f)} fills")
    for k, nm in (("REAL", "HT sold at +6"), ("REFUSED", "refused by HT's filters")):
        L.append(f"     {nm}: {txt(p[f.entry_enc_kind.astype(str) == k].dropna()) if len(f) else 'none yet'}")
    f, pa = fa, (pd.to_numeric(fa.pnl_percentage, errors="coerce") if len(fa) else pd.Series([], dtype=float))   # shadows: all fills (both exit eras)
    p = pa
    if len(f):
        sh = shadow20(f, now_ms, bars_fn)
        ok = [i for i, v in enumerate(sh) if v is not None and np.isfinite(p.iloc[i])]
        L.append(f"     shadow 20 % trail (never deciding, ex funding — the booked % carries it; all fills, both exit eras) on the {len(ok)} finished fills: {txt([sh[i] for i in ok])} | booked there: {txt([p.iloc[i] for i in ok])}")
        oi = pd.to_numeric(f.get("encore_oi_shadow_pnl"), errors="coerce") if "encore_oi_shadow_pnl" in f else pd.Series([np.nan] * len(f))
        m = oi.notna().values & p.notna().values
        L.append(f"     shadow open-interest exit (OFF; the study: unseen +0.57 per trade, 9 of 9 better; EVAA 11-29 +149 instead of riding): fired on {int(m.sum())} fills"
                 + (f": shadow {txt(oi[m])} | booked there {txt(p[m])} | fills it would have improved {int((oi[m].values > p[m].values).sum())}" if m.any() else ""))
    d = setups() if dec is None else dec
    if len(d):
        c = d.enc_block.fillna(d.enc_status).value_counts().to_dict()
        L.append("     setups: " + " · ".join(f"{k} {v}" for k, v in c.items()))
    return L + [""]


if __name__ == "__main__":
    print("\n".join(report()))
