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
from services.encore import ENCORE_LONG, revert_gate     # noqa: E402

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


def report(frame=None, dec=None, now_ms=None, bars_fn=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    f = _W.load(sleeve=ENCORE_LONG, cols=COLS) if frame is None else frame
    L = ["## 🔁💰 DL 677 ENCORE_LONG — booked fills (paper, declared override; the alert never switches anything)", ""]
    p = pd.to_numeric(f.pnl_percentage, errors="coerce") if len(f) else pd.Series([], dtype=float)
    g = revert_gate(list(zip(f.o, p))) if len(f) else revert_gate([])
    L.append(f"  **{g[0]}** — {g[1]}")
    for k, nm in (("REAL", "HT sold at +6"), ("REFUSED", "refused by HT's filters")):
        L.append(f"     {nm}: {txt(p[f.entry_enc_kind.astype(str) == k].dropna()) if len(f) else 'none yet'}")
    if len(f):
        sh = shadow20(f, now_ms, bars_fn)
        ok = [i for i, v in enumerate(sh) if v is not None and np.isfinite(p.iloc[i])]
        L.append(f"     shadow 20 % trail (never deciding, ex funding — the booked % carries it) on the {len(ok)} finished fills: {txt([sh[i] for i in ok])} | booked there: {txt([p.iloc[i] for i in ok])}")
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
