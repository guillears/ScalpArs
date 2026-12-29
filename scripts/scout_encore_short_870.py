#!/usr/bin/env python3
"""🔁🩳 Scout — ENCORE_SHORT booked fills (DECISION_LOG 870): the review alert (services.encore_short.revert_gate: the first 10 closed trades average below zero →
full review, alert only), which flat base matched (A = 10 to 4 days before · B = the 3 days before the pump), with / without the best trade, and the setups tally
from the decisions exports (why an EXHAUSTION take profit did not become a trade: never fell 10 %, no flat base, BTC up, volume, held, late …).
Booked % = the bot's own result (fees + funding). Operator-closed trades are out. Never changes a setting, never calls the bot.
Usage: venv/bin/python -I scripts/scout_encore_short_870.py"""
import os
import sys

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_exh_wide_585 as _W              # noqa: E402  (shared orders loader)
import scout_blocked_filters as _BF          # noqa: E402
import export_glob as _EG                    # noqa: E402
from services.encore_short import ENCORE_SHORT, revert_gate     # noqa: E402

COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "entry_price", "entry_ens_base")
REF = "backtest 132 · 64 % wins · avg +2.56 % (plan on +1.5 to +2 %)"


def txt(x):
    x = [float(v) for v in x]
    if not x:
        return "none yet"
    wo = f" · without best {(sum(x) - max(x)) / (len(x) - 1):+.2f}" if len(x) > 1 else ""
    return f"{len(x)} · {np.mean([v > 0 for v in x]) * 100:.0f} % wins · avg {np.mean(x):+.2f} %{wo} · Σ {sum(x):+.1f}"


def setups(paths=None):
    """e=ENCORE_SHORT rows of the decisions exports → the last state of every setup."""
    fr = []
    for f in (paths if paths is not None else sorted(_EG.glob_exports(_BF.DEC_GLOB), key=lambda f: str(_EG.export_stamp(f) or ""))):
        try:
            d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("e", "pair", "ens_setup_at", "ens_status", "ens_block"))
        except Exception:
            continue
        if "ens_status" in d and "e" in d:
            fr.append(d[d.e == ENCORE_SHORT])
    return pd.concat(fr).drop_duplicates(["pair", "ens_setup_at"], keep="last") if fr else pd.DataFrame(columns=["ens_status", "ens_block"])


def report(frame=None, dec=None, now_ms=None):
    a = _W.load(sleeve=ENCORE_SHORT, cols=COLS) if frame is None else frame
    a = a[pd.to_numeric(a.pnl_percentage, errors="coerce").notna()] if len(a) else a
    d = setups() if dec is None else dec
    out = ["## 🔁🩳 DL 870 ENCORE_SHORT — booked trades (alert only)", "", revert_gate([float(v) for v in a.pnl_percentage] if len(a) else [])[1],
           f"- all: {txt(a.pnl_percentage) if len(a) else 'none yet'} | {REF}"]
    for k, nm in (("A", "flat 10 to 4 days before"), ("B", "flat in the 3 days before the pump"), ("AB", "both")):
        x = a[a.entry_ens_base.astype(str) == k] if len(a) else a
        if len(x):
            out.append(f"  - {nm}: {txt(x.pnl_percentage)}")
    if len(d):
        c = d.ens_block.where(d.ens_block.notna(), d.ens_status).value_counts()
        out.append("- setups: " + " · ".join(f"{k} {v}" for k, v in c.items()))
    return out + [""]


if __name__ == "__main__":
    print("\n".join(report()))
