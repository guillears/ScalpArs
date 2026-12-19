#!/usr/bin/env python3
"""🪢 Scout — DIST TRAIL (SHIPPED in paper, DECISION_LOG 792 declared override) revert gate. Observe only — never changes config, no bot API;
public 1m klines only (the DIST_TP_SHADOW budgeted fetcher / cache).

LIVE RULE  services/distribution.distribution_exit_for (trail branch): a DISTRIBUTION_SHORT row with distribution_trail_k (stored at the open:
           switch on, entry ATR readable) has no take profit — it arms once its best net P&L ≥ distribution_trail_arm_pct (0.40) and exits
           at max(best − k × entry_atr_pct, distribution_trail_floor_pct 0.10) → DIST_TRAIL; own price stop and 24 h unchanged. Size since
           DL 792: 0.75 × 8× (HT's size; the entry depth guard shrinks what the book cannot fill).
PRICED     every CLOSED trail fill (distribution_trail_k > 0, opened ≥ the DL 792 commit + 10 min, operator closes out) on its OWN 1m path:
             EXIT B   the pre-792 exit at the row's own stored levels (scout_dist_tp_shadow.walk_x: TP entry_dist_tp_pct maker ≥ 0.05 %
                      through, the row's price stop first, 24 h, modelled slip, no funding) = what Exit B would have booked
             BOOKED   the trail fill's booked net % with its funding taken out (the walk carries none), re-priced with the SAME modelled
                      slippage (services.exhaustion.gate_net_pct: entry leg + the taker exit — DIST_TRAIL is a market exit) so a tie reads a tie
           Δ = BOOKED − EXIT B per fill (one size %; the size change is NOT priced here — % are size-free).
🔒 GATE    (pre-committed 2026-12-19, never re-fit; decided ONCE, frozen in reports/SCOUT_DIST_TRAIL_792.json): at the first 20 priced trail
           fills spanning ≥ 8 UTC days (open-time order) → the one-sided 90 % UPPER bound of the mean Δ (day-block bootstrap, seed 792) < 0 →
           REVERT (distribution_trail_enabled false + DIST size back to 0.5 × 5×; the operator applies — rows already open finish on the
           trail, k is stored on the row) · else KEEP. A plain "Σ Δ < 0" would flag a true tie half the time — rejected. Alert only.
Usage: venv/bin/python -I scripts/scout_dist_trail_792.py"""
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_R = os.path.dirname(_D)
for _p in (_D, _R):
    _p in sys.path or sys.path.insert(0, _p)
import scout_gatekit as _GK                 # noqa: E402
import scout_exh_wide_585 as _W             # noqa: E402  (shared orders loader)
import scout_long_stop4 as LS               # noqa: E402
import scout_dist_tp_shadow as SH           # noqa: E402  (walk_x, fetch_bars, thresholds)
from services.distribution import DISTRIBUTION_SHORT, row_levels   # noqa: E402
from services.exhaustion import entry_leg_slip, gate_net_pct       # noqa: E402

DL, KEY = 792, "DIST_TRAIL_792"
STATE = os.path.join(_R, "reports", "SCOUT_DIST_TRAIL_792.json")
N_GATE, DAYS_GATE, Q, BOOT, SEED = 20, 8, 0.90, 4000, 792
DAY, HOUR = 86_400_000, 3_600_000
COLS = SH.COLS + ("distribution_trail_k", "funding_fee_usd", "entry_atr_pct", "closed_at")


def booked_price_only(r):
    """booked net % minus the funding folded in (funding_fee_usd: + received / − paid; % of the notional). Pure."""
    b = SH._f(getattr(r, "pnl_percentage", None))
    if b is None:
        return None
    f, n = SH._f(getattr(r, "funding_fee_usd", None)), SH._f(getattr(r, "notional_value", None))
    return b - (f / n * 100.0 if (f is not None and n) else 0.0)


def upper_bound(deltas, days, q=Q, B=BOOT, seed=SEED):
    """one-sided q upper bound of the mean Δ, day-block bootstrap (resample UTC days). Pure."""
    d, w = np.asarray(deltas, float), np.asarray(days)
    u = np.unique(w)
    g = [d[w == x] for x in u]
    rng = np.random.default_rng(seed)
    m = np.array([np.concatenate([g[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(B)])
    return float(np.quantile(m, q))


def verdict(rows):
    """rows = [(day, Δ)] in open-time order → (state, text, n_used). Frozen ONCE at the first N_GATE rows spanning ≥ DAYS_GATE days. Pure."""
    for n in range(N_GATE, len(rows) + 1):
        sub = rows[:n]
        if len({d for d, _ in sub}) >= DAYS_GATE:
            ub = upper_bound([x for _, x in sub], [d for d, _ in sub])
            st = "REVERT" if ub < 0 else "KEEP"
            return st, f"mean Δ {np.mean([x for _, x in sub]):+.2f} pts/fill · 90 % upper bound {ub:+.2f} on {n} fills / {len({d for d, _ in sub})} days", n
    return None, f"⏳ COLLECTING {len(rows)}/{N_GATE} fills · {len({d for d, _ in rows})}/{DAYS_GATE} days", len(rows)


def run(now_ms=None, frame=None, bars_fn=None, since_ms=None, state_path=STATE):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 🪢 DIST_TRAIL (DECISION_LOG {DL}, declared override in paper) — revert gate: trail fills BOOKED (funding out) vs the Exit B walk on "
         "the same 1m path (row's own TP / stop, 24 h, modelled slip)", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=10, label=KEY)
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
    a = _W.load(sleeve=DISTRIBUTION_SHORT, cols=COLS) if frame is None else frame
    if len(a):
        k = pd.to_numeric(a.get("distribution_trail_k"), errors="coerce")
        a = a[(a.o >= pd.Timestamp(int(since_ms), unit="ms")) & (k > 0)]
    th = SimpleNamespace(**SH._TH)
    bud, rows, pend = LS.Budget(), [], 0
    for r in a.itertuples():
        E = SH._f(r.entry_price)
        slip = SH._f(getattr(r, "entry_dist_model_slip_pct", None)) or 0.0
        tp, sl = row_levels(r, th)
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), SH._f(getattr(r, "entry_depth_walk_pct", None)))
        te = int(r.o.value // 1_000_000)
        bars = bars_fn(r.pair, te, now_ms) if bars_fn else SH.fetch_bars(r.pair, te, now_ms, bud)
        w, v, _ = SH.walk_x(bars, E, te, tp, sl, slip, es) if bars else ("UNPRICED", np.nan, None)
        b = gate_net_pct(booked_price_only(r), getattr(r, "close_reason", None), slip, es)   # (review) the same modelled slippage as the walk
        if v != v or b is None:
            pend += 1
            continue
        rows.append((te // DAY, b - v, r.pair, b, v, w))
    L.append(f"cohort: CLOSED trail fills opened ≥ the DL {DL} commit + 10 min · priced {len(rows)} · unpriced / path open {pend}")
    if rows:
        d = np.array([x[1] for x in rows])
        L.append(f"  booked (funding out) {np.mean([x[3] for x in rows]):+.2f} vs Exit B walk {np.mean([x[4] for x in rows]):+.2f} %/fill · "
                 f"Σ Δ {d.sum():+.1f} · better {int((d > 0.01).sum())} / worse {int((d < -0.01).sum())}")
    try:
        st = json.load(open(state_path)) if os.path.exists(state_path) else {}
    except (OSError, ValueError):
        st = None
    rec = (st or {}).get(KEY)
    if rec:
        L.append(f"🔒 FROZEN {rec['state']} at {rec['run_at']} — {rec['text']} (alert only; the operator decides)")
        return L + [""]
    state, text, n = verdict([(x[0], x[1]) for x in rows])
    if state is None:
        L.append(f"🔒 gate (frozen, alert only): {text}")
        return L + [""]
    if st is not None:
        st[KEY] = dict(state=state, text=text, n=n, run_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(now_ms / 1000)))
        tmp = state_path + ".tmp"
        json.dump(st, open(tmp, "w"), indent=1)
        os.replace(tmp, state_path)
    L.append(f"🔒 VERDICT {state} — {text}" + (" → flag: distribution_trail_enabled false + DIST size 0.5 × 5× (operator applies)" if state == "REVERT" else ""))
    return L + [""]


if __name__ == "__main__":
    print("\n".join(run()))
