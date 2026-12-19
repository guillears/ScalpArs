#!/usr/bin/env python3
"""4️⃣5️⃣👁 Scout — EXH_TP4_SHADOW + EXH_TP5_SHADOW: EXHAUSTION_SHORT at TP 4 % / TP 5 % vs today's TP on real fills (DECISION_LOG 729,
operator 2026-12-12 "add TP 4 and TP 5 to the EXH shadow too"; OBSERVE only — alert-only, never changes config, public 1m klines only).

QUESTION   reports/TP4_EXH_DIST_2026-12-12.md (DL 728) + B29_EXH_WL §9 (DL 726): a lower EXH TP loses — B28 TP 4 −1.01 pts/fill
           (CI −1.67 … −0.20), B28+4 TP 5 −0.63; backtest 1,830 fills TP 4 −0.58 / TP 5 −0.37 per fill, 0 / 6 half-years at TP 4. This line
           tracks both on fresh real fills so a regime change would show up.
RULE       every CLOSED EXHAUSTION_SHORT fill (both universes; NOSPOT_SHORT is its own sleeve, not read) that ran the TP-7 or today's TP-6 exit
           (services.exhaustion.exit_era_609) is walked on its own 1m path from the REAL fill price (scout_dist_tp_shadow.walk_x: from the minute
           after the fill, the fill's own stop first, maker TP ≥ 0.05 % through, 24 h, modelled slip on taker exits, entry leg per DL 584) at
           TODAY (row_levels: min(20 × ATR, the live cap — 6 % since DL 793)) and at TP 4 / TP 5 (only when below the fill's own TP; else not a test). No funding (stated:
           a lower TP holds shorter → funding would favour it slightly). Δ = net(TP X) − net(TODAY).
INFO       every TP-7-era fill since the DL 609 commit is summarised per arm (Σ Δ, mean, better / worse share) — information only, never counted.
🔒 READ    per arm, only fills opened ≥ the DL 729 commit + 10 min (B28 is in-sample — the studies were run on it); frozen ONCE on its own key
           (EXH_TP4_SHADOW / EXH_TP5_SHADOW in reports/SCOUT_EXH_TP_SHADOW_729_rb793.json) at the first k ≥ 30 priced fills on ≥ 10 UTC
           days: one-sided day-cluster bootstrap P(mean Δ > 0) ≥ 0.95 ∧ mean Δ without the best 5 % > 0 → SHIP CANDIDATE (operator decides,
           with the EXH size) · else NO SHIP (keep today's TP); risk read (one-size DCR / max DD / worst day at 0.61) beside it. Holds: a kline fetch
           stopped this run · newest export < the prefix's last fill + 24 h · > 10 % of the prefix NOT EVALUABLE. A path still incomplete 48 h
           after entry → NOT_EVALUABLE. Same machinery as DIST_TP4_SHADOW (scout_dist_tp_shadow._paired_section). Summaries only.
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): EXH TP cap 7 → 6 (DL 793) → "today" = the row's own level under the live cap (row_levels:
           min(20 × ATR, 6 %); a TP-7 stamp above the cap is walked at 6); TP 4 / TP 5 vs today's TP (6); the READ counts fills opened ≥ the
           LATER of the DL 729 commit and the DL 793 commit + 10 min (either not in git → NOT EVALUABLE) on a fresh state file
           reports/SCOUT_EXH_TP_SHADOW_729_rb793.json (the old one is kept, never read). The info block still spans every fill since DL 609.
Usage: venv/bin/python -I scripts/scout_exh_tp_shadow_729.py"""
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_gatekit as _GK          # noqa: E402
import scout_exh_wide_585 as _W      # noqa: E402  (shared orders loader)
import scout_long_stop4 as LS        # noqa: E402  (budgeted, cached public fapi klines)
import scout_dist_tp_shadow as _DT   # noqa: E402  (walk_x, fetch_bars, newest_export, _paired_section)
from services.exhaustion import EXHAUSTION_SHORT, row_levels, entry_leg_slip, exit_era_609   # noqa: E402

DL, ERA_DL = 729, 609
ARMS = ((4.0, "EXH_TP4_SHADOW", "TP4"), (5.0, "EXH_TP5_SHADOW", "TP5"))
STATE = os.path.join(_R, "reports", "SCOUT_EXH_TP_SHADOW_729_rb793.json")
REBASE_DL = 793   # 🔁 (DECISION_LOG 794) EXH TP cap 7 → 6 → fresh count from the DL 793 deploy + 10 min (fresh _rb793 state file)
COLS = ("opened_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "entry_price", "entry_exh_tp_pct",
        "entry_exh_sl_pct", "entry_exh_atr_pct", "entry_exh_model_slip_pct", "entry_depth_mode", "entry_depth_walk_pct")
DAY, HOUR, STALE_H = _DT.DAY, _DT.HOUR, _DT.STALE_H
EVIDENCE = {4.0: "  Evidence (DL 728 / 726, never counted): B28 real 45 fills TP 7 +1.74 → TP 4 +0.72 %/fill, Δ −1.01 (90 % CI −1.67 … −0.20);"
                 " backtest 1,830 fills +1.42 → +0.85, Δ −0.58 (−0.72 … −0.43), 0 / 6 half-years.",
            5.0: "  Evidence (DL 726 §9, never counted): B28 + 4 real fills (49) Σ Δ TP 5 − TP 7 −30.8 (−0.63 / fill; 2 losers saved +19.8, 29 winners"
                 " cut −50.6); backtest 1,830 fills Δ −0.37 / fill."}


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def report(frame=None, era_since_ms=None, since_ms=None, state_path=STATE, now_ms=None, bars_fn=None, newest=None, th=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 4️⃣5️⃣👁 EXH TP shadow (DECISION_LOG {DL}, OBSERVE only) — EXHAUSTION at TP 4 % / TP 5 % vs today's TP (6, DL 793) on real fills "
         "(1m walk from the real fill price, own stop first, TP ≥ 0.05 % through, 24 h, modelled slip, no funding)"]
    if era_since_ms is None:
        era_since_ms = _GK.dl_deploy_ms(ERA_DL, lag_min=10, label="EXH_TP_SHADOW era")
    if era_since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {ERA_DL} commit is not in git; nothing is read.", ""]
    if since_ms is None:
        since_ms = _GK.rebased_floor_ms(_GK.dl_deploy_ms(DL, lag_min=10, label="EXH_TP_SHADOW"), REBASE_DL)   # 🔁 (794) the later of both (None → info only)
    th = th if th is not None else SimpleNamespace(**_DT._thresholds())
    a = _W.load(sleeve=EXHAUSTION_SHORT, cols=COLS) if frame is None else frame
    a = a[a.o >= pd.Timestamp(int(era_since_ms), unit="ms")].sort_values("o") if len(a) else a
    try:
        with open(state_path) as fh:
            st = json.load(fh)
    except FileNotFoundError:
        st = {}
    except (OSError, ValueError):
        st = None
    if st is not None and not isinstance(st, dict):
        st = None
    bud, stopped, n_era, n_ne_era, par = LS.Budget(), False, 0, 0, []
    info = {x: [] for x, _, _ in ARMS}
    fwd = {x: dict(rows=[], ne=[], out=0) for x, _, _ in ARMS}
    for r in a.itertuples():
        if not exit_era_609(getattr(r, "entry_exh_tp_pct", None), getattr(r, "entry_exh_atr_pct", None), r.o):
            continue                                            # not a TP-7 / TP-6-era fill (an older stamp / opened inside the deploy lag)
        n_era += 1
        E, slip = _f(r.entry_price), _f(getattr(r, "entry_exh_model_slip_pct", None)) or 0.0
        tp0, sl = row_levels(r, th)
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), _f(getattr(r, "entry_depth_walk_pct", None)))
        te = int(r.o.value // 1_000_000)
        bars = bars_fn(r.pair, te, now_ms) if bars_fn else _DT.fetch_bars(r.pair, te, now_ms, bud)
        fwd_on = since_ms is not None and te >= int(since_ms)
        stopped |= fwd_on and bars is None                      # a fetch stop on an info-only fill never holds the forward freezes
        w0, v0, x0 = _DT.walk_x(bars, E, te, tp0, sl, slip, es) if bars else ("UNPRICED", np.nan, None)
        stale = bars is not None and now_ms > te + STALE_H * HOUR
        if v0 == v0 and _f(r.pnl_percentage) is not None:
            par.append(abs(v0 - _f(r.pnl_percentage)))
        elif v0 != v0 and stale:
            n_ne_era += 1
        for x, _, _ in ARMS:
            test = bool(tp0 and tp0 > x)
            wx, vx, xx = _DT.walk_x(bars, E, te, x, sl, slip, es) if (bars and test) else (w0, v0, x0)
            if test and v0 == v0 and vx == vx:
                info[x].append(vx - v0)
            if not fwd_on:
                continue
            f = fwd[x]
            if not test:
                f["out"] += 1                                   # own TP ≤ X % → not a test of TP X (row_levels never returns None: caps)
            elif v0 == v0 and vx == vx:
                f["rows"].append((te // DAY, v0, vx, r.o, (x0 // DAY, xx // DAY)))
            elif stale:
                f["ne"].append(r.o)
            else:
                f["rows"].append(None)                          # pending → the read waits here
    L.append(f"  TP-7 / TP-6-era fills since the DECISION_LOG {ERA_DL} commit: {n_era}" + (f" · {n_ne_era} without a complete path" if n_ne_era else "")
             + (f" · parity today's-TP walk vs booked: median |diff| {np.median(par):.2f} (TP-7 rows above the cap are walked at 6 — not a parity row)" if par else ""))
    if since_ms is None:
        L.append(f"  ⚠ READ NOT EVALUABLE — the DECISION_LOG {DL} / {REBASE_DL} commit is not in git yet (🔁 794 re-base): information only.")
    newest = _DT.newest_export() if newest is None else newest
    for x, key, rk in ARMS:
        d = np.asarray(info[x], float)
        pre = [(f"  every TP-7 / TP-6-era fill (information, never counted): {len(d)} tested · Σ Δ TP {x:g} − today's TP {d.sum():+.2f} · mean {d.mean():+.2f} · "
                f"better {100 * (d > 0).mean():.0f} % · worse {100 * (d < 0).mean():.0f} %") if len(d) else "  every TP-7 / TP-6-era fill: none tested yet"]
        f = fwd[x]
        L += _DT._paired_section(
            f["rows"], f["ne"], since_ms, st, state_path, now_ms, stopped, newest, dl=DL, key=key, alt=f"TP {x:g}", risk_name=rk,
            title=f"### {'4️⃣' if x == 4.0 else '5️⃣'} {key} (DECISION_LOG {DL}, OBSERVE only) — TP {x:g} % (own stop / 24 h) vs today's TP (6)",
            evidence=EVIDENCE[x], pre=pre, base="today's TP", extra=(f" · {f['out']} with own TP ≤ {x:g} % (not a test)" if f["out"] else ""))
        try:                                                    # a freeze above wrote the file — the next arm must see it (both keys survive)
            with open(state_path) as fh:
                cur = json.load(fh)
            st = cur if isinstance(cur, dict) else st
        except (FileNotFoundError, OSError, ValueError):
            pass
    return L + [""]


if __name__ == "__main__":
    print("\n".join(report()))
