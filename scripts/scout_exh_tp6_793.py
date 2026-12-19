#!/usr/bin/env python3
"""🎯🔒 Scout — EXH_TP6 revert gate (DECISION_LOG 793, operator 2026-12-19 "yes build EXH TP 6, reviews, commit and push", operator-declared;
ALERT-only, never changes config, public 1m klines only) + 👁 EXH_TP5_X075 watch (operator "add in watchlist the TP 5 with 0.75x 5x, to be
reviewed on batch review").

CHANGE     EXHAUSTION_SHORT take profit cap 7 → 6 % (exhaustion_tp_cap_pct 6: TP min(20 × ATR, 6 %); SL min(1.5 × ATR, 6 %), 24 h and the
           0.5 × 5× size unchanged). Evidence reports/EXH_TP6_2026-12-19.md + EXH_TP_SIZE_2026-12-19.md: batch 61 fills +1.15 → +1.22 / fill,
           +1.22 → +1.32 %/day, max DD −17.9 → −20.5 % (worst day same; 4 of 35 fills that reached +6 % later stopped = 11 % vs the ≈ 10 %
           breakeven: +8.9 per rescued near-miss vs −1 per trimmed winner); backtest 1,649 fills −0.13 / fill (95 % −0.23 … −0.02; 69 saved
           +615 vs 830 trimmed −830, ≈ 1 in 12) — the report's own verdict was NO CHANGE; a declared override decided here on FRESH fills.
QUESTION   is TP 6 shown WORSE than TP 7 on real fills?
COHORT     CLOSED EXHAUSTION_SHORT fills opened ≥ the DECISION_LOG 793 commit + 10 min whose stamped TP ≤ 6 % (rows open at the deploy keep a TP-7
           stamp; row_levels clamps their live TP to the cap) — orders exports, dedup, CLOSED wins, operator-closed out. Each fill is walked on
           its own 1m path from the REAL fill price (scout_dist_tp_shadow.walk_x: own stop first, maker TP ≥ 0.05 % through, 24 h, modelled
           slip on taker exits, entry leg per DL 584) at TP 6 = the row's own level and TP 7 = min(20 × the stamped ATR, 7 %). No funding on
           either side. Δ = net(TP 6) − net(TP 7). Parity = the TP 6 walk vs the booked %.
🔒 GATE     frozen ONCE (reports/SCOUT_EXH_TP6_793.json, gitignored) at the first 30 priced fills (open-time prefix) spanning ≥ 10 UTC days:
           the one-sided 80 % upper bound of mean Δ (day-block bootstrap, 2,000, seed 793) < 0 → REVERT (tighter than the standard 90 %: a declared
           override against the report's own NO-CHANGE verdict and a backtest CI below 0) (alert: exhaustion_tp_cap_pct back to
           7 — operator decides) · else KEEP. Freezing waits while a kline fetch stopped or the newest export is < the deciding fill + 24 h.
👁 WATCH    EXH_TP5_X075 (information, read by hand at each batch review — no verdict): the same fills walked at TP 5 and read at 0.75 × 5×
           (X 0.914) vs today (TP 6 at 0.5 × 5×, X 0.609): N · WR · avg · daily compound over every calendar day since the deploy · max DD ·
           worst day. One size per side; no depth / clustering model.
Usage: venv/bin/python -I scripts/scout_exh_tp6_793.py"""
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
import scout_dist_tp_shadow as _DT   # noqa: E402  (walk_x, fetch_bars, newest_export)
import scout_exh_exit_override as XO  # noqa: E402  (upper_bound: day-block one-sided bound)
from services.exhaustion import EXHAUSTION_SHORT, row_levels, entry_leg_slip   # noqa: E402
from services.paper_costs import funding_pct_of   # noqa: E402  💸 (613) the Closed Orders ruler (entry × (qty + partial_closed_qty))

DL = 793
KEY = "EXH_TP6"
STATE = os.path.join(_R, "reports", "SCOUT_EXH_TP6_793.json")
COLS = ("opened_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "entry_price", "entry_exh_tp_pct",
        "entry_exh_sl_pct", "entry_exh_atr_pct", "entry_exh_model_slip_pct", "entry_depth_mode", "entry_depth_walk_pct", "entry_exh_universe",
        "funding_fee_usd", "quantity", "partial_closed_qty", "closed_at")   # 💸 (613) the funding read
TP_OLD_ATR, TP_OLD_CAP = 20.0, 7.0
TP5_CAP, X_TODAY, X_WATCH = 5.0, 0.5 * 0.24375 * 5, 0.75 * 0.24375 * 5
N_GATE, DAYS_MIN, UPPER_Q, BOOT_N, SEED = 30, 10, 0.80, 2000, 793   # (review) a declared override → a TIGHTER bound than the standard 90 %
HOLD_H, STALE_H, DAY, HOUR = 24, 48, 86_400_000, 3_600_000


def funding_read(funding_usd, entry_px, qty, opened, closed, partial_qty=None):
    """💸 (613) → (funding % on the SAME base as pnl_percentage / the Closed Orders Funding % (negative = paid) or None,
    hold hours or None). PURE, never raises."""
    pct = funding_pct_of(funding_usd, entry_px, qty, partial_qty)
    try:
        h = (pd.Timestamp(str(closed)[:19]) - pd.Timestamp(str(opened)[:19])).total_seconds() / 3600.0
        h = h if h >= 0 else None      # NaT → the comparison is False → None
    except Exception:
        h = None
    return pct, h


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def tp_old(atr_pct):
    """TP 7's level for this fill: min(20 × ATR, 7 %); None on a bad ATR stamp. PURE."""
    a = _f(atr_pct)
    return round(min(TP_OLD_ATR * a, TP_OLD_CAP), 6) if a and a > 0 else None


def era_793(tp_stamp) -> bool:
    """a fill that ran the TP-6 exit: stamped TP ≤ 6 % (+1e-9). Rows open at the deploy keep their TP-7 stamp → out. PURE."""
    t = _f(tp_stamp)
    return t is not None and 0 < t <= 6.0 + 1e-9


def one_size(points, d0, d1, X):
    """points = [(close ms, net %)] → (daily compound %/day, max DD %, worst day %) at size X over every calendar day d0 … d1. PURE."""
    days = np.arange(d0, d1 + 1)
    r = pd.Series([v for _, v in points]).groupby([int(t) // DAY for t, _ in points]).sum().reindex(days, fill_value=0.0).values * X / 100
    eq = np.cumprod(1 + r)
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, r.min() * 100


def watch_lines(watch, since_ms, now_ms):
    """👁 EXH_TP5_X075 — today (TP 6 at 0.5 × 5×) vs TP 5 at 0.75 × 5× on the same priced fills. Information only. PURE."""
    out = ["", "### 👁 EXH_TP5_X075 watch (operator 12-19; read by hand at each batch review — no verdict)"]
    w = [x for x in watch if x[0] is not None and x[2] is not None and x[1] == x[1] and x[3] == x[3]]
    if not w:
        return out + ["  no priced fills yet."]
    d0, d1 = int(since_ms) // DAY, int(now_ms) // DAY
    a = one_size([(x[0], x[1]) for x in w], d0, d1, X_TODAY)
    b = one_size([(x[2], x[3]) for x in w], d0, d1, X_WATCH)
    v6, v5 = np.array([x[1] for x in w]), np.array([x[3] for x in w])
    out.append(f"  {len(w)} fills · TODAY TP 6 @ 0.5 × 5×: WR {(v6 > 0).mean() * 100:.0f} % · {v6.mean():+.2f} / fill · {a[0]:+.3f} %/day · max DD {a[1]:.1f} % · worst day {a[2]:.1f} %")
    out.append(f"  {'':{len(str(len(w)))}}         WATCH TP 5 @ 0.75 × 5×: WR {(v5 > 0).mean() * 100:.0f} % · {v5.mean():+.2f} / fill · {b[0]:+.3f} %/day · max DD {b[1]:.1f} % · worst day {b[2]:.1f} %")
    return out


def gate(rows):
    """rows = [(day, Δ)] priced prefix in open-time order → (state, text). PURE. (gate_k gives the cut length.)"""
    return gate_k(rows)[:2]


def gate_k(rows):
    """→ (state, text, k): k = the length of the deciding prefix (≥ N_GATE fills spanning ≥ DAYS_MIN days), None while COLLECTING. PURE."""
    for k in range(N_GATE, len(rows) + 1):
        if len({d for d, _ in rows[:k]}) >= DAYS_MIN:
            cut = rows[:k]                  # the first prefix with ≥ N_GATE fills spanning ≥ DAYS_MIN days
            m = float(np.mean([x for _, x in cut]))
            ub = XO.upper_bound(cut, q=UPPER_Q, n_boot=BOOT_N, seed=SEED)
            info = f"first {len(cut)} fills on {len({d for d, _ in cut})} days: mean Δ (TP 6 − TP 7) {m:+.2f} pts · {UPPER_Q:.0%} upper bound {ub:+.2f}"
            return (("REVERT", info + " — TP 6 shown worse: flag cap back to 7 (operator decides)", k) if ub < 0 else
                    ("KEEP", info + " — TP 6 not shown worse: keep", k))
    n = len(rows)
    return "COLLECTING", (f"⏳ {n}/{N_GATE} fills on {len({d for d, _ in rows})}/{DAYS_MIN} days" +
                          (f" · running mean Δ {np.mean([x for _, x in rows]):+.2f} (not judged)" if n else "")), None


def report(frame=None, since_ms=None, state_path=STATE, now_ms=None, bars_fn=None, newest=None, th=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 🎯🔒 EXH_TP6 revert gate (DECISION_LOG {DL}, operator-declared) — EXHAUSTION TP 6 vs TP 7 on real fills "
         "(1m walk from the real fill price, own stop first, TP ≥ 0.05 % through, 24 h, modelled slip, no funding)", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=10, label="EXH_TP6")
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
    # services.exhaustion reads thresholds by attribute (getattr) — a plain dict would fall back to the study defaults (cap 5)
    th = th if th is not None else SimpleNamespace(**_DT._thresholds())
    a = _W.load(sleeve=EXHAUSTION_SHORT, cols=COLS) if frame is None else frame
    a = a[a.o >= pd.Timestamp(int(since_ms), unit="ms")] if len(a) else a
    try:
        with open(state_path) as fh:
            st = json.load(fh)
    except FileNotFoundError:
        st = {}
    except (OSError, ValueError):
        st = None
    rec = st.get(KEY) if isinstance(st, dict) else None
    bud, rows, opens, par, stopped, wick, fund, watch = LS.Budget(), [], [], [], False, [], [], []
    for r in a.itertuples():
        if not era_793(getattr(r, "entry_exh_tp_pct", None)):
            L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} → not TP-6 era (stamp {getattr(r, 'entry_exh_tp_pct', None)}; opened inside the deploy lag) — out")
            continue
        E, slip = _f(r.entry_price), _f(getattr(r, "entry_exh_model_slip_pct", None)) or 0.0
        t7, sl = row_levels(r, th)
        t10 = tp_old(getattr(r, "entry_exh_atr_pct", None))
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), _f(getattr(r, "entry_depth_walk_pct", None)))
        te = int(r.o.value // 1_000_000)
        tag = f"{r.pair} {r.o:%m-%d %H:%M}"
        if t10 is None:
            L.append(f"  · {tag} → NOT_EVALUABLE (no ATR stamp for the TP 7 level) — out of the read")
            continue
        bars = bars_fn(r.pair, te, now_ms) if bars_fn else _DT.fetch_bars(r.pair, te, now_ms, bud)
        stopped |= bars is None
        w7, v7, x6 = _DT.walk_x(bars, E, te, t7, sl, slip, es) if bars else ("UNPRICED", np.nan, None)   # t7 / w7 / v7 = the TP-6 row level · t10 / w10 / v10 = the TP-7 replica (names kept from DL 609)
        w10, v10, _ = _DT.walk_x(bars, E, te, t10, sl, slip, es) if bars else ("UNPRICED", np.nan, None)
        if v7 != v7 or v10 != v10:
            if bars is not None and now_ms > te + STALE_H * HOUR:
                L.append(f"  · {tag} → NOT_EVALUABLE (no complete price path) — out of the read")
                continue
            L.append(f"  · {tag} booked {_f(r.pnl_percentage) or 0:+.2f} → pending / unpriced (holds the read)")
            break                           # open-time prefix: the read waits at the first unpriced fill
        if _f(r.pnl_percentage) is not None:
            par.append(abs(v7 - _f(r.pnl_percentage)))
        w5, v5, x5 = _DT.walk_x(bars, E, te, min(t7, TP5_CAP), sl, slip, es)
        watch.append((x6, v7, x5, v5))
        rows.append((te // DAY, v7 - v10))
        opens.append(r.o)
        fpct, hold_h = funding_read(getattr(r, "funding_fee_usd", None), E, getattr(r, "quantity", None), r.opened_at, getattr(r, "closed_at", None),
                                    getattr(r, "partial_closed_qty", None))
        fund.append((fpct, hold_h))
        wick.append(w7 == "TP" and w10 == "STOP")   # TP 6 booked, the TP-7 replica stopped — may be a wick live rode through
        L.append(f"  · {tag} booked {_f(r.pnl_percentage) or 0:+.2f} · TP {t7:g} {w7} {v7:+.2f} · TP {t10:g} {w10} {v10:+.2f} · Δ {v7 - v10:+.2f}"
                 + (f" · funding {fpct:+.2f} %" if fpct is not None else "") + (f" · held {hold_h:.1f} h" if hold_h is not None else ""))
    v, txt, k = gate_k(rows)
    last_o = opens[k - 1] if k else None
    L.append(f"  cohort: CLOSED fills opened ≥ {pd.Timestamp(int(since_ms), unit='ms'):%Y-%m-%d %H:%M} UTC · priced {len(rows)} on "
             f"{len({d for d, _ in rows})} days" + (f" · parity TP 6 walk vs booked: median |diff| {np.median(par):.2f}" if par else ""))
    hold = []
    if stopped:
        hold.append("a kline fetch stopped this run")
    newest = _DT.newest_export() if newest is None else newest
    if v != "COLLECTING" and (newest is None or last_o is None or newest < last_o + pd.Timedelta(hours=HOLD_H)):
        hold.append("newest export < the deciding prefix's last fill + 24 h")
    if st is None:
        L.append("⚠ state file corrupt — operator restore needed; not frozen this run.")
    elif rec is None and v != "COLLECTING" and not hold:
        rec = dict(verdict=v, detail=txt, run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
        st[KEY] = rec
        try:
            tmp = state_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(st, fh, indent=1)
            os.replace(tmp, state_path)
        except OSError as e:
            L.append(f"⚠ state not saved ({e})")
    if rec:
        L.append(f"**FROZEN ({rec.get('run_at')}): {rec.get('verdict')}** — {rec.get('detail')}")
    else:
        L.append(f"Now: {v} — {txt}" + (" · ⏸ freezing deferred: " + " · ".join(hold) if hold else ""))
    fset = fund[:k] if k else fund        # the deciding prefix once a verdict is reached, else every priced fill
    fp = [x for x, _ in fset if x is not None]
    hh = [h for _, h in fset if h is not None]
    if fp or hh:   # 💸 (613) information only — never part of the verdict
        who = f"the {k} deciding fills" if k else f"the {len(fset)} priced fills"
        L.append(f"  💸 funding on {who} (booked, information only): avg {np.mean(fp):+.2f} % of notional per fill ({len(fp)} read; negative = paid)"
                 if fp else f"  💸 funding: no funding stamps on {who}")
        if hh:
            L[-1] += f" · avg hold {np.mean(hh):.1f} h (median {np.median(hh):.1f} h)"
    if any(wick):   # sensitivity (information only, never deciding): the replica TP-7 arm can stop on a 1m wick live polling rode through
        nw = sum(wick)
        rest = [x for x, w in zip(rows, wick) if not w]
        L.append(f"  ⚠ replica sensitivity: {nw} fill(s) booked TP 6 while the TP-7 replica STOPPED (Σ Δ {sum(x[1] for x, w in zip(rows, wick) if w):+.2f}) — "
                 f"the read without them: {gate(rest)[0]} ({len(rest)} fills; information only)")
    L += watch_lines(watch, since_ms, now_ms)
    return L + [""]


if __name__ == "__main__":
    print("\n".join(report()))
