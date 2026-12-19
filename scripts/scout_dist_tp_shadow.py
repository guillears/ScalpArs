#!/usr/bin/env python3
"""🎯👁 Scout — DIST_TP_SHADOW: DISTRIBUTION_SHORT at TP 5 % / TP 8 % vs today's Exit B TP (DECISION_LOG 605, operator 2026-11-20
"register the DIST TP 5 / 8 watch line too"; OBSERVE only — alert-only, never changes config, public 1m klines only).

QUESTION   reports/TP_GRID_2026-11-20_DIST.md (DL 603): at one size a lower TP loses per trade (backtest TP 5 −0.20 … −0.55, TP 8 −0.01 … −0.32
           %/fill vs TP 10), but at EQUAL drawdown it is a coin flip over 2023–26 and leans to TP 5 / 8 on HOLDOUT (P better 0.79–0.81).
           This line tracks both on real fills so the batch review can decide TP × size on fresh evidence.
RULE       every CLOSED DISTRIBUTION_SHORT fill opened ≥ the DL 605 commit + 10 min (orders exports, dedup, CLOSED wins, operator-closed out)
           is walked on its own 1m path from the REAL fill price (entry_price), from the minute AFTER the fill minute (its range holds
           pre-fill prints), for 24 h with the fill's own stamped stop (entry_dist_sl_pct, stop first on a bar touching both, a gap books
           the open) at three TPs: TODAY (entry_dist_tp_pct = min(20 × ATR, 10 %)), 5 % and 8 % (a TP lower than today's only; a resting
           maker TP fills only when a trade goes ≥ 0.05 % through). Net = gross − 0.05 entry fee − exit fee (maker 0.02 / taker 0.05)
           − the entry leg still owed (services.exhaustion.entry_leg_slip: an impact-mode fill already booked its walk) − on a taker exit
           max(the fill's modelled slip, 0.10). Levels = services.distribution.row_levels (stamps, else the caps). No funding (stated).
           Paired Δ5 = net(TP 5) − net(TODAY), Δ8 = net(TP 8) − net(TODAY); parity line = the TODAY walk vs the booked %.
🔒 READ    frozen ONCE (reports/SCOUT_DIST_TP_SHADOW.json, gitignored) at the first k ≥ 30 priced fills spanning ≥ 10 UTC days, per arm:
           SHIP CANDIDATE (operator decides, together with the DIST size) iff the one-sided day-cluster bootstrap P(mean Δ > 0) ≥ 0.95
           (4,000, seed 7) ∧ the mean Δ without the best 5 % of fills > 0 · else NO SHIP (keep today's TP). Shown beside it (never deciding):
           the RISK read at one size 0.61 × equity over the cohort's calendar days — daily compound, max drawdown, worst day per arm — and the
           equal-drawdown daily compound (each arm sized to TODAY's max drawdown; each arm bucketed by its own exit day). A fill whose own TP is
           ≤ the arm's level is out of that arm (Δ ≡ 0). Freezing waits while a kline fetch stopped this run or the
           newest orders export is < the read prefix's last fill + 24 h (an earlier-opened fill could still be open). A fill whose path is still
           incomplete 48 h after entry with the klines answering → NOT_EVALUABLE (out of the read; the read cannot stall).
🪢 TRAIL   (DECISION_LOG 647, operator 2026-11-26 "add it" — the DL 645 least-bad trail, registered although DL 645 refuted it: 0 / 7
           backtest half-years, HOLDOUT Δ −0.61 / trade, batch +1.48 in-sample N 8) DIST_TRAIL_SHADOW — the same walk with Exit B's TP / stop / 24 h
           PLUS an ATR trail: armed once the best low so far (bars before the current one) is ≥ 2 % below the fill price; the stop is then
           min(own stop, best low × (1 + 0.5 × entry_dist_atr_pct %)) (dist_exit_sim.sim_trade mech 4, arm 2, 0.5 × ATR); a trail exit is a taker
           market order (fees + slip as a stop); bar-granular like mech 4 (the bar that makes the arming low is not intrabar-stopped). Forward = fills opened ≥ the DL 647 commit only (its own floor; earlier fills are not read).
           🔒 frozen ONCE (key DIST_TRAIL_SHADOW, same state file) at the first k ≥ 30 priced fills on ≥ 10 UTC days: arm_verdict on Δ = trail − today
           (one-sided day-cluster bootstrap P(mean Δ > 0) ≥ 0.95 ∧ mean Δ without the best 5 % > 0) → SHIP CANDIDATE (operator decides) · else NO
           SHIP (keep Exit B); the risk read (DCR / max DD / worst day at 0.61, today vs trail) shown beside it. Same freeze holds.
4️⃣ TP 4    (DECISION_LOG 728, operator 2026-12-12 "yes add TP 4 to the DIST shadow") DIST_TP4_SHADOW — the same walk at TP 4 % (Exit B stop / 24 h,
           maker TP ≥ 0.05 % through) vs today's Exit B. Every listed fill shows its TP 4 walk (information); the READ counts only fills opened
           ≥ the DL 728 commit + 10 min (B28 made the case — 15 fills +0.11 pts/fill, CI −2.45 … +2.76 after the DL 732 futures-only fix — so B28 is in-sample and never counted;
           backtest 1,493 fills −0.46 / fill, 0 / 7 half-years: reports/TP4_EXH_DIST_2026-12-12_data). A fill whose own TP is ≤ 4 % is not a test
           (out of the read, counted). 🔒 frozen ONCE (key DIST_TP4_SHADOW, same state file) at the first k ≥ 30 priced fills on ≥ 10 UTC days:
           arm_verdict on Δ = TP 4 − today → SHIP CANDIDATE (operator decides) · else NO SHIP; risk read (DCR / max DD / worst day at 0.61) beside it.
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): DIST Exit B → the trail (DL 792) — the live exit has NO take profit any more. "TODAY" in every arm
           (TP 5 / TP 8 · the DL 647 Exit-B-plus-trail shadow · TP 4) is now the BOOKED trail result made comparable to the walks: booked
           pnl_percentage minus its funding (funding_fee_usd ÷ notional × 100 — scout_dist_trail_792.booked_price_only), re-priced with the
           modelled slippage (services.exhaustion.gate_net_pct: entry leg + a taker exit; DIST_TRAIL / STOP / TIME are market exits) — exactly
           the DL 792 revert gate's BOOKED side. The variant walks are unchanged (fixed TP 5 / 8 / 4 with the row's own stop via walk_x; the
           DL 645 / 647 trail via walk_trail on the row's stored Exit B TP). Only TRAIL rows (distribution_trail_k > 0) are read; every arm is a
           test (the trail has no TP to sit under). Every floor = the LATER of the line's own DL commit and the DL 792 commit + 10 min (either
           not in git → NOT EVALUABLE); an Exit B row inside the deploy lag is out. Fresh state file reports/SCOUT_DIST_TP_SHADOW_rb792.json
           (the Exit B-era file is kept, never read). The evidence lines below are Exit B-era (never counted).
Usage: venv/bin/python -I scripts/scout_dist_tp_shadow.py"""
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
import export_glob as _EG          # noqa: E402
import scout_gatekit as _GK        # noqa: E402
import scout_exh_wide_585 as _W    # noqa: E402  (shared orders loader)
import scout_long_stop4 as LS      # noqa: E402  (budgeted, cached public fapi klines)
from services.distribution import DISTRIBUTION_SHORT, row_levels   # noqa: E402
from services.exhaustion import entry_leg_slip, gate_net_pct       # noqa: E402

DL = 605
KEY = "DIST_TP_SHADOW"
STATE = os.path.join(_R, "reports", "SCOUT_DIST_TP_SHADOW_rb792.json")
REBASE_DL = 792   # 🔁 (DECISION_LOG 794) DIST Exit B → the trail (DL 792) → fresh count from the DL 792 deploy + 10 min (fresh _rb792 state file)
CACHE = os.path.join(_R, "reports", "backtest_cache", "scout_dist_tp")
COLS = ("opened_at", "pair", "direction", "status", "entry_strategy", "pnl", "pnl_percentage", "close_reason", "notional_value",
        "entry_price", "entry_dist_tp_pct", "entry_dist_sl_pct", "entry_dist_model_slip_pct", "entry_depth_mode", "entry_depth_walk_pct",
        "entry_dist_atr_pct")
ARMS = (5.0, 8.0)
THRU, FEE_IN, FEE_MK, FEE_TK = 0.05, 0.05, 0.02, 0.05
EXIT_SLIP_MIN = 0.10                     # taker exits pay at least the study's model slip (DL 603)
HOLD_H, MIN1, HOUR, DAY, PAGE = 24, 60_000, 3_600_000, 86_400_000, 900
N_MIN, DAYS_MIN, P_MIN, BOOT, SEED, TOP = 30, 10, 0.95, 4000, 7, 0.05
SIZE = 0.61
TR_DL, TR_KEY, TR_ARM, TR_K = 647, "DIST_TRAIL_SHADOW", 2.0, 0.5   # 🪢 (647) arm +2 % (best low), trail 0.5 × entry ATR
T4_DL, T4_KEY, T4_TP = 728, "DIST_TP4_SHADOW", 4.0                  # 4️⃣ (728) TP 4 % vs Exit B, forward from the DL 728 commit + 10 min
TRAIL_COLS = ("distribution_trail_k", "funding_fee_usd", "closed_at")  # 🔁 (794) the booked-trail "today" (read with COLS; COLS itself unchanged)


def _thresholds():
    try:
        with open(os.path.join(_R, "trading_config.json")) as fh:
            return (json.load(fh) or {}).get("thresholds") or {}
    except Exception:
        return {}


_TH = _thresholds()
_TH_NS = SimpleNamespace(**_TH)   # (DL 609 deep review) the services read thresholds by getattr — a dict would fall back to the code defaults
STALE_H = 48


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def is_trail_row(r):
    """🔁 (794) True when the row ran the DL 792 trail (distribution_trail_k stored > 0 at the open). Pure."""
    k = _f(getattr(r, "distribution_trail_k", None))
    return k is not None and k > 0


def booked_today(r, slip, entry_slip=None):
    """🔁 (794) the BOOKED trail result made comparable to the walks: booked % minus funding (scout_dist_trail_792.booked_price_only),
    re-priced with the modelled slippage (gate_net_pct; the trail / stop / time exits are taker). None when unbooked. Pure."""
    import scout_dist_trail_792 as _T792     # lazy: scout_dist_trail_792 imports this module
    return gate_net_pct(_T792.booked_price_only(r), getattr(r, "close_reason", None), max(float(slip or 0.0), EXIT_SLIP_MIN), entry_slip)   # (review 794 F2) = walk_x exit slip floor


def _closed_ms(r, te):
    """exit time in ms of a booked row (closed_at), else the open time (its day buckets the risk read). Pure."""
    try:
        t = pd.Timestamp(str(getattr(r, "closed_at", None))[:19])
        return int(t.value // 1_000_000) if pd.notna(t) else int(te)
    except (ValueError, TypeError):
        return int(te)


def walk(bars, E, te, tp, sl, slip=0.0, entry_slip=None):
    """→ (why, net %) — see walk_x. PURE."""
    return walk_x(bars, E, te, tp, sl, slip, entry_slip)[:2]


def walk_x(bars, E, te, tp, sl, slip=0.0, entry_slip=None):
    """short from the real fill price E at te; 1m CLOSED bars [[open ms, o, h, l, c], …]; from the minute after the fill minute; stop
    sl % above first on a bar touching both (a gap books the open); TP tp % below needs THRU % through (maker, books the line); 24 h →
    the first bar opening ≥ te + 24 h, at its open (taker). → (why, net %, exit bar open ms); PENDING when the path ends first. PURE."""
    if not (E and E > 0 and tp and tp > 0 and sl and sl > 0):
        return "UNPRICED", np.nan, None
    b = [q for q in (bars or []) if int(q[0]) >= int(te) // MIN1 * MIN1 + MIN1]
    if not b:
        return "UNPRICED", np.nan, None
    s = max(float(slip or 0.0), 0.0)
    se = s if entry_slip is None else max(float(entry_slip), 0.0)   # the entry leg still owed (DL 584: impact fills booked their walk)
    sx = max(s, EXIT_SLIP_MIN)                                       # a taker exit pays ≥ the study's 0.10 model slip
    stop, tpl = E * (1 + sl / 100), E * (1 - (tp + THRU) / 100)
    taker = lambda px: float(-(px / E - 1) * 100 - FEE_IN - FEE_TK - se - sx)
    for q in b:
        if int(q[0]) >= te + HOLD_H * HOUR:
            return "TIME", taker(float(q[1])), int(q[0])
        if q[2] >= stop:
            return "STOP", taker(max(float(q[1]), stop)), int(q[0])
        if q[3] <= tpl:
            return "TP", float(tp - FEE_IN - FEE_MK - se), int(q[0])
    return "PENDING", np.nan, None


def walk_trail(bars, E, te, tp, sl, atr, slip=0.0, entry_slip=None, arm=TR_ARM, k=TR_K):
    """🪢 (647) walk_x + the DL 645 ATR trail (dist_exit_sim mech 4): best = min(E, the lowest low of the bars BEFORE this one); armed once
    (1 − best ÷ E) × 100 ≥ arm; stop = min(E × (1 + sl %), best × (1 + k × atr %)) when armed, else the own stop; stop first on a bar touching
    both, a gap books the open; a trail exit is a taker exit like the stop. → (why 'TP' | 'STOP' | 'TRAIL' | 'TIME' | 'PENDING' | 'UNPRICED',
    net %, exit bar open ms). PURE."""
    if not (E and E > 0 and tp and tp > 0 and sl and sl > 0 and atr and atr > 0):
        return "UNPRICED", np.nan, None
    b = [q for q in (bars or []) if int(q[0]) >= int(te) // MIN1 * MIN1 + MIN1]
    if not b:
        return "UNPRICED", np.nan, None
    s = max(float(slip or 0.0), 0.0)
    se = s if entry_slip is None else max(float(entry_slip), 0.0)
    sx = max(s, EXIT_SLIP_MIN)
    own, tpl = E * (1 + sl / 100), E * (1 - (tp + THRU) / 100)
    taker = lambda px: float(-(px / E - 1) * 100 - FEE_IN - FEE_TK - se - sx)
    best = E
    for q in b:
        if int(q[0]) >= te + HOLD_H * HOUR:
            return "TIME", taker(float(q[1])), int(q[0])
        armed = (1 - best / E) * 100 >= arm
        stop = min(own, best * (1 + k * atr / 100)) if armed else own
        if q[2] >= stop:
            return ("TRAIL" if stop < own - 1e-12 else "STOP"), taker(max(float(q[1]), stop)), int(q[0])
        if q[3] <= tpl:
            return "TP", float(tp - FEE_IN - FEE_MK - se), int(q[0])
        best = min(best, float(q[3]))
    return "PENDING", np.nan, None


def trail_risk(rows, d0, d1, alt="TRAIL"):
    """🪢 (647) one-size DCR / max DD / worst day, today vs the alternative (TRAIL; 4️⃣ 728: TP4); rows = [((close day today, close day alt),
    net_today, net_alt)]. PURE."""
    if not rows:
        return {}
    days = np.arange(d0, d1 + 1)
    out = {}
    for n, j in (("TODAY", 1), (alt, 2)):
        r = pd.Series([x[j] for x in rows]).groupby([x[0][j - 1] for x in rows]).sum().reindex(days, fill_value=0.0).values
        g = np.maximum(1 + r * SIZE / 100, 1e-9); eq = np.cumprod(g)
        out[n] = dict(dcr=round((eq[-1] ** (1 / len(g)) - 1) * 100, 3),
                      dd=round((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, 3), worst=round((g.min() - 1) * 100, 3))
    return out


def fetch_bars(pair, te, now_ms, bud):
    """1m closed bars from te's minute for 24 h + 1 bar (2 pages). → bars or None on a budget / error stop (this fill's own errors only)."""
    start, end, out, e0 = int(te) // MIN1 * MIN1, int(te) + HOLD_H * HOUR + MIN1, [], getattr(bud, "errors", 0)
    while start <= min(end, now_ms):
        pg = LS.fapi_klines(pair, "1m", start, PAGE, bud, CACHE, now_ms, fetch=True)
        if pg is None or getattr(bud, "errors", 0) > e0:
            return None
        out += [q[:5] for q in pg]
        if len(pg) < PAGE:
            break
        start += PAGE * MIN1
    return out


def arm_verdict(deltas, days, seed=SEED):
    """one arm's frozen read on its paired Δ (fill order; NaN-free prefix) → (state, text). SHIP CANDIDATE iff the one-sided day-cluster
    bootstrap P(mean Δ > 0) ≥ P_MIN ∧ mean Δ without the best TOP share > 0; else NO SHIP. PURE."""
    d, w = np.asarray(deltas, float), np.asarray(days)
    u = np.unique(w)
    g = [d[w == x] for x in u]
    rng = np.random.default_rng(seed)
    m = np.array([np.concatenate([g[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(BOOT)])
    p = float((m > 0).mean())
    cut = max(1, int(np.ceil(TOP * len(d))))
    loo = float(np.sort(d)[:-cut].mean())
    ok = p >= P_MIN and loo > 0
    return ("SHIP CANDIDATE" if ok else "NO SHIP"), (f"mean Δ {d.mean():+.2f} pts/fill · P(Δ > 0) {p:.2f} (need ≥ {P_MIN:.2f}) · "
                                                     f"without the best {cut} {loo:+.2f} (need > 0)")


def prefix(rows):
    """rows = [(day, Δ5, Δ8, ...)] in fill order, NaN-free → the first k ≥ N_MIN spanning ≥ DAYS_MIN days, or None. PURE."""
    for k in range(N_MIN, len(rows) + 1):
        if len({r[0] for r in rows[:k]}) >= DAYS_MIN:
            return k
    return None


def risk_read(rows, d0, d1):
    """one-size daily compound / max drawdown / worst day per arm + the equal-drawdown daily compound (each arm sized to TODAY's max
    drawdown). rows = [((close day today, close day TP5, close day TP8), net_today, net5, net8)] — each arm bucketed by ITS OWN close day.
    Information only. PURE."""
    if not rows:
        return {}
    days = np.arange(d0, d1 + 1)
    out = {}
    def series(j):
        s = pd.Series([r[j] for r in rows]).groupby([r[0][j - 1] for r in rows]).sum()
        return s.reindex(days, fill_value=0.0).values
    def stats(r, x):
        g = np.maximum(1 + r * x / 100, 1e-9)
        eq = np.cumprod(g)
        return (eq[-1] ** (1 / len(g)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, (g.min() - 1) * 100
    R = {n: series(j) for n, j in (("TODAY", 1), ("TP5", 2), ("TP8", 3))}
    tdd = stats(R["TODAY"], SIZE)[1]
    for n, r in R.items():
        dcr, dd, wd = stats(r, SIZE)
        eq_dcr = None
        if tdd < 0:
            lo, hi = 0.0, 50.0
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if stats(r, mid)[1] > tdd else (lo, mid)
            eq_dcr = stats(r, lo)[0] if lo < 49.9 else None   # never reaches today's drawdown → n/a
        out[n] = dict(dcr=dcr, dd=dd, worst=wd, eq_dcr=eq_dcr)
    return out


def newest_export():
    t = None
    for pat in _W.PATTERNS:
        for f in _EG.glob_exports(pat):
            s = _EG.export_stamp(f)
            try:
                x = pd.Timestamp(s) if s else pd.Timestamp(os.path.getmtime(f), unit="s")
            except (OSError, ValueError):
                continue
            t = x if t is None or x > t else t
    return t


def report(frame=None, since_ms=None, state_path=STATE, now_ms=None, bars_fn=None, newest=None, tr_since_ms=None, t4_since_ms=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 🎯👁 DIST_TP_SHADOW (DECISION_LOG {DL}, OBSERVE only; 🔁 re-based DL 794) — DISTRIBUTION_SHORT at TP 5 % / 8 % vs today's TRAIL "
         "(DL 792: booked, funding out, modelled slip), on real trail fills (1m walk from the real fill price from the next minute, the fill's own "
         "stop first, TP ≥ 0.05 % through, 24 h; modelled slip; no funding)", ""]
    if since_ms is None:
        since_ms = _GK.rebased_floor_ms(_GK.dl_deploy_ms(DL, lag_min=10, label="DIST_TP_SHADOW"), REBASE_DL)   # 🔁 (794) the later of both
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} / {REBASE_DL} commit is not in git yet; nothing is counted.", ""]
    a = _W.load(sleeve=DISTRIBUTION_SHORT, cols=COLS + TRAIL_COLS) if frame is None else frame
    a = a[a.o >= pd.Timestamp(int(since_ms), unit="ms")] if len(a) else a
    try:
        with open(state_path) as fh:
            st = json.load(fh)
    except FileNotFoundError:
        st = {}
    except (OSError, ValueError):
        st = None
    if st is not None and not isinstance(st, dict):
        st = None
    rec = (st or {}).get(KEY)
    tp_bad = rec is not None and not (isinstance(rec, dict) and {"run_at", "k", "arms"} <= set(rec))
    if tp_bad:                                  # (review) a damaged TP record must not hide the trail line below
        L.append(f"⚠ frozen {KEY} record damaged — operator restore needed; not re-decided.")
        rec = None
    bud, rows, par, stopped = LS.Budget(), [], [], False
    trs = tr_since_ms if tr_since_ms is not None else _GK.rebased_floor_ms(_GK.dl_deploy_ms(TR_DL, lag_min=0, label=TR_KEY), REBASE_DL)   # 🪢 (647) own floor · 🔁 794
    trows, tr_ne = [], []
    t4s = t4_since_ms if t4_since_ms is not None else _GK.rebased_floor_ms(_GK.dl_deploy_ms(T4_DL, lag_min=10, label=T4_KEY), REBASE_DL)   # 4️⃣ (728) · 🔁 794
    n_exit_b = 0
    t4rows, t4_ne, t4_out, t4_all = [], [], 0, []
    for r in a.itertuples():
        if not is_trail_row(r):
            n_exit_b += 1                               # 🔁 (794) an Exit B row (inside the deploy lag / no ATR at the open) → out of every read
            continue
        E, slip = _f(r.entry_price), _f(getattr(r, "entry_dist_model_slip_pct", None)) or 0.0
        tp_b, sl = row_levels(r, _TH_NS)                # the stamps, else the caps (the row's stored Exit B TP feeds only the DL 647 shadow walk)
        tp0 = float("inf")                              # 🔁 (794) the trail has no TP → every arm is a test
        es = entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), _f(getattr(r, "entry_depth_walk_pct", None)))
        te = int(r.o.value // 1_000_000)
        bars = bars_fn(r.pair, te, now_ms) if bars_fn else fetch_bars(r.pair, te, now_ms, bud)
        stopped |= bars is None
        b0 = booked_today(r, slip, es)                  # 🔁 (794) TODAY = the booked trail (funding out, modelled slip)
        w0 = str(getattr(r, "close_reason", "") or "?").split(" ")[0]
        v0, x0 = (np.nan if b0 is None else float(b0)), _closed_ms(r, te)
        arms = [walk_x(bars, E, te, x, sl, slip, es) if bars else ("UNPRICED", np.nan, None) for x in ARMS]
        vals = [v0] + [v for _, v, _ in arms]
        if trs is not None and te >= int(trs):                 # 🪢 (647) the trail walk on the same path — its own list / pending / read
            atr = _f(getattr(r, "entry_dist_atr_pct", None))
            tw, tv, tx = walk_trail(bars, E, te, tp_b, sl, atr, slip, es) if (bars and atr and atr > 0) else ("UNPRICED", np.nan, None)
            if v0 == v0 and tv == tv:
                trows.append((te // DAY, v0, tv, r.o, (x0 // DAY, tx // DAY)))
            elif not (atr and atr > 0) or (bars is not None and now_ms > te + STALE_H * HOUR):
                tr_ne.append(r.o)                               # no ATR stamp (never priceable) / no complete path → out of the trail read
            else:
                trows.append(None)
        w4, v4, x4 = (walk_x(bars, E, te, T4_TP, sl, slip, es) if bars else ("UNPRICED", np.nan, None))
        if v0 == v0 and v4 == v4 and tp0 and tp0 > T4_TP:
            t4_all.append(v4 - v0)                              # 4️⃣ (728) every listed fill that tests TP 4 — information only, never counted
        if t4s is not None and te >= int(t4s):                  # 4️⃣ (728) the TP 4 read — its own floor / list / pending
            if not (tp0 and tp0 > T4_TP):
                t4_out += 1                                     # own TP ≤ 4 % → not a test of TP 4
            elif v0 == v0 and v4 == v4:
                t4rows.append((te // DAY, v0, v4, r.o, (x0 // DAY, x4 // DAY)))
            elif bars is not None and now_ms > te + STALE_H * HOUR:
                t4_ne.append(r.o)
            else:
                t4rows.append(None)
        if any(v != v for v in vals):
            if bars is not None and now_ms > te + STALE_H * HOUR:
                L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} → NOT_EVALUABLE (no complete price path) — out of the read")
                continue
            L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} booked {_f(r.pnl_percentage) or 0:+.2f} → pending / unpriced (holds the read)")
            rows.append(None)
            continue
        rows.append((te // DAY, v0, vals[1], vals[2], r.o, (x0 // DAY, arms[0][2] // DAY, arms[1][2] // DAY), tp0))
        L.append(f"  · {r.pair} {r.o:%m-%d %H:%M} booked {_f(r.pnl_percentage) or 0:+.2f} · today trail {w0} {v0:+.2f} (funding out, re-priced) · "
                 f"TP 5 {arms[0][0]} {vals[1]:+.2f} (Δ {vals[1] - v0:+.2f}) · TP 8 {arms[1][0]} {vals[2]:+.2f} (Δ {vals[2] - v0:+.2f}) · "
                 f"TP 4 {w4} {v4:+.2f} (Δ {v4 - v0:+.2f})")
    done = []
    for x in rows:                      # fill order; the read waits at the first unpriced fill
        if x is None:
            break
        done.append(x)
    if not len(a):
        L.append("  no new fills yet.")
    L.append(f"  cohort: CLOSED trail fills opened ≥ {pd.Timestamp(int(since_ms), unit='ms'):%Y-%m-%d %H:%M} UTC · priced {len(done)} on "
             f"{len({x[0] for x in done})} days" + (f" · {n_exit_b} Exit B row(s) after the floor — out (🔁 794: trail rows only)" if n_exit_b else ""))
    k = prefix([(x[0],) for x in done])
    res = {}
    if k:
        pre = done[:k]
        for i, nm, X in ((2, "TP 5", 5.0), (3, "TP 8", 8.0)):
            sub = [x for x in pre if x[6] > X]           # a fill whose own TP is ≤ X is not a test of X (Δ ≡ 0) → out of that arm
            if len(sub) >= 2:
                sv, tx = arm_verdict([x[i] - x[1] for x in sub], [x[0] for x in sub])
                res[nm] = (sv, tx + f" · {len(sub)} of {k} fills tested (the trail has no TP)")
            else:
                res[nm] = ("NO SHIP", f"only {len(sub)} of {k} fills tested — nothing to test")
    hold = []
    if stopped:
        hold.append("a kline fetch stopped this run")
    newest = newest_export() if newest is None else newest
    if k and (newest is None or newest < max(x[4] for x in done[:k]) + pd.Timedelta(hours=HOLD_H)):   # only fills up to the read's prefix matter
        hold.append("newest export < the last priced fill + 24 h (an earlier-opened fill could still be open)")
    if st is None:
        L.append("⚠ state file corrupt — operator restore needed; not frozen this run.")
    elif rec is None and res and not hold and not tp_bad:
        pr = done[:k]
        rr = risk_read([(x[5], x[1], x[2], x[3]) for x in pr], int(min(min(x[5]) for x in pr)), int(max(max(x[5]) for x in pr)))
        rec = dict(run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"), k=k,
                   arms={n: dict(state=s, detail=t) for n, (s, t) in res.items()},
                   risk={n: {kk: (round(vv, 3) if vv is not None else None) for kk, vv in d.items()} for n, d in rr.items()})
        st[KEY] = rec
        try:
            tmp = state_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(st, fh, indent=1)
            os.replace(tmp, state_path)
        except OSError as e:
            L.append(f"⚠ state not saved ({e})")
    if rec:
        L.append(f"**Frozen read ({rec.get('run_at')}, first {rec.get('k')} fills):** " +
                 " · ".join(f"{n}: {d.get('state')} — {d.get('detail')}" for n, d in (rec.get("arms") or {}).items()))
        for n, d in (rec.get("risk") or {}).items():
            L.append(f"  risk at 0.61 × equity — {n}: DCR {d.get('dcr')} %/day · max DD {d.get('dd')} % · worst day {d.get('worst')} % · "
                     f"DCR at today's drawdown {d.get('eq_dcr') if d.get('eq_dcr') is not None else 'n/a'} %/day")
    elif res and not tp_bad:
        L.append("Now: " + " · ".join(f"{n}: {s} — {t}" for n, (s, t) in res.items()))
        if hold:
            L.append("  ⏸ freezing deferred: " + " · ".join(hold) + " — re-checked next run.")
    elif not tp_bad:
        L.append(f"Now: ⏳ COLLECTING — {len(done)}/{N_MIN} fills on {len({x[0] for x in done})}/{DAYS_MIN} days")
    L += trail_section(trows, tr_ne, trs, st, state_path, now_ms, stopped, newest)
    L.append("  Evidence (DL 603, Exit B era, never counted): backtest 1,547 fills — same size TP 10 +0.93 vs 8 +0.81 vs 5 +0.60 %/fill; equal drawdown "
             "ALL P(better) 0.35–0.52 · HOLDOUT 0.75–0.81 (ranges include 0). A SHIP CANDIDATE is decided with the DIST size (pre-live list).")
    L += tp4_section(t4rows, t4_ne, t4s, st, state_path, now_ms, stopped, newest, t4_out, t4_all)
    return L + [""]


def trail_section(trows, tr_ne, trs, st, state_path, now_ms, stopped, newest):
    """🪢 (647) the DIST_TRAIL_SHADOW summary + its frozen read (own key). Summaries only."""
    return _paired_section(
        trows, tr_ne, trs, st, state_path, now_ms, stopped, newest, dl=TR_DL, key=TR_KEY, alt="trail", risk_name="TRAIL",
        title=f"### 🪢 DIST_TRAIL_SHADOW (DECISION_LOG {TR_DL}, OBSERVE only; 🔁 794) — Exit B + ATR trail (armed at +{TR_ARM:g} %, {TR_K:g} × entry ATR) vs today's trail (DL 792)",
        base="today's trail",
        evidence="  Evidence (DL 645, never counted): backtest HOLDOUT Δ −0.61 / trade, 0 / 7 half-years, DCR +0.85 → +0.24 %/day, max DD −55 → −25 %;"
                 " batch 11-19 → 11-25 (in-sample) −1.83 → −0.35.")


def tp4_section(rows, ne, since, st, state_path, now_ms, stopped, newest, n_out, all_d):
    """4️⃣ (728) the DIST_TP4_SHADOW summary + its frozen read (own key). Summaries only."""
    d = np.asarray(all_d, float)
    info = (f"  every listed fill (information, never counted): {len(d)} priced · Σ Δ TP 4 − today's trail {d.sum():+.2f} · mean {d.mean():+.2f} · "
            f"better {100 * (d > 0).mean():.0f} % · worse {100 * (d < 0).mean():.0f} %" if len(d) else "  every listed fill: none priced yet")
    return _paired_section(
        rows, ne, since, st, state_path, now_ms, stopped, newest, dl=T4_DL, key=T4_KEY, alt="TP 4", risk_name="TP4",
        title=f"### 4️⃣ DIST_TP4_SHADOW (DECISION_LOG {T4_DL}, OBSERVE only; 🔁 794) — TP {T4_TP:g} % (own stop / 24 h) vs today's trail (DL 792)",
        base="today's trail",
        pre=[info], extra=(f" · {n_out} with own TP ≤ {T4_TP:g} % (not a test)" if n_out else ""),
        evidence="  Evidence (DL 728, never counted): B28 real 15 fills (in-sample) +0.75 → +0.86 %/fill, Δ +0.11 (90 % CI −2.45 … +2.76; DL 732: futures prices only);"
                 " backtest 1,493 fills +0.98 → +0.51, Δ −0.46 (−0.68 … −0.25), 0 / 7 half-years, HOLDOUT −0.34 (−0.64 … −0.05).")


def _paired_section(trows, tr_ne, trs, st, state_path, now_ms, stopped, newest, dl, key, alt, risk_name, title, evidence, pre=(), extra="", base="Exit B"):
    """a forward paired line (Δ = alt − Exit B) with its own floor, frozen ONCE on its own key at the first k ≥ N_MIN fills on ≥ DAYS_MIN days.
    rows = [(day, net_today, net_alt, opened, (close day today, close day alt))] | None (pending) in fill order. Summaries only."""
    TR_DL, TR_KEY = dl, key                                                      # noqa: N806 (the 647 body, parameterised)
    L = ["", title, *pre]
    if trs is None:
        return L + [f"  ⚠ NOT EVALUABLE — the DECISION_LOG {TR_DL} commit is not in git yet; nothing is counted."]
    done = []
    for x in trows:
        if x is None:
            break
        done.append(x)
    d = np.array([x[2] - x[1] for x in done], float)
    L.append(f"  forward (opened ≥ {pd.Timestamp(int(trs), unit='ms'):%Y-%m-%d %H:%M} UTC): priced {len(done)} on {len({x[0] for x in done})} days"
             + (f" · {base} {np.mean([x[1] for x in done]):+.2f} → {alt} {np.mean([x[2] for x in done]):+.2f} %/fill · Σ Δ {d.sum():+.2f} · "
                f"better {100 * (d > 0).mean():.0f} %" if len(done) else "") + (f" · {len(tr_ne)} not evaluable" if tr_ne else "") + extra
             + (" · the read waits at a pending fill" if len(done) < len(trows) else ""))
    rec = (st or {}).get(TR_KEY) if isinstance(st, dict) else None
    if rec is not None and not (isinstance(rec, dict) and {"run_at", "k", "state"} <= set(rec)):
        return L + [f"  ⚠ frozen {TR_KEY} record damaged — operator restore needed; not re-decided."]
    k = prefix([(x[0],) for x in done])
    if rec is None and k:
        sv, tx = arm_verdict(list(d[:k]), [x[0] for x in done[:k]])
        hold = (["a kline fetch stopped this run"] if stopped else []) + (
            ["newest export < the last priced fill + 24 h"] if (newest is None or newest < max(x[3] for x in done[:k]) + pd.Timedelta(hours=HOLD_H)) else [])
        nne = sum(1 for o in tr_ne if o <= max(x[3] for x in done[:k]))
        if nne > 0.10 * (k + nne):              # (review) a partly-stamped / unpriced prefix would be a filtered sample
            hold.append(f"{nne} fills NOT EVALUABLE inside the prefix (> 10 %) — check before reading")
        if st is None:
            L.append("  ⚠ state file corrupt — operator restore needed; not frozen this run.")
        elif hold:
            L.append(f"  Now: {sv} — {tx} · ⏸ freezing deferred: " + " · ".join(hold))
        else:
            pr = done[:k]
            rk = trail_risk([(x[4], x[1], x[2]) for x in pr], int(min(min(x[4]) for x in pr)), int(max(max(x[4]) for x in pr)), risk_name)
            rec = dict(run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"), k=k, state=sv, detail=tx, risk=rk)
            try:
                with open(state_path) as fh:            # re-read: the TP-shadow / other paired read may have written its key this run
                    cur = json.load(fh)
            except (FileNotFoundError, OSError, ValueError):
                cur = dict(st)
            cur = cur if isinstance(cur, dict) else dict(st)
            cur[TR_KEY] = rec
            try:
                tmp = state_path + ".tmp"
                with open(tmp, "w") as fh:
                    json.dump(cur, fh, indent=1)
                os.replace(tmp, state_path)
            except OSError as e:
                L.append(f"  ⚠ state not saved ({e})")
    if rec:
        L.append(f"  **Frozen read ({rec.get('run_at')}, first {rec.get('k')} fills): {rec.get('state')}** — {rec.get('detail')}")
        for n, v in (rec.get("risk") or {}).items():
            L.append(f"    risk at 0.61 × equity — {n}: DCR {v.get('dcr')} %/day · max DD {v.get('dd')} % · worst day {v.get('worst')} %")
    elif not k:
        L.append(f"  Now: ⏳ COLLECTING — {len(done)}/{N_MIN} fills on {len({x[0] for x in done})}/{DAYS_MIN} days")
    L.append(evidence)
    return L


if __name__ == "__main__":
    print("\n".join(report()))
