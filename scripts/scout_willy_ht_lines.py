#!/usr/bin/env python3
"""👁 Scout — WILLY / WILLY_HT watch lines (three registered 2026-11-18, DECISION_LOG 580 · two HT lines 2026-11-19, DL 596 · HT BURST_REJECTION
2026-11-21, DL 618; OBSERVE ONLY — never changes config, no bot API).

WHY        operator 11-18: "Build the 3 WILLY / HT observe lines" after reports/HT_TP6_WL_2026-11-18.md (no filter passes: best 1D/2D luck
           p 0.08, Kelly floor ≤ 0) and reports/WILLY_BACKTEST_AUDIT_2026-11-18.md (the rebuild matches the real fills; HT re-anchored
           entries −0.39 over 114 trades). Each line is frozen here, read on REAL forward fills only, decided ONCE, never re-fit.
LINES      (zone = the entries the line would block; rest = the scored others; a missing input → UNSCORED, never counted)
  CROWDED_LONGS    top-trader ACCOUNT long/short ratio > 1.19 OR global ACCOUNT long/short ratio > 1.0624 at entry (crowded longs —
                   theory: late buyers are already in; reports/HT_TP6_WL: rebuild kept 210 · +0.39 vs blocked 207 · −0.88, holdout agrees,
                   real fills DISAGREE: the 9 blocked were 89 % winners). Values: Binance /futures/data/topLongShortAccountRatio and
                   /futures/data/globalLongShortAccountRatio, 5m; the API's `timestamp` is the END of the 5m period (Binance docs), so the
                   latest row with timestamp ≤ the fill − 1 min is the last period CLOSED before the fill (1 min publication guard).
                   The API keeps ~30 days → older fills are UNSCORED; an empty answer is never cached (retried next run); a run whose
                   fetches failed never freezes a CROWDED_LONGS verdict; ≤ 300 calls per run (weight 0, 1,000 / 5 min IP cap).
                   Cached in reports/.willy_ht_lines_cache.json (gitignored).
  NEAR_SPIKE_HIGH  off_peak = (entry_price ÷ entry_frenzy_willy_spike_high − 1) × 100 > −1.4 (bought within 1.4 % of the spike high —
                   theory: no pull-back to buy; WL_DEEP_WILLY_HT top-tercile cut). Measured on the REAL fill (the rebuild's off_peak differs
                   by up to ~1 pt on the same trade — this line uses the fill only).
                   ⚠ ARMED for WILLY_HT since DECISION_LOG 594 (2026-11-19, operator-declared; frenzy_willy_ht_min_dip_pct 1.4, 0.7 since DL 678 — the
                   engine judges the DECISION price vs the same H, the fill sits a few bps away). INFORMATION ONLY for HT since DL 678: the 0.7–1.4 % part
                   trades again and scout_ht_dip_zone_678.py decides it (no HT verdict is frozen here); the refusals' forward verdict is the blocked-trade pricer (scout_blocked_filters.py,
                   FRENZY_WILLY_HT · WILLY_HT_NEAR_HIGH, absolute gate: first 15 priced on ≥ 8 days, avg ≥ 0 → REVERT).
  REANCHORED       entry A (entry_frenzy_willy_trigger == "A") > 1 h after the spike (entry_frenzy_hours > 1.0 — measured signal-bar
                   OPEN − spike-bar OPEN, services/frenzy.py, ≈ 5 min more than "since the spike close"): entry A fired on a spike
                   that re-anchored an episode already running (audit: HT 114 · −0.39; today it fires only when the pair is warm, restarts
                   suppress it). Non-A entries → UNSCORED.
  PRE_VOL_SURGE    (WILLY_HT only · registered 2026-11-19, DECISION_LOG 596) entry_frenzy_pre_vol15_vs60 > 1.60 — the 15 minutes before the
                   fill traded > 1.6× the hour before (theory: buying into a fresh volume burst = buying the chase; reports/WILLY_HT_WL594_2026-11-19:
                   master 22 · 32 % · −1.21 vs 22 · 77 % · +2.93, family-wise luck p 0.33 — NOT a filter; the backtest has no volume → unchecked).
                   The stamp is written by the post-fill backfill (services.frenzy.pre_vol15_vs60, 1m base volume); NULL → UNSCORED.
  BTC5M_UP         (WILLY_HT only · DL 596) entry_btc_trend_gap_pct > 0 — BTC 5m EMA13 above EMA50 at entry (master 20 · 30 % · −1.37 vs
                   24 · 75 % · +2.73; the BACKTEST FLIPPED it in both periods → a REFUTE line: it is expected to retire). MARKET-WIDE → counted in
                   WINDOW units: its zone needs ≥ 15 distinct UTC days (LINE_DAYS_MIN), not just 15 fills.
                   Both 596 lines count only HT fills opened ≥ the DECISION_LOG 596 commit + 10 min (the NEAR_HIGH-filtered era, forward only).
  BURST_REJECTION  (WILLY_HT only · registered 2026-11-21, DECISION_LOG 618) zone = PRE_VOL_SURGE (pre_vol15_vs60 > 1.60) AND cloc15 < 0.50 —
                   the 15 one-minute bars CLOSED before the fill minute (the same window as pre_vol) ended in the LOWER half of their high–low
                   range: a volume burst whose buying was sold back down before we bought (theory: a climax absorbed, not fresh demand).
                   Pre-registered in reports/WILLY_HT_THEORY_2D_2026-11-21_PREREG.md (V4); evidence reports/WILLY_HT_THEORY_2D_2026-11-21.md:
                   real 24 → 3 blocked, all −4.10 (master 1 · batch 2); backtest HOLDOUT 267 → 38 blocked · −0.62 (+$720), P(mean<0) 0.78,
                   permutation p ≈ 0.20, best-of-6 p 0.61, flips at the median cut → NOT a filter. rest = every other scored HT fill (no burst,
                   or a burst that closed in the upper half). cloc15 is NOT stamped by the engine: the scout reads Binance 1m klines
                   (GET /fapi/v1/klines, weight 1, endTime = fill minute − 1 ms, 15 bars), cached per fill in the lines cache; a burst
                   fill whose bars are unreadable (network / HTTP) → UNSCORED and no BURST_REJECTION verdict is frozen that run; an answer with
                   < 15 closed bars, a flat range or an HTTP 400 (invalid / delisted symbol) is cached as "SHORT" (terminal: UNSCORED,
                   never blocks the freeze). Only HT burst fills
                   opened ≥ the DECISION_LOG 618 commit + 10 min are fetched and counted. The scout needs ≥ 15 prior bars (the study dropped
                   fills with < 300 — differs only on coins listed minutes before the fill). Cut strict: cloc15 < 0.50 (the PREREG; the study's
                   evaluator used ≤ — no fill sits exactly at 0.50 in the evidence).
                   ⚠ ARMED for WILLY_HT since DECISION_LOG 619 (2026-11-21, operator-declared; frenzy_willy_ht_burst_rejection_enabled — the
                   engine judges the same zone at the DECISION minute with services.frenzy.pre_vol15_vs60 + cloc15, the fill sits seconds later)
                   → forward HT zone fills should be ~0 and the HT row here mostly shows rest-side fills; the filter's forward verdict is the
                   blocked-trade pricer (scout_blocked_filters.py, FRENZY_WILLY_HT · WILLY_HT_BURST_REJECTION, TIGHT absolute gate: first 10
                   priced on ≥ 5 days, avg ≥ 0 → REVERT). cloc15 here = services.frenzy.cloc15 (one definition).
COHORT     CLOSED FRENZY_WILLY and FRENZY_WILLY_HT LONG fills from the orders exports (scout_willy_failed_spike_watch.load: dedup, CLOSED beats
           OPEN, newest export wins), operator-closed out, opened ≥ the DECISION_LOG 580 commit + 10 min (forward only). Each sleeve × line
           read and decided SEPARATELY (never pooled).
FROZEN BAR the WILLY_FAILED_SPIKE / WILLY_GAP bar (DL 414 / 509), per sleeve: at the first prefix where a line's ZONE reaches N ≥ 15 on ≥ 8 UTC
           days, decided ONCE — zone avg ≥ rest avg or ≥ 0 → RETIRED · FILTER CANDIDATE (operator decides; never automatic) iff zone WR <
           the sleeve's breakeven (WILLY 69.0 % · HT 66.7 % → 44.4 % at DL 587 → 40.0 % re-based at DL 608, TP +6 / SL −4; HT cohort from the 608 commit) ∧ zone mean < 0 at day-bootstrap P(mean < 0) ≥ 0.95 ∧ no day / pair ≥ 50 % of
           the zone's gross loss · else KEEP OBSERVING. ⚠ HT's 40.0 % is frozen from THEORY (+6 / −4 net = 4 ÷ 10 — no stop slippage, no
           24 h time exits), WILLY's 69.0 % from real fills (V2b, N 50). Booked P&L → pinned to the WILLY / HT exit keys in observe_registry.
STATE      reports/SCOUT_WILLY_HT_LINES.json (gitignored).
Usage: venv/bin/python -I scripts/scout_willy_ht_lines.py"""
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
import export_glob as _EG          # noqa: E402,F401  (Downloads + exports_archive/, DL 409 — used through WF.load)
import scout_gatekit as _GK        # noqa: E402
import scout_b1h_negflank as NF    # noqa: E402
import scout_willy_failed_spike_watch as WF   # noqa: E402  (the loader + the frozen bar — one definition)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
from services import frenzy as _FZ   # noqa: E402  💥 (619) the shared pure cloc15 (engine + this scout)

DL = 580
DL_ARMED_NEAR_HIGH = 594   # 🧱 (DECISION_LOG 594) NEAR_SPIKE_HIGH ARMED for WILLY_HT (the engine refuses the zone; the blocked-trade pricer decides)
DL_596 = 596   # 📊 (DECISION_LOG 596) PRE_VOL_SURGE + BTC5M_UP registered 2026-11-19 — HT only, forward from that commit
DL_618 = 618   # 💥 (DECISION_LOG 618) BURST_REJECTION registered 2026-11-21 — HT only, forward from that commit
DL_ARMED_BURST = 619   # 💥 (DECISION_LOG 619) BURST_REJECTION ARMED for WILLY_HT (the engine refuses the zone; the blocked-trade pricer decides)
DL_HT = 608   # 🔁 (DECISION_LOG 608) RE-BASED 2026-11-21: HT's TP +5 → +6 net (stop −4; was 587: +2 → +5) → HT counts only fills ≥ the DL 608 commit + 10 min
SLEEVES = ("FRENZY_WILLY", "FRENZY_WILLY_HT")
# FROZEN breakevens: WILLY V2b (DL 509) · HT re-based at DL 608 = the +6 / −4 exit: |loss| ÷ (win + |loss|) = 4 ÷ 10 (0.444 at +5 / −4, 0.667 at +2 / −4)
BE_WR = {"FRENZY_WILLY": 0.690, "FRENZY_WILLY_HT": 0.400}
BE_NOTE = WF.BE_NOTE   # HT's 40.0 % is frozen from theory (+6 / −4 net), WILLY's 69.0 % from real fills
STATE_KEY = {"FRENZY_WILLY": "FRENZY_WILLY", "FRENZY_WILLY_HT": "FRENZY_WILLY_HT@608"}   # the HT verdicts of the +2 / +5 eras are never read again
TOP_ACC_CUT, GLOB_ACC_CUT, OFF_PEAK_CUT, REANCHOR_H = 1.19, 1.0624, -1.4, 1.0
PRE_VOL_CUT, BTC_GAP_CUT = 1.60, 0.0   # 📊 (596) FROZEN — the WL594 cuts (never re-fit)
CLOC_CUT, CLOC_BARS = 0.50, _FZ.CLOC_BARS   # 💥 (618) FROZEN — the pre-registered V4 cut (never re-fit) · the pre_vol "recent" window
LINES = ("CROWDED_LONGS", "NEAR_SPIKE_HIGH", "REANCHORED", "PRE_VOL_SURGE", "BTC5M_UP", "BURST_REJECTION")
LINES_596 = ("PRE_VOL_SURGE", "BTC5M_UP")   # HT only, floor = the DL 596 commit + 10 min
LINES_618 = ("BURST_REJECTION",)            # HT only, floor = the DL 618 commit + 10 min
RETIRED_842 = {("FRENZY_WILLY_HT", "CROWDED_LONGS"), ("FRENZY_WILLY_HT", "PRE_VOL_SURGE")}   # ⛔ (842, operator 2026-12-26) decided RETIRED → no longer shown or read
LINE_DAYS_MIN = {"BTC5M_UP": 15}   # 📊 (596 review) market-wide → WINDOW units: the zone needs ≥ 15 distinct UTC days (not 15 fills)
N_MIN, DAYS_MIN, P_MIN, SHARE_MAX, BOOT_N, BOOT_SEED = 15, 8, 0.95, 0.50, 4000, 7
LAG_MS = 60_000
MAX_CALLS = 300
API_DAYS = 29
_ROOT = os.path.dirname(_D)
STATE = os.path.join(_ROOT, "reports", "SCOUT_WILLY_HT_LINES.json")
CACHE = os.path.join(_ROOT, "reports", ".willy_ht_lines_cache.json")
EXTRA = ("entry_price", "entry_frenzy_willy_spike_high", "entry_frenzy_hours", "entry_frenzy_willy_trigger",
         "entry_frenzy_pre_vol15_vs60", "entry_btc_trend_gap_pct")   # 📊 (596)
CANDIDATE = "FILTER CANDIDATE (operator decides; never automatic)"
UA = "Mozilla/5.0"


class NetStop(Exception):
    """418 / 429 — stop fetching for this run."""


# ── the three zones (pure) ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def zone_crowded(top_acc, glob_acc):
    t, g = _f(top_acc), _f(glob_acc)
    if t is None and g is None:
        return "unscored"
    if (t is not None and t > TOP_ACC_CUT) or (g is not None and g > GLOB_ACC_CUT):
        return "zone"
    if t is None or g is None:
        return "unscored"            # one side missing and the other not crowded → cannot say "rest"
    return "rest"


def off_peak(entry_price, spike_high):
    e, h = _f(entry_price), _f(spike_high)
    if e is None or h is None or e <= 0 or h <= 0:
        return None
    return (e / h - 1.0) * 100.0


def zone_near_high(entry_price, spike_high):
    op = off_peak(entry_price, spike_high)
    if op is None:
        return "unscored"
    return "zone" if op > OFF_PEAK_CUT else "rest"


def zone_reanchored(trigger, hours):
    if str(trigger or "").strip().upper() != "A":
        return "unscored"
    h = _f(hours)
    if h is None:
        return "unscored"
    return "zone" if h > REANCHOR_H else "rest"


def zone_above(v, cut):
    """📊 (596) value > cut → zone · ≤ cut → rest · missing → unscored. Pure."""
    x = _f(v)
    if x is None:
        return "unscored"
    return "zone" if x > cut else "rest"


def cloc15(rows_1m, fill_ms):
    """💥 (618) close location of the 15 one-minute bars CLOSED before the fill minute: (last close − low) ÷ (high − low) over those bars.
    → float in [0, 1], or None (fewer than 15 such bars / flat range / unreadable). Since DECISION_LOG 619 the ONE definition lives in
    services.frenzy.cloc15 (the engine's WILLY_HT_BURST_REJECTION judges the same function at the decision) — this is a re-export. Pure."""
    return _FZ.cloc15(rows_1m, fill_ms)


def zone_burst_rejection(pre_vol, cloc):
    """💥 (618) burst (pre_vol > 1.60) AND cloc < 0.50 → zone · no burst → rest (cloc not needed) · burst with cloc ≥ 0.50 → rest ·
    pre_vol missing, or a burst whose cloc is missing → unscored. Pure."""
    pv = _f(pre_vol)
    if pv is None:
        return "unscored"
    if pv <= PRE_VOL_CUT:
        return "rest"
    c = _f(cloc)
    if c is None:
        return "unscored"
    return "zone" if c < CLOC_CUT else "rest"


# ── the long/short ratios (network, lag-safe) ───────────────────────────────────────────────────────────────────────────────────────

_last = [0.0]
_calls = [0]


def _get(path, params):
    if _calls[0] >= MAX_CALLS:
        raise NetStop(f"per-run call cap {MAX_CALLS}")
    _calls[0] += 1
    wait = 0.6 - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    url = "https://fapi.binance.com" + path + "?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=20) as r:
            _last[0] = time.time()
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        _last[0] = time.time()
        if e.code in (418, 429):
            raise NetStop(f"HTTP {e.code}")
        raise


def pick_ratio(rows, entry_ms):
    """the latest row with timestamp (period END) ≤ entry − 1 min → its longShortRatio (None if none). Pure."""
    best = None
    for r in rows or []:
        t, v = _f(r.get("timestamp")), _f(r.get("longShortRatio"))
        if t is None or v is None or t > entry_ms - LAG_MS:
            continue
        if best is None or t > best[0]:
            best = (t, v)
    return best[1] if best else None


def ratios(pair, entry_ms, cache, now_ms):
    """→ (top_acc, glob_acc) or (None, None). Cached per fill; fills older than the API window → (None, None)."""
    key = f"{pair}|{int(entry_ms)}"
    if key in cache:
        v = cache[key]
        return (v[0], v[1]) if isinstance(v, list) else (None, None)
    if now_ms - entry_ms > API_DAYS * 86_400_000:
        cache[key] = "OLD"
        return None, None
    q = dict(symbol=pair, period="5m", startTime=int(entry_ms - 40 * 60_000), endTime=int(entry_ms), limit=30)
    top = pick_ratio(_get("/futures/data/topLongShortAccountRatio", q), entry_ms)
    glob = pick_ratio(_get("/futures/data/globalLongShortAccountRatio", q), entry_ms)
    if top is not None and glob is not None:
        cache[key] = [top, glob]                                  # only a complete answer is cached; partial / empty → retried next run
    else:
        raise ValueError(f"incomplete ratio answer for {pair}")   # → this run's CROWDED_LONGS verdicts are not frozen (score() stop)
    return top, glob


def burst_cloc(pair, entry_ms, cache):
    """💥 (618) cloc15 for one burst fill from Binance 1m klines, cached per fill. → float, or None when Binance ANSWERED but the window is
    short / flat (cached as the terminal "SHORT" → UNSCORED, never retried, never blocks the freeze). Network / HTTP errors raise (→ UNSCORED
    this run, no BURST_REJECTION freeze, retried next run)."""
    key = f"cloc|{pair}|{int(entry_ms)}"
    if key in cache:
        v = cache[key]
        return float(v) if isinstance(v, (int, float)) else None
    m0 = (int(entry_ms) // 60_000) * 60_000
    try:
        rows = _get("/fapi/v1/klines", dict(symbol=pair, interval="1m", endTime=int(m0 - 1), limit=CLOC_BARS + 5))
    except urllib.error.HTTPError as e:
        if e.code == 400:                      # (618 review) invalid / delisted symbol (Binance −1121) → terminal, never blocks the freeze
            cache[key] = "SHORT"
            return None
        raise
    if not isinstance(rows, list):
        raise ValueError(f"unreadable kline answer for {pair}")
    v = cloc15(rows, entry_ms)
    cache[key] = v if v is not None else "SHORT"
    return v


def _load_cache():
    try:
        with open(CACHE) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache(c):
    try:
        with open(CACHE, "w") as f:
            json.dump(c, f)
    except Exception:
        pass


# ── read ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def load(paths=None):
    """the WILLY loader (one definition) + the columns these lines need."""
    return WF.load(paths, extra=EXTRA)


def score(c, now_ms, fetch=True, br_floor_ms=None):
    """add zone columns for every line. fetch False → CROWDED_LONGS / BURST_REJECTION from the cache only. br_floor_ms → BURST_REJECTION
    reads klines only for HT fills opened ≥ it (the DL 618 floor; earlier fills are never counted); None → every HT burst fill."""
    cache = _load_cache()
    _calls[0] = 0
    stop = None
    failed = []
    tops, globs = [], []
    for r in c.itertuples():
        t = g = None
        v = cache.get(f"{r.pair}|{int(r.o.value // 1_000_000)}")
        if isinstance(v, list):
            t, g = v[0], v[1]                                     # cached → always read, also after a stop
        elif fetch and stop is None:
            try:
                t, g = ratios(r.pair, int(r.o.value // 1_000_000), cache, now_ms)
            except NetStop as e:
                stop = str(e)
            except (urllib.error.URLError, OSError, ValueError) as e:
                failed.append(f"{type(e).__name__} on {r.pair}")     # this fill stays UNSCORED this run; the others are still fetched
        tops.append(t)
        globs.append(g)
    _save_cache(cache)
    if failed and not stop:
        stop = f"{len(failed)} fill(s) not readable ({failed[0]}{' …' if len(failed) > 1 else ''})"   # any gap → no CROWDED_LONGS freeze this run
    c = c.copy()
    c["top_acc"], c["glob_acc"] = tops, globs
    c["z_CROWDED_LONGS"] = [zone_crowded(a, b) for a, b in zip(tops, globs)]
    c["z_NEAR_SPIKE_HIGH"] = [zone_near_high(a, b) for a, b in zip(c.get("entry_price", [None] * len(c)), c.get("entry_frenzy_willy_spike_high", [None] * len(c)))]
    c["z_REANCHORED"] = [zone_reanchored(a, b) for a, b in zip(c.get("entry_frenzy_willy_trigger", [None] * len(c)), c.get("entry_frenzy_hours", [None] * len(c)))]
    c["z_PRE_VOL_SURGE"] = [zone_above(v, PRE_VOL_CUT) for v in c.get("entry_frenzy_pre_vol15_vs60", [None] * len(c))]   # 📊 (596)
    c["z_BTC5M_UP"] = [zone_above(v, BTC_GAP_CUT) for v in c.get("entry_btc_trend_gap_pct", [None] * len(c))]
    # 💥 (618) BURST_REJECTION — cloc15 only for the burst fills (the others are "rest" without it); its own stop flag
    clocs, br_stop, br_failed = [], None, []
    for r, pv in zip(c.itertuples(), c.get("entry_frenzy_pre_vol15_vs60", [None] * len(c))):
        x = None
        ems = int(r.o.value // 1_000_000)
        if ((_f(pv) or 0.0) > PRE_VOL_CUT and str(getattr(r, "entry_strategy", "")) == "FRENZY_WILLY_HT"
                and (br_floor_ms is None or ems >= int(br_floor_ms))):
            v = cache.get(f"cloc|{r.pair}|{ems}")
            if isinstance(v, (int, float)):
                x = float(v)
            elif v == "SHORT":
                x = None                                                  # terminal: Binance answered, no complete window → UNSCORED
            elif fetch and br_stop is None:
                try:
                    x = burst_cloc(r.pair, ems, cache)
                except NetStop as e:
                    br_stop = str(e)
                except (urllib.error.URLError, OSError, ValueError) as e:
                    br_failed.append(f"{type(e).__name__} on {r.pair}")
            elif not fetch:
                br_failed.append(f"not cached: {r.pair}")
        clocs.append(x)
    _save_cache(cache)
    if br_failed and not br_stop:
        br_stop = f"{len(br_failed)} burst fill(s) not readable ({br_failed[0]}{' …' if len(br_failed) > 1 else ''})"
    c["cloc15"] = clocs
    c["z_BURST_REJECTION"] = [zone_burst_rejection(pv, x) for pv, x in zip(c.get("entry_frenzy_pre_vol15_vs60", [None] * len(c)), clocs)]
    c.attrs["br_stop"] = br_stop
    return c, stop


def verdict(zone, rest, be, days_min=DAYS_MIN):
    """the frozen bar (WF.verdict with the sleeve's own breakeven). days_min = the line's day floor (BTC5M_UP: 15, window units). PURE."""
    n, nd = len(zone), zone.day.nunique() if len(zone) else 0
    if n < N_MIN or nd < days_min:
        return "COLLECTING", f"zone N {n}/{N_MIN} · {nd}/{days_min} days"
    mz, mr = float(zone.pct.mean()), (float(rest.pct.mean()) if len(rest) else float("nan"))
    wr = float((zone.pct > 0).mean())
    p = NF.p_mean_neg(zone.pct.values, zone.day.values, BOOT_N, BOOT_SEED)
    sd, sp = NF.gross_loss_share(zone.pct.values, zone.day.values), NF.gross_loss_share(zone.pct.values, zone.pair.values)
    det = (f"zone N {n} · {nd} d · WR {wr:.0%} (breakeven {be:.1%}) · avg {mz:+.3f} % vs rest {mr:+.3f} % (N {len(rest)}) · "
           f"P(mean<0) {(p if p is not None else float('nan')):.2f} · top day {sd:.0%} / top pair {sp:.0%} of the zone's gross loss")
    if mz >= 0 or (len(rest) and mz >= mr):
        return "RETIRED", det
    if wr < be and mz < 0 and p is not None and p >= P_MIN and sd < SHARE_MAX and sp < SHARE_MAX:
        return CANDIDATE, det
    return "KEEP OBSERVING", det


def crossing_prefix(sc, col, days_min=DAYS_MIN):
    seen, nz = set(), 0
    for k, (g, d) in enumerate(zip(sc[col].values, sc.day.values), 1):
        if g != "zone":
            continue
        nz += 1
        seen.add(d)
        if nz >= N_MIN and len(seen) >= days_min:
            return sc.iloc[:k]
    return None


def _row(lab, g):
    if not len(g):
        return f"| {lab} | 0 | – | – | – |"
    return f"| {lab} | {len(g)} | {g.day.nunique()} | {(g.pct > 0).mean():.0%} | {g.pct.mean():+.3f} % |"


def run(now_ms=None, paths=None, state_path=STATE, since_ms=None, fetch=True):
    """→ markdown lines. since_ms None → the DECISION_LOG 580 commit + 10 min (not in git → NOT EVALUABLE). state_path None → no write."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 👁 WILLY / WILLY_HT lines — CROWDED_LONGS · NEAR_SPIKE_HIGH · REANCHORED (registered 2026-11-18, DECISION_LOG {DL}) · "
         f"HT BTC5M_UP (2026-11-19, DECISION_LOG {DL_596}) · HT BURST_REJECTION (2026-11-21, DECISION_LOG {DL_618}) — OBSERVE only", ""]
    given = since_ms
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=10, label="WILLY / HT lines")
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
    since = pd.Timestamp(int(since_ms), unit="ms")
    c, newest = load(paths)
    c = c[c.o >= since] if len(c) else c
    keep, ox = _GK.split_operator_closed(c) if len(c) else (c, c)
    floor_618 = (_GK.dl_deploy_ms(DL_618, lag_min=10, label="WILLY_HT BURST_REJECTION (DL 618)") if given is None else since_ms)
    br_floor = floor_618 if floor_618 is not None else 2 ** 62   # 💥 (618) no commit yet → fetch nothing for BURST_REJECTION
    keep, stop = score(keep, now_ms, fetch, br_floor_ms=br_floor) if len(keep) else (keep, None)
    br_stop = keep.attrs.get("br_stop") if len(keep) else None   # 💥 (618)
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    changed = False
    L += [f"Cohort: CLOSED fills opened ≥ {since:%Y-%m-%d %H:%M} UTC ({'DL ' + str(DL) + ' commit + 10 min' if given is None else 'floor given'}) · "
          f"each sleeve × line decided separately · {_GK.operator_closed_line(ox)}.", ""]
    if stop:
        L += [f"⚠ ratio fetching stopped this run ({stop}) — later fills stay UNSCORED for CROWDED_LONGS and no CROWDED_LONGS verdict is frozen this run.", ""]
    if br_stop:
        L += [f"⚠ 1m kline reads incomplete this run ({br_stop}) — those burst fills stay UNSCORED for BURST_REJECTION and no BURST_REJECTION verdict is frozen this run.", ""]
    ht_floor = (_GK.dl_deploy_ms(DL_HT, lag_min=10, label="WILLY_HT lines (re-based, DL 608)") if given is None else since_ms)
    floor_596 = (_GK.dl_deploy_ms(DL_596, lag_min=10, label="WILLY_HT PRE_VOL_SURGE / BTC5M_UP (DL 596)") if given is None else since_ms)
    for es in SLEEVES:
        s = keep[keep.entry_strategy.astype(str) == es] if len(keep) else keep
        L += [f"### {es}", ""]
        if es == "FRENZY_WILLY_HT":   # 🔁 (608) re-based on the +6 / −4 exit
            if ht_floor is None:
                L += [f"⚠ HT re-based on the DECISION_LOG {DL_HT} exit (TP +6 / SL −4) — NOT EVALUABLE until that commit is in git.", ""]
                continue
            s = s[s.o >= pd.Timestamp(int(ht_floor), unit="ms")] if len(s) else s
            L += [f"(re-based: HT fills opened ≥ {pd.Timestamp(int(ht_floor), unit='ms'):%Y-%m-%d %H:%M} UTC — the DL {DL_HT} TP +6 / SL −4 exit; breakeven 40.0 %)", f"⚠ {BE_NOTE}.",
                  f"⚠ NEAR_SPIKE_HIGH is ARMED for WILLY_HT since DECISION_LOG {DL_ARMED_NEAR_HIGH} (frenzy_willy_ht_min_dip_pct; 0.7 since DECISION_LOG 678) — entries < 0.7 % are REFUSED, the 0.7–1.4 % part of this zone "
                  "trades again (information only here, decided by scout_ht_dip_zone_678.py). The filter's forward verdict is the blocked-trade "
                  "pricer (scout_blocked_filters: FRENZY_WILLY_HT · WILLY_HT_NEAR_HIGH — the refused zone trades priced on HT's live exit).",
                  f"⚠ BURST_REJECTION is ARMED for WILLY_HT since DECISION_LOG {DL_ARMED_BURST} (frenzy_willy_ht_burst_rejection_enabled) — zone entries are "
                  "REFUSED at the decision, so forward HT zone fills should be ~0. Its forward verdict is the blocked-trade pricer (scout_blocked_filters: "
                  "FRENZY_WILLY_HT · WILLY_HT_BURST_REJECTION, tight gate 10 priced on ≥ 5 days, avg ≥ 0 → REVERT).",
                  "⛔ CROWDED_LONGS and PRE_VOL_SURGE are RETIRED for WILLY_HT (DECISION_LOG 842: both decided, their zones made money).", ""]
        elif es == "FRENZY_WILLY":
            L += ["(plain WILLY entries back ON since DECISION_LOG 595 (2026-11-19) — OFF 11-18 → 11-19 (DL 587), no fills in that gap)", ""]
        for ln in LINES:
            if (es, ln) in RETIRED_842:   # ⛔ (842) the columns stay scored: WILLY reads CROWDED_LONGS, the armed BURST_REJECTION uses the volume ratio
                continue
            col = f"z_{ln}"
            s_ln = s
            if ln in LINES_596:   # 📊 (596) HT only, forward from the DL 596 commit
                if es != "FRENZY_WILLY_HT":
                    continue
                if floor_596 is None:
                    L += [f"**{ln}** — ⚠ NOT EVALUABLE until the DECISION_LOG {DL_596} commit is in git.", ""]
                    continue
                s_ln = s[s.o >= pd.Timestamp(int(floor_596), unit="ms")] if len(s) else s
            if ln in LINES_618:   # 💥 (618) HT only, forward from the DL 618 commit
                if es != "FRENZY_WILLY_HT":
                    continue
                if floor_618 is None:
                    L += [f"**{ln}** — ⚠ NOT EVALUABLE until the DECISION_LOG {DL_618} commit is in git.", ""]
                    continue
                s_ln = s[s.o >= pd.Timestamp(int(floor_618), unit="ms")] if len(s) else s
            if not len(s_ln) or col not in s_ln:
                L += [f"**{ln}** — no counted fills yet.", ""]
                continue
            sc = s_ln[s_ln[col] != "unscored"]
            zone, rest, uns = sc[sc[col] == "zone"], sc[sc[col] == "rest"], s_ln[s_ln[col] == "unscored"]
            L += [f"**{ln}**", "", "| Group | N | days | WR | avg % |", "|---|---|---|---|---|",
                  _row("zone (would block)", zone), _row("rest", rest), _row("UNSCORED — never counted", uns), ""]
            key = f"{STATE_KEY[es]}|{ln}"
            rec = st.get(key) if ok else None
            if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "at", "run_at"} <= set(rec)):
                rec, ok = None, False
            if not rec and ok and not (ln == "NEAR_SPIKE_HIGH" and es == "FRENZY_WILLY_HT") and not (ln == "CROWDED_LONGS" and stop) and not (ln == "BURST_REJECTION" and br_stop):
                dmin = LINE_DAYS_MIN.get(ln, DAYS_MIN)
                pre = crossing_prefix(sc, col, dmin)
                if pre is not None:
                    last = pre.o.max()
                    if newest is not None and newest >= last + pd.Timedelta(minutes=WF.cap_minutes(es=es)):   # 🔁 (587) HT: its own 24 h cap
                        state, det = verdict(pre[pre[col] == "zone"], pre[pre[col] == "rest"], BE_WR[es], dmin)
                        rec = dict(state=state, detail=det, at=f"{last:%Y-%m-%d %H:%M} UTC",
                                   run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
                        if state_path:
                            st[key] = rec
                            changed = True
            live_state, live_det = verdict(zone, rest, BE_WR[es], LINE_DAYS_MIN.get(ln, DAYS_MIN))
            if rec and ok and state_path:
                L += [f"Frozen verdict (crossing {rec['at']}, frozen {rec['run_at']}): **{rec['state']}** ({rec['detail']})",
                      f"Live (information only): {live_state} — {live_det}", ""]
            else:
                L += [f"Now: ⏳ {live_state} ({live_det}).", ""]
    if changed and ok and state_path:
        NF.du_save_state(st, state_path)
    if not ok:
        L.append(f"⚠ frozen state corrupt — operator restore needed ({os.path.basename(state_path)}.*.bad); freezing skipped this run.")
    L += [f"FROZEN cuts: CROWDED_LONGS top-trader account L/S > {TOP_ACC_CUT} or global account L/S > {GLOB_ACC_CUT} (5m period ended ≤ fill − 1 min) · "
          f"NEAR_SPIKE_HIGH off_peak > {OFF_PEAK_CUT} % on the real fill · REANCHORED entry A > {REANCHOR_H:g} h after the spike · "
          f"PRE_VOL_SURGE pre_vol15_vs60 > {PRE_VOL_CUT:g} · BTC5M_UP BTC 5m EMA13−EMA50 gap > {BTC_GAP_CUT:g} (both HT-only, from the DL {DL_596} commit; "
          "BTC5M_UP is market-wide and already refuted on the backtest — a refute line) · "
          f"BURST_REJECTION pre_vol15_vs60 > {PRE_VOL_CUT:g} AND cloc15 < {CLOC_CUT:g} (the 15 1m bars before the fill closed in the lower half; "
          f"HT-only, from the DL {DL_618} commit; read from Binance 1m klines, not stamped). "
          f"Bar: zone N ≥ {N_MIN} on ≥ {DAYS_MIN} days (BTC5M_UP: ≥ {LINE_DAYS_MIN['BTC5M_UP']} days — window units), decided once (RETIRED / {CANDIDATE} / KEEP OBSERVING). In-sample evidence at "
          "registration (never counted): reports/HT_TP6_WL_2026-11-18.md, reports/WILLY_BACKTEST_AUDIT_2026-11-18.md.", ""]
    return L


def main():
    print("\n".join(run()))


if __name__ == "__main__":
    main()
