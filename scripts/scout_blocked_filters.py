#!/usr/bin/env python3
"""🧱💲 Scout — BLOCKED-TRADE PRICER + per-line REVERT GATES for the ARMED watch-line filters (DECISION_LOG 529; the filters: DL 527).
OBSERVE / ALERT only — never changes config, never calls the bot API; writes only reports/.

WHAT     Every entry an armed filter refused is a decisions-CSV e=BLOCKED row (blocked_signals: pair, sleeve, refusal time, decision price,
         the refusing lines, sole flag, the entry_* snapshot). This scout prices each one AS IF IT HAD OPENED, on TODAY's exit of its sleeve,
         and compares the blocked trades with the trades the same sleeve really kept over the same period.
RULER    entry = the refusal + 8 s at the decision price moved 0.10 % against the trade (the live latency / slip ruler) · taker entry fee ·
         the sleeve's live exit read from trading_config.json each run:
           FRENZY_LITE / FRENZY_LITE_RETRY   TP frenzy_lite_tp_pct / stop frenzy_stop_pct / cap frenzy_max_hold_minutes
           FRENZY_LONG                       TP frenzy_tp_pct / stop frenzy_long_stop_pct (or frenzy_stop_pct) / the same cap
           FRENZY_WILLY                      the V2b exit: target from the spike high (the engine's frenzy_willy_high_target), stop
                                             frenzy_willy_stop_pct, late TP, cap frenzy_willy_max_hold_minutes
           FRENZY_WILLY_HT                   HT's OWN exit (DECISION_LOG 587; ht_exit(), the engine's services.frenzy pieces):
                                             frenzy_willy_ht_high_target_enabled false → a FLAT target frenzy_willy_ht_tp_pct (or WILLY's
                                             base TP when 0) — net % of the position, as the engine stores it (no spike high needed); true →
                                             max(HT TP, the V2b spike-high target) as before · late TP only when frenzy_willy_ht_late_tp_enabled ·
                                             cap frenzy_willy_ht_max_hold_minutes (0 / blank → WILLY's) · stop frenzy_willy_stop_pct
             (all FRENZY: the validated net-path walker scout_willy_exit_v2.walk_v2 on scout_frenzy_willy_exit.load_path — the walker the
              v2b shadow's parity check uses against live fills)
           SPIKE_FADE                        today's live fade exit from the ENGINE's pure pieces (fade_base_shadow_seed for the stop /
                                             ladder, short_runner_arm + next_fade_late_peak for the normal AND the late arm, short_trail_floor)
                                             on 1m bars from the entry minute (each bar: high, low, close — adverse first); a stop / a floor
                                             from an earlier bar books its LINE (the bar open on a gap), as live polling fills ≈ at the line;
                                             a floor raised by a peak inside the same bar books the reading (1m cannot see the in-bar order);
                                             the order's ATR from the snapshot; cap max_holding_time_minutes (investment block)
           MOMENTUM_LONG                     the validated ML exit replica (scripts/ml_exit_optimize_yr5.py RP.BASE via
                                             scout_ml_matched_refusals.price_replica — DL 380 parity)
         A path not complete yet → PENDING (re-priced next run); no path ≥ 1 day after the horizon → NOT_EVALUABLE (listed, never counted).
         Final prices are cached (reports/SCOUT_BLOCKED_FILTERS.csv) WITH the exit era they were priced on: when a sleeve's exit changes,
         its stored prices are re-priced on the new exit (never two exit eras in one gate prefix — CLAUDE.md entry × exit ④).
         🎲 (DL 587, re-based 2026-11-19) HT's era carries its own exit fields (HT_KEYS): every stored HT price of the +2 / V2b / 90-min exit
         is re-priced on HT's live exit (TP +6 / SL −4 / 24 h since DL 608) — blocked AND kept, so the DL 527 window stays ONE exit era; HT's gate state is namespaced
         FRENZY_WILLY_HT@608 (GATE_KEY; @587 until the DL 608 TP +6). A 24 h hold keeps an HT row PENDING up to a day (1m top-up pages ≤ 1,500 bars per call).
EPISODES The engine records one refusal per (pair, sleeve, bar) — a setup that stays blocked for 2 h gives ~24 ML rows. Only one shadow per
         (pair, sleeve) is open at a time (live holds one position per pair): a refusal inside an earlier blocked shadow's life (its priced
         exit; still PENDING = open) is SHADOWED — listed, never counted.
COHORT   BLOCKED rows from every decisions export (export_glob: Downloads + exports_archive/), dedup (pair, sleeve, bar), refused at ≥ the
         DECISION_LOG 527 commit + 10 min. KEPT = the same sleeve's CLOSED full-size fills (orders exports, is_probe / *_PROBE out,
         operator-closed out) opened in the same window, re-priced by the SAME pricer on the SAME ruler (real entry price moved 0.10 %
         against the trade — the blocked side's slip; the latency is already in the real fill), booked % shown beside.
🔒 REVERT GATE (pre-committed in DL 527, decided ONCE per line, persisted in reports/.scout_blocked_filters_gate.json — never re-decided):
         per line, every priced (not shadowed) blocked trade the line refused (sole or shared), in refusal order; at the first prefix with
         N ≥ 15 on ≥ 8 UTC days — and only when no earlier refusal of that line is still PENDING and ≥ 5 kept fills of the sleeve in the same
         window are priced (none of them pending) — the blocked trades' average > 0 OR above the sleeve's kept average over the same window
         → REVERT CANDIDATE (operator switches the line off — never automatic); else KEEP. Before that: COLLECTING. The sole-blocked subset
         is shown beside (the line's own effect).
         🧱 (DL 594; since DL 678 only refusals under TODAY's cut count) WILLY_HT_NEAR_HIGH (FRENZY_WILLY_HT, operator-declared): an ABSOLUTE gate instead — first 15 priced refusals on ≥ 8
         days, avg net on HT's exit ≥ 0 → REVERT CANDIDATE (frenzy_willy_ht_min_dip_pct → 0), else KEEP; also frozen on its sole refusals
         (key FRENZY_WILLY_HT@608:WILLY_HT_NEAR_HIGH|sole since DL 608).
         💥 (DL 619) WILLY_HT_BURST_REJECTION (FRENZY_WILLY_HT, operator-declared, FAILS the locked bar): the same ABSOLUTE gate, TIGHTER —
         first 10 priced refusals on ≥ 5 days, avg net on HT's exit ≥ 0 → REVERT CANDIDATE (frenzy_willy_ht_burst_rejection_enabled → false),
         else KEEP; also frozen on its sole refusals. Its refusals count only from the DECISION_LOG 619 commit + 10 min (LINE_FLOOR_DL).
         🫧 (DL 804) WILLY_HT_PREMIUM_GAP (FRENZY_WILLY_HT, operator-declared override, in-sample evidence): its own two-step gate (PREM_GATE),
         priced refusals in refusal order — EARLY: Σ net on HT's exit ≥ +12 points at any read (within the first 8) → REVERT CANDIDATE; FINAL:
         at the 8th priced refusal (no earlier refusal of the sleeve pending) avg > 0 → REVERT CANDIDATE, else KEEP
         (frenzy_willy_ht_premium_gap_enabled → false). Decided once. It is judged LAST in the engine (after every other line and MARKET_CRASH),
         so every refusal is sole — no separate sole row. Counts from the DECISION_LOG 804 commit + 10 min.
         🌫 (DL 850) WILLY_HT_FLAT_QUIET (FRENZY_WILLY_HT, operator-declared override, found in a search): the FINAL step only — the first 5
         priced refusals (no earlier one pending) average > 0 → REVERT CANDIDATE (frenzy_willy_ht_flat_quiet_enabled → false), else KEEP. Judged
         after the premium gap, so every refusal is sole. Counts from the DECISION_LOG 850 commit + 10 min. Valid for the 20 / 40 cuts only: if
         they change, the count mixes both. Since DL 850 an earlier HT line's "sole" refusal may also sit in this zone (never read there):
         check that overlap by hand before acting on an 804 / 594 / 619 verdict.
PARITY   on B25 real CLOSED fills (deep review 2026-11-11): FRENZY LITE / RETRY / WILLY / HT exact (corr 1.000, bias ≤ 0.01 %/fill) ·
         momentum long 53 / 53 priced with the top-up, corr 0.97, bias −0.01 · SPIKE_FADE 29 / 30, same sign 90 %, corr 0.71, bias +0.07,
         median |Δ| 0.08 — without TLM (+0.31 booked, +3.44 priced: an intra-minute trail exit 1m bars cannot see) corr 0.78, bias −0.04,
         median |Δ| 0.06. 1m resolution misses intra-minute exits both ways (RAYSOL booked −1.49, priced −0.03); ticks exist for few fades.
Usage: venv/bin/python -I scripts/scout_blocked_filters.py [--no-fetch]
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_ROOT = os.path.dirname(_D)
_ROOT in sys.path or sys.path.insert(0, _ROOT)
import export_glob as _EG              # noqa: E402
import scout_gatekit as _GK            # noqa: E402

DL, FLOOR_DL = 529, 527
LAT_MS, SLIP = 8_000, 0.10
TAKER = 0.045
N_MIN, DAYS_MIN = 15, 8
K_MIN = 5                      # kept fills of the sleeve priced in the gate window before a verdict may freeze (review: never judge vs 0 kept)
MIN, DAY = 60_000, 86_400_000
DEC_GLOB = os.path.expanduser("~/Downloads/scalpars_decisions_*.csv")
ORD_GLOB = os.path.expanduser("~/Downloads/scalpars_orders_*.csv")
STORE = os.path.join(_ROOT, "reports", "SCOUT_BLOCKED_FILTERS.csv")
STATE = os.path.join(_ROOT, "reports", ".scout_blocked_filters_gate.json")
CONFIG = os.path.join(_ROOT, "trading_config.json")
FRENZY = ("FRENZY_LITE", "FRENZY_LITE_RETRY", "FRENZY_LONG", "FRENZY_WILLY", "FRENZY_WILLY_HT")
SHORTS = ("SPIKE_FADE",)
DEC_COLS = ("t", "e", "pair", "dir", "price", "gate", "strategy", "bl_sleeve", "bl_bar_at", "bl_lines", "bl_sole", "bl_is_paper", "bl_entry_fields")
ORD_COLS = ("opened_at", "closed_at", "pair", "direction", "entry_strategy", "status", "pnl_percentage", "close_reason", "cell_multiplier_source",
            "pattern_cell_source", "is_probe", "entry_price")


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _ms(v):
    if v is None or (isinstance(v, float) and v != v) or str(v) in ("", "nan", "None"):
        return None
    try:
        return int(pd.Timestamp(str(v).replace(" ", "T")[:23]).value // 10**6)
    except Exception:
        return None


def th():
    with open(CONFIG, encoding="utf-8") as fh:
        c = json.load(fh)
    t = dict(c.get("thresholds", c))
    for blk in (c, c.get("investment") or {}):                 # max_holding_time_minutes lives in the investment block
        for k in ("max_holding_time_minutes",):
            if k in blk and k not in t:
                t[k] = blk[k]
    return t


def exit_of(sleeve, t):
    """the sleeve's live exit (dict) from the config each run."""
    st = float(t.get("frenzy_stop_pct", 3.0) or 3.0)
    cap = int(t.get("frenzy_max_hold_minutes", 720) or 720)
    if sleeve in ("FRENZY_LITE", "FRENZY_LITE_RETRY"):
        return dict(tp=float(t.get("frenzy_lite_tp_pct") or t.get("frenzy_tp_pct") or 3.0), sl=st, cap=cap)
    if sleeve == "FRENZY_LONG":
        return dict(tp=float(t.get("frenzy_tp_pct", 1.5) or 1.5), sl=float(t.get("frenzy_long_stop_pct") or st), cap=cap)
    if sleeve in ("FRENZY_WILLY", "FRENZY_WILLY_HT"):
        x = dict(sl=float(t.get("frenzy_willy_stop_pct", 4.0) or 4.0), cap=int(t.get("frenzy_willy_max_hold_minutes", 90) or 90),
                 late=float(t.get("frenzy_willy_late_tp_minutes", 30) or 30), ltp=float(t.get("frenzy_willy_late_tp_pct", 0.25) or 0.25))
        return ht_exit(t, x) if sleeve == "FRENZY_WILLY_HT" else x
    if sleeve == "SPIKE_FADE":
        return dict(sl=float(t.get("spike_fade_sl_pct", -1.5) or -1.5), cap=int(t.get("max_holding_time_minutes", 1200) or 1200))
    if sleeve in ML_SLEEVES:
        try:
            import scout_ml_matched_refusals as MM
            return dict(cap=int(MM._rp().HORIZON_MS // MIN))           # the replica's own horizon
        except Exception:
            return dict(cap=2 * 1440)
    return dict(cap=1200)


HT_KEYS = ("frenzy_willy_ht_tp_pct", "frenzy_willy_ht_high_target_enabled", "frenzy_willy_ht_late_tp_enabled", "frenzy_willy_ht_max_hold_minutes")


def ht_exit(t, x):
    """🎲 (DECISION_LOG 587) FRENZY_WILLY_HT's OWN live exit from the engine's pure pieces (services.frenzy), on top of WILLY's dict x:
    cap = frenzy_willy_ht_max_hold (None → WILLY's cap) · late / ltp = frenzy_willy_late_tp(th, HT) (None when HT's late TP is off) ·
    flat = HT's spike-high target OFF → tp = the flat target the engine stores at entry (frenzy_willy_ht_tp, or WILLY's base TP when that is
    0 / blank) — a NET % of the position (entry taker + maker exit fees in), the same unit as the V2b target. Engine unreadable / any error →
    x + err (review: NEVER priced on WILLY's exit silently — price_frenzy returns NOT_EVALUABLE for the run, era_of never matches a stored
    price, run() prints a ⚠ line naming the error)."""
    try:
        from types import SimpleNamespace
        from services.frenzy import (frenzy_willy_ht_high_target_on, frenzy_willy_ht_max_hold, frenzy_willy_ht_tp, frenzy_willy_late_tp,
                                     frenzy_willy_levels)
        ns = SimpleNamespace(**{str(k): v for k, v in t.items()})
        hm = frenzy_willy_ht_max_hold(ns)
        late = frenzy_willy_late_tp(ns, "FRENZY_WILLY_HT")
        out = dict(sl=x["sl"], cap=int(hm) if hm is not None else x["cap"], late=(float(late[0]) if late else None),
                   ltp=(float(late[1]) if late else None), flat=not frenzy_willy_ht_high_target_on(ns))
        if out["flat"]:
            htp = frenzy_willy_ht_tp(ns)
            out["tp"] = float(htp if htp is not None else frenzy_willy_levels(ns)[0])
        return out
    except Exception as e:
        return dict(x, err=f"{type(e).__name__}: {str(e)[:80]}")


# ─────────────────────────── load ───────────────────────────
EXEC_PREFIX = "EXEC_"   # 🚦 (DECISION_LOG 660) execution refusals (EXEC_DISLOC / EXEC_LATE / EXEC_CATCHUP_MOVED) — never a filter's cohort


def is_exec_lines(lines) -> bool:
    """🚦 (660) True when a BLOCKED row's lines are an execution refusal (engine TradingEngine._exec_refusal)."""
    return any(str(x).startswith(EXEC_PREFIX) for x in str(lines or "").split("+"))


_FRAMES = {}      # (833) the BLOCKED rows of the last file set read in this process: several scouts of one opportunity_scout run read the same exports


def _blocked_frames(paths):
    """[BLOCKED rows of each export] — read once per process while no file changes (path, mtime, size). Callers must not modify the frames."""
    paths = list(paths)
    try:
        key = tuple((str(p), os.stat(p).st_mtime_ns, os.stat(p).st_size) for p in paths)
    except OSError:
        key = None
    if key is not None and key in _FRAMES:
        return _FRAMES[key]
    fr = []
    for p in paths:
        try:
            d = pd.read_csv(p, low_memory=False, usecols=lambda c: c in DEC_COLS)
        except Exception:
            key = None                                          # an unreadable file is tried again by the next caller
            continue
        if "e" not in d or "bl_sleeve" not in d:
            continue
        d = d[d.e.astype(str) == "BLOCKED"]
        if len(d):
            fr.append(d)
    if key is not None:
        _FRAMES.clear()
        _FRAMES[key] = fr
    return fr


def load_blocked(paths=None, since_ms=None, exec_rows=False):
    """→ one row per (pair, sleeve, bar): te (refusal + 8 s), E (price 0.10 % against the trade), lines, sole, snapshot dict.
    🚦 (660) exec_rows False (default — every filter reader, gate and study) drops the EXEC_ rows; True keeps ONLY them (key prefix "X|")."""
    fr = _blocked_frames(_EG.glob_exports(DEC_GLOB) if paths is None else paths)
    cols = ["pair", "sleeve", "direction", "t_ms", "te", "price", "E", "lines", "sole", "snap", "bar", "day", "key"]
    if not fr:
        return pd.DataFrame(columns=cols)
    d = pd.concat(fr, ignore_index=True)
    d["t_ms"] = [_ms(x) for x in d.t]
    d["bar"] = d.bl_bar_at.astype(str).str[:19]
    _lx = d.bl_lines.where(d.bl_lines.notna(), d.gate if "gate" in d else "").astype(str)
    _isx = _lx.map(is_exec_lines)
    d = d[_isx] if exec_rows else d[~_isx]                       # 🚦 (660) split BEFORE the dedup: an EXEC row never drops a filter row
    d = d[d.t_ms.notna()].sort_values("t_ms").drop_duplicates(["pair", "bl_sleeve", "bar"], keep="first")
    if since_ms is not None:
        d = d[d.t_ms >= since_ms]
    out = []
    for r in d.itertuples():
        px = _f(r.price)
        if not (px and px > 0):
            continue
        short = str(r.dir).upper() == "SHORT"
        try:
            snap = json.loads(r.bl_entry_fields) if isinstance(r.bl_entry_fields, str) else {}
        except Exception:
            snap = {}
        te = int(r.t_ms) + LAT_MS
        _lines = str(r.bl_lines if pd.notna(r.bl_lines) and str(r.bl_lines) else (r.gate if pd.notna(r.gate) else ""))
        _sl = ML_RISKCAP if (str(r.bl_sleeve) == "MOMENTUM_LONG" and "ML_RISK_CAP" in _lines) else str(r.bl_sleeve)   # 📈 (533) own label
        out.append(dict(pair=str(r.pair), sleeve=_sl, direction="SHORT" if short else "LONG", t_ms=int(r.t_ms), te=te, price=px,
                        E=px * (1 - SLIP / 100 if short else 1 + SLIP / 100), lines=str(r.bl_lines if pd.notna(r.bl_lines) and str(r.bl_lines) else (r.gate if pd.notna(r.gate) else "")),
                        sole=str(r.bl_sole).lower() in ("true", "1", "1.0"), snap=snap, bar=r.bar,
                        day=pd.Timestamp(te, unit="ms").strftime("%Y-%m-%d"), key=("X|" if exec_rows else "") + f"{r.pair}|{_sl}|{r.bar}"))
    return pd.DataFrame(out, columns=cols)


def sleeve_of(es, d):
    es = str(es)
    if es in ("MOMENTUM", "", "nan"):
        return "MOMENTUM_LONG" if str(d).upper() == "LONG" else "MOMENTUM_SHORT"
    return es


def load_kept(paths=None, since_ms=None):
    """CLOSED full-size bot fills (sleeve, opened ms, pct, day), dedup (opened_at[:19], pair), newest export wins; operator-closed out."""
    fr = []
    for i, p in enumerate(_EG.glob_exports(ORD_GLOB) if paths is None else paths):
        try:
            d = pd.read_csv(p, low_memory=False, usecols=lambda c: c in ORD_COLS or str(c).startswith("entry_"))
        except Exception:
            continue
        if {"opened_at", "pair", "entry_strategy", "status", "pnl_percentage"} <= set(d.columns):
            if since_ms is not None:                              # the floor right after the read (an export holds months of fills)
                d = d[pd.to_datetime(d.opened_at.astype(str).str.replace(" ", "T").str[:19], errors="coerce") >= pd.Timestamp(int(since_ms), unit="ms")]
            fr.append(d.copy().assign(_m=os.path.getmtime(p) if os.path.exists(p) else i))
    if not fr:
        return pd.DataFrame(columns=["sleeve", "o_ms", "pct", "day"])
    d = pd.concat(fr, ignore_index=True)
    d["_k"] = d.opened_at.astype(str).str.replace(" ", "T").str[:19]
    d = d.sort_values("_m").drop_duplicates(["_k", "pair"], keep="last")
    d = d[d.status.astype(str).str.upper() == "CLOSED"]
    prb = pd.Series(False, index=d.index)
    for c in ("cell_multiplier_source", "pattern_cell_source"):
        if c in d:
            prb |= d[c].astype(str).str.upper().str.contains("PROBE")
    if "is_probe" in d:
        prb |= d.is_probe.astype(str).str.lower().isin(("true", "1", "1.0"))
    d = d[~prb]
    d, _ox = _GK.split_operator_closed(d) if len(d) else (d, d)
    d["o_ms"] = [_ms(x) for x in d._k]
    d = d[d.o_ms.notna()]
    if since_ms is not None:
        d = d[d.o_ms >= since_ms]
    d["sleeve"] = [sleeve_of(e, x) for e, x in zip(d.entry_strategy, d.get("direction", pd.Series("LONG", index=d.index)))]
    d["pct"] = pd.to_numeric(d.pnl_percentage, errors="coerce")
    d["day"] = pd.to_datetime(d.o_ms, unit="ms").dt.strftime("%Y-%m-%d")
    return d[d.pct.notna()].reset_index(drop=True)


def kept_as_rows(K):
    """kept fills → pricer rows at their REAL entry moved 0.10 % against the trade (the blocked side's slip ruler — review M1: the paper
    fills carry ≈ 0 slip, so without it every blocked trade would start 0.10 % behind what it is compared with); the same pricer prices
    both sides of the gate."""
    cols = ["pair", "sleeve", "direction", "t_ms", "te", "price", "E", "lines", "sole", "snap", "bar", "day", "key", "booked"]
    out = []
    for r in K.to_dict("records"):
        E = _f(r.get("entry_price"))
        if not (E and E > 0):
            continue
        snap = {k: v for k, v in r.items() if str(k).startswith("entry_")}
        sp = snap.get("entry_frenzy_spike_at")
        if isinstance(sp, str) and sp:
            snap["entry_frenzy_spike_at"] = _ms(sp)
        short = str(r.get("direction", "LONG")).upper() == "SHORT"
        out.append(dict(pair=str(r["pair"]), sleeve=r["sleeve"], direction="SHORT" if short else "LONG", t_ms=int(r["o_ms"]), te=int(r["o_ms"]),
                        price=E, E=E * (1 - SLIP / 100 if short else 1 + SLIP / 100), lines="KEPT", sole=False, snap=snap, bar=pd.Timestamp(int(r["o_ms"]), unit="ms").strftime("%Y-%m-%dT%H:%M:%S"),
                        day=r["day"], key=f"K|{r['pair']}|{r['sleeve']}|{int(r['o_ms'])}", booked=r["pct"]))
    return pd.DataFrame(out, columns=cols)


# ─────────────────────────── pricing ───────────────────────────
def _late_over(now_ms, end_ms):
    """a path that is still missing ≥ 1 day after its horizon will not come — NOT_EVALUABLE; before that PENDING."""
    return "NOT_EVALUABLE" if now_ms > end_ms + DAY else "PENDING"


def _frenzy_exit_ms(P, x, T=None):
    """the event time the walk_v2 exit fired (the same stop / TP / late-TP conditions, no floor) — the shadow's life for EPISODES."""
    te = int(P["te"])
    t, hi, lo = P["t"], P["hi"], P["lo"]
    n = int(np.searchsorted(t, te + x["cap"] * MIN, side="right"))
    tp = float(T if T is not None else x["tp"])
    late, ztp = x.get("late"), x.get("ltp")
    use_late = T is not None and late is not None and ztp is not None and float(ztp) < tp
    for i in range(n):
        line = float(ztp) if (use_late and t[i] > te + late * MIN) else tp
        if lo[i] <= -x["sl"] or hi[i] >= line:
            return int(t[i])
    return te + x["cap"] * MIN


def _ht_target(T, t=None):
    """🎯 (537) the live frenzy_willy_ht_tp_pct applied to an HT target (services.frenzy.frenzy_willy_ht_target); t = the run's thresholds
    (None → read trading_config.json); unreadable → T. Used only while HT's spike-high target is ON (DL 587: off → ht_exit's flat tp)."""
    try:
        from types import SimpleNamespace
        from services.frenzy import frenzy_willy_ht_tp, frenzy_willy_ht_target
        th_ = SimpleNamespace(**{str(k): v for k, v in (th() if t is None else t).items()})
        v = frenzy_willy_ht_target(T, frenzy_willy_ht_tp(th_))
        return T if v is None else v
    except Exception:
        return T


def price_frenzy(r, t, now_ms, path_cache, tcache, bud):
    """FRENZY family on the validated net-path walker. → (pct, why, status, exit_ms)."""
    import scout_frenzy_willy_exit as FX
    import scout_willy_exit_v2 as SV
    import scout_frenzy_v2b_shadow as VB
    x = exit_of(r["sleeve"], t)
    end = int(r["te"]) + (x["cap"] + 1) * MIN
    if x.get("err"):                                         # HT's own exit unreadable → unpriced this run (never WILLY's exit)
        return None, f"ERR:HT_EXIT {x['err']}"[:90], "NOT_EVALUABLE", None
    P = FX.load_path(r["pair"], int(r["te"]), float(r["E"]), x["cap"], path_cache)
    if P is None or not len(P.get("t", [])):
        return None, "NO_PATH", _late_over(now_ms, end), None
    T = None
    if r["sleeve"] == "FRENZY_WILLY_HT" and x.get("flat"):   # 🎲 (DECISION_LOG 587) HT's flat take profit — no spike high needed
        T = float(x["tp"])
        w = SV.walk_v2(P, T, sl=x["sl"], cap=x["cap"], late=x.get("late"), ztp=x.get("ltp"))
    elif r["sleeve"] in ("FRENZY_WILLY", "FRENZY_WILLY_HT"):
        rr = dict(pair=r["pair"], opened_at=pd.Timestamp(r["te"], unit="ms").strftime("%Y-%m-%dT%H:%M:%S"),
                  entry_frenzy_spike_at=(pd.Timestamp(int(r["snap"]["entry_frenzy_spike_at"]), unit="ms").strftime("%Y-%m-%dT%H:%M:%S")
                                         if _f(r["snap"].get("entry_frenzy_spike_at")) else r["snap"].get("entry_frenzy_spike_at")),
                  entry_price=r["E"], quantity=1.0, entry_fee=r["E"] * TAKER / 100)
        H, _src = VB.resolve_h(rr, now_ms, bud, tcache)
        T = VB.v2b_target(rr, H)[0] if H else None
        if T is None:
            return None, "NO_TARGET", _late_over(now_ms, end), None
        if r["sleeve"] == "FRENZY_WILLY_HT":   # 🎯 (DECISION_LOG 537, review) HT's own take profit: max(HT TP, the V2b target) — read live
            T = _ht_target(T, t)
        w = SV.walk_v2(P, T, sl=x["sl"], cap=x["cap"], late=x["late"], ztp=x["ltp"])
    else:
        w = SV.walk_v2(P, x["tp"], sl=x["sl"], cap=x["cap"], late=None, ztp=None)
    if w["why"] == "UNRES":
        return None, "UNRES", _late_over(now_ms, end), None
    _SRC[r.get("key")] = "1m" if int(P.get("n_bar", 0) or 0) > 0 else "ticks"   # (538 review) a 1m price is re-priced once ticks cover it
    return float(w["pct"]), str(w["why"]), "PRICED", _frenzy_exit_ms(P, x, T)


def price_fade(r, t, now_ms, k1m=None):
    """SPIKE_FADE short on today's live fade exit, fed 1m bars (high → low → close per bar). → (pct, why, status, exit_ms).
    Per reading, the live order (services/trading_engine.py, the realtime non-flip SHORT block): stop first (engine epsilon +0.01), the
    flat HARD_TP cap if no ladder, then the floor from the peak BEFORE this reading — the ATR trail armed by short_runner_arm (normal arm
    on the since-entry peak, or the LATE arm on the post-X peak) and the HARD_TP ladder on the since-entry peak, the higher binding —
    then the peaks update. A crossed stop / floor books the LINE, or the bar open when the bar opened through it (a gap)."""
    import scout_willy_timecap as WT
    from services.trading_engine import (fade_base_shadow_seed, hard_tp_ladder_floor, next_fade_late_peak, short_runner_arm,
                                         short_trail_floor)
    x = exit_of("SPIKE_FADE", t)
    k = WT.load_1m(r["pair"]) if k1m is None else k1m
    te = int(r["te"])
    end = te + x["cap"] * MIN
    first = (te // MIN) * MIN                                          # the ENTRY minute too (review: a stop inside it was missed)
    b = k[(k.open_time >= first) & (k.open_time < end)] if len(k) else k
    if not len(b):
        return None, "NO_PATH", _late_over(now_ms, end), None
    E = float(r["E"])
    fees = 2 * TAKER
    T = SimpleTh(t)
    st = fade_base_shadow_seed(T, 0.0, _f(r["snap"].get("entry_atr_pct")) or 0.0, stop=x["sl"])
    pk, lpk = st["peak"], None
    net = lambda px: (E - float(px)) / E * 100 - fees
    has_o = "o" in b.columns
    pk_new = False                                                    # the floor's peak was set inside THIS bar
    for bar in b.itertuples():
        age = (int(bar.open_time) + MIN - te) / MIN                # the bar's readings are judged at its close age (conservative for X)
        op = net(bar.o) if (has_o and _f(bar.o) is not None and int(bar.open_time) > first) else None
        pk_new = False
        for j, px in enumerate((bar.h, bar.l, bar.c)):
            v = net(px)
            # a stop / a floor from an EARLIER bar books its line (the bar OPEN on a gap, first reading of a later bar only); a floor raised by a
            # peak inside this same bar books the reading itself — 1m bars cannot tell how far the in-bar peak / give-back went (deep review:
            # the line there over-credits, the open under-credits)
            hit = (lambda line: min(line, op)) if (j == 0 and op is not None) else (lambda line: line)
            if v <= st["stop"] + 0.01:
                return float(hit(st["stop"])), "STOP", "PRICED", int(bar.open_time) + MIN
            if st.get("flat_cap") and v >= st["flat_cap"]:
                return float(st["flat_cap"]), "HARD_TP", "PRICED", int(bar.open_time) + MIN
            armed, pkf, late = short_runner_arm(T, "SPIKE_FADE", age, pk, lpk)
            tf = short_trail_floor(T, pkf, st["atr"])[0] if (armed and st["atr"] > 0 and st.get("use_atr", True)) else None
            lf = hard_tp_ladder_floor(st["rungs"], pk)[0] if st.get("rungs") else None
            cand = [(f, w) for f, w in ((tf, "TRAIL_LATE" if late else "TRAIL"), (lf, "LADDER")) if f is not None]
            if cand:
                fl, why = max(cand, key=lambda q: q[0])
                if fl >= 0 and v <= fl:
                    return float(v if pk_new else hit(fl)), why, "PRICED", int(bar.open_time) + MIN
            if v > pk:
                pk, pk_new = v, True
            lpk = next_fade_late_peak(T, "SPIKE_FADE", age, lpk, v)
    if int(b.open_time.iloc[-1]) + MIN >= end:
        return float(net(b.c.iloc[-1])), "CAP", "PRICED", end
    return None, "UNRES", _late_over(now_ms, end), None


class SimpleTh:
    """the config dict as the attribute namespace the engine's pure functions read — a missing key raises AttributeError, so the
    engine's own getattr defaults apply (review: returning None silently switched the ATR trail / ladder off)."""
    def __init__(self, d):
        self.__dict__.update(d)

    def __getattr__(self, k):
        raise AttributeError(k)


def price_ml(rows, now_ms, fetch=True):
    """momentum long on the RP.BASE replica; with fetch, tops up the 1m / 5m / BTC paths first (scout_ml_matched_refusals.ensure_paths,
    budgeted, the folder the replica reads — review H1: nothing else fetches a blocked ML row). → {key: (pct, why, status, exit_ms)}."""
    import scout_ml_matched_refusals as MM
    fills = [dict(key=r["key"], pair=r["pair"], o_ms=int(r["te"]), E=float(r["E"]), atr=_f(r["snap"].get("entry_atr_pct")),
                  adx=_f(r["snap"].get("entry_adx_delta"))) for r in rows]   # 🔂 (DL 532) adx → the second chance applies (both sides of the gate)
    if not fills:
        return {}
    if fetch:
        try:
            MM.ensure_paths(fills, now_ms, MM.Budget(), MM._rp().HORIZON_MS)
        except Exception:
            pass
    out = MM.price_replica(fills, now_ms)
    hz = int(MM._rp().HORIZON_MS)
    te = {f["key"]: f["o_ms"] for f in fills}
    return {k: ((v["pct"], v["reason"], v["status"], v.get("exit_ms")) if (v.get("pct") is not None or v["status"] != "PRICED")
                else (None, v["reason"], _late_over(now_ms, te.get(k, 0) + hz), None)) for k, v in out.items()}   # no pct: times out


def era_of(sleeve, t):
    """the exit a stored price was made on — a different era = re-price (never mix two exits in one gate)."""
    if sleeve in ML_SLEEVES:
        try:
            import scout_ml_matched_refusals as MM
            import hashlib
            return ("ML:" + hashlib.sha1(json.dumps(MM._rp().BASE, sort_keys=True, default=str).encode()).hexdigest() + f"|{SLIP}|{LAT_MS}|{TAKER}"
                    + "|SC:" + json.dumps(MM._live_sc_params(), sort_keys=True))   # 🔂 (DL 532) a second-chance change re-prices every stored ML price
        except Exception:
            return "ML:?"
    x = exit_of(sleeve, t)
    if sleeve in FRENZY:                                                 # keys that shape the FRENZY / WILLY exit beyond exit_of (review)
        x = dict(x, **{k: t.get(k) for k in ("frenzy_lock_arm_pct", "frenzy_lite_c_enabled", "frenzy_willy_high_target_enabled",
                                              "frenzy_willy_high_k_pct", "frenzy_willy_high_tp_max_pct", "frenzy_willy_tp_pct")})
    if sleeve == "FRENZY_WILLY_HT":                                      # 🎲 (587) HT's own exit fields: any change re-prices every stored HT price
        x = dict(x, **{k: t.get(k) for k in HT_KEYS})
    x = dict(x, _ruler=(SLIP, LAT_MS, TAKER))                            # the slip / latency / fee ruler is part of the price
    if sleeve in SHORTS:
        x = dict(x, **{k: t.get(k) for k in ("hard_tp_enabled", "hard_tp_ladder_short", "hard_tp_pct", "runner_trail_short_arm_peak",
                                              "runner_trail_short_atr_mult", "runner_trail_short_giveback_frac", "runner_trail_short_use_atr",
                                              "runner_trail_short_be_ratchet_enabled", "runner_trail_short_be_lock_pct",
                                              "spike_fade_late_arm_after_min", "spike_fade_late_arm_peak")})
    return json.dumps(x, sort_keys=True, default=str)


def load_store(path=STORE):
    """{key: (pct, why, exit_ms, era)}; an unreadable store is moved aside (.bad-<ts>), never silently overwritten."""
    if not path or not os.path.exists(path):
        return {}
    try:
        s = pd.read_csv(path, dtype={"era": str})
        ex = s.exit_ms if "exit_ms" in s else pd.Series([None] * len(s))
        er = s.era if "era" in s else pd.Series([""] * len(s))
        return {k: (float(p), w, (int(e) if _f(e) is not None else None), (a if isinstance(a, str) else ""))
                for k, p, w, e, a in zip(s.key, s.pct, s.why, ex, er) if pd.notna(p)}
    except Exception:
        try:
            os.replace(path, f"{path}.bad-{int(time.time())}")
        except Exception:
            pass
        return {}


def save_store(store, path=STORE):
    tmp = f"{path}.{os.getpid()}.tmp"
    pd.DataFrame([dict(key=k, pct=v[0], why=v[1], exit_ms=v[2], era=v[3]) for k, v in sorted(store.items())],
                 columns=["key", "pct", "why", "exit_ms", "era"]).to_csv(tmp, index=False)
    os.replace(tmp, path)


_SRC = {}                       # key → the path source of this run's FRENZY price ("1m" / "ticks")
ERA_1M = "|1m"                  # stored-era suffix: a FRENZY price made on 1m bars (provisional — re-priced when ticks cover its window)


def _ticks_cover(pair, te, exit_ms):
    """True when the tick archive covers every UTC day from the entry to the stored exit (→ a 1m-priced row is re-priced on ticks)."""
    try:
        import scout_willy_timecap as WT
        a = pd.Timestamp(int(te), unit="ms").normalize()
        b = pd.Timestamp(int(exit_ms if exit_ms is not None else te), unit="ms").normalize()
        return all(WT._tick_file(pair, f"{d:%Y-%m-%d}") is not None for d in pd.date_range(a, b, freq="D"))
    except Exception:
        return False


TOPUP_MAX_CALLS, TOPUP_WEIGHT_STOP, TOPUP_BUDGET_S, TOPUP_EMPTY_MAX = 20, 800, 60.0, 3
SPAN_MAX = 1497                 # the shared WT.ensure_data 1m page asks span + 3 bars — Binance's klines limit is 1,500
TOPUP_STATE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", ".blocked_topup_attempts.json")
_FETCH_NOTES = []


def _topup_state(path=TOPUP_STATE):
    try:
        st = json.load(open(path)) if (path and os.path.exists(path)) else {}
        return st if isinstance(st, dict) else {}
    except Exception:
        return {}


def _topup_save(st, path=TOPUP_STATE):
    if not path:
        return
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(st, fh)
    os.replace(tmp, path)


def _topup_1m(fz, t, now_ms, state_path=TOPUP_STATE):
    """🧱 (DECISION_LOG 538, operator 11-12: blocked trades sat PENDING ~20 h) the shared WT.ensure_data fetches a 1m page only once the WHOLE
    hold window has closed (span = the longest cap of the batch — the fade's 1,200 min), so a blocked fill that would have hit its TP in
    minutes waited a day. Here: every unpriced FRENZY / fade row gets its missing CLOSED 1m bars from its entry minute up to NOW (or its cap)
    into the shared cache the walkers read (WT._append_1m → WT.MY_CACHE/1m) — public klines, ≤ TOPUP_MAX_CALLS calls and ≤ TOPUP_BUDGET_S
    seconds per run, stop at weight ≥ TOPUP_WEIGHT_STOP or on a rate limit (WT._fetch_1m arms the shared cooldown and raises NF.RateLimited).
    Review 538: a pair Binance answers 4xx for (delisted / not a futures symbol) is final; a window answered EMPTY TOPUP_EMPTY_MAX times is
    given up (reports/.blocked_topup_attempts.json) — neither ever starves the newer rows. → notes. A path still short of an exit stays
    PENDING (the walkers price only an exit seen in the data)."""
    import time as _time
    import urllib.error as _ue
    import scout_willy_timecap as WT
    import scout_b1h_negflank as NF
    if NF._cooldown_until() > now_ms:
        return ["1m top-up skipped: shared Binance cooldown active"]
    st = _topup_state(state_path)
    n, used, out, dirty = 0, 0, [], False
    deadline = _time.monotonic() + TOPUP_BUDGET_S
    for r in fz.sort_values("te").to_dict("records"):
        te = int(r["te"]); first = (te // MIN) * MIN                     # the entry minute (the walkers never read earlier bars)
        end = min(now_ms, te + (exit_of(r["sleeve"], t)["cap"] + 1) * MIN)
        need_last = ((end // MIN) * MIN) - MIN                          # the last CLOSED bar we want
        key = f"{r['pair']}|{te}"
        rec = st.get(key, {})
        if need_last < first or rec.get("final") or int(rec.get("empty", 0)) >= TOPUP_EMPTY_MAX:
            continue
        k = WT.load_1m(r["pair"])
        have = set(k.open_time.astype("int64")) if len(k) else set()
        miss = [x for x in range(first, need_last + 1, MIN) if x not in have]
        if not miss:
            continue
        if n >= TOPUP_MAX_CALLS:
            out.append(f"1m top-up cap {TOPUP_MAX_CALLS}/run reached — the rest next run"); break
        if used >= TOPUP_WEIGHT_STOP:
            out.append(f"1m top-up stopped: used weight {used} ≥ {TOPUP_WEIGHT_STOP}"); break
        if _time.monotonic() > deadline:
            out.append(f"1m top-up time budget {TOPUP_BUDGET_S:.0f} s used — the rest next run"); break
        try:
            new, used = WT._fetch_1m(r["pair"], miss[0], min(1500, (need_last - miss[0]) // MIN + 1), now_ms)
            n += 1
        except NF.RateLimited as e:
            out.append(f"1m top-up stopped: {str(e)[:80]}"); break
        except _ue.HTTPError as e:
            n += 1
            if e.code == 403:                                    # (538 review) Binance's temporary WAF block — stop, never "final"
                out.append("1m top-up stopped: HTTP 403 (temporary block)"); break
            if 400 <= e.code < 500:
                st[key] = dict(rec, final=f"HTTP {e.code}"); dirty = True
            out.append(f"1m top-up {r['pair']}: HTTP {e.code}")
            continue
        except TimeoutError as e:
            out.append(f"1m top-up stopped: {str(e)[:60]}"); break
        except Exception as e:
            out.append(f"1m top-up {r['pair']}: {str(e)[:60]}")
            continue
        if new is None or not len(new) or not set(new.open_time.astype("int64")) & set(miss):
            st[key] = dict(rec, empty=int(rec.get("empty", 0)) + 1); dirty = True
            continue
        WT._append_1m(r["pair"], new)
    if dirty:
        try:
            _topup_save(st, state_path)
        except Exception:
            out.append("1m top-up attempt state not saved")
    if n:
        out.append(f"1m top-up: {n} public kline call(s)")
    return out


def price_all(B, now_ms, fetch=True, store_path=STORE):
    """→ B + pct / why / status / exit_ms. Final prices are cached with their exit era; pending ones (and another era's) re-priced."""
    t = th()
    store = load_store(store_path) if store_path else {}
    B = B.copy()
    eras = {sl: era_of(sl, t) for sl in set(B.sleeve)} if len(B) else {}
    _SRC.clear()

    def _fresh(k, sl, pair, te):
        if k not in store:
            return False
        era = store[k][3]
        if era == eras.get(sl):
            return True
        if era == eras.get(sl, "") + ERA_1M:                  # (538 review) a 1m price stays until the tick archive covers its window
            return not _ticks_cover(pair, te, store[k][2])
        return False
    fresh = [_fresh(k, sl, pr, te) for k, sl, pr, te in zip(B.key, B.sleeve, B.pair, B.te)]
    res = {}
    todo = B[[not f for f in fresh]]
    fz = todo[todo.sleeve.isin(FRENZY + SHORTS)]
    if fetch and len(fz):
        try:
            import scout_willy_timecap as WT
            span = max(exit_of(sl, t)["cap"] for sl in set(fz.sleeve))       # HT's 24 h cap (DL 587) / the fade's 1,200 min
            span = min(span, SPAN_MAX)       # one 1m page is ≤ 1,500 bars (WT fetches span + 3); _topup_1m pages the rest, one call per row per run
            _FETCH_NOTES.extend(WT.ensure_data(pd.DataFrame(dict(ts=pd.to_datetime(fz.te, unit="ms"), pair=fz.pair.values, te=fz.te.values, src=None)),
                                               span, now_ms, fetch=True, max_req=40) or [])
        except Exception as _ed:
            _FETCH_NOTES.append(f"shared path fetch failed: {str(_ed)[:80]}")   # review 538: never silent
        try:
            _FETCH_NOTES.extend(_topup_1m(fz, t, now_ms))
        except Exception as _te:
            _FETCH_NOTES.append(f"1m top-up failed: {str(_te)[:80]}")
    path_cache, tcache = {}, {}
    try:
        import scout_frenzy_v2b_shadow as VB
        bud = VB._Bud(fetch)
    except Exception:
        bud = None
    for r in todo.to_dict("records"):
        try:
            if r["sleeve"] in FRENZY:
                res[r["key"]] = price_frenzy(r, t, now_ms, path_cache, tcache, bud)
            elif r["sleeve"] in SHORTS:
                res[r["key"]] = price_fade(r, t, now_ms)
        except Exception as e:
            res[r["key"]] = (None, f"ERR:{str(e)[:60]}", _late_over(now_ms, int(r["te"]) + (exit_of(r["sleeve"], t)["cap"] + 1) * MIN), None)
    ml = todo[todo.sleeve.isin(ML_SLEEVES)]
    try:
        res.update(price_ml(ml.to_dict("records"), now_ms, fetch=fetch))
    except Exception as e:
        for k, te in zip(ml.key, ml.te):
            res[k] = (None, f"ERR:{str(e)[:60]}", _late_over(now_ms, int(te) + 2 * DAY), None)
    pct, why, stt, exm = [], [], [], []
    for k, sl, ok in zip(B.key, B.sleeve, fresh):
        if ok:
            p, w, e, _a = store[k]; s = "PRICED"
        else:
            p, w, s, e = res.get(k, (None, "UNKNOWN_SLEEVE", "NOT_EVALUABLE", None))
            if s == "PRICED" and p is not None:
                store[k] = (p, w, e, eras.get(sl, "") + (ERA_1M if _SRC.get(k) == "1m" else ""))
        pct.append(p); why.append(w); stt.append(s); exm.append(e)
    B["pct"], B["why"], B["status"], B["exit_ms"] = pct, why, stt, exm
    if store_path:
        save_store(store, store_path)
    return B


def shadow_episodes(B, t=None):
    """one blocked shadow per (pair, sleeve) at a time: a refusal while an earlier counted shadow on that pair / sleeve is still open (its
    priced exit; PENDING = open until priced; NOT_EVALUABLE = its cap) → status SHADOWED (listed, never counted)."""
    if not len(B):
        return B
    t = th() if t is None else t
    B = B.sort_values("te").copy()
    stt = B.status.tolist()
    busy = {}
    for i, (p, sl, te, s, e) in enumerate(zip(B.pair, B.sleeve, B.te, B.status, B.exit_ms)):
        k = (p, sl)
        if te < busy.get(k, -1):
            stt[i] = "SHADOWED"
            continue
        cap_end = int(te) + exit_of(sl, t)["cap"] * MIN
        busy[k] = (int(e) if (s == "PRICED" and _f(e) is not None) else (float("inf") if s == "PENDING" else cap_end))
    B["status"] = stt
    return B


# ─────────────────────────── gate ───────────────────────────
def _has_line(lines, line):
    return lines.astype(str).str.split("+").map(lambda ls: line in ls)


# 🧱 (DECISION_LOG 554) a DECLARED-OVERRIDE line with a TIGHTER pre-committed gate: decided at its first TIGHT_N priced refusals (no day / kept
# minimum) — REVERT if their average > 0 OR ≥ TIGHT_WINS of them won; else KEEP. Frozen once like every line.
TIGHT = {"LITE_BTC_RSI_HOT": (5, 3), "ML_WEAK_RESCUE": (8, None), "LITE_WEAK_HOLD": (8, None), "ML_WEAK_MARKET": (8, None), "ML_FADING_QUIET": (8, None)}   # (555) first 8 priced: avg > 0 → revert (no winner-count leg)


# 🧱 (DECISION_LOG 594) an operator-declared line with an ABSOLUTE pre-committed gate: at the first prefix of N priced refusals on ≥ D UTC days
# (no earlier refusal of the sleeve still pending) — the blocked trades' average net on the sleeve's own exit ≥ 0 → REVERT; else KEEP. No kept
# comparison. Frozen once. SOLE_GATED lines also freeze a second verdict on their SOLE refusals (the line's own effect) under "<key>|sole".
ABS_GATE = {"WILLY_HT_NEAR_HIGH": (15, 8), "WILLY_HT_BURST_REJECTION": (10, 5)}   # 💥 (619) tighter than NEAR_HIGH (it fails the locked bar)
SOLE_GATED = ("WILLY_HT_NEAR_HIGH", "WILLY_HT_BURST_REJECTION")
# 💥 (DECISION_LOG 619) a line armed after the pricer's DL 527 floor counts its refusals only from ITS commit + 10 min (none can exist before;
# the floor also keeps a hand-replayed / mislabelled row out). Not in git yet → that line is NOT EVALUABLE (never counted).
LINE_FLOOR_DL = {"WILLY_HT_BURST_REJECTION": 619, "WILLY_HT_PREMIUM_GAP": 804, "WILLY_HT_FLAT_QUIET": 850}
# 🫧 (DECISION_LOG 804) WILLY_HT_PREMIUM_GAP's pre-committed two-step gate (frozen; alert only — the operator decides): (N at the FINAL read,
# EARLY Σ points). EARLY: the priced refusals' cumulative net (refusal order, the first N) reaches ≥ +EARLY points at any read → REVERT;
# FINAL: at the N-th priced refusal (no earlier refusal pending) avg > 0 → REVERT, else KEEP. Decided once (persisted like every line).
PREM_GATE = {"WILLY_HT_PREMIUM_GAP": (8, 12.0), "WILLY_HT_FLAT_QUIET": (5, None)}   # 🌫 (850) None = no EARLY step: the first 5, once
REVERT_TXT = "REVERT CANDIDATE (operator switches the line off — never automatic)"


def gate_read(B, K, line, sole=False):
    """the line's blocked trades (priced, not shadowed, refusal order) vs the sleeve's kept fills → (state, detail, prefix).
    sole=True → only the refusals this line made ALONE (the sole-line case; the pending check still reads every refusal of the sleeve)."""
    a = B[_has_line(B.lines, line)].sort_values("te") if len(B) else B
    if sole and len(a):
        a = a[a.sole.astype(bool)]
    g = a[a.status == "PRICED"]
    if line in PREM_GATE:   # 🫧 (804)
        pn, pe = PREM_GATE[line]
        # (804 deep review) refusal order with no gap: stop at the line's first still-PENDING refusal — an EARLY Σ never skips an unpriced
        # earlier refusal (it could be a −4 that changes the sum), and the "first 8" are the first 8 refusals, not the first 8 priced
        _o = a[a.status.isin(["PRICED", "PENDING"])]
        _pi = [i for i, s in enumerate(_o.status) if s == "PENDING"]
        h = (_o.iloc[:_pi[0]] if _pi else _o).iloc[:pn]
        cs = h.pct.cumsum() if len(h) else h.pct
        hit = [] if pe is None else [i for i, v in enumerate(cs) if v >= pe]
        if hit:
            pre = h.iloc[:hit[0] + 1]
            det = (f"EARLY: Σ {pre.pct.sum():+.2f} points ≥ +{pe:g} after {len(pre)} priced refusal(s) on {pre.day.nunique()} d · WR "
                   f"{(pre.pct > 0).mean():.0%} · avg {pre.pct.mean():+.3f} % (alert only — the operator decides)")
            return REVERT_TXT, det, pre
        if len(h) < pn:
            return "COLLECTING", (f"{len(h)}/{pn} priced · Σ {h.pct.sum() if len(h) else 0.0:+.2f} points ({'' if pe is None else f'EARLY revert at ≥ +{pe:g}; '}FINAL at "
                                  f"{pn}: avg > 0 → revert; declared override)"), g
        pend = B[(B.status == "PENDING") & (B.te <= int(h.te.max()))]
        if len(pend):
            return "COLLECTING", f"{pn} priced, but {len(pend)} earlier refusal(s) still pending", g
        ba = float(h.pct.mean())
        det = (f"FINAL: blocked {pn} on {h.day.nunique()} d · WR {(h.pct > 0).mean():.0%} · avg {ba:+.3f} % · Σ {h.pct.sum():+.2f} "
               f"(avg > 0 → revert; alert only — the operator decides)")
        return (REVERT_TXT if ba > 0 else "KEEP"), det, h
    if line in ABS_GATE:
        an, ad = ABS_GATE[line]
        seen, cut = set(), None
        for i, dd in enumerate(g.day):
            seen.add(dd)
            if i + 1 >= an and len(seen) >= ad:
                cut = i + 1
                break
        if cut is None:
            return "COLLECTING", f"{len(g)}/{an} priced on {g.day.nunique() if len(g) else 0}/{ad} days (absolute gate, declared override)", g
        pre = g.iloc[:cut]
        pend = B[(B.status == "PENDING") & (B.te <= int(pre.te.max()))]
        if len(pend):
            return "COLLECTING", f"{cut} priced, but {len(pend)} earlier refusal(s) still pending", g
        ba = float(pre.pct.mean())
        det = f"blocked {cut} on {pre.day.nunique()} d · WR {(pre.pct > 0).mean():.0%} · avg {ba:+.3f} % (absolute gate: avg ≥ 0 → revert)"
        return (REVERT_TXT if ba >= 0 else "KEEP"), det, pre
    if line in TIGHT:
        tn, tw = TIGHT[line]
        if len(g) < tn:
            return "COLLECTING", f"{len(g)}/{tn} priced (tight gate, declared override)", g
        pre = g.iloc[:tn]
        pend = a[(a.status == "PENDING") & (a.te <= int(pre.te.max()))]
        if len(pend):
            return "COLLECTING", f"{tn} priced, but {len(pend)} earlier refusal(s) still pending", g
        ba, wins = float(pre.pct.mean()), int((pre.pct > 0).sum())
        det = f"blocked {tn} (tight gate) · {wins} winners · avg {ba:+.3f} %"
        if ba > 0 or (tw is not None and wins >= tw):
            return "REVERT CANDIDATE (operator switches the line off — never automatic)", det, pre
        return "KEEP", det, pre
    seen, n, cut = set(), 0, None
    for i, dd in enumerate(g.day):
        n += 1; seen.add(dd)
        if n >= N_MIN and len(seen) >= DAYS_MIN:
            cut = i + 1
            break
    if cut is None:
        return "COLLECTING", f"{len(g)}/{N_MIN} priced on {g.day.nunique() if len(g) else 0}/{DAYS_MIN} days", g
    pre = g.iloc[:cut]
    end = int(pre.te.max())
    pend = B[(B.status == "PENDING") & (B.te <= end)]  # ANY pending refusal of the sleeve (review: a pending row of another line can
    if len(pend):                                    # shadow this line's refusals on its pair) → the first 15 REFUSALS are not decidable yet
        return "COLLECTING", f"{N_MIN} priced, but {len(pend)} earlier refusal(s) still pending", g
    sleeves = {KEPT_AS.get(x, x) for x in set(pre.sleeve)}   # 📈 (533) the risk-cap label compares against the momentum longs kept
    kw = K[K.sleeve.isin(sleeves) & (K.te <= end)] if len(K) and "status" in K else K.iloc[0:0]
    k = kw[kw.status == "PRICED"] if len(kw) else kw
    if len(kw[kw.status == "PENDING"]) if len(kw) else 0:
        return "COLLECTING", f"{N_MIN} priced; {int((kw.status == 'PENDING').sum())} kept fill(s) in the window still pending", g
    if len(k) < K_MIN:
        return "COLLECTING", f"{N_MIN} priced; kept fills priced in the window {len(k)}/{K_MIN}", g
    ba, ka = float(pre.pct.mean()), float(k.pct.mean())
    det = (f"blocked {len(pre)} on {pre.day.nunique()} d · WR {(pre.pct > 0).mean():.0%} · avg {ba:+.3f} % vs kept {len(k)} · "
           f"{(k.pct > 0).mean():.0%} · {ka:+.3f} %")
    if ba > 0 or ba > ka:
        return "REVERT CANDIDATE (operator switches the line off — never automatic)", det, pre
    return "KEEP", det, pre


# 📈 (DECISION_LOG 533) the ML risk cap's skips get their OWN label (load_blocked): priced exactly as a momentum long, judged against the kept
# momentum longs, but never in the MOMENTUM_LONG shadow / pending set (a risk-cap skip must not shadow or hold the ML_MKT_HOT / ML_BULL90 gates)
ML_RISKCAP = "MOMENTUM_LONG_RISKCAP"
ML_SLEEVES = ("MOMENTUM_LONG", ML_RISKCAP)
KEPT_AS = {ML_RISKCAP: "MOMENTUM_LONG"}
LINES = {"FRENZY_WILLY": ("WILLY_GAP", "WILLY_FAILED_SPIKE"), "FRENZY_WILLY_HT": ("WILLY_FAILED_SPIKE", "WILLY_HT_NEAR_HIGH", "WILLY_HT_BURST_REJECTION", "WILLY_HT_PREMIUM_GAP", "WILLY_HT_FLAT_QUIET"), "FRENZY_LITE_RETRY": ("RETRY_BTC1H",),   # 🧱 (594) near high · 💥 (619) burst rejection · 🫧 (804) premium gap · 🌫 (850) flat BTC + quiet coin
         "FRENZY_LITE": ("LITE_BTC_EMA20_DOWN", "LITE_BTC_RSI_HOT", "LITE_WEAK_HOLD"), "FRENZY_LONG": ("LONG_WEAK_FRENZY",), "SPIKE_FADE": ("FADE_LATE_WEAK",),
         "MOMENTUM_LONG": ("ML_MKT_HOT", "ML_BULL90", "ML_WEAK_RESCUE", "ML_WEAK_MARKET", "ML_FADING_QUIET"),
         ML_RISKCAP: ("ML_RISK_CAP",)}   # 📈 (533) a RISK limiter, not an edge filter: its "REVERT CANDIDATE" reads as what the cap COST
# (skipped trades still profitable) — weigh it against the drawdown it avoided; never an automatic revert


# 🎲 (DECISION_LOG 587 → 608) gate-state namespace per exit era: HT's verdict is read on its live exit only (TP +6 / SL −4 / 24 h since DL 608) — a record frozen under the
# plain key (the +2 / V2b era) is never read as it (none had frozen at the re-base, 2026-11-19). Every HT price, blocked AND kept, is re-priced
# on today's exit (era_of carries HT_KEYS), so the whole DL 527 window is ONE exit era — the window keeps the DL 527 floor.
# 🎯 (DECISION_LOG 608) HT TP +5 → +6: the +5-era HT gate records (none frozen at the re-base, 2026-11-21) are never read as the +6 verdict
GATE_KEY = {"FRENZY_WILLY_HT": "FRENZY_WILLY_HT@608"}


def _load_state(path):
    """→ (state dict, usable path or None, warning or None). Valid JSON of the wrong shape counts as unreadable (never crashes the run)."""
    if not (path and os.path.exists(path)):
        return {}, path, None
    try:
        st = json.load(open(path))
        if not isinstance(st, dict) or not all(isinstance(v, dict) and {"state", "detail", "at"} <= set(v) for v in st.values()):
            raise ValueError("shape")
        return st, path, None
    except Exception:
        return {}, None, "⚠ gate state unreadable — nothing frozen this run (operator restore needed)."


def near_high_today(B, cut):
    """🧱 (DECISION_LOG 678) WILLY_HT_NEAR_HIGH refusals judged on TODAY's cut: a recorded refusal whose dip below the spike high is ≥ `cut` would trade now → the
    line is taken off that row (a row it refused alone leaves; with other lines it stays theirs). Unreadable dip / cut → the recorded refusal stands. Pure."""
    c = _f(cut)
    if not len(B) or c is None or c <= 0:
        return B
    ln, out = "WILLY_HT_NEAR_HIGH", []
    for r in B.to_dict("records"):
        ls = [x for x in str(r["lines"]).split("+") if x]
        if r["sleeve"] == "FRENZY_WILLY_HT" and ln in ls:
            h, p = _f((r["snap"] or {}).get("entry_frenzy_willy_spike_high")), _f(r["price"])
            if h and h > 0 and p and (h - p) / h * 100 >= c:
                ls = [x for x in ls if x != ln]
                if not ls:
                    continue
                r["lines"], r["sole"] = "+".join(ls), len(ls) == 1
        out.append(r)
    return pd.DataFrame(out, columns=B.columns)


def _nh_tag(line):
    """🧱 (678) the NEAR_HIGH gate key carries the cut it judged (1.4 = the plain key, as before) — a verdict at one cut is never read at another."""
    c = _f(th().get("frenzy_willy_ht_min_dip_pct"))
    return f"|cut{c:g}" if line == "WILLY_HT_NEAR_HIGH" and c is not None and abs(c - 1.4) > 1e-9 else ""


def run(now_ms=None, dec_paths=None, ord_paths=None, state_path=STATE, store_path=STORE, since_ms=None, fetch=True, line_floors=None,
        exec_since_ms=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 🧱💲 BLOCKED TRADES — the armed filters' refusals priced on today's exit + per-line revert gates (DECISION_LOG {DL}; filters DL {FLOOR_DL})", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(FLOOR_DL, lag_min=10, label="armed filters (blocked-trade pricer)")
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {FLOOR_DL} commit is not in git; nothing is counted.", ""]
    B0 = near_high_today(load_blocked(dec_paths, since_ms), th().get("frenzy_willy_ht_min_dip_pct"))   # 🧱 (678)
    if len(B0):   # 🌋 (693 review) MARKET_CRASH refusals are a market-state guard judged per crash WINDOW (scripts/scout_market_crash_693.py prices them with
        B0 = B0[~_has_line(B0.lines, "MARKET_CRASH")]   # this pricer) — kept out of here so they never count per trade, hold or shadow the WILLY / HT filter gates
    K0 = load_kept(ord_paths, since_ms)
    K0 = K0[K0.sleeve.isin(list(LINES))] if len(K0) else K0
    KR = kept_as_rows(K0) if len(K0) else kept_as_rows(pd.DataFrame())
    ALL = pd.concat([B0.assign(booked=np.nan), KR], ignore_index=True) if (len(B0) or len(KR)) else B0.assign(booked=[])
    _FETCH_NOTES.clear()
    ALL = price_all(ALL, now_ms, fetch=fetch, store_path=store_path) if len(ALL) else ALL.assign(pct=[], why=[], status=[], exit_ms=[])
    isk = ALL.key.astype(str).str.startswith("K|")
    _hx = exit_of("FRENZY_WILLY_HT", th())
    if _hx.get("err"):
        L += [f"⚠ FRENZY_WILLY_HT's own exit (DECISION_LOG 587) could not be built from services.frenzy ({_hx['err']}) — every unpriced HT "
              "row is NOT_EVALUABLE this run (never priced on WILLY's exit); fix the import / config and re-run.", ""]
    B = shadow_episodes(ALL[~isk].reset_index(drop=True))
    K = ALL[isk].reset_index(drop=True)
    st, state_path, warn = _load_state(state_path)
    if warn:
        L.append(warn)
    n_sh = int((B.status == "SHADOWED").sum()) if len(B) else 0
    L += [f"Cohort: BLOCKED rows refused ≥ {pd.Timestamp(since_ms, unit='ms'):%Y-%m-%d %H:%M} UTC · priced {int((B.status == 'PRICED').sum())} · "
          f"pending {int((B.status == 'PENDING').sum())} · not evaluable {int((B.status == 'NOT_EVALUABLE').sum())} · shadowed (inside an earlier "
          f"blocked shadow of the same pair) {n_sh} · kept fills {len(K)} (both sides 0.10 % slip against the trade, taker; blocked entry +8 s; "
          f"each sleeve's live exit)." + (f" Data: {' · '.join(_FETCH_NOTES)}." if _FETCH_NOTES else ""), "",
          "| Sleeve · line | Blocked N | days | WR | avg % | Σ % | sole: N · avg | kept (same pricer): N · avg · booked avg | 🔒 revert gate |",
          "|---|---|---|---|---|---|---|---|---|"]
    changed = False
    if line_floors is None:   # 💥 (619) per-line floors (line → ms or None = not evaluable)
        line_floors = {ln: _GK.dl_deploy_ms(dl, lag_min=10, label=f"{ln} (blocked-trade pricer, DL {dl})") for ln, dl in LINE_FLOOR_DL.items()}
    for sl, lines in LINES.items():
        Bs = B[B.sleeve == sl] if len(B) else B
        Ks = K[K.sleeve == KEPT_AS.get(sl, sl)] if len(K) else K
        Kk = Ks[Ks.status == "PRICED"] if len(Ks) else Ks
        kept = f"{len(Kk)} · {Kk.pct.mean():+.3f} · {pd.to_numeric(Kk.booked, errors='coerce').mean():+.3f}" if len(Kk) else "0"
        for ln, _sole in [(x, v) for x in lines for v in ((False, True) if x in SOLE_GATED else (False,))]:
            _lab = f"{ln} (sole)" if _sole else ln
            Bs_ln = Bs
            if ln in LINE_FLOOR_DL:   # 💥 (619) this line's refusals count from its own commit + 10 min
                _lf = line_floors.get(ln)
                if _lf is None:
                    L.append(f"| {sl} · {_lab} | – | – | – | – | – | – | {kept} | NOT EVALUABLE — the DECISION_LOG {LINE_FLOOR_DL[ln]} commit is not in git |")
                    continue
                Bs_ln = Bs[~_has_line(Bs.lines, ln) | (Bs.te >= int(_lf))] if len(Bs) else Bs
            P = Bs_ln[_has_line(Bs_ln.lines, ln) & (Bs_ln.status == "PRICED")] if len(Bs_ln) else Bs_ln
            if _sole and len(P):
                P = P[P.sole.astype(bool)]
            S = P[P.sole.astype(bool)] if len(P) else P
            key = f"{GATE_KEY.get(sl, sl)}:{ln}" + ("|sole" if _sole else "") + _nh_tag(ln)   # 🧱 (678) a NEAR_HIGH verdict names its cut
            rec = st.get(key)
            if not rec:
                state, det, _ = gate_read(Bs_ln, Ks, ln, sole=_sole) if len(Bs_ln) else ("COLLECTING", "0 priced", None)
                if state != "COLLECTING" and state_path:
                    st[key] = rec = dict(state=state, detail=det, at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
                    changed = True
                gtxt = f"COLLECTING ({det})" if state == "COLLECTING" else f"**{state}**"
            else:
                gtxt = f"**{rec['state']}** (frozen {rec['at']}: {rec['detail']})"
            sole = f"{len(S)} · {S.pct.mean():+.3f}" if len(S) else "0"
            if len(P):
                L.append(f"| {sl} · {_lab} | {len(P)} | {P.day.nunique()} | {(P.pct > 0).mean():.0%} | {P.pct.mean():+.3f} | {P.pct.sum():+.2f} | {sole} | {kept} | {gtxt} |")
            else:
                L.append(f"| {sl} · {_lab} | 0 | – | – | – | – | 0 | {kept} | {gtxt} |")
    if changed and state_path:
        tmp = f"{state_path}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(st, fh, indent=1)
        os.replace(tmp, state_path)
    pend = B[B.status.isin(("PENDING", "NOT_EVALUABLE"))] if len(B) else B
    if len(pend):
        L += ["", "Not priced: " + " · ".join(f"{r.sleeve} {r.pair} {pd.Timestamp(r.te, unit='ms'):%m-%d %H:%M} ({r.status}: {r.why})"
                                              for r in pend.head(12).itertuples()) + (" …" if len(pend) > 12 else "")]
    L += ["", f"🔒 Gate (DL {FLOOR_DL}, frozen once per line): at {N_MIN} priced blocked trades on {DAYS_MIN} UTC days (no earlier refusal pending, "
          f"≥ {K_MIN} kept fills priced in the window) — blocked avg > 0 OR above the sleeve's kept avg over the same window (the kept fills "
          "priced by the SAME pricer on the SAME slip ruler) → REVERT CANDIDATE (the operator switches that line's watch_block_* toggle off); "
          "else KEEP. Never automatic. 🧱 (DL 594) FRENZY_WILLY_HT · WILLY_HT_NEAR_HIGH runs its own ABSOLUTE gate: at the first 15 priced "
          "blocked HT trades on ≥ 8 UTC days (no earlier refusal pending), their average net on HT's exit ≥ 0 → REVERT CANDIDATE (set "
          "frenzy_willy_ht_min_dip_pct to 0); else KEEP — frozen once, and once more on its sole refusals (\"(sole)\" row). 💥 (DL 619) "
          "FRENZY_WILLY_HT · WILLY_HT_BURST_REJECTION (declared override, fails the locked bar) runs a TIGHTER absolute gate: first 10 priced "
          "blocked HT trades on ≥ 5 UTC days (refused ≥ the DL 619 commit + 10 min), average ≥ 0 → REVERT CANDIDATE (set "
          "frenzy_willy_ht_burst_rejection_enabled false); else KEEP — frozen once, and once more on its sole refusals. 🫧 (DL 804) "
          "FRENZY_WILLY_HT · WILLY_HT_PREMIUM_GAP (declared override, in-sample evidence; refusals ≥ the DL 804 commit + 10 min): EARLY — the "
          "priced blocked HT trades' Σ net on HT's exit reaches ≥ +12 points at any read (first 8) → REVERT CANDIDATE; FINAL — at the 8th priced "
          "refusal (no earlier refusal pending) average > 0 → REVERT CANDIDATE (set frenzy_willy_ht_premium_gap_enabled false), else KEEP — "
          "frozen once. 🌫 (DL 850) FRENZY_WILLY_HT · WILLY_HT_FLAT_QUIET (declared override, found in a search; refusals ≥ the DL 850 commit + "
          "10 min): the first 5 priced refusals average > 0 → REVERT CANDIDATE (set frenzy_willy_ht_flat_quiet_enabled false), else KEEP — "
          "frozen once. Alert only: the operator decides.", ""]
    try:
        L += exec_section(dec_paths, K, now_ms, fetch=fetch, store_path=store_path, since_ms=exec_since_ms)
    except Exception as e:   # the filter gates above never depend on this section
        L += ["", f"⚠ execution-refusals section failed this run ({type(e).__name__}: {str(e)[:100]})", ""]
    return L


# ─────────────────────────── 🚦 execution refusals (DECISION_LOG 660) ───────────────────────────
EXEC_DL = 660


def exec_tight_band_lines(X):
    """🚦🔒 (DECISION_LOG 667) the 1.0 → 0.95 cap's REVERT read (alert only): FRENZY-family DISLOC / CATCHUP_MOVED refusals whose move against the trade is in
    (0.95, 1.0] at the ORDER stage — every filter already passed, so exactly what the tighter cap refuses on top of the old one — priced as if opened.
    First 5 by time (a still-PENDING earlier one holds the read): avg > 0 → REVERT alert (back to 1.0), else KEEP. SCAN-stage rows (judged before the
    bearish-day block, the armed filters, the depth and funding guards) are counted, never decided. Blind spots: a row shadowed by an earlier refusal
    of the same pair is hidden; FRENZY_WIDE is not in FRENZY (sleeve off); ≈ 1 such setup in 2 years of backtest → read by hand at each batch review."""
    L = ["", f"**🔒 Price cap 1.0 → 0.95 revert read (DL {CAP_DL}):** "]
    z, nscan = [], 0
    if X is not None and len(X):
        mv = [_f((sn or {}).get("exec_move_pct")) for sn in X.snap]
        adv = [(None if m is None else (-m if str(d).upper() == "SHORT" else m)) for m, d in zip(mv, X.direction)]
        keep = [a is not None and CAP_NEW_PCT < a <= CAP_OLD_PCT for a in adv]
        z = X[keep & X.sleeve.isin(FRENZY).values & X.lines.astype(str).str.contains("DISLOC|CATCHUP_MOVED").values & (X.status != "SHADOWED").values].sort_values("t_ms")
        order = [(sn or {}).get("exec_stage") == "order" for sn in z.snap]
        nscan, z = len(z) - sum(order), z[order]
    sc = f" (+ {nscan} scan-stage, not counted)" if nscan else ""
    if not len(z):
        return [L[0], L[1] + f"0 order-stage refusals{sc} in ({CAP_NEW_PCT}, {CAP_OLD_PCT}] % yet. Gate: first {CAP_MIN_N} priced, avg > 0 → REVERT alert (operator sets 1.0; never automatic)."]
    ne = int((z.status == "NOT_EVALUABLE").sum())
    z = z[z.status != "NOT_EVALUABLE"]
    pend = z[z.status != "PRICED"]
    g = z[(z.status == "PRICED") & ((z.t_ms < pend.t_ms.min()) if len(pend) else True)]
    P = g.head(CAP_MIN_N)
    txt = f"{len(g)} priced (WR {(g.pct > 0).mean():.0%} · avg {g.pct.mean():+.3f} %), {len(pend)} pending. " if len(g) else f"0 priced, {len(pend)} pending. "
    txt = txt[:-2] + f", {ne} not evaluable{sc}. "
    if len(P) >= CAP_MIN_N:
        txt += f"First {CAP_MIN_N} avg {P.pct.mean():+.3f} % → " + ("🔴 **REVERT alert** (set frenzy_max_entry_dislocation_pct back to 1.0 — operator)." if P.pct.mean() > 0 else "🟢 KEEP 0.95.")
    else:
        txt += f"⚪ COLLECTING ({len(P)}/{CAP_MIN_N})."
    return [L[0], L[1] + txt]


def exec_move_side(direction, move_pct):
    """🚦 (660) the live price vs the decision price, read from the trade's side: CHEAPER (a long met a lower price / a short a higher one —
    the move went the trade's way before the order) · DEARER (against it) · "–" (no move read: LATE rows, unreadable)."""
    m = _f(move_pct)
    if m is None or m == 0:
        return "–"
    return "CHEAPER" if ((m < 0) if str(direction).upper() != "SHORT" else (m > 0)) else "DEARER"


ADMIT_MIN_N, ADMIT_MIN_DAYS = 10, 5
ADMIT_CUT_PCT = 1.0                                        # 🔒 (660) frozen: a fill "admitted" by the one-sided guard = book > 1.0 % better than the decision
CAP_DL, CAP_OLD_PCT, CAP_NEW_PCT, CAP_MIN_N = 667, 1.0, 0.95, 5   # 🔒 (667) frozen: the band the tighter cap refuses on top of the old one


def exec_admitted_lines(K, since_ms, max_pct=None):
    """🚦🔒 (DECISION_LOG 660) the one-sided guard's REVERT read (alert only): the FRENZY-family fills it now lets through — kept fills opened
    ≥ the DL 660 commit whose book at the order sat > max % BETTER than the decision (entry_book_drift_pct < −max; + = cost to us) — vs the
    same sleeves' other kept fills in the window, same pricer. First 10 on ≥ 5 days: avg < 0 AND below the others → REVERT alert (back to
    two-sided). Blind spot: a scan-stage admit (live vs the signal close in _frenzy_open) carries no stamp — not counted here."""
    if max_pct is None:
        max_pct = ADMIT_CUT_PCT if float(th().get("frenzy_max_entry_dislocation_pct", ADMIT_CUT_PCT) or 0) > 0 else 0.0   # 🔒 (667) FROZEN at DL 660's 1.0: the cap moving to 0.95 must not move this read's threshold
    L = ["", f"**🔒 One-sided guard revert read (DL {EXEC_DL}):** "]
    if K is None or not len(K) or max_pct <= 0:
        return [L[0], L[1] + ("guard off — nothing to read." if max_pct <= 0 else "0 kept fills yet.")]
    k = K[(K.status == "PRICED") & K.sleeve.isin(FRENZY) & (K.t_ms >= since_ms)].copy()
    k["drift"] = [_f((sn or {}).get("entry_book_drift_pct")) for sn in k.snap]
    adm = k[k.drift.notna() & (k.drift < -max_pct)].sort_values("te")
    rest = k[~k.index.isin(adm.index)]
    ra = f"{rest.pct.mean():+.3f}" if len(rest) else "–"
    if not len(adm):
        return [L[0], L[1] + f"0 cheaper-admitted fills yet (other FRENZY kept fills {len(rest)} · avg {ra} %). Gate: first {ADMIT_MIN_N} on ≥ "
                f"{ADMIT_MIN_DAYS} days, avg < 0 AND below the others → REVERT alert (never automatic)."]
    a10 = adm.head(ADMIT_MIN_N)
    txt = (f"{len(adm)} cheaper-admitted fills on {adm.day.nunique()} days · WR {(adm.pct > 0).mean():.0%} · avg {adm.pct.mean():+.3f} % "
           f"(booked {pd.to_numeric(adm.booked, errors='coerce').mean():+.3f}) vs other FRENZY kept fills {len(rest)} · avg {ra} %. ")
    if len(a10) >= ADMIT_MIN_N and a10.day.nunique() >= ADMIT_MIN_DAYS:
        bad = a10.pct.mean() < 0 and (not len(rest) or a10.pct.mean() < rest.pct.mean())
        txt += ("🔴 **REVERT alert** — first 10 avg < 0 and below the others (operator decides)." if bad else "🟢 KEEP — first 10 read.")
    else:
        txt += f"⚪ COLLECTING ({len(a10)}/{ADMIT_MIN_N} on {a10.day.nunique()}/{ADMIT_MIN_DAYS} days)."
    return [L[0], L[1] + txt]


def exec_section(dec_paths, K, now_ms, fetch=True, store_path=STORE, since_ms=None):
    """🚦 (DECISION_LOG 660) OBSERVE only, no gate: every execution refusal (EXEC_DISLOC · EXEC_LATE · EXEC_CATCHUP_MOVED) priced as if
    it had opened — same pricer, same ruler (row price = the price the order would have met, + 8 s, 0.10 % slip, taker) — per sleeve ×
    line × side of the move, beside the sleeve's kept fills. Its own shadow episodes (never shadows a filter refusal). Sleeves the pricer has
    no exit for (EXH / DIST / FLATBASE / SURGE / BULLRUN_LONG) are counted, not priced."""
    L = ["", f"### 🚦 Execution refusals — price moved / too late / catch-up moved, priced on today's exit (DECISION_LOG {EXEC_DL}; alert-only revert reads: one-sided guard · cap 0.95 DL {CAP_DL})", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(EXEC_DL, lag_min=10, label="execution refusals (blocked-trade pricer)")
    if since_ms is None:
        return L + [f"Not evaluable yet — the DECISION_LOG {EXEC_DL} commit is not in git (rows count from its commit + 10 min). Before it the "
                    "engine only counted these refusals (counter names *_DISLOC / *_LATE / *_CATCHUP_MOVED, no price).", ""]
    X = load_blocked(dec_paths, since_ms, exec_rows=True)
    if not len(X):
        return L + [f"0 execution refusals since {pd.Timestamp(since_ms, unit='ms'):%Y-%m-%d %H:%M} UTC.", ""]
    # an order-stage LATE with no live price would walk from a ≥ 120 s old decision price → counted, never priced (review 660)
    _stale = [(sn or {}).get("exec_stage") == "order" and _f((sn or {}).get("exec_live_px")) is None and "EXEC_LATE" in str(ln)
              for sn, ln in zip(X.snap, X.lines)]
    Xs, X = X[_stale], X[[not v for v in _stale]]
    X = price_all(X.assign(booked=np.nan), now_ms, fetch=fetch, store_path=store_path) if len(X) else X.assign(booked=[], pct=[], why=[], status=[], exit_ms=[])
    if len(Xs):
        X = pd.concat([X, Xs.assign(booked=np.nan, pct=np.nan, why="NO_LIVE_PX", status="NOT_EVALUABLE", exit_ms=None)], ignore_index=True)
    X = shadow_episodes(X.reset_index(drop=True))
    X["side"] = [exec_move_side(dr, (sn or {}).get("exec_move_pct")) for dr, sn in zip(X.direction, X.snap)]
    L += [f"Since {pd.Timestamp(since_ms, unit='ms'):%Y-%m-%d %H:%M} UTC: {len(X)} refusals · priced {int((X.status == 'PRICED').sum())} · pending "
          f"{int((X.status == 'PENDING').sum())} · not evaluable {int((X.status == 'NOT_EVALUABLE').sum())} (no exit in the pricer, or no path) · "
          f"shadowed {int((X.status == 'SHADOWED').sum())}. CHEAPER = the price moved the trade's way before the order (a long met a lower "
          "price); DEARER = against it.", "",
          "| Sleeve · refusal · side | N | priced | days | WR | avg % | Σ % | TP / STOP / other | kept (same pricer): N · avg |", "|---|---|---|---|---|---|---|---|---|"]
    for (sl, ln, sd), g in X.groupby(["sleeve", "lines", "side"], sort=True):
        P = g[g.status == "PRICED"]
        Ks = K[(K.sleeve == KEPT_AS.get(sl, sl)) & (K.status == "PRICED")] if (K is not None and len(K)) else pd.DataFrame()
        kept = f"{len(Ks)} · {Ks.pct.mean():+.3f}" if len(Ks) else "0"
        if len(P):
            w = P.why.astype(str)
            tp, stp = int(w.str.contains("TP").sum()), int(w.str.contains("STOP").sum())
            mark = "🟢" if P.pct.mean() > 0 else "🔴"
            L.append(f"| {sl} · {ln.replace(EXEC_PREFIX, '')} · {sd} | {len(g)} | {len(P)} | {P.day.nunique()} | {(P.pct > 0).mean():.0%} | "
                     f"{mark} {P.pct.mean():+.3f} | {P.pct.sum():+.2f} | {tp} / {stp} / {len(P) - tp - stp} | {kept} |")
        else:
            L.append(f"| {sl} · {ln.replace(EXEC_PREFIX, '')} · {sd} | {len(g)} | 0 | – | – | ⚪ – | – | – | {kept} |")
    L += exec_tight_band_lines(X)
    L += exec_admitted_lines(K, since_ms)
    L += ["", "Read: since DL 660 the price guard is ONE-SIDED — a CHEAPER price no longer refuses, so a CHEAPER row here means the guard "
          "misfired (check the engine); the cheaper entries it now lets through are REAL fills, read in the revert line above. DEARER and LATE are the guard doing its job if they lose. A LATE row is priced from the decision "
          "price (the market at the refusal may already sit elsewhere). Counted per (pair, sleeve, 5m bar) — the first refusal of the bar.", ""]
    return L


if __name__ == "__main__":
    print("\n".join(run(fetch="--no-fetch" not in sys.argv)))
