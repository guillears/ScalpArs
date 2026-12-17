"""🚫🔭 NOSPOT_SHORT (2026-12-11, DECISION_LOG 727 — operator-approved PAPER sleeve: "the No Spot short by its own can be a new sleeve …",
"yes build it"; size: operator 12-11 "0.5 inv × 0.25 lev, same as EXH", its OWN fields) — pure rules shared by the engine (services/trading_engine.py), the scout
(scripts/scout_nospot_short_727.py) and the tests. No I/O.

FROZEN DEFINITION (reports/NOSPOT_CELL_2026-12-11.md · reports/NOSPOT_SLEEVE2_2026-12-11.md):
  trigger   the EXHAUSTION_SHORT signal (same FRENZY pass, same 15m RSI(14) cross 70 → ≤ 70, same tracked episodes, universes FRENZY + WIDE)
            on a coin EXHAUSTION refuses with EXH_NO_SPOT (no Binance SPOT USDT market after services.exhaustion.spot_symbol_for). EXH's own
            row / counter stay as they are; NOSPOT judges the signal AFTER it, only while nospot_short_enabled is on.
  rules     (in order, fail-closed — anything unreadable → NOSPOT_NO_DATA) services.exhaustion.features(perp 5m, spot None, has_spot False):
            data ok → the RSI cross re-read on the exchange klines (NOSPOT_NO_SIGNAL) → 24 h quote volume ≥ the universe floor
            (NOSPOT_VOL24_LOW) → vol_decay ≥ exhaustion_vol_decay_min (NOSPOT_VOL_DECAY, the EXH rule) → vol_decay ≥ nospot_vol_decay_min
            0.9685 (NOSPOT_VOL_PEAK: the last hour is still at its post-spike volume peak) → the GLOBAL long/short ACCOUNT ratio's 1 h % change
            ≥ nospot_gla_chg1h_min 0.0 (NOSPOT_CROWD: the crowd is adding longs). One position per coin (NOSPOT_PAIR_HELD). EXH's SSC_OIVOL /
            BEAR80 / EARLY_SPIKE / CROWDED_SHORTS gates are NOT applied (the evidence never applied them).
  glA_chg1h GET /futures/data/globalLongShortAccountRatio (period 5m, endTime T): i = the last row with timestamp ≤ T, j = the last row with
            timestamp ≤ T − 1 h; unreadable if either is missing, (T − 1 h − ts[j]) > 15 min or v[j] == 0; chg = (v[i] ÷ v[j] − 1) × 100
            (scripts/NOSPOT_SLEEVE2_2026-12-11_real.py `chg`).
  exit      EXACTLY the EXHAUSTION exit, read from the EXH fields (no exit config of its own): TP min(tp_atr × ATR15 %, tp_cap) resting row TP,
            SL min(sl_atr × ATR, sl_cap), exhaustion_max_hold_hours, the backstop, the 5m-bar start timing, the depth + funding guards.
  size      nospot_invest_mult 0.2 (Flatbase's size, DL 770; was EXH's 0.5) × nospot_lev_mult 0.25 (its OWN fields, never read from exhaustion_*),
            absolute-assign, a bot slot (only the shared book binds).
Evidence (in-sample, read the caveats): the top REAL 2D cell 12 setups · 75 % · +3.71 %/trade (picked on them) · BACKTEST HOLDOUT 483 · 52.8 % ·
+0.90 (window CI +0.34 … +1.46), luck test p 0.006 · in the BTC bear crash 49 · +0.09 (≈ breakeven) · DESIGN Kelly@floor < 0 · capacity ≈ $8k / setup.
Every helper is total: bad input → a fail-closed answer, never an exception."""
import math
from typing import Dict, List, Optional, Sequence, Tuple

NOSPOT_SHORT = "NOSPOT_SHORT"
NOSPOT_CLASS = (NOSPOT_SHORT,)

MIN_MS, HOUR_MS = 60_000, 3_600_000
GLA_LIMIT = 30                             # 5m rows asked for (2.5 h ending at T) — a weight-0 data endpoint, one call per signal past the kline gates
GLA_WIN_MS = HOUR_MS                       # the change window
GLA_TOL_MS = 15 * MIN_MS                   # the T − 1 h row must be ≤ 15 min older than T − 1 h
GLA_STALE_MS = 5 * MIN_MS                  # the 'now' row must be ≤ 5 min older than T (else unreadable)
GLA_RETRY_S = 7.0                          # the T row is published ≤ ~10 s after the boundary → ONE re-read after this wait (budget allowing)

DEFAULTS = dict(vol_decay_min=0.9685, gla_chg1h_min=0.0, invest=0.2, lev=0.25)   # invest 0.5 → 0.2 (DL 770)
FIELDS = dict(vol_decay_min='nospot_vol_decay_min', gla_chg1h_min='nospot_gla_chg1h_min', invest='nospot_invest_mult', lev='nospot_lev_mult')
_RANGES = dict(vol_decay_min=("a number ≥ 0 and ≤ 1 (share of the episode's peak hourly volume)", lambda x: 0 <= x <= 1.0),
               gla_chg1h_min=("a number ≥ −100 and ≤ 100 (% change of the global long/short account ratio over 1 h)", lambda x: -100.0 <= x <= 100.0),
               invest=("a number > 0 and ≤ 1", lambda x: 0 < x <= 1.0), lev=("a number > 0 and ≤ 1", lambda x: 0 < x <= 1.0))

# journal status (models.NospotSignal) + block codes (filter-block counters, D11 — NOSPOT_ prefix = the sleeve's own)
ST_OPENED, ST_BLOCKED, ST_REFUSED = "OPENED", "BLOCKED", "REFUSED"
B_NO_DATA, B_NO_SIGNAL, B_VOL24, B_VOL_DECAY = "NOSPOT_NO_DATA", "NOSPOT_NO_SIGNAL", "NOSPOT_VOL24_LOW", "NOSPOT_VOL_DECAY"
B_VOL_PEAK, B_CROWD, B_PAIR_HELD = "NOSPOT_VOL_PEAK", "NOSPOT_CROWD", "NOSPOT_PAIR_HELD"
B_OPEN_REFUSED, B_FAILED, B_BOOK_FULL = "NOSPOT_OPEN_REFUSED", "NOSPOT_FAILED", "NOSPOT_BOOK_FULL"
B_LATE = "NOSPOT_LATE"                     # the queue reached the signal after EXH_ENTRY_MAX_LATE_S (no read) · also the open path's lateness counter
ST_FAILED = "FAILED"                       # a NOSPOT judgement that raised (best-effort row, block NOSPOT_FAILED)
RULE_BLOCKS = (B_NO_DATA, B_NO_SIGNAL, B_VOL24, B_VOL_DECAY, B_VOL_PEAK, B_CROWD)   # the order decide() returns them in (NO_DATA first)

# 🔒 pre-committed ALERT-ONLY gates (DECISION_LOG 727) — the scout writes the verdict once; nothing here switches anything
REVERT_N, REVERT_WR_MAX, GOLIVE_N, GOLIVE_DAYS, GOLIVE_COIN_MAX = 20, 45.0, 30, 8, 0.30


def _fin(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def nospot_enabled(th) -> bool:
    """the master switch (nospot_short_enabled); anything but True = off."""
    return getattr(th, 'nospot_short_enabled', False) is True


def nospot_params(th) -> Dict[str, float]:
    """the values the engine USES: each config field when inside its range, else the frozen value (a hand-edited bad value never widens the
    rule or the size). Never raises."""
    out = {}
    for k, d in DEFAULTS.items():
        v = _fin(getattr(th, FIELDS[k], d))
        out[k] = v if (v is not None and _RANGES[k][1](v)) else d
    return out


def nospot_config_errors(th, base_leverage=20.0) -> list:
    """PUT /api/config refusals for the NOSPOT fields (DECISION_LOG 727). Its stop is EXHAUSTION's widest stop (exhaustion_sl_cap_pct): the exchange
    backstop at NOSPOT's OWN leverage must still sit beyond it (its lev mult can differ from EXH's)."""
    errs = []
    for _k in ('nospot_short_enabled', 'nospot_ddrsi_block_enabled'):
        if not isinstance(getattr(th, _k, False), bool):
            errs.append(f"{_k} must be true or false")
    vals = {}
    for k, (txt, ok) in _RANGES.items():
        v = _fin(getattr(th, FIELDS[k], DEFAULTS[k]))
        if v is None or not ok(v):
            errs.append(f"{FIELDS[k]} must be {txt}")
        vals[k] = v
    if not errs:
        try:
            from services.trading_engine import order_backstop_pct, MANUAL_BACKSTOP_MIN_GAP_PCT
            from services.exhaustion import exhaustion_params
            lev = max(1, int(round(float(base_leverage or 20.0) * vals['lev'])))
            sl = exhaustion_params(th)['sl_cap']
            bk = order_backstop_pct(th, NOSPOT_SHORT, leverage=lev)
            if bk - sl < MANUAL_BACKSTOP_MIN_GAP_PCT - 1e-9:
                errs.append(f"nospot_lev_mult: at {lev}× NOSPOT_SHORT's exchange backstop ({bk:g} %, capped by liquidation) must sit ≥ "
                            f"{MANUAL_BACKSTOP_MIN_GAP_PCT:g} % beyond EXHAUSTION's stop cap {sl:g} % — lower nospot_lev_mult")
        except Exception:
            errs.append("nospot_lev_mult: the backstop distance could not be checked")
    return errs


# ── the crowd read ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def gla_rows(rows) -> Tuple[List[int], List[float]]:
    """raw API rows [{'timestamp', 'longShortRatio', …}] → (ts ascending, values); unreadable rows dropped. Pure."""
    pts = []
    for r in rows or []:
        try:
            t, v = int(r.get('timestamp')), _fin(r.get('longShortRatio'))
        except (TypeError, ValueError, AttributeError):
            continue
        if v is not None:
            pts.append((t, v))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts]


def _last_le(ts: Sequence[int], T: int) -> int:
    i = -1
    for k, t in enumerate(ts):
        if t <= T:
            i = k
        else:
            break
    return i


def gla_read_ex(rows, T) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """(glA now, glA_chg1h %, lag s = T − ts[i]) at T. i = the last row ≤ T (the study's i = the T row; live, Binance publishes it a few
    seconds after the 5m boundary — the engine re-reads once). j = the last row ≤ ts[i] − 1 h (= T − 1 h when ts[i] == T, the study's `chg`;
    otherwise a 60-min window ending at the newest published row). chg None (→ NOSPOT_NO_DATA, fail-closed) when: i missing · T − ts[i] >
    5 min (stale) · j missing · i == j · (ts[i] − 1 h − ts[j]) > 15 min · v[j] == 0. glA now = v[i] (None when i is missing). Pure, never raises."""
    try:
        T = int(T)
        ts, v = gla_rows(rows)
        i = _last_le(ts, T)
        if i < 0:
            return None, None, None
        lag = (T - ts[i]) / 1000.0
        if T - ts[i] > GLA_STALE_MS:
            return v[i], None, lag
        j = _last_le(ts, ts[i] - GLA_WIN_MS)
        if j < 0 or j == i or (ts[i] - GLA_WIN_MS - ts[j]) > GLA_TOL_MS or v[j] == 0:
            return v[i], None, lag
        return v[i], (v[i] / v[j] - 1.0) * 100.0, lag
    except (TypeError, ValueError, ZeroDivisionError):
        return None, None, None


def gla_read(rows, T) -> Tuple[Optional[float], Optional[float]]:
    """(glA now, glA_chg1h %) — gla_read_ex without the lag. Pure."""
    return gla_read_ex(rows, T)[:2]


def gla_has_t_row(rows, T) -> bool:
    """True when the snapshot stamped exactly T (the study's i) is in the answer. Pure."""
    try:
        return int(T) in gla_rows(rows)[0]
    except (TypeError, ValueError):
        return False


def gate_prefix(rows):
    """rows = [(status, net %)] of the sleeve's fills in opened-time order (operator-closed already out) → the counted PREFIX of nets: it
    ends at the first OPEN or unpriced (None / non-finite) fill (DL 724 rule — a later fill never jumps an open one). Pure."""
    out = []
    for st, x in rows or []:
        x = _fin(x)
        if str(st or "").upper() != "CLOSED" or x is None:
            break
        out.append(x)
    return out


# ── the rule ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _r(v, d=1) -> str:
    x = _fin(v)
    return "n/a" if x is None else f"{x:.{d}f}"


def decide_klines(f: Dict, th, min_vol: float) -> Tuple[bool, Optional[str], str]:
    """the kline gates on a services.exhaustion.features() dict (has_spot False): data → the RSI cross → 24 h volume ≥ min_vol (the universe
    floor) → vol_decay ≥ exhaustion_vol_decay_min → vol_decay ≥ nospot_vol_decay_min. (ok, block, reason); fail-closed. Pure."""
    try:
        from services.exhaustion import exhaustion_params
        xp = exhaustion_params(th)
        p = nospot_params(th)
        mv = _fin(min_vol)
        if mv is None:
            mv = xp['min_vol']
        if not f or not f.get('ok'):
            return False, B_NO_DATA, f"inputs unreadable: {(f or {}).get('why') or 'no data'} (fail-closed)"
        if not f.get('cross'):
            return False, B_NO_SIGNAL, (f"RSI re-read on the exchange klines: {_r(f.get('rsi_prev'))} → {_r(f.get('rsi'))} — no cross below "
                                        f"{xp['rsi_level']:g}")
        v24 = _fin(f.get('vol24'))
        if v24 is None or v24 < mv:
            return False, B_VOL24, f"24 h volume ${(v24 or 0) / 1e6:.1f}M < ${mv / 1e6:g}M"
        vd = _fin(f.get('vol_decay'))
        if vd is None or vd < xp['vol_decay_min']:
            return False, B_VOL_DECAY, f"vol_decay {_r(vd, 3)} < {xp['vol_decay_min']:g} (the EXHAUSTION rule)"
        if vd < p['vol_decay_min']:
            return False, B_VOL_PEAK, f"vol_decay {_r(vd, 4)} < {p['vol_decay_min']:g} — the last hour is off its post-spike volume peak"
        return True, None, f"RSI {_r(f.get('rsi_prev'))} → {_r(f.get('rsi'))} · vol_decay {_r(vd, 4)} · ATR {_r(f.get('atr_pct'), 2)} %"
    except Exception:
        return False, B_NO_DATA, "rule evaluation failed (fail-closed)"


B_DDRSI, B_DDRSI_UNREAD = "NOSPOT_DD_BTCRSI", "NOSPOT_DD_BTCRSI_UNREAD"   # 📉 (DECISION_LOG 761) the block · the fail-open counter


def ddrsi_enabled(th) -> bool:
    """📉 (761) the NOSPOT_DD_BTCRSI switch (nospot_ddrsi_block_enabled); anything but True = off."""
    return getattr(th, 'nospot_ddrsi_block_enabled', False) is True


def ddrsi_block(btc_dd30, btc_rsi5, th) -> Tuple[Optional[str], bool, str]:
    """📉 (DECISION_LOG 761, declared override) EXH's DL 760 zone on NOSPOT — the SAME cuts (exhaustion_ddrsi_btc_dd_max_pct / _btc_rsi_min, one
    place), its own switch, BOTH universes (NOSPOT's backtest held both). (block code or None, unread, reason). Switch off → (None, False, "").
    Unreadable → (None, True, why) — FAIL-OPEN (a missing BTC read never stops a trade the rest of the rule took). Never raises."""
    try:
        if not ddrsi_enabled(th):
            return None, False, ""
        d, r = _fin(btc_dd30), _fin(btc_rsi5)
        if d is None or r is None:
            return None, True, "BTC 30-day drawdown / BTC 5m RSI unreadable — NOSPOT_DD_BTCRSI skipped (fail-open)"
        from services.exhaustion import exhaustion_params
        p = exhaustion_params(th)
        if d <= p['ddrsi_dd_max'] + 1e-12 and r >= p['ddrsi_rsi_min'] - 1e-12:
            return B_DDRSI, False, (f"BTC {d:+.1f} % under its 30-day high (≤ {p['ddrsi_dd_max']:g} %) and BTC 5m RSI {r:.1f} ≥ {p['ddrsi_rsi_min']:g} — "
                                    "a BTC bounce inside a deep drawdown (DL 761 declared override, shadow-priced)")
        return None, False, ""
    except Exception:
        return None, True, "NOSPOT_DD_BTCRSI judge error (fail-open)"


def decide_crowd(gla_chg1h, th) -> Tuple[bool, Optional[str], str]:
    """the crowd gate: glA_chg1h unreadable → NOSPOT_NO_DATA · < nospot_gla_chg1h_min → NOSPOT_CROWD. Pure."""
    c = _fin(gla_chg1h)
    p = nospot_params(th)
    if c is None:
        return False, B_NO_DATA, "global long/short account ratio 1 h change unreadable (fail-closed)"
    if c < p['gla_chg1h_min']:
        return False, B_CROWD, f"global long/short account ratio {c:+.3f} % over 1 h < {p['gla_chg1h_min']:+g} % — the crowd is not adding longs"
    return True, None, f"crowd adding longs (glA {c:+.3f} % / 1 h)"


def decide(f: Dict, gla_chg1h, th, min_vol: float) -> Tuple[bool, Optional[str], str]:
    """the whole rule in its order (kline gates, then the crowd). (ok, block, reason). Pure."""
    ok, code, why = decide_klines(f, th, min_vol)
    if not ok:
        return ok, code, why
    ok2, code2, why2 = decide_crowd(gla_chg1h, th)
    if not ok2:
        return ok2, code2, why2
    return True, None, f"{why} · {why2}"


# ── the pre-committed alert-only gates (DECISION_LOG 727) ───────────────────────────────────────────────────────────────────────────

def revert_gate(pcts) -> Tuple[str, str]:
    """REVERT ALERT at the first 20 closed fills (opened-time order) if WR ≤ 45 % or avg ≤ 0 — alert only. pcts = booked net % per fill in
    opened order. → (status, text). Pure."""
    xs = [x for x in (_fin(p) for p in (pcts or [])) if x is not None]
    if len(xs) < REVERT_N:
        return "PENDING", f"🔒 revert alert (DL 727): {len(xs)} / {REVERT_N} closed fills — reads WR ≤ {REVERT_WR_MAX:g} % or avg ≤ 0 at {REVERT_N}"
    first = xs[:REVERT_N]
    wr = 100.0 * sum(1 for x in first if x > 0) / REVERT_N
    avg = sum(first) / REVERT_N
    if wr <= REVERT_WR_MAX or avg <= 0:
        return "REVERT", f"🔴 REVERT ALERT (DL 727): first {REVERT_N} fills WR {wr:.0f} % · avg {avg:+.2f} % — operator review (alert only)"
    return "KEEP", f"🟢 revert gate passed (DL 727): first {REVERT_N} fills WR {wr:.0f} % · avg {avg:+.2f} %"
