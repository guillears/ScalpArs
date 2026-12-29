"""🔁🩳 ENCORE_SHORT (2026-12-29, DECISION_LOG 870 — operator "yes, build Short ENCORE", LIVE) — pure rules shared by the engine, the scout and the tests.

After an EXHAUSTION_SHORT sold at its own take profit the coin is shorted AGAIN, as its own sleeve, when the pump collapses back to where it came from:
  ① setup = an EXHAUSTION_SHORT order the bot closed at its take profit (any other close is no setup) — one try per setup;
  ② the first finished 5m candle (opened after the candle of that close, ≤ 24 h) that closes ≥ down_pct (10 %) below EXHAUSTION's entry price;
  ③ FLAT BASE, by either measure on 5m closes (≥ 90 % of the bars, else not flat): max ÷ min − 1 ≤ base_range (25 %) AND the price still ≥ base_above
     (30 %) over the median of (a) the window from 10 to 4 days before the candle, or (b) the 3 days before the pump started;
  ④ BTC not up over the last 4 closed hours (≤ btc4h_max, 0 %); ⑤ 24 h quote volume ≥ min_vol ($20M);
  ⑥ SHORT at market, +10 % net take profit (resting maker limit), −10 % net stop, 5 days. No funding guard (the test had none; funding is counted).
Pump start = with the highest high of the last 4 days and the lowest low of the 10 days up to it: the last hour close ≤ low + 20 % of that range.
Evidence (reports/SHORT_ENCORE2_2026-12-29.md, 1m exits, all costs and funding): 132 · 64 % · +2.56 % per trade (2020–mid 23 20 · +4.41 · mid 23–24 35 · +2.50 ·
2025–26 77 · +2.10), without the best 3 positive, +2.24 when 3 min late with 0.30 % slip; rule (a) luck p 0.013 on the tests of its round. The +10 % candle, the base
measures and the exit were chosen on these rows → plan on +1.5–2 %. DISTRIBUTION's targets lose → excluded.
Every helper is total: bad input → a fail-closed answer, never an exception."""
import math
from typing import Dict, List, Optional, Tuple

ENCORE_SHORT = "ENCORE_SHORT"
ENCORE_SHORT_CLASS = (ENCORE_SHORT,)

MIN_MS, M5_MS, HOUR_MS, DAY_MS = 60_000, 300_000, 3_600_000, 86_400_000
WAIT_MAX_MS = 24 * HOUR_MS
ENTRY_MAX_LATE_S = 180                   # the study still made +2.24 % when 3 min late with triple slippage
BASE_A_FROM_MS, BASE_A_TO_MS = 10 * DAY_MS, 4 * DAY_MS
PUMP_HIGH_MS, PUMP_LOW_MS, PUMP_LOW_FRAC, BASE_B_MS = 4 * DAY_MS, 10 * DAY_MS, 0.20, 3 * DAY_MS
HISTORY_MS = 17 * DAY_MS                 # 4 d (high) + 10 d (low) + 3 d (base)
HISTORY_BARS = HISTORY_MS // M5_MS       # 4,896 bars = 4 reads of ≤ 1,500
MIN_SHARE = 0.9
SETUP_REASON = "FRENZY_TP"               # EXHAUSTION's take-profit close reason (services.exhaustion.TP_REASON)

DEFAULTS = dict(down=10.0, base_range=25.0, base_above=30.0, btc4h_max=0.0, min_vol=20e6, tp=10.0, stop=10.0, max_hold_h=120.0, invest=0.5, lev=0.25)
FIELDS = dict(down='encore_short_down_pct', base_range='encore_short_base_range_max_pct', base_above='encore_short_base_above_min_pct',
              btc4h_max='encore_short_btc4h_max_pct', min_vol='encore_short_min_vol_usd', tp='encore_short_tp_pct', stop='encore_short_stop_pct',
              max_hold_h='encore_short_max_hold_hours', invest='encore_short_invest_mult', lev='encore_short_lev_mult')
_RANGES = dict(down=("a number > 6 and ≤ 50 (% below EXHAUSTION's entry)", lambda x: 6 < x <= 50),
               base_range=("a number > 0 and ≤ 200 (%)", lambda x: 0 < x <= 200), base_above=("a number ≥ 0 and ≤ 500 (%)", lambda x: 0 <= x <= 500),
               btc4h_max=("a number ≥ −20 and ≤ 100 (%; 100 = off)", lambda x: -20 <= x <= 100), min_vol=("a number ≥ 0 (USD)", lambda x: x >= 0),
               tp=("a number > 0 and ≤ 50 (net %)", lambda x: 0 < x <= 50), stop=("a number > 0 and ≤ 15 (net %)", lambda x: 0 < x <= 15),
               max_hold_h=("a number > 0 and ≤ 240 (hours)", lambda x: 0 < x <= 240),
               invest=("a number > 0 and ≤ 1", lambda x: 0 < x <= 1.0), lev=("a number > 0 and ≤ 1", lambda x: 0 < x <= 1.0))

WAIT_DOWN, ST_OPENED, ST_BLOCKED, ST_REFUSED, ST_ENDED = "WAIT_DOWN", "OPENED", "BLOCKED", "REFUSED", "ENDED"
B_NO_DATA, B_NO_BASE, B_BTC_UP, B_VOL, B_PAIR_HELD, B_LATE, B_BOOK_FULL, B_OPEN_REFUSED, B_COOLDOWN, B_BACKSTOP = (
    "ENS_NO_DATA", "ENS_NO_BASE", "ENS_BTC_UP", "ENS_VOL24_LOW", "ENS_PAIR_HELD", "ENS_LATE", "ENS_BOOK_FULL", "ENS_OPEN_REFUSED", "ENS_COOLDOWN", "ENS_BACKSTOP")
E_NO_DOWN, E_OLD = "NO_DOWN10", "EXPIRED"

# 🔒 pre-committed ALERT-ONLY gate (DECISION_LOG 870): the first 10 closed fills average below zero → full review
GATE_N = 10


def _fin(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def encore_short_enabled(th) -> bool:
    return getattr(th, 'encore_short_enabled', False) is True


def encore_short_params(th) -> Dict[str, float]:
    """the values the engine USES: each config field when inside its range, else the frozen value (a bad value never widens the rule or the size)."""
    out = {}
    for k, d in DEFAULTS.items():
        v = _fin(getattr(th, FIELDS[k], d))
        out[k] = v if (v is not None and _RANGES[k][1](v)) else d
    return out


def encore_short_config_errors(th, base_leverage=20.0) -> list:
    """PUT /api/config refusals; the exchange backstop at the sleeve's leverage must sit outside its stop."""
    errs = []
    if not isinstance(getattr(th, 'encore_short_enabled', False), bool):
        errs.append("encore_short_enabled must be true or false")
    vals = {}
    for k, (txt, ok) in _RANGES.items():
        v = _fin(getattr(th, FIELDS[k], DEFAULTS[k]))
        if v is None or not ok(v):
            errs.append(f"{FIELDS[k]} must be {txt}")
        vals[k] = v
    if not errs:
        try:
            from services.trading_engine import order_backstop_pct, MANUAL_BACKSTOP_MIN_GAP_PCT
            lev = max(1, int(round(float(base_leverage or 20.0) * vals['lev'])))
            bk = order_backstop_pct(th, ENCORE_SHORT, leverage=lev)
            if bk - vals['stop'] < MANUAL_BACKSTOP_MIN_GAP_PCT - 1e-9:
                errs.append(f"encore_short_stop_pct {vals['stop']:g} % is too wide for ENCORE_SHORT at {lev}×: its exchange backstop ({bk:g} %, capped by "
                            f"liquidation) must sit ≥ {MANUAL_BACKSTOP_MIN_GAP_PCT:g} % beyond it — lower encore_short_lev_mult")
        except Exception:
            errs.append("encore_short_stop_pct: the backstop distance could not be checked")
    return errs


# ── the setup ────────────────────────────────────────────────────────────────

def is_setup(strategy, close_reason) -> bool:
    """an EXHAUSTION_SHORT order the bot closed at its own take profit (an operator / override / stop / time close is no setup). Pure."""
    return strategy == "EXHAUSTION_SHORT" and str(close_reason or "").split(" ")[0] == SETUP_REASON


def down_level(E, th) -> float:
    return E * (1 - encore_short_params(th)['down'] / 100.0)


def walk_down(bars, closed_ms, E, th) -> Tuple[str, Optional[int]]:
    """5m bars [(open ms, o, h, l, c)] ascending → ('DOWN', the candle's close ms) at the first candle that closes ≤ the level · (E_NO_DOWN, None) once the
    24 h window is over · (WAIT_DOWN, None) else. Only candles opened after the candle of EXHAUSTION's close count (the study). Pure."""
    t0 = int(closed_ms) // M5_MS * M5_MS
    lvl = down_level(float(E), th)
    for b in bars or ():
        o = int(b[0])
        if o <= t0:
            continue
        if o + 4 * MIN_MS >= t0 + WAIT_MAX_MS:
            return E_NO_DOWN, None
        if float(b[4]) <= lvl:
            return "DOWN", o + M5_MS
    return WAIT_DOWN, None


# ── the rule ─────────────────────────────────────────────────────────────────

def _median(y: List[float]) -> float:
    s, n = sorted(y), len(y)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def _seg(rows, a, b, px) -> Tuple[Optional[float], Optional[float]]:
    """(range %, price above the median %) of the closes opened in [a, b); (None, None) under 90 % of the bars."""
    y = [r[4] for r in rows if a <= r[0] < b]
    if len(y) < MIN_SHARE * ((b - a) / M5_MS) or not y or min(y) <= 0:
        return None, None
    return (max(y) / min(y) - 1) * 100.0, (px / _median(y) - 1) * 100.0


def parse5(raw, T) -> List[tuple]:
    """raw exchange 5m klines → unique ascending (open ms, o, h, l, c, quote volume), closed by T. Pure."""
    d = {}
    for x in raw or ():
        try:
            r = (int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[7]))
        except (TypeError, ValueError, IndexError):
            continue
        if r[0] + M5_MS <= int(T) and all(math.isfinite(v) for v in r):
            d[r[0]] = r
    return [d[k] for k in sorted(d)]


def features(raw, T) -> Dict:
    """the readings at T (the trigger candle's close) from ≤ 17 days of raw 5m klines → dict(ok, why, close, vol24, q5, a_range, a_above, b_range, b_above, pump_h).
    ok False = the last candle or the 24 h volume is not readable. Never raises."""
    o = dict(ok=False, why=None, close=None, vol24=None, q5=None, a_range=None, a_above=None, b_range=None, b_above=None, pump_h=None)
    try:
        T = int(T)
        rows = [r for r in parse5(raw, T) if r[0] >= T - HISTORY_MS]
        if not rows or rows[-1][0] != T - M5_MS:
            o['why'] = "the trigger candle is missing"
            return o
        day = [r[5] for r in rows if r[0] >= T - DAY_MS]
        if len(day) < MIN_SHARE * 288:
            o['why'] = f"24 h volume: {len(day)} of 288 candles"
            return o
        px = rows[-1][4]
        o.update(close=px, vol24=sum(day), q5=rows[-1][5])
        o['a_range'], o['a_above'] = _seg(rows, T - BASE_A_FROM_MS, T - BASE_A_TO_MS, px)
        hi = None
        for r in rows:
            if r[0] >= T - PUMP_HIGH_MS and (hi is None or r[2] > hi[2]):
                hi = r
        w = [r for r in rows if hi[0] - PUMP_LOW_MS <= r[0] <= hi[0]]
        lo = min(r[3] for r in w)
        cut = lo + PUMP_LOW_FRAC * (hi[2] - lo)
        st = [r[0] for r in w if (r[0] + M5_MS) % HOUR_MS == 0 and r[4] <= cut]
        if st:
            o['pump_h'] = (T - st[-1]) / HOUR_MS
            o['b_range'], o['b_above'] = _seg(rows, st[-1] - BASE_B_MS, st[-1], px)
        o['ok'] = True
    except Exception as e:
        o['why'] = f"reading failed ({str(e)[:60]})"
        o['ok'] = False
    return o


def btc_ret4h(raw_1h, T) -> Optional[float]:
    """BTC's change over the last 4 closed 1h candles at T, %: close of the last closed hour ÷ the close 4 h before − 1. None = unreadable. Pure."""
    try:
        j = int(T) // HOUR_MS * HOUR_MS - HOUR_MS
        c = {int(x[0]): float(x[4]) for x in raw_1h or ()}
        a, b = c.get(j), c.get(j - 4 * HOUR_MS)
        v = (a / b - 1) * 100.0 if a and b and a > 0 and b > 0 else None
        return v if v is not None and math.isfinite(v) else None
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return None


def flat_base(f: Dict, th) -> Optional[str]:
    """'A' (10 to 4 days before) · 'B' (3 days before the pump) · 'AB' · None = no flat base. Pure."""
    p = encore_short_params(th)
    ok = lambda r, u: r is not None and u is not None and r <= p['base_range'] + 1e-9 and u >= p['base_above'] - 1e-9
    s = ("A" if ok(f.get('a_range'), f.get('a_above')) else "") + ("B" if ok(f.get('b_range'), f.get('b_above')) else "")
    return s or None


def _r(v, d=0) -> str:
    x = _fin(v)
    return "n/a" if x is None else f"{x:.{d}f}"


def decide(f: Dict, btc4h, th) -> Tuple[bool, Optional[str], str]:
    """data → 24 h volume → flat base → BTC. (ok, block, reason); fail-closed. Pure."""
    try:
        p = encore_short_params(th)
        if not f or not f.get('ok'):
            return False, B_NO_DATA, f"inputs unreadable: {(f or {}).get('why') or 'no data'} (fail-closed)"
        v = _fin(f.get('vol24'))
        if v is None or v < p['min_vol']:
            return False, B_VOL, f"24 h volume ${(v or 0) / 1e6:.1f}M < ${p['min_vol'] / 1e6:g}M"
        base = flat_base(f, th)
        txt = (f"10–4 days before: range {_r(f.get('a_range'))} %, price {_r(f.get('a_above'))} % above · 3 days before the pump: range {_r(f.get('b_range'))} %, "
               f"price {_r(f.get('b_above'))} % above")
        if base is None:
            return False, B_NO_BASE, f"no flat base ({txt})"
        b = _fin(btc4h)
        if b is None:
            return False, B_NO_DATA, "BTC 4 h change unreadable (fail-closed)"
        if b > p['btc4h_max']:
            return False, B_BTC_UP, f"BTC {b:+.2f} % over 4 h > {p['btc4h_max']:+g} %"
        return True, None, f"flat base {base} ({txt}) · BTC 4 h {b:+.2f} % · 24 h volume ${v / 1e6:.0f}M"
    except Exception:
        return False, B_NO_DATA, "rule evaluation failed (fail-closed)"


# ── the exit ─────────────────────────────────────────────────────────────────

def exit_levels(th, taker=0.0005, maker=0.0002) -> Tuple[float, float]:
    """(TP %, SL %) as PRICE distances from the fill whose NET result is +tp / −stop: entry at the taker fee, TP at the maker fee (resting limit), stop at the
    taker fee. Stamped on the row (entry_exh_tp_pct / entry_exh_sl_pct). Pure."""
    p = encore_short_params(th)
    tk = _fin(taker)
    mk = _fin(maker)
    tk = tk * 100 if tk is not None and 0 <= tk < 0.01 else 0.05
    mk = mk * 100 if mk is not None and 0 <= mk < 0.01 else 0.02
    return round((p['tp'] + tk + mk) / (1 + mk / 100), 6), round((p['stop'] - 2 * tk) / (1 + tk / 100), 6)


def row_levels(row, th) -> Tuple[float, float]:
    """the (TP %, SL %) price distances THIS row runs — its stamps, restart-proof; a missing / bad stamp → today's levels. Order or cache dict."""
    g = (lambda k: row.get(k)) if isinstance(row, dict) else (lambda k: getattr(row, k, None))
    dt, ds = exit_levels(th)
    tp, sl = _fin(g('entry_exh_tp_pct')), _fin(g('entry_exh_sl_pct'))
    return (tp if tp is not None and 0 < tp <= 51 else dt), (sl if sl is not None and 0 < sl <= 15 else ds)


def max_hold_minutes(th) -> int:
    return int(round(encore_short_params(th)['max_hold_h'] * 60))


def revert_gate(pcts) -> Tuple[str, str]:
    """🔒 (DL 870) the first 10 closed fills (opened order) average < 0 → REVIEW, alert only. (status, text). Pure."""
    xs = [x for x in (_fin(p) for p in (pcts or [])) if x is not None]
    if len(xs) < GATE_N:
        return "PENDING", f"🔒 review alert (DL 870): {len(xs)} / {GATE_N} closed trades — average below 0 at {GATE_N} → full review"
    first = xs[:GATE_N]
    avg, wr = sum(first) / GATE_N, 100.0 * sum(1 for x in first if x > 0) / GATE_N
    if avg < 0:
        return "REVIEW", f"🔴 REVIEW ALERT (DL 870): first {GATE_N} trades {wr:.0f} % wins · average {avg:+.2f} % — full review (alert only)"
    return "KEEP", f"🟢 gate passed (DL 870): first {GATE_N} trades {wr:.0f} % wins · average {avg:+.2f} %"
