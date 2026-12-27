"""🔁💰 ENCORE_LONG (2026-12-01, DECISION_LOG 677 — operator-approved PAPER run, DECLARED OVERRIDE: the first unseen read was MIXED) — pure rules.

After a WILLY_HT setup has touched +6 % net before −4 % net (within 24 h) the coin is bought AGAIN, as its own sleeve, when it keeps running:
  ① setup = an HT order that sold at its +6 take profit (kind REAL) or a setup HT's own entry FILTERS refused whose price did the same (kind REFUSED);
  ② the first finished 5m candle (≥ 5 min after the touch, ≤ 24 h) that closes ≥ +10 % above HT's entry price — one try per setup;
  ③ the coin's last 24 h quote volume ≥ $130M;
  ④ CHURN skip: market buys ≤ 50.3 % of the 24 h quote volume AND 24 h volume > 1.613 × its 7-day daily mean → no trade (found on 2025–26, confirmed once on
     2021–24: family p 0.082 on all turnover classes, 0.30 on turnover ≥ 1 or unknown alone; DEV family p 0.81);
  ⑤ LONG at market, −10 % net stop, trail = best price − 5 × ATR(1h) (mean true range of the last 14 closed hours, refreshed each hour — the line may widen again,
     exactly as tested), 5 days. The open-interest exit (coins down ≥ 8 % in 4 h once the best gain is ≥ +100 %) is OFF (operator 12-01: "we want to catch the EVAAs"):
     SHADOW only — the moment it would have sold and the net % there are stamped on the order (encore_oi_shadow_at / _pnl).
  ⑥ 🕐 (DECISION_LOG 848) a LOSING trade is sold at market when an hourly candle closes below its EMA20 (1h) — see ema_line / ema_exit; the −10 % stop stays behind it.
Evidence (reports/ENCORE_OOS_2026-12-01.md · ENCORE_FINAL_2026-12-01.csv; turnover ≥ 1, after ③ ④, one position per coin, this exit): 2025–26 109 · 33 % · +10.4
(without best 3 +4.7; in-sample) · 2021-12 → 2024-12 48 · 50 % · +6.5 (+3.3) — optimistic: CHURN was confirmed on those same rows (first unseen look, before it: 54 ·
+5.0, +2.1); + unknown supply 158 · +2.4 (+0.7). Setups HT's filters refused 80 · +5.2 (+0.6) / 42 · +4.6 (+1.6). Giants carry it; losing streaks ≥ 10.
Every helper is total: bad input → a fail-closed answer, never an exception."""
import math
from typing import Dict, Optional, Tuple

ENCORE_LONG = "ENCORE_LONG"
ENCORE_CLASS = (ENCORE_LONG,)

MIN_MS, M5_MS, HOUR_MS, DAY_MS = 60_000, 300_000, 3_600_000, 86_400_000
FEE_T, FEE_M = 0.05, 0.02                # % per side — the study's costs: HT's +6 / −4 touch levels are the same ruler as the backtest and scout 668 / 677
HT_TP, HT_SL, HT_HOLD_MS = 6.0, 4.0, 24 * HOUR_MS
TOUCH_OVER = 1.0005                      # a resting +6 sale needs 0.05 % through (the study)
WAIT_MIN_MS, WAIT_MAX_MS = 5 * MIN_MS, 24 * HOUR_MS
ENTRY_MAX_LATE_S = 60                    # the order must start ≤ this long after the trigger candle closed (the study bought the next 1m open)
ATR_N = 14
OI_WIN_MS, OI_TOL_MS, OI_LAG_MAX_MS = 4 * HOUR_MS, 15 * MIN_MS, 30 * MIN_MS
HT_FILTERS = ("WILLY_FAILED_SPIKE", "WILLY_HT_FAILED_SPIKE", "WILLY_HT_NEAR_HIGH", "WILLY_HT_BURST_REJECTION", "WILLY_HT_PREMIUM_GAP", "WILLY_HT_FLAT_QUIET")   # 🫧 (804) premium gap · 🌫 (850) flat quiet = HT entry filters too

DEFAULTS = dict(up=10.0, min_vol=130e6, churn_taker=0.503, churn_vol=1.613, stop=10.0, atr_k=5.0, oi_gain=100.0, oi_drop=0.0, max_hold_h=120.0, invest=0.75, lev=0.25, fade_gain=30.0, ema_h=20.0)
FIELDS = dict(up='encore_up_pct', min_vol='encore_min_vol_usd', churn_taker='encore_churn_taker_max', churn_vol='encore_churn_vol_mult', stop='encore_stop_pct',
              atr_k='encore_atr_trail_mult', oi_gain='encore_oi_exit_min_gain_pct', oi_drop='encore_oi_exit_drop_pct', max_hold_h='encore_max_hold_hours',
              invest='encore_invest_mult', lev='encore_lev_mult', fade_gain='encore_fade_exit_min_gain_pct', ema_h='encore_ema_exit_hours')
_RANGES = dict(up=("a number > 6 and ≤ 100 (% above HT's entry)", lambda x: 6 < x <= 100), min_vol=("a number ≥ 0 (USD)", lambda x: x >= 0),
               churn_taker=("a number ≥ 0 and < 1 (market-buy share; 0 = skip rule off)", lambda x: 0 <= x < 1),
               churn_vol=("a number > 0 and ≤ 20 (× the 7-day daily mean)", lambda x: 0 < x <= 20),
               stop=("a number > 0 and ≤ 15 (net %)", lambda x: 0 < x <= 15), atr_k=("a number ≥ 1 and ≤ 20", lambda x: 1 <= x <= 20),
               oi_gain=("a number ≥ 0 and ≤ 1000 (%)", lambda x: 0 <= x <= 1000), oi_drop=("a number ≥ 0 and < 100 (%; 0 = the exit is off)", lambda x: 0 <= x < 100),
               max_hold_h=("a number > 0 and ≤ 240 (hours)", lambda x: 0 < x <= 240),
               invest=("a number > 0 and ≤ 1", lambda x: 0 < x <= 1.0), lev=("a number > 0 and ≤ 1", lambda x: 0 < x <= 1.0),
               fade_gain=("0 (the buyers-fade exit is off) or a number ≥ 10 and ≤ 1000 (% best price gain)", lambda x: x == 0 or 10 <= x <= 1000),
               ema_h=("0 (the hourly EMA exit is off) or a whole number ≥ 10 and ≤ 100 (hours)", lambda x: x == 0 or (10 <= x <= 100 and x == int(x))))

REAL, REFUSED_KIND = "REAL", "REFUSED"
WAIT_TOUCH, WAIT_UP, ST_OPENED, ST_BLOCKED, ST_REFUSED, ST_ENDED = "WAIT_TOUCH", "WAIT_UP", "OPENED", "BLOCKED", "REFUSED", "ENDED"
ACTIVE = (WAIT_TOUCH, WAIT_UP)
B_NO_DATA, B_VOL, B_CHURN, B_PAIR_HELD, B_LATE, B_BOOK_FULL, B_OPEN_REFUSED = ("ENC_NO_DATA", "ENC_VOL24_LOW", "ENC_CHURN", "ENC_PAIR_HELD", "ENC_LATE", "ENC_BOOK_FULL",
                                                                               "ENC_OPEN_REFUSED")
E_STOP, E_TIME, E_NO_UP, E_HT_OTHER, E_OLD = "NO_TOUCH_STOP", "NO_TOUCH_TIME", "NO_UP10", "HT_NOT_TP", "EXPIRED"
R_STOP, R_TRAIL, R_OI, R_TIME = "STOP_LOSS", "ENCORE_TRAIL", "ENCORE_OI", "MAX_HOLD_TIME"
R_FADE = "ENCORE_FADE"                   # 🫗 (DL 689) the buyers-fade exit
R_EMA = "ENCORE_EMA"                     # 🕐 (DL 848) a losing trade whose hourly candle closed below its EMA20
EMA_BARS = 400                           # closed 1h bars read (the study's history; the EMA's start no longer matters)
# 🫗 (DL 689) buyers-fade exit — the DL 677 frozen cell cvd_div@30 (scripts/ENCORE_EXIT_2026-12-01.py, confirmed on 2021–24 unseen +0.53 p 0.05), read on each 15m close
FADE_NEW_HIGH_MIN, FADE_WIN_MIN, FADE_CLOSE_BACK_MIN, FADE_MIN_HELD_MIN = 15, 240, 720, 30
FADE_BARS = FADE_CLOSE_BACK_MIN + 1      # 1m bars needed (≤ 1000 fetched)


def _fin(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def encore_enabled(th) -> bool:
    return getattr(th, 'encore_long_enabled', False) is True


def refused_kind_on(th) -> bool:
    return getattr(th, 'encore_include_refused', True) is True


def encore_params(th) -> Dict[str, float]:
    """the values the engine USES: each config field when inside its range, else the frozen value (a bad value never widens the rule)."""
    out = {}
    for k, d in DEFAULTS.items():
        v = _fin(getattr(th, FIELDS[k], d))
        out[k] = v if (v is not None and _RANGES[k][1](v)) else d
    return out


def encore_config_errors(th, base_leverage=20.0) -> list:
    """PUT /api/config refusals for the ENCORE fields (DECISION_LOG 677); the stop's exchange backstop at the sleeve's leverage must sit outside it."""
    errs = []
    for k in ('encore_long_enabled', 'encore_include_refused'):
        if not isinstance(getattr(th, k, True), bool):
            errs.append(f"{k} must be true or false")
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
            bk = order_backstop_pct(th, ENCORE_LONG, leverage=lev)
            if bk - vals['stop'] < MANUAL_BACKSTOP_MIN_GAP_PCT - 1e-9:
                errs.append(f"encore_stop_pct {vals['stop']:g} % is too wide for ENCORE_LONG at {lev}×: its exchange backstop ({bk:g} %, capped by liquidation) must "
                            f"sit ≥ {MANUAL_BACKSTOP_MIN_GAP_PCT:g} % beyond it — lower encore_lev_mult")
        except Exception:
            errs.append("encore_stop_pct: the backstop distance could not be checked")
    return errs


# ── the setup ────────────────────────────────────────────────────────────────

def sold_at_tp(close_reason, tp_target) -> bool:
    """an HT order that sold at its own +6 take profit: the close reason and the row's target (the booked % carries funding — never used). Pure."""
    t = _fin(tp_target)
    return str(close_reason or "").split(" ")[0] in ("FRENZY_TP", "TP") and t is not None and abs(t - HT_TP) < 0.05


def skips_reentry_wait(last_strategy, close_reason, tp_target) -> bool:
    """⏳ (DECISION_LOG 843) True = the coin's last bot trade was an HT order sold at its own +6 target → ENCORE may buy at once, without the
    same-pair re-entry wait (it is built to buy again after exactly that sale). Any other last close → the wait stays. Pure."""
    return last_strategy == "FRENZY_WILLY_HT" and sold_at_tp(close_reason, tp_target)


def refused_lines_ok(lines) -> bool:
    """a blocked HT row counts only when HT's own entry FILTERS refused it (never a funding / depth / lateness refusal). Pure."""
    ln = [x.strip() for x in str(lines or "").replace("|", "+").split("+") if x.strip()]
    return bool(ln) and all(x in HT_FILTERS for x in ln)


def touch_levels(E) -> Tuple[float, float]:
    """(the 1m high that proves HT's +6 sale, the 1m low that is its −4 stop) for an entry at E."""
    return E * (100 + HT_TP + FEE_T) / (100 - FEE_M) * TOUCH_OVER, E * (100 - HT_SL + FEE_T) / (100 - FEE_T)


def up_pct_level(E, th) -> float:
    return E * (1 + encore_params(th)['up'] / 100.0)


def walk_touch(bars, start_ms, E) -> Tuple[str, Optional[int]]:
    """HT's +6 / −4 / 24 h walk on CLOSED 1m bars [open ms, o, h, l, c] from start_ms (a minute), stop first inside a bar → (WAIT_TOUCH, None) · (WAIT_UP, touch
    minute) · (E_STOP, minute) · (E_TIME, None). Pure."""
    hi, lo = touch_levels(E)
    end = int(start_ms) + HT_HOLD_MS
    last = None
    for b in bars or ():
        t = int(b[0])
        if t < int(start_ms) or t >= end:
            continue
        last = t
        if float(b[3]) <= lo:
            return E_STOP, t
        if float(b[2]) >= hi:
            return WAIT_UP, t
    if last is not None and last >= end - MIN_MS:
        return E_TIME, None
    return WAIT_TOUCH, None


def walk_up(bars, touch_ms, E, th) -> Tuple[str, Optional[int]]:
    """the first 5m candle (its last 1m bar > 4 bars after the touch minute, < 24 h after it) closing ≥ +up % → ("UP", decision ms = the candle's close) ·
    (WAIT_UP, None) · (E_NO_UP, None). CLOSED 1m bars. Pure — the study's trigger (scripts/HT_TREND_EXIT_2026-11-30.py trig)."""
    t0 = int(touch_ms) // MIN_MS * MIN_MS
    lvl = up_pct_level(E, th)
    last = None
    for b in bars or ():
        t = int(b[0])
        if t <= t0 + 4 * MIN_MS:
            continue
        if t >= t0 + WAIT_MAX_MS:
            return E_NO_UP, None
        last = t
        if (t + MIN_MS) % M5_MS == 0 and float(b[4]) >= lvl:
            return "UP", t + MIN_MS
    if last is not None and last >= t0 + WAIT_MAX_MS - MIN_MS:
        return E_NO_UP, None
    return WAIT_UP, None


# ── the decision ─────────────────────────────────────────────────────────────

def features(rows5, T) -> Dict:
    """rows5 = raw 5m klines (open ms, o, h, l, c, v, close ms, quote volume, n, taker base, taker quote …) covering the 7 days before T (a 5m close) → close,
    vol24 ($, 288 bars), taker24 (market-buy share), vol24_7d (24 h ÷ the 7-day daily mean, the sum over what exists ÷ 7 like the study), n24. Missing → NaN-free None."""
    T = int(T)
    by = {}
    for r in rows5 or ():
        try:
            t = int(r[0])
            q, tb, c = float(r[7]), float(r[10]), float(r[4])
        except (TypeError, ValueError, IndexError):
            continue
        if T - 7 * DAY_MS <= t <= T - M5_MS and math.isfinite(q) and math.isfinite(tb):
            by[t] = (q, tb, c)
    d = [by[t] for t in range(T - DAY_MS, T, M5_MS) if t in by]
    out = dict(n24=len(d), n7=len(by), close=None, vol24=None, taker24=None, vol24_7d=None)
    if T - M5_MS in by:
        out['close'] = by[T - M5_MS][2]
    if len(d) >= 280:                                           # ≥ 23 h 20 of real bars (a coin with gaps trades nothing in them)
        v = sum(x[0] for x in d)
        w = sum(x[0] for x in by.values())
        out['vol24'] = v
        out['taker24'] = (sum(x[1] for x in d) / v) if v > 0 else None
        out['vol24_7d'] = (v / (w / 7.0)) if w > 0 else None
    return out


def decide(f, th) -> Tuple[bool, Optional[str], str]:
    """③ volume floor · ④ CHURN skip. Unreadable → blocked (fail-closed)."""
    p = encore_params(th)
    v, tk, r, c = (_fin((f or {}).get(k)) for k in ('vol24', 'taker24', 'vol24_7d', 'close'))
    if None in (v, tk, r, c):
        return False, B_NO_DATA, "24 h / 7-day volume unreadable (fail-closed)"
    if v < p['min_vol']:
        return False, B_VOL, f"24 h volume ${v / 1e6:.1f}M < ${p['min_vol'] / 1e6:g}M"
    if p['churn_taker'] > 0 and tk <= p['churn_taker'] and r > p['churn_vol']:
        return False, B_CHURN, f"CHURN: market buys {tk * 100:.1f} % ≤ {p['churn_taker'] * 100:.1f} % and volume {r:.2f} × its week > {p['churn_vol']:g} ×"
    return True, None, f"24 h volume ${v / 1e6:.0f}M · market buys {tk * 100:.1f} % · {r:.2f} × its week"


def atr1h(rows1h, T, n=ATR_N) -> Optional[float]:
    """mean true range (price) of the last n hours CLOSED at T (raw or plain klines). None = fewer than n + 1 closed hours, or a gap in them. Pure."""
    h = []
    for r in rows1h or ():
        try:
            t, hi, lo, c = int(r[0]), float(r[2]), float(r[3]), float(r[4])
        except (TypeError, ValueError, IndexError):
            continue
        if t + HOUR_MS <= int(T):
            h.append((t, hi, lo, c))
    h.sort()
    h = h[-(n + 1):]
    if len(h) < n + 1 or any(h[i + 1][0] - h[i][0] != HOUR_MS for i in range(n)) or int(T) - (h[-1][0] + HOUR_MS) >= 2 * HOUR_MS:
        return None
    tr = [max(b[1] - b[2], abs(b[1] - a[3]), abs(b[2] - a[3])) for a, b in zip(h, h[1:])]
    v = sum(tr) / n
    return v if math.isfinite(v) and v > 0 else None


def oi_drop_pct(rows, now_ms) -> Optional[float]:
    """rows of /futures/data/openInterestHist (5m) → the 4 h change of open interest in COINS, % (negative = positions closing), newest snapshot ≤ now (the study's vision rows carry their period's
    OPEN as label, so its "≤ now − 5 min" is the same snapshot — DL 614). None = unreadable."""
    r = []
    for x in rows or ():
        try:
            r.append((int(x['timestamp']), float(x['sumOpenInterest'])))
        except (TypeError, ValueError, KeyError):
            continue
    r = sorted(x for x in r if x[0] <= int(now_ms) and x[1] > 0)
    if not r or int(now_ms) - r[-1][0] > OI_LAG_MAX_MS:
        return None
    t1, o1 = r[-1]
    b = [x for x in r if x[0] <= t1 - OI_WIN_MS]
    if not b or (t1 - OI_WIN_MS) - b[-1][0] > OI_TOL_MS:
        return None
    return (o1 / b[-1][1] - 1) * 100.0


# ── the exit ─────────────────────────────────────────────────────────────────

def peak_price(entry_px, qty, entry_fee, peak_pnl, taker_rate) -> Optional[float]:
    """the best price behind peak_pnl (net %, taker exit — the engine's own formula inverted); never below the entry. Pure."""
    e, q, f, p, t = (_fin(x) for x in (entry_px, qty, entry_fee or 0.0, peak_pnl or 0.0, taker_rate))
    if not (e and e > 0 and q and q > 0) or f is None or t is None or t >= 1:
        return None
    if p is None or p <= 0:
        return e
    return max(e, (e * (1 + p / 100.0) + f / q) / (1 - t))


def encore_exit_for(entry_px, price, qty, entry_fee, pnl_pct, peak_pnl, held_minutes, th, atr=None, oi_exit=False, taker_rate=0.00045) -> Tuple[bool, str, Optional[float]]:
    """(close, reason, line as net %): pnl ≤ −stop → STOP_LOSS · price ≤ best − k × ATR(1h) → ENCORE_TRAIL · the pass's exit flag → ENCORE_OI / ENCORE_FADE / ENCORE_EMA
    (oi_exit = True or the reason string; 🕐 ENCORE_EMA sells only while the price is under the entry — never a trade in profit) · 5 days → MAX_HOLD_TIME.
    No readable ATR → the stop alone protects (the trail can only be tighter or wider than it, never instead of it)."""
    p = encore_params(th)
    try:
        pnl = float(pnl_pct)
        if pnl <= -p['stop'] + 1e-9:
            return True, R_STOP, -p['stop']
        a, px, e = _fin(atr), _fin(price), _fin(entry_px)
        pk = peak_price(entry_px, qty, entry_fee, max(float(peak_pnl or 0.0), pnl), taker_rate)
        if a and a > 0 and pk and px and px > 0 and e:
            ln = pk - p['atr_k'] * a
            if ln > 0 and px <= ln:
                return True, R_TRAIL, (ln / e - 1) * 100.0
        if oi_exit == R_EMA:
            if px and e and 0 < px < e:
                return True, R_EMA, pnl
        elif oi_exit:
            return True, (oi_exit if oi_exit in (R_OI, R_FADE) else R_OI), pnl
        if held_minutes is not None and float(held_minutes) >= p['max_hold_h'] * 60.0:
            return True, R_TIME, pnl
        return False, R_TIME, -p['stop']
    except (TypeError, ValueError):
        return False, R_TIME, None


def oi_armed(entry_px, qty, entry_fee, peak_pnl, taker_rate, th) -> bool:
    """the open-interest exit (or its shadow) is read only once the best PRICE gain reached encore_oi_exit_min_gain_pct."""
    p = encore_params(th)
    pk, e = peak_price(entry_px, qty, entry_fee, peak_pnl, taker_rate), _fin(entry_px)
    return bool(pk and e and (pk / e - 1) * 100.0 >= p['oi_gain'])


def fade_armed(entry_px, qty, entry_fee, peak_pnl, taker_rate, th) -> bool:
    """🫗 (DL 689) the buyers-fade read is worth its 1m fetch: on, and the order's best price (ticks) is within 5 points of the gain level (the rule itself reads the
    1m highs, which can sit above the tick best)."""
    p = encore_params(th)
    pk, e = peak_price(entry_px, qty, entry_fee, peak_pnl, taker_rate), _fin(entry_px)
    return bool(p['fade_gain'] > 0 and pk and e and (pk / e - 1) * 100.0 >= p['fade_gain'] - 5.0)   # (689 deep) 5 points of room: the 1m high can sit above the tick best


def oi_exit(drop_pct, th) -> bool:
    d, p = _fin(drop_pct), encore_params(th)
    return p['oi_drop'] > 0 and d is not None and d <= -p['oi_drop'] + 1e-9


def oi_shadow(drop_pct) -> bool:
    d = _fin(drop_pct)
    return d is not None and d <= -OI_SHADOW_DROP + 1e-9


def buyers_fade(rows1m, T, entry_px, opened_ms, th) -> Tuple[bool, Optional[Dict]]:
    """🫗 (DL 689) the buyers-fade exit on the 15m close T (ms) — the study's cell cvd_div@30 (scripts/ENCORE_EXIT_2026-12-01.py), bar for bar, on the last CLOSED
    1m bar (closing at T): ① held ≥ 30 min · ② best HIGH since the entry minute (incl. that bar) ≥ encore_fade_exit_min_gain_pct above the entry (0 = OFF) · ③ that
    best was set in the last 15 bars (a strictly higher high than every bar before them; the entry price counts) · ④ close > the close 720 bars earlier ·
    ⑤ net market buying (2 × taker-buy quote − quote volume) of the previous 4 h > 0 and of the last 4 h < half of it.
    rows1m = raw 1m klines (open ms, o, h, l, c, v, close ms, quote vol, n, taker-buy base, taker-buy QUOTE), contiguous, from the entry minute (or earlier) to T and
    ≥ 721 bars. → (fire, readings); (False, None) = unreadable / too few bars / off — fails closed (the trail and the stop stay). Pure."""
    try:
        g = encore_params(th)['fade_gain']
        E, T, t0 = _fin(entry_px), int(T), int(opened_ms)
        if g <= 0 or not E or E <= 0 or T - (t0 - t0 % MIN_MS) < FADE_MIN_HELD_MIN * MIN_MS:   # (689 deep) held counted from the entry MINUTE, as the study
            return False, None
        b = sorted({int(r[0]): (int(r[0]), float(r[2]), float(r[4]), float(r[7]), float(r[10])) for r in rows1m or () if int(r[0]) + MIN_MS <= T}.values())
        if len(b) < FADE_BARS or b[-1][0] + MIN_MS != T or b[0][0] > t0 - t0 % MIN_MS or any(b[i + 1][0] - b[i][0] != MIN_MS for i in range(len(b) - 1)):
            return False, None
        nb = FADE_NEW_HIGH_MIN
        since = [x for x in b if x[0] + MIN_MS > t0]                          # from the entry minute (the study: bar q onward)
        last15 = max(x[1] for x in since[-nb:])
        before = max([E] + [x[1] for x in since[:-nb]])                     # the best BEFORE the last 15 bars (the entry price counts)
        gain = (max(before, last15) / E - 1) * 100.0
        new_high = last15 > before
        net = lambda xs: sum(2 * x[4] - x[3] for x in xs)
        n4, p4 = net(b[-FADE_WIN_MIN:]), net(b[-2 * FADE_WIN_MIN:-FADE_WIN_MIN])
        up12 = b[-1][2] > b[-1 - FADE_CLOSE_BACK_MIN][2]
        d = dict(gain=round(gain, 2), new_high=new_high, up12=up12, net4h=round(n4, 0), prev4h=round(p4, 0), close=b[-1][2])
        return bool(gain >= g and new_high and up12 and p4 > 0 and n4 < 0.5 * p4), d
    except (TypeError, ValueError, IndexError):
        return False, None


def ema_line(rows1h, T, n) -> Tuple[Optional[float], Optional[float]]:
    """🕐 (DL 848) (close, EMA n) of the last hourly candle, the one closing at T (ms, a full hour), from raw 1h klines — closed bars only. The EMA is the plain one
    (weight 2 / (n + 1), started on the first bar given), as the study. (None, None) = unreadable, fewer than n + 1 hours, or the last candle is not there. Pure."""
    try:
        n, T = int(n), int(T)
        b = sorted({int(r[0]): float(r[4]) for r in rows1h or () if int(r[0]) + HOUR_MS <= T}.items())
        if n < 1 or len(b) < n + 1 or b[-1][0] + HOUR_MS != T or not all(math.isfinite(c) and c > 0 for _, c in b):
            return None, None
        k, e = 2.0 / (n + 1), b[0][1]
        for _, c in b[1:]:
            e += k * (c - e)
        return b[-1][1], e
    except (TypeError, ValueError, IndexError):
        return None, None


def ema_exit(close, ema, entry_px) -> bool:
    """🕐 (DL 848) the hourly candle closed below its EMA AND below the entry price. Unreadable → False (the stop and the trail stay). Pure."""
    c, m, e = _fin(close), _fin(ema), _fin(entry_px)
    return bool(c and m and e and c < m and c < e)


def max_hold_minutes(th) -> int:
    return int(round(encore_params(th)['max_hold_h'] * 60))


# ── the revert alert (never switches anything) ───────────────────────────────
GATE_N, GATE_SUM = 15, -60.0
OI_SHADOW_DROP = 8.0                     # the shadow's frozen drop (the exit's own value when it is switched on)


def revert_gate(fills) -> Tuple[str, str]:
    """fills = [(opened_at, net %)] of CLOSED bot fills (operator-closed out), any order. First moment of: 15 fills OR Σ ≤ −60 points → average ≤ 0 = REVIEW (flag
    only), else KEEP at 15. Both averages (with / without the best fill) shown."""
    x = [(a, _fin(b)) for a, b in fills or ()]
    x = [v for a, v in sorted((q for q in x if q[0] is not None and q[1] is not None), key=lambda q: q[0])]
    if not x:
        return "COLLECTING", f"⏳ 0/{GATE_N} closed — REVIEW if the average ≤ 0 at {GATE_N} fills, or Σ ≤ {GATE_SUM:g} % earlier (alert only)"

    def txt(n):
        s = x[:n]
        wo = (sum(s) - max(s)) / (n - 1) if n > 1 else float('nan')
        return f"{n} fills · {sum(v > 0 for v in s) / n * 100:.0f} % wins · avg {sum(s) / n:+.2f} % · without best {wo:+.2f} · Σ {sum(s):+.1f}"
    s = 0.0
    for i, v in enumerate(x, 1):
        s += v
        if s <= GATE_SUM and i < GATE_N:
            return "REVIEW", f"⚠ Σ ≤ {GATE_SUM:g} % at fill {i}: {txt(i)} → operator review (alert only) · now {txt(len(x))}"
        if i == GATE_N:
            ok = s / i > 0
            return ("KEEP" if ok else "REVIEW"), f"{'✅ average > 0' if ok else '⚠ average ≤ 0 → operator review (alert only)'} at {GATE_N}: {txt(GATE_N)} · now {txt(len(x))}"
    return "COLLECTING", f"⏳ {len(x)}/{GATE_N}: {txt(len(x))}"
