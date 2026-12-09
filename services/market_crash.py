"""🌋 MARKET_CRASH — the long sleeves' crash guard (DECISION_LOG 693, operator 2026-12-09 at the B28 review: "entering LONG during a crash makes
no sense at all" · "how you define crash! not only with one variable" · "yes build it").

A crash is several things at once — fast, still under pressure, inside a bear market, and either disorderly or market-wide. ON at time t when,
on the bars CLOSED before t (no look-ahead):
  ① SPEED     BTC 1h close ≥ drop % (5) below the highest BTC 1h high of the last `hours` (24) hours
  ② PRESSURE  BTC 1h close below its 1h EMA `ema` (50)
  ③ BEAR      BTC daily EMA50 < daily EMA200 (closed days)
  ④ PANIC     BTC 24 h realised volatility (std of the last 24 1h log returns × √24) ≥ `panic` (2) × its median over the last 720 hours
  ⑤ BROAD     ETH 1h close ≥ `eth_drop` % (5) below its own 24 h high
  CRASH = ① ∧ ② ∧ ③ ∧ (④ ∨ ⑤).
While ON, no NEW entry for FRENZY_WILLY, FRENZY_WILLY_HT and ENCORE_LONG (shorts and open positions untouched). Unreadable → None → the caller
FAILS OPEN (the entry proceeds, counted MARKET_CRASH_UNREAD), like every other guard.

Evidence (reports/BATCH28_REVIEW_2026-12-09_data, scripts/BATCH28_CRASH_MULTI_2026-12-09.py): ON 1.8 % of hours, 34 windows since 2025-11 (never in a
bull market). Blocked: HT backtest 2025–26 6 · 33 % · −0.74 (1 of 5 windows +) · HT real 8 · 0 % · −3.96 · WILLY real 6 · 67 % · −1.01 · ENCORE
real 2 · −10.18; WILLY's 2026 backtest on its OLD +1.25 exit disagrees (26 · +0.49). B28 all longs +2.00 → +4.05 %/day, max DD −28.7 → −3.7 %
(in-sample, 30–50 % haircut). Declared override (window N below the locked bar). PURE — no I/O.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

HOUR, DAY = 3_600_000, 86_400_000
B_CRASH = "MARKET_CRASH"
B_UNREAD = "MARKET_CRASH_UNREAD"
SLEEVES = ("FRENZY_WILLY", "FRENZY_WILLY_HT", "ENCORE_LONG")
DEFAULTS = dict(enabled=True, drop=5.0, hours=24, ema=50, panic=2.0, eth_drop=5.0)
FIELDS = dict(enabled='market_crash_guard_enabled', drop='market_crash_btc_drop_pct', hours='market_crash_drop_hours',
              ema='market_crash_btc_ema', panic='market_crash_panic_mult', eth_drop='market_crash_eth_drop_pct')
VOL_N, VOL_MED_H, D_FAST, D_SLOW = 24, 720, 50, 200


def params(th) -> Dict:
    """the live settings (a missing / bad value → the default). Pure."""
    out = {}
    for k, d in DEFAULTS.items():
        v = getattr(th, FIELDS[k], d) if th is not None else d
        if k == 'enabled':
            out[k] = v is True
            continue
        try:
            v = float(v)
            out[k] = v if math.isfinite(v) else d
        except (TypeError, ValueError):
            out[k] = d
    out['hours'] = int(round(out['hours'])); out['ema'] = int(round(out['ema']))
    return out


def config_errors(th) -> List[str]:
    """the UI / save validation (empty = ok). Pure."""
    p, e = params(th), []
    if not (1.0 <= p['drop'] <= 50.0): e.append("market_crash_btc_drop_pct must be 1–50")
    if not (2 <= p['hours'] <= 168): e.append("market_crash_drop_hours must be 2–168")
    if not (5 <= p['ema'] <= 400): e.append("market_crash_btc_ema must be 5–400")
    if not (1.0 <= p['panic'] <= 10.0): e.append("market_crash_panic_mult must be 1–10")
    if not (1.0 <= p['eth_drop'] <= 50.0): e.append("market_crash_eth_drop_pct must be 1–50")
    return e


def _closed(rows, step, now_ms) -> List[Tuple[int, float, float]]:
    """[(open ms, high, close)] of the bars CLOSED at now_ms, sorted, de-duplicated; bad rows dropped. Pure."""
    out = {}
    for r in rows or []:
        try:
            t, h, c = int(r[0]), float(r[2]), float(r[4])
        except (TypeError, ValueError, IndexError):
            continue
        if t + step <= int(now_ms) and h > 0 and c > 0 and math.isfinite(h) and math.isfinite(c):
            out[t] = (t, h, c)
    return [out[k] for k in sorted(out)]


def _ema(xs: Sequence[float], n: int) -> float:
    a, e = 2.0 / (n + 1.0), float(xs[0])
    for x in xs[1:]:
        e = a * float(x) + (1.0 - a) * e
    return e


def _contig(bars, step) -> bool:
    return all(bars[i + 1][0] - bars[i][0] == step for i in range(len(bars) - 1))


def state(btc_1h, eth_1h, btc_1d, now_ms, th) -> Tuple[Optional[bool], Dict, str]:
    """(on: True / False / None-unreadable, readings, reason). The switch is NOT checked here (the caller does — params(th)['enabled']).
    BTC 1h needs ≥ VOL_MED_H + VOL_N + 1 closed contiguous bars, ETH 1h ≥ hours, BTC 1d ≥ D_SLOW + 20 closed days. Never raises."""
    try:
        p = params(th)
        H = p['hours']
        b = _closed(btc_1h, HOUR, now_ms)
        e = _closed(eth_1h, HOUR, now_ms)
        d = _closed(btc_1d, DAY, now_ms)
        need_b = max(VOL_MED_H + VOL_N + 1, H, p['ema'] * 3)
        if len(b) < need_b or len(e) < H or len(d) < D_SLOW + 20:
            return None, dict(n_btc_1h=len(b), n_eth_1h=len(e), n_btc_1d=len(d)), "market data too short (fail-open)"
        b = b[-(VOL_MED_H + VOL_N + 1 + 600):]
        if not (_contig(b[-(VOL_MED_H + VOL_N + 1):], HOUR) and _contig(e[-H:], HOUR)):
            return None, {}, "market data has a gap (fail-open)"
        if int(now_ms) - b[-1][0] > 3 * HOUR or int(now_ms) - e[-1][0] > 3 * HOUR or int(now_ms) - d[-1][0] > 3 * DAY:
            return None, {}, "market data stale (fail-open)"
        c = [x[2] for x in b]
        bc = c[-1]
        hi = max(x[1] for x in b[-H:])
        off = (bc / hi - 1.0) * 100.0
        ema = _ema(c, p['ema'])
        dc = [x[2] for x in d]
        f, s = _ema(dc, D_FAST), _ema(dc, D_SLOW)
        lr = [math.log(c[i] / c[i - 1]) for i in range(1, len(c))]
        vols = []
        for i in range(VOL_N, len(lr) + 1):
            w = lr[i - VOL_N:i]; m = sum(w) / VOL_N
            vols.append(math.sqrt(sum((x - m) ** 2 for x in w) / (VOL_N - 1)) * math.sqrt(24.0))
        v_now = vols[-1]
        med = sorted(vols[-VOL_MED_H:])
        n = len(med); v_med = (med[n // 2] if n % 2 else (med[n // 2 - 1] + med[n // 2]) / 2.0)
        ec = e[-1][2]; ehi = max(x[1] for x in e[-H:]); eoff = (ec / ehi - 1.0) * 100.0
        c1, c2, c3 = off <= -p['drop'], bc < ema, f < s
        c4 = v_med > 0 and v_now >= p['panic'] * v_med
        c5 = eoff <= -p['eth_drop']
        on = bool(c1 and c2 and c3 and (c4 or c5))
        rd = dict(btc_off24_pct=round(off, 3), btc_close=bc, btc_ema=round(ema, 2), btc_1d_ema50=round(f, 2), btc_1d_ema200=round(s, 2),
                  vol24=round(v_now, 5), vol_med30=round(v_med, 5), vol_ratio=(round(v_now / v_med, 3) if v_med > 0 else None),
                  eth_off24_pct=round(eoff, 3), c_speed=c1, c_pressure=c2, c_bear=c3, c_panic=c4, c_broad=c5,
                  bar_ms=int(b[-1][0]) + HOUR)
        why = (f"BTC {off:+.1f} % vs its {H} h high ({'≤' if c1 else '>'} −{p['drop']:g}) · {'below' if c2 else 'above'} its 1h EMA{p['ema']} · daily "
               f"EMA50 {'<' if c3 else '≥'} EMA200 · vol ×{(v_now / v_med if v_med > 0 else float('nan')):.2f} (panic ≥ ×{p['panic']:g}: {'yes' if c4 else 'no'}) · "
               f"ETH {eoff:+.1f} % ({'≤' if c5 else '>'} −{p['eth_drop']:g})")
        return on, rd, ("CRASH — " if on else "no crash — ") + why
    except Exception as ex:   # never raises: an internal error fails open, counted
        return None, {}, f"crash judge error {type(ex).__name__} (fail-open)"


def stamps(on, rd) -> Dict:
    """the entry stamps every fill carries (None when unread). Pure."""
    rd = rd or {}
    return dict(entry_mkt_crash=(None if on is None else (1.0 if on else 0.0)),
                entry_mkt_crash_btc_off24_pct=rd.get('btc_off24_pct'), entry_mkt_crash_eth_off24_pct=rd.get('eth_off24_pct'),
                entry_mkt_crash_vol_ratio=rd.get('vol_ratio'))
