"""🎯 (DECISION_LOG 817, operator 2026-12-23) the exits of the ACTIVE sleeves, offered by name to a 🖐 manual / 📥 imported position.

Pure rules, no I/O. ONE function (plan) turns a sleeve's saved settings + the coin's readings into the levels the row will run; the import, the
manual entry, the edit of an open trade AND the text on the screen all come from it, so what is shown is what runs.

  HT · EXH · DIST  LINES: a stop and a take profit decided when the exit is picked and stored on the row (pattern_fixed_sl_pct / _tp_pct, P&L %
                   net of fees) → the manual Custom path runs them (resting maker TP included). EXH / DIST levels are PRICE distances from the
                   entry (min(N × ATR(15m), cap)), converted to the net unit.
  WILLY            services.frenzy.frenzy_willy_exit_for on the row's own target / runner stamps (the sleeve's function; the target sells at
                   market on the touch — a manual row rests no limit for it, its target changes with the trade's age).
  ENCORE           services.encore.encore_exit_for (stop · ATR(1h) trail · buyers fade · hourly EMA while losing); the ATR is stored on the row and refreshed by the pass.
Every mode has the sleeve's own time limit, counted from the row's opened_at (an import: from the import)."""
import math
from typing import Dict, Optional, Tuple

from services import encore as _enc, exhaustion as _exh, distribution as _dist
from services.frenzy import (FRENZY_WILLY_HT, frenzy_willy_levels, frenzy_willy_ht_tp, frenzy_willy_ht_high_target_on, frenzy_willy_late_tp,
                             frenzy_willy_high_target, frenzy_willy_runner_k_for, frenzy_willy_exit_for)

MODES = ("HT", "WILLY", "ENCORE", "EXH", "DIST")
LINE_MODES = ("HT", "EXH", "DIST")
SIDE = {"HT": "LONG", "WILLY": "LONG", "ENCORE": "LONG", "EXH": "SHORT", "DIST": "SHORT"}
LABEL = {"HT": "HT exit", "WILLY": "WILLY exit", "ENCORE": "ENCORE exit", "EXH": "EXH exit", "DIST": "DIST exit"}
FADE_REASON = "MANUAL_FADE"
_WILLY_REASONS = {"FRENZY_TP": "MANUAL_TP", "WILLY_LATE_TP": "MANUAL_TP", "WILLY_RUNNER_TRAIL": "MANUAL_TRAIL", "MAX_HOLD_TIME": "MAX_HOLD_TIME"}
_ENCORE_REASONS = {_enc.R_TRAIL: "MANUAL_TRAIL", _enc.R_EMA: "MANUAL_EMA", _enc.R_FADE: FADE_REASON, _enc.R_OI: FADE_REASON, _enc.R_TIME: "MAX_HOLD_TIME"}


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _g(row, key):
    return row.get(key) if isinstance(row, dict) else getattr(row, key, None)


def is_mode(entry_strategy, exit_mode) -> bool:
    """a MANUAL row on a sleeve's exit."""
    return str(entry_strategy or "") == "MANUAL" and str(exit_mode or "").upper() in MODES


def sleeve_on(th, mode) -> bool:
    """the sleeve this exit belongs to is switched on today (only those are offered)."""
    on = lambda k: getattr(th, k, False) is True
    return {"HT": on('frenzy_willy_enabled') and on('frenzy_willy_ht_enabled'),
            "WILLY": on('frenzy_willy_enabled') and on('frenzy_willy_plain_entries_enabled'),
            "ENCORE": on('encore_long_enabled'), "EXH": on('exhaustion_short_enabled'), "DIST": on('distribution_short_enabled')}.get(mode, False)


def max_hold_minutes(th, mode) -> int:
    if mode == "HT":
        return frenzy_willy_levels(th, FRENZY_WILLY_HT)[2]
    if mode == "WILLY":
        return frenzy_willy_levels(th)[2]
    return {"ENCORE": _enc, "EXH": _exh, "DIST": _dist}[mode].max_hold_minutes(th)


def own_stop_pct(th, mode, fixed_sl_pct=None) -> Optional[float]:
    """the loss stop a row on this exit carries (positive %): the stored line · WILLY / ENCORE: the sleeve's live setting. None = none."""
    if mode in LINE_MODES:
        s = _f(fixed_sl_pct)
        return abs(s) if (s is not None and s < 0) else None
    if mode == "WILLY":
        s = frenzy_willy_levels(th)[1]
        return abs(s) if s else None
    return _enc.encore_params(th)['stop'] if mode == "ENCORE" else None


def plan(th, mode, direction, entry_px, inputs, taker_pct, maker_rate) -> Dict:
    """The exit a position entered at entry_px will run → dict(sl, tp, willy_tp, runner_k, encore_atr, hold_min). sl / tp = P&L % net of fees
    (sl negative; tp None when there is no single line). inputs: EXH / DIST atr_pct · WILLY spike_high, atr_pct, gap · ENCORE atr1h (price).
    taker_pct = the taker fee in %, maker_rate = the maker fee as a rate. Raises ValueError (readable) when the exit cannot run."""
    if mode not in MODES:
        raise ValueError("unknown sleeve exit")
    d = str(direction or "").upper()
    if SIDE[mode] != d:
        raise ValueError(f"the {LABEL[mode]} is for {SIDE[mode]} positions")
    if not sleeve_on(th, mode):
        raise ValueError(f"the {mode} sleeve is switched off — its exit is not offered")
    e = _f(entry_px)
    if not (e and e > 0):
        raise ValueError("no entry price to place the exit from")
    x = inputs or {}
    out = dict(mode=mode, sl=None, tp=None, willy_tp=None, runner_k=None, encore_atr=None, hold_min=max_hold_minutes(th, mode))
    if mode == "HT":
        if frenzy_willy_ht_high_target_on(th) or frenzy_willy_late_tp(th, FRENZY_WILLY_HT) is not None:
            raise ValueError("HT now runs a moving take profit — its exit is not offered for manual trades")   # never a flat line that is not HT's
        st = frenzy_willy_levels(th, FRENZY_WILLY_HT)[1]
        if not st:
            raise ValueError("the HT exit has no stop set")
        out.update(sl=float(st), tp=float(frenzy_willy_ht_tp(th) or frenzy_willy_levels(th)[0]))
    elif mode in ("EXH", "DIST"):
        if mode == "DIST" and _dist.distribution_trail_on(th):
            raise ValueError("DIST now runs its trailing exit — it is not offered for manual trades")
        tp, sl = (_exh if mode == "EXH" else _dist).exit_levels(x.get('atr_pct'), th)
        if tp is None:
            raise ValueError("the coin's volatility (ATR) could not be read right now — try again in a moment")
        net = _exh.rtp_net_tp(e, taker_pct, maker_rate, tp)
        if net is None:
            raise ValueError("the take profit does not cover the fees")
        out.update(sl=round(-(sl + taker_pct + taker_pct * (1 + sl / 100.0)), 4), tp=round(net, 4))   # short: the exit fee is on the higher price
    elif mode == "WILLY":
        if own_stop_pct(th, mode) is None:
            raise ValueError("the WILLY exit has no stop set")
        if not (_f(x.get('spike_high')) or 0) > 0:
            raise ValueError("this coin has no recent price spike — WILLY's take profit is set from the spike's high")
        if x.get('trend_unread'):
            raise ValueError("the coin's hourly trend could not be read right now — try again in a moment")
        t, _ = frenzy_willy_high_target(th, e, x.get('spike_high'), taker_pct, maker_rate)
        out.update(sl=-own_stop_pct(th, mode), tp=float(t), willy_tp=float(t), spike_high=float(x.get('spike_high')),
                   runner_k=frenzy_willy_runner_k_for(th, "FRENZY_WILLY", x.get('gap'), x.get('atr_pct')))
    else:
        a = _f(x.get('atr1h'))
        if not (a and a > 0):
            raise ValueError("the coin's hourly volatility (ATR) could not be read right now — try again in a moment")
        out.update(sl=-_enc.encore_params(th)['stop'], encore_atr=a)
    return out


def at_fill(th, p, fill_px, taker_pct, maker_rate) -> Dict:
    """the plan at the REAL fill: WILLY's target is a price (under the spike's high), so its % moves with the entry; every other level is a
    distance and stays. Runs after the order filled → never raises (the plan is kept as it was)."""
    try:
        if p['mode'] == "WILLY":
            t, _ = frenzy_willy_high_target(th, fill_px, p['spike_high'], taker_pct, maker_rate)
            return dict(p, tp=float(t), willy_tp=float(t))
    except Exception:
        pass
    return p


def row_values(p) -> Dict:
    """the Order columns a plan writes (the lines only for LINE_MODES: WILLY / ENCORE read their exit from their own function)."""
    line = p['mode'] in LINE_MODES
    return dict(manual_exit_mode=p['mode'], pattern_fixed_sl_pct=(p['sl'] if line else None), pattern_fixed_tp_pct=(p['tp'] if line else None),
                frenzy_willy_tp_target_pct=p['willy_tp'], frenzy_willy_runner_k=p['runner_k'], encore_atr1h=p['encore_atr'])


def exit_for(th, row, price, pnl, peak, held_minutes, taker_rate, encore_atr=None, encore_flag=False) -> Tuple[Optional[str], Optional[float]]:
    """WILLY / ENCORE on a manual row (an Order or its cache dict) → (close reason or None, the line). The sleeve's own function decides."""
    mode = str(_g(row, 'manual_exit_mode') or "").upper()
    if mode == "WILLY":
        px = dict(entry_strategy="FRENZY_WILLY", frenzy_willy_tp_target_pct=_g(row, 'frenzy_willy_tp_target_pct'),
                  frenzy_willy_runner_k=_g(row, 'frenzy_willy_runner_k'), entry_atr_pct=_g(row, 'entry_atr_pct'))
        c, why, line = frenzy_willy_exit_for(pnl, peak, th, held_minutes, row=px)
        return (_WILLY_REASONS.get(why, "MANUAL_SL") if c else None), line
    if mode == "ENCORE":
        c, why, line = _enc.encore_exit_for(_g(row, 'entry_price'), price, _g(row, 'quantity'), _g(row, 'entry_fee'), pnl, peak, held_minutes, th,
                                            atr=encore_atr, oi_exit=encore_flag, taker_rate=taker_rate)
        return (_ENCORE_REASONS.get(why, "MANUAL_SL") if c else None), line
    return None, None


def _hold(m) -> str:
    return f"{m / 1440:g} days" if m >= 2880 else f"{m / 60:g} h" if m >= 120 else f"{m:g} min"


def texts(th, p, entry_px) -> Dict[str, str]:
    """plain-language lines for the screen: how the take profit works beyond its number, and the time limit."""
    out = dict(tp_note="", sl_note="", hold=f"Closes after {_hold(p['hold_min'])} if nothing was hit")
    m = p['mode']
    if m == "WILLY":
        late = frenzy_willy_late_tp(th)
        k = getattr(th, 'frenzy_willy_high_k_pct', 1.0)
        out['tp_note'] = f"set {k:g} % under the spike's high"
        if p['runner_k']:
            fl = _f(getattr(th, 'frenzy_willy_runner_floor_pct', 0.1)) or 0.0
            out['tp_note'] += (f"; once reached it does not sell: it follows the price {p['runner_k']:g} × ATR under the best level, never below +{fl:g} %")
        if late:
            out['tp_note'] += f"; after {late[0]:g} min the target drops to +{late[1]:g} %" + (" if it was not reached" if p['runner_k'] else "")
    elif m == "ENCORE":
        q = _enc.encore_params(th)
        out['tp_note'] = (f"none fixed — sells when the price falls {q['atr_k'] * p['encore_atr'] / float(entry_px) * 100:.1f} % of the entry price "
                          f"({q['atr_k']:g} × hourly ATR) below its best level")
        if q['fade_gain'] > 0:
            out['tp_note'] += f", or when buying fades after a gain of +{q['fade_gain']:g} %"
        if q['ema_h'] > 0:
            out['sl_note'] = f"or earlier: while the trade is losing, when an hourly candle closes below its {q['ema_h']:g}-hour average (EMA{q['ema_h']:g})"
    elif m in ("EXH", "DIST"):
        out['sl_note'] = "from the coin's volatility now"
    return out
