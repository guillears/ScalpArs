"""🪫 EXHAUSTION_SHORT (2026-11-18, DECISION_LOG 578 — operator-approved PAPER run, DECLARED OVERRIDE: the study's verdict was OBSERVE) — pure
rules shared by the engine (services/trading_engine.py), the scout (scripts/scout_exhaustion_short.py) and the tests. No I/O.

The research it implements (reports/SPOT_SHARE_DEEP_2026-11-17.md — R4 "R0 × vol_decay", ADDENDUM 2 capped exits, the SIZING paper spec).
Every definition below is COPIED from the study code and checked against study rows by tests/test_exhaustion_short.py (fixture
tests/fixtures/exh_parity.npz, built by scripts/exh_parity_fixture.py from the study's own data):
  episode   a FRENZY episode from the engine's own detection (services.frenzy.frenzy_walk / frenzy_flagged — the flag the FRENZY longs and
            FLATBASE use). spike_ts = the CLOSE of the spike bar; on_ms = its OPEN (= the study's episodes_meta on_ms; spike_ms = on_ms + 5 min).
            A signal bar is eligible while its close T lies in [spike_ts, spike_ts + 72 h] (frenzy_ta_build.work: ep_of over [on, spike + 72 h]).
  5m grid   the perp 5m klines WITH the exchange quote volume (kline field 7), on a continuous grid; a missing bar is filled flat at the
            previous close with zero volume (frenzy_ta_build.load).
  15m bars  5m bars grouped by open // 15 min: open = first, high = max, low = min, close = last, quote volume = sum (ta_wl_features.agg).
  RSI(14)   Wilder: d = diff(close, prepend close[0]); up / down = EWM(alpha 1/14, adjust=False) of max(d, 0) / max(−d, 0);
            RSI = 100 − 100 / (1 + up / down); down = 0 → 100; the first 14 values undefined (frenzy_ta_build.rsi).
  SIGNAL    RSI14X SHORT on the CLOSED 15m bar that closes at T: RSI(prev bar) > 70 and RSI(this bar) ≤ 70 (frenzy_ta_build.family_signals
            'RSI14X' short = (sh(r14) > 70) & (r14 <= 70) — the operator's "≥ 70 → < 70" in the study's own boundary convention).
  ATR(14)   Wilder ATR on the 15m bars at the signal bar: TR = max(h − l, |h − prev close|, |l − prev close|) (first TR = h − l), EWM alpha
            1/14 adjust=False, first 14 undefined (frenzy_ta_build.atr). atr_pct = ATR ÷ price × 100 (study: ÷ the entry bar's open; live: ÷
            the signal close, the decision price — the same price up to the first tick of the entry bar).
  vol24     Σ quote volume of the 288 5m bars ending at the signal bar's last 5m bar ≥ $20M (frenzy_ta_build.work VOL_GATE).
  vol_decay roll1h(j) ÷ max(roll1h over the episode's bars from the spike bar's open to j), roll1h = Σ quote volume of the 12 5m bars ending
            at that bar (rolling 12, min 12; undefined → 0 in the running max) — ta_wl_features.work. KEEP when ≥ 0.6366 (R4: ssd_capped
            VD_THR, "the DESIGN-better half"): the last hour still carries ≥ 63.66 % of the episode's peak hourly volume. (The operator's
            sentence "volume cooled ≥ ~64 %" describes the opposite side; the study's code — the source of the evidence — keeps ≥ 0.6366.)
  spot_share_chg   s1 / (s1 + p1) − s24 / (s24 + p24): s1 = spot 15m quote volume of the bars opened in [T − 1 h, T − 15 min] (≥ 3 bars),
            s24 = those opened in [T − 25 h, T − 1 h) (≥ 80 bars); p1 = perp roll1h at the signal bar; p24 = perp 5m quote volume of the
            bars opened in [T − 25 h, T − 1 h) (ta_wl_features.work B2). KEEP when finite and < −0.0066 (ssd_eval CUT). No Binance SPOT
            USDT market → unscored → no trade (the study's has_spot = 0 rows are never kept). 🔤 (589) the spot symbol is the exact perp
            symbol, else the multiplier-prefix-stripped coin (1000PEPEUSDT → PEPEUSDT; spot_symbol_for). The study (frenzy_early_data._spot_sym)
            stripped 1000 / 1000000 UNCONDITIONALLY, so 1000SATS / 1000CAT / 1000CHEEMS (spot lists them WITH the prefix) were no-spot in the
            study; the engine reads them on their exact spot symbol — a small widening beyond the study's universe.
  lags      every input closes ≤ T (perp 5m bars open + 5 min ≤ T, spot 15m bars open + 15 min ≤ T). The study's metrics rule
            (create_time ≤ T − 5 min) applies to no input of this rule (no metrics feature is used).
  ENTRY     SHORT at market right after T (the study: the next 5m bar's open).
  EXIT      TP = min(3 × ATR%, 5 %) below the fill (resting maker limit) · SL = min(1.5 × ATR%, 5 %) above the fill · 24 h time exit
            (ssd_capped "TPcap 5% + SLcap 5%", 24 h; the SIZING spec). PRICE levels from the fill, as in the sim.
  Q5 / slip Q5 = median 5m quote volume of the 12 bars ending at the signal bar (ssd_bars q5); modelled slippage % = max(0, −0.042 + 0.276 ·
            √(notional ÷ Q5)) (reports/SPOT_SHARE_DEEP_data/slip_model.json) — the revert gate prices paper fills with it.
Every helper is total: bad input → a fail-closed answer, never an exception."""
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

EXHAUSTION_SHORT = "EXHAUSTION_SHORT"
NOSPOT_SHORT = "NOSPOT_SHORT"   # 🚫🔭 (DECISION_LOG 727) services.nospot — the no-spot short runs EXACTLY this exit (TP / SL / hold / resting TP / backstop)
ENCORE_SHORT = "ENCORE_SHORT"   # 🔁🩳 (DECISION_LOG 870) services.encore_short — the same exit machinery (row TP resting limit / SL / time) on ITS OWN levels and hold
EXHAUSTION_CLASS = (EXHAUSTION_SHORT, NOSPOT_SHORT, ENCORE_SHORT)   # every exit / protection site: run the EXHAUSTION exit (EXH + 🚫🔭 NOSPOT, 727 + 🔁🩳 870)

BAR_MS = 300_000
M15_MS = 900_000
HOUR_MS = 3_600_000
VOL24_BARS = 288
ROLL1H_BARS = 12
SPOT_MIN_1H, SPOT_MIN_24H = 3, 80          # ta_wl_features: (b1 − a1) ≥ 3 and (a1 − a24) ≥ 80
KLINE_LIMIT = 1500                         # the perp 5m read on a signal (weight 10): 125 h ≥ the 72 h window + 24 h volume + RSI warm-up
SPOT_LIMIT = 104                           # spot 15m bars ending before T (100 needed: 25 h ÷ 15 min; weight 2)
ENTRY_MAX_LATE_S = 300                     # the order must reach open_position within the entry 5m bar (the study filled at its open)
SLIP_A, SLIP_B = -0.041640290342889685, 0.27612727721342023   # reports/SPOT_SHARE_DEEP_data/slip_model.json (118 live fills)

DEFAULTS = dict(rsi_period=14, rsi_level=70.0, vol_decay_min=0.6366, ssc_max=-0.0066, tp_atr=3.0, tp_cap=5.0, sl_atr=1.5, sl_cap=5.0,
                max_hold_h=24.0, max_h=72.0, min_vol=20e6, invest=0.5, lev=0.25,
                oivol_ssc_min=-0.0366, oivol_min=0.128,   # 🧯 (DECISION_LOG 582) EXH_SSC_OIVOL block cuts
                wide_vol_mult=15.0, wide_min_vol=5e6,     # 🌐 (DECISION_LOG 585) the WIDE universe
                bear_max=80.0, min_h_spike=0.5,           # 🌡⏱ (DECISION_LOG 650) EXH_BEAR80 / EXH_EARLY_SPIKE cuts
                crowded_max=0.0,                          # 🫂 (DECISION_LOG 694) EXH_CROWDED_SHORTS: block while BTC's last SETTLED funding < this (decimal)
                e2_runup_max=5.0, e2_age_min=1.0,         # 🕯 (DECISION_LOG 747) EXH_E2: block run-up 3 h ≤ this % ∧ 24 h high older than this many hours
                old_top_max_age=0.75, fresh_mult=1.25,    # 🏔 (DECISION_LOG 832) EXH_OLD_TOP: block a 24 h high older than this many hours · the fresh-top size factor (off)
                rally_r7_min=5.0, rally_off90_max=5.0, rally_acct_min=-0.05,   # 🐂 (DECISION_LOG 865) EXH_RALLY: BTC up ≥ this % in 7 days ∧ at most this % under its 90-day high (∧ the two EMA legs) ∧ the top-trader account ratio's 30-min change ≥ this
                rev_drop_min=5.0, rev_btc4h_min=0.25, rev_atr1h_min=0.75,   # 🔄 (DECISION_LOG 868) EXH_REVERSAL: bearish share down ≥ this many points in 60 min ∧ BTC up ≥ this % over 4 h ∧ BTC 1h ATR ≥ this % of price
                squeeze_fund_max=-1.5, squeeze_oivol_max=0.075,   # 🧨 (DECISION_LOG 838) EXH_SQUEEZE: block the coin's last settled funding ≤ this % ∧ OI ÷ vol24 ≤ this ∧ the coin up over the last hour
                ddrsi_dd_max=-20.0, ddrsi_rsi_min=60.0)   # 📉 (DECISION_LOG 760) EXH_DD_BTCRSI: block BTC ≤ this % under its 30-day high ∧ BTC 5m RSI ≥ this
FIELDS = dict(rsi_period='exhaustion_rsi_period', rsi_level='exhaustion_rsi_level', vol_decay_min='exhaustion_vol_decay_min',
              ssc_max='exhaustion_spot_share_chg_max', tp_atr='exhaustion_tp_atr_mult', tp_cap='exhaustion_tp_cap_pct',
              sl_atr='exhaustion_sl_atr_mult', sl_cap='exhaustion_sl_cap_pct', max_hold_h='exhaustion_max_hold_hours',
              max_h='exhaustion_max_hours_after_spike', min_vol='exhaustion_min_vol_usd', invest='exhaustion_invest_mult',
              lev='exhaustion_lev_mult', oivol_ssc_min='exhaustion_ssc_oivol_ssc_min', oivol_min='exhaustion_ssc_oivol_oivol_min',
              wide_vol_mult='exhaustion_wide_spike_vol_mult', wide_min_vol='exhaustion_wide_min_vol_usd',
              bear_max='exhaustion_bear_pct_max', min_h_spike='exhaustion_min_hours_after_spike',
              crowded_max='exhaustion_crowded_shorts_btc_funding_max',
              e2_runup_max='exhaustion_e2_runup_max_pct', e2_age_min='exhaustion_e2_high_age_min_h',
              old_top_max_age='exhaustion_old_top_max_age_h', fresh_mult='exhaustion_fresh_top_size_mult',
              rally_r7_min='exhaustion_rally_btc_7d_min_pct', rally_off90_max='exhaustion_rally_btc_off90_max_pct',
              rally_acct_min='exhaustion_rally_acct_chg_min',
              rev_drop_min='exhaustion_reversal_bear_drop_min', rev_btc4h_min='exhaustion_reversal_btc_4h_min_pct',
              rev_atr1h_min='exhaustion_reversal_btc_atr1h_min_pct',
              squeeze_fund_max='exhaustion_squeeze_funding_max_pct', squeeze_oivol_max='exhaustion_squeeze_oivol_max',
              ddrsi_dd_max='exhaustion_ddrsi_btc_dd_max_pct', ddrsi_rsi_min='exhaustion_ddrsi_btc_rsi_min')
MAX_H_CAP = 100.0                          # the 1,500-bar window must hold the spike bar, 25 h of volume and the RSI warm-up
_RANGES = dict(rsi_period=("a whole number ≥ 2 and ≤ 50", lambda x: 2 <= x <= 50 and x == int(x)),
               rsi_level=("a number > 50 and < 100", lambda x: 50 < x < 100),
               vol_decay_min=("a number ≥ 0 and ≤ 1 (share of the episode's peak hourly volume)", lambda x: 0 <= x <= 1.0),
               ssc_max=("a number ≥ −1 and ≤ 1 (spot-share change, a fraction)", lambda x: -1.0 <= x <= 1.0),
               tp_atr=("a number > 0 and ≤ 20", lambda x: 0 < x <= 20), tp_cap=("a number > 0 and < 50 (price %)", lambda x: 0 < x < 50),
               sl_atr=("a number > 0 and ≤ 20", lambda x: 0 < x <= 20), sl_cap=("a number > 0 and < 50 (price %)", lambda x: 0 < x < 50),
               max_hold_h=("a number > 0 and ≤ 240 (hours)", lambda x: 0 < x <= 240),
               max_h=(f"a number > 0 and ≤ {MAX_H_CAP:g} (hours — the 5m window must hold the spike bar)", lambda x: 0 < x <= MAX_H_CAP),
               min_vol=("a number ≥ 0 (USD)", lambda x: x >= 0), invest=("a number > 0 and ≤ 1", lambda x: 0 < x <= 1.0),
               lev=("a number > 0 and ≤ 1", lambda x: 0 < x <= 1.0),
               oivol_ssc_min=("a number ≥ −1 and ≤ 1 (spot-share change, a fraction)", lambda x: -1.0 <= x <= 1.0),
               oivol_min=("a number ≥ 0 and ≤ 100 (open interest ÷ 24 h quote volume)", lambda x: 0 <= x <= 100.0),
               wide_vol_mult=("a number > 0 and ≤ 100 (× the normal hour)", lambda x: 0 < x <= 100.0),
               wide_min_vol=("a number ≥ 0 (USD)", lambda x: x >= 0),
               bear_max=("a number ≥ 50 and ≤ 100 (market bearish %)", lambda x: 50 <= x <= 100),
               min_h_spike=("a number ≥ 0 and ≤ 24 (hours after the spike)", lambda x: 0 <= x <= 24),
               crowded_max=("a number ≥ −0.001 and ≤ 0.001 (BTC funding per settlement, a decimal — 0 = block below zero)", lambda x: -0.001 <= x <= 0.001),
               e2_runup_max=("a number ≥ −20 and ≤ 50 (the coin's 3 h run-up, %)", lambda x: -20.0 <= x <= 50.0),
               e2_age_min=("a number ≥ 0 and ≤ 23 (hours since the 24 h high)", lambda x: 0 <= x <= 23.0),
               old_top_max_age=("a number ≥ 0.25 and ≤ 24 (hours since the 24 h high)", lambda x: 0.25 <= x <= 24.0),
               fresh_mult=("a number ≥ 1 and ≤ 1.5 (× the EXHAUSTION invest mult)", lambda x: 1.0 <= x <= 1.5),
               rally_r7_min=("a number ≥ 0 and ≤ 50 (BTC's 7-day change, %)", lambda x: 0.0 <= x <= 50.0),
               rally_off90_max=("a number ≥ 0 and ≤ 50 (BTC % under its 90-day high)", lambda x: 0.0 <= x <= 50.0),
               rally_acct_min=("a number ≥ −1 and ≤ 1 (30-min change of the top-trader account ratio)", lambda x: -1.0 <= x <= 1.0),
               rev_drop_min=("a number > 0 and ≤ 100 (points the bearish share fell in 60 min)", lambda x: 0.0 < x <= 100.0),
               rev_btc4h_min=("a number ≥ 0 and ≤ 20 (BTC's 4 h change, %)", lambda x: 0.0 <= x <= 20.0),
               rev_atr1h_min=("a number ≥ 0 and ≤ 10 (BTC's 1h ATR, % of price)", lambda x: 0.0 <= x <= 10.0),
               squeeze_fund_max=("a number ≥ −3 and ≤ −0.05 (the coin's last settled funding, % per settlement)", lambda x: -3.0 <= x <= -0.05),
               squeeze_oivol_max=("a number > 0 and ≤ 1 (open interest ÷ 24 h volume)", lambda x: 0 < x <= 1.0),
               ddrsi_dd_max=("a number ≥ −90 and ≤ 0 (BTC % under its 30-day high)", lambda x: -90.0 <= x <= 0.0),
               ddrsi_rsi_min=("a number ≥ 50 and ≤ 100 (BTC 5m RSI)", lambda x: 50.0 <= x <= 100.0))

# the journal's status (models.ExhaustionSignal) — one row per evaluated signal
ST_OPENED, ST_BLOCKED, ST_REFUSED = "OPENED", "BLOCKED", "REFUSED"
# block codes (filter-block counters, D11) — EXH_ prefix = the sleeve's own (never a momentum Top-Pairs reason)
B_NO_DATA, B_NO_SPOT, B_VOL24, B_VOL_DECAY, B_SPOT_SHARE, B_NO_SIGNAL = ("EXH_NO_DATA", "EXH_NO_SPOT", "EXH_VOL24_LOW", "EXH_VOL_DECAY",
                                                                         "EXH_SPOT_SHARE", "EXH_NO_SIGNAL")
B_PAIR_HELD, B_OPEN_REFUSED, B_FAILED, B_LATE = "EXH_PAIR_HELD", "EXH_OPEN_REFUSED", "EXH_FAILED", "EXH_LATE"
B_SSC_OIVOL, B_SSC_OIVOL_UNREAD = "EXH_SSC_OIVOL", "EXH_SSC_OIVOL_UNREAD"   # 🧯 (DECISION_LOG 582) the block · the fail-open counter
B_BEAR80, B_BEAR80_UNREAD, B_EARLY_SPIKE = "EXH_BEAR80", "EXH_BEAR80_UNREAD", "EXH_EARLY_SPIKE"   # 🌡⏱ (DECISION_LOG 650)
B_CROWDED, B_CROWDED_UNREAD = "EXH_CROWDED_SHORTS", "EXH_CROWDED_SHORTS_UNREAD"   # 🫂 (DECISION_LOG 694) the block · the fail-open counter
B_E2, B_E2_UNREAD = "EXH_E2", "EXH_E2_UNREAD"   # 🕯 (DECISION_LOG 747) the block · the fail-open counter
B_DDRSI, B_DDRSI_UNREAD = "EXH_DD_BTCRSI", "EXH_DD_BTCRSI_UNREAD"   # 📉 (DECISION_LOG 760) the block · the fail-open counter
B_OLD_TOP, B_OLD_TOP_UNREAD = "EXH_OLD_TOP", "EXH_OLD_TOP_UNREAD"   # 🏔 (DECISION_LOG 832) the block · the fail-open counter
B_SQUEEZE, B_SQUEEZE_UNREAD = "EXH_SQUEEZE", "EXH_SQUEEZE_UNREAD"   # 🧨 (DECISION_LOG 838) the block · the fail-open counter
B_RALLY, B_RALLY_UNREAD = "EXH_RALLY", "EXH_RALLY_UNREAD"   # 🐂 (DECISION_LOG 865) the block · the fail-open counter
B_REVERSAL, B_REVERSAL_UNREAD = "EXH_REVERSAL", "EXH_REVERSAL_UNREAD"   # 🔄 (DECISION_LOG 868) the block · the fail-open counter
C_SPOT_MAPPED = "EXH_SPOT_MAPPED"   # 🔤 (DECISION_LOG 589) engine counter (NOT a filter block): a perp read against its prefix-stripped spot symbol
B_SPOT_MISMATCH = "EXH_SPOT_MISMATCH"   # 🔤 (589 re-review 5) a mapped spot coin that does not price like the perp (or an unreadable close) → blocked
B_SPOT_MISMATCH_TXT = "mapped spot price mismatch"
TP_REASON = "FRENZY_TP"                    # the resting-TP / software TP close reason (the FRENZY / FLATBASE label the close funnel knows)


def _fin(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def exhaustion_enabled(th) -> bool:
    """the master switch (exhaustion_short_enabled); anything but True = off."""
    return getattr(th, 'exhaustion_short_enabled', False) is True


def exhaustion_params(th) -> Dict[str, float]:
    """the values the engine USES: each config field when usable (inside the range exhaustion_config_errors accepts), else the study's
    value — a hand-edited bad value never widens the rule. Never raises."""
    out = {}
    for k, d in DEFAULTS.items():
        v = _fin(getattr(th, FIELDS[k], d))
        out[k] = v if (v is not None and _RANGES[k][1](v)) else d
    out['rsi_period'] = int(out['rsi_period'])
    return out


def exhaustion_config_errors(th, base_leverage=20.0) -> list:
    """🪫 PUT /api/config refusals for the EXHAUSTION_SHORT fields (DECISION_LOG 578). The stop cap's exchange backstop at the sleeve's leverage
    (base_leverage × exhaustion_lev_mult) must sit ≥ MANUAL_BACKSTOP_MIN_GAP_PCT beyond the widest stop (exhaustion_sl_cap_pct)."""
    errs = []
    for k in ('exhaustion_short_enabled', 'resting_tp_exhaustion_enabled', 'momentum_long_entries_enabled', 'momentum_short_entries_enabled',
              'exhaustion_ssc_oivol_block_enabled', 'exhaustion_wide_enabled', 'exhaustion_bear80_block_enabled',
              'exhaustion_early_spike_block_enabled', 'exhaustion_crowded_shorts_block_enabled', 'exhaustion_e2_block_enabled',
              'exhaustion_ddrsi_block_enabled', 'exhaustion_old_top_block_enabled', 'exhaustion_fresh_top_size_enabled',
              'exhaustion_squeeze_block_enabled', 'exhaustion_rally_block_enabled', 'exhaustion_reversal_block_enabled'):
        if not isinstance(getattr(th, k, True), bool):
            errs.append(f"{k} must be true or false")
    vals = {}
    for k, (txt, ok) in _RANGES.items():
        v = _fin(getattr(th, FIELDS[k], DEFAULTS[k]))
        if v is None or not ok(v):
            errs.append(f"{FIELDS[k]} must be {txt}")
        vals[k] = v
    if not errs and vals.get('oivol_ssc_min') is not None and vals.get('ssc_max') is not None and vals['oivol_ssc_min'] >= vals['ssc_max']:
        errs.append(f"exhaustion_ssc_oivol_ssc_min {vals['oivol_ssc_min']:g} must be below exhaustion_spot_share_chg_max {vals['ssc_max']:g} "
                    "(else the EXH_SSC_OIVOL filter can never block — DECISION_LOG 582)")
    if not errs:
        try:
            from services.trading_engine import order_backstop_pct, MANUAL_BACKSTOP_MIN_GAP_PCT
            lev = max(1, int(round(float(base_leverage or 20.0) * vals['lev'])))
            bk = order_backstop_pct(th, EXHAUSTION_SHORT, leverage=lev)
            if bk - vals['sl_cap'] < MANUAL_BACKSTOP_MIN_GAP_PCT - 1e-9:
                errs.append(f"exhaustion_sl_cap_pct {vals['sl_cap']:g} % is too wide for EXHAUSTION_SHORT at {lev}×: its exchange backstop ({bk:g} %, "
                            f"capped by liquidation) must sit ≥ {MANUAL_BACKSTOP_MIN_GAP_PCT:g} % beyond it — lower exhaustion_lev_mult")
        except Exception:
            errs.append("exhaustion_sl_cap_pct: the backstop distance could not be checked")
    return errs


# ── series helpers (pure python; equal to the study's pandas / numpy code) ──────────────────────────────────────────────────────────────

def wilder(x: Sequence[float], n: int) -> List[float]:
    """pandas Series(x).ewm(alpha=1/n, adjust=False).mean(): y0 = x0, y_t = (1 − α) y_{t−1} + α x_t."""
    a = 1.0 / n
    out, y = [], None
    for v in x:
        y = v if y is None else (1.0 - a) * y + a * v
        out.append(y)
    return out


def rsi(c: Sequence[float], n: int = 14) -> List[Optional[float]]:
    """frenzy_ta_build.rsi: Wilder RSI; None for the first n values."""
    if not c:
        return []
    d = [0.0] + [c[i] - c[i - 1] for i in range(1, len(c))]
    up = wilder([max(x, 0.0) for x in d], n)
    dn = wilder([max(-x, 0.0) for x in d], n)
    out = []
    for i, (u, w) in enumerate(zip(up, dn)):
        if i < n:
            out.append(None)
        elif w == 0:
            out.append(100.0)
        else:
            out.append(100.0 - 100.0 / (1.0 + u / w))
    return out


def atr(h: Sequence[float], l: Sequence[float], c: Sequence[float], n: int = 14) -> List[Optional[float]]:
    """frenzy_ta_build.atr: Wilder ATR, first TR = h − l; None for the first n values."""
    if not c:
        return []
    tr = []
    for i in range(len(c)):
        pc = c[i - 1] if i else c[0]
        tr.append(max(h[i] - l[i], abs(h[i] - pc), abs(l[i] - pc)))
    a = wilder(tr, n)
    return [None if i < n else v for i, v in enumerate(a)]


def grid5(rows, upto_ms) -> Optional[Tuple[list, list, list, list, list, list]]:
    """CLOSED 5m rows → (t, o, h, l, c, qv) on a continuous 5m grid (frenzy_ta_build.load: a missing bar = flat at the previous close, zero
    volume). rows = [open_ms, o, h, l, c, v(, …, quote volume at index 7)] — raw Binance klines carry the quote volume at index 7; a row
    without it (the engine's [t, o, h, l, c, v] rows) gets qv = None (callers that need volume fail closed). Only bars with open + 5 min ≤
    upto_ms are kept. None on bad / empty / off-grid rows."""
    try:
        rr = []
        for r in rows or []:
            t0 = int(r[0])
            if t0 % BAR_MS or t0 + BAR_MS > int(upto_ms):
                continue
            q = _fin(r[7]) if len(r) > 7 else None
            rr.append((t0, float(r[1]), float(r[2]), float(r[3]), float(r[4]), q))
        if not rr:
            return None
        rr.sort(key=lambda x: x[0])
        by = {}
        for x in rr:
            by[x[0]] = x
        t_first, t_last = rr[0][0], rr[-1][0]
        T, O, H, L, C, Q = [], [], [], [], [], []
        prev_c = None
        for t0 in range(t_first, t_last + 1, BAR_MS):
            x = by.get(t0)
            if x is None:
                T.append(t0); O.append(prev_c); H.append(prev_c); L.append(prev_c); C.append(prev_c); Q.append(0.0)
                continue
            if not all(v > 0 and math.isfinite(v) for v in x[1:5]):
                return None
            T.append(t0); O.append(x[1]); H.append(x[2]); L.append(x[3]); C.append(x[4]); Q.append(x[5])
            prev_c = x[4]
        return T, O, H, L, C, Q
    except (TypeError, ValueError, IndexError):
        return None


def agg15(t, o, h, l, c, q=None):
    """ta_wl_features.agg on the 5m grid: buckets by open // 15 min → (t15, o15, h15, l15, c15, q15) (q15 None when q is None)."""
    T, O, H, L, C, Q = [], [], [], [], [], []
    for i in range(len(t)):
        g = t[i] // M15_MS * M15_MS
        if not T or T[-1] != g:
            T.append(g); O.append(o[i]); H.append(h[i]); L.append(l[i]); C.append(c[i]); Q.append(q[i] if q is not None else None)
        else:
            H[-1] = max(H[-1], h[i]); L[-1] = min(L[-1], l[i]); C[-1] = c[i]
            if q is not None:
                Q[-1] = (Q[-1] or 0.0) + (q[i] or 0.0)
    return T, O, H, L, C, (Q if q is not None else None)


def _k15_at(t15, T) -> Optional[int]:
    """index of the 15m bar that CLOSES at T (open T − 15 min) — None when absent (the window does not reach T)."""
    want = int(T) - M15_MS
    if not t15 or t15[-1] != want:
        return None
    return len(t15) - 1


def rsi_cross(rows, T, th) -> Dict:
    """the SIGNAL on CLOSED 5m rows (the engine's FRENZY window, no volume needed): the 15m bar closing at T crossed DOWN through the level —
    RSI(prev) > level ≥ RSI(now). → dict(cross, rsi_prev, rsi, close). cross False (+ None values) on unreadable rows. Never raises."""
    out = dict(cross=False, rsi_prev=None, rsi=None, close=None)
    try:
        if int(T) % M15_MS:
            return out
        g = grid5(rows, T)
        if g is None:
            return out
        t, o, h, l, c, _ = g
        t15, _o, _h, _l, c15, _ = agg15(t, o, h, l, c)
        k = _k15_at(t15, T)
        p = exhaustion_params(th)
        if k is None or k < 1:
            return out
        r = rsi(c15, p['rsi_period'])
        a, b = r[k - 1], r[k]
        out.update(rsi_prev=a, rsi=b, close=c15[k])
        out['cross'] = bool(a is not None and b is not None and a > p['rsi_level'] and b <= p['rsi_level'])
        return out
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return dict(cross=False, rsi_prev=None, rsi=None, close=None)


# ── 🔤 (DECISION_LOG 589) the perp → SPOT symbol ──────────────────────────────────────────────────────────────────────────────────────
# Binance lists low-priced coins on the perp market with a size multiplier in the base asset (1000PEPE, 1000BONK, 1000000BOB, 1MBABYDOGE …)
# while spot lists the plain coin (PEPEUSDT). The engine looked up the EXACT perp symbol in the spot list, so these coins were refused
# EXH_NO_SPOT — the study (scripts/frenzy_early_data._spot_sym) always read them under the stripped name, so its evidence includes them.
# Rule: the exact symbol when spot lists it (1000SATS / 1000CAT / 1MBABYDOGE trade on spot WITH the prefix) · else the base asset with a
# leading multiplier prefix stripped — a "1" followed by ≥ 3 zeros, or "1M" — ONLY when spot lists that symbol (derived from the spot list,
# no hard-coded coin list). Spot share uses QUOTE (USDT) volumes on both sides — unit-free, the multiplier never enters it; the only
# base-unit quantity is the price, used once as a sanity check (spot close × multiplier ≈ the perp close, spot_price_consistent).
_MULT_PREFIX = re.compile(r"^(1(?:0{3,})|1M)(?=[A-Z])")


def spot_symbol_for(pair, spot_syms) -> Tuple[Optional[str], int]:
    """(spot symbol, base multiplier) for perp `pair` ('1000PEPEUSDT') against the set of spot USDT symbols — (pair, 1) when spot lists it
    as is, (stripped, 10^k / 10^6) when only the prefix-stripped coin is listed, (None, 1) otherwise. Pure, never raises."""
    try:
        p = str(pair or "").upper().replace('/USDT:USDT', 'USDT').replace('/', '')
        syms = spot_syms or ()
        if p in syms:
            return p, 1
        if not p.endswith("USDT"):
            return None, 1
        m = _MULT_PREFIX.match(p[:-4])
        if not m:
            return None, 1
        pre = m.group(1)
        cand = p[len(pre):]
        if cand == "USDT" or cand not in syms:
            return None, 1
        return cand, (1_000_000 if pre == "1M" else 10 ** (len(pre) - 1))
    except Exception:
        return None, 1


def spot_price_consistent(perp_rows, spot_rows, mult, tol=2.0) -> Optional[bool]:
    """a MAPPED spot symbol is the same coin when the last spot close × mult is within a factor `tol` of the last perp close (both closed
    ≤ T; a 15-minute gap on a spike coin moves price far less than 2×, a wrong coin / wrong multiplier misses by orders of magnitude).
    None = unreadable (the engine blocks a mapped coin on anything but True — fail-closed). Pure."""
    try:
        pc = _fin(list(perp_rows)[-1][4])
        sc = _fin(list(spot_rows)[-1][4])
        if pc is None or sc is None or pc <= 0 or sc <= 0:
            return None
        r = pc / (sc * float(mult))
        return (1.0 / tol) <= r <= tol
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return None


def spot_share_chg(spot_rows, T, p1, p24) -> Tuple[Optional[float], int, int]:
    """(spot_share_chg, n bars in the last hour, n bars in the 24 h window) — spot_rows = [open_ms, …, quote volume at index 7] raw spot
    klines, or [open_ms, qv] pairs (the parity fixture). None when either window is short (< 3 / < 80 bars) or volumes are unreadable."""
    try:
        s1 = s24 = 0.0
        n1 = n24 = 0
        T = int(T)
        for r in spot_rows or []:
            t0 = int(r[0])
            q = _fin(r[7] if len(r) > 7 else r[1])
            if q is None:
                return None, 0, 0
            if T - HOUR_MS <= t0 <= T - M15_MS:
                s1 += q; n1 += 1
            elif T - 25 * HOUR_MS <= t0 < T - HOUR_MS:
                s24 += q; n24 += 1
        if n1 < SPOT_MIN_1H or n24 < SPOT_MIN_24H:
            return None, n1, n24
        if not (s1 + p1 > 0 and s24 + p24 > 0):
            return None, n1, n24
        return s1 / (s1 + p1) - s24 / (s24 + p24), n1, n24
    except (TypeError, ValueError, IndexError):
        return None, 0, 0


def features(rows_qv, spot_rows, T, on_ms, has_spot, th) -> Dict:
    """every input of the rule at the signal close T from RAW perp 5m klines (quote volume at index 7) and RAW spot 15m klines.
    → dict(ok, why, rsi_prev, rsi, cross, close, atr, atr_pct, vol24, vol_decay, spot_share_chg, spot_n1, spot_n24, q5, has_spot, ret_1h).
    ok False + why = the window cannot score the rule (fail-closed). spot_share_chg None when has_spot is False / unscorable. Never raises."""
    out = dict(ok=False, why="no data", rsi_prev=None, rsi=None, cross=False, close=None, atr=None, atr_pct=None, vol24=None, vol_decay=None,
               spot_share_chg=None, spot_n1=0, spot_n24=0, q5=None, has_spot=bool(has_spot), ret_1h=None)
    try:
        T = int(T)
        p = exhaustion_params(th)
        g = grid5(rows_qv, T)
        if g is None:
            out['why'] = "perp 5m klines unreadable"
            return out
        t, o, h, l, c, q = g
        if any(x is None for x in q):
            out['why'] = "perp 5m quote volume missing"
            return out
        j = len(t) - 1
        if t[j] + BAR_MS != T:
            out['why'] = "the 5m window does not reach the signal close"
            return out
        t15, o15, h15, l15, c15, _ = agg15(t, o, h, l, c)
        k = _k15_at(t15, T)
        if k is None or k < 1:
            out['why'] = "the 15m signal bar is not in the window"
            return out
        r = rsi(c15, p['rsi_period'])
        a = atr(h15, l15, c15, 14)
        out.update(rsi_prev=r[k - 1], rsi=r[k], close=c[j], atr=a[k])
        # 📉 (DECISION_LOG 596, OBSERVE) the coin's move over the hour before the decision: the signal close vs the 5m close 12 bars earlier
        # (= the close at T − 60 min; set before the later data checks, so a journal row that failed one still carries it) — the EXH_AFTER_DROP watch line's input (= the ret_1h of reports/EXH_BADDAY_2026-11-18_PREREG.md, same two 5m closes)
        out['ret_1h'] = ((c[j] / c[j - 12] - 1.0) * 100.0) if (j >= 12 and c[j - 12] and c[j - 12] > 0) else None
        out['cross'] = bool(r[k - 1] is not None and r[k] is not None and r[k - 1] > p['rsi_level'] and r[k] <= p['rsi_level'])
        if a[k] is None or not a[k] > 0:
            out['why'] = "ATR undefined"
            return out
        out['atr_pct'] = a[k] / c[j] * 100.0
        if j < VOL24_BARS - 1:
            out['why'] = "fewer than 288 5m bars (24 h volume)"
            return out
        out['vol24'] = sum(q[j - VOL24_BARS + 1: j + 1])
        q12 = sorted(q[j - ROLL1H_BARS + 1: j + 1])
        out['q5'] = (q12[5] + q12[6]) / 2.0                      # rolling(12).median at j (12 values)
        # vol_decay — roll1h(j) ÷ the running max of roll1h from the spike bar's open (ta_wl_features: ion = searchsorted(t, on))
        on = int(on_ms)
        if on < t[0] or on > t[j]:
            out['why'] = "the spike bar is not in the 5m window"
            return out
        ion = (on - t[0] + BAR_MS - 1) // BAR_MS                  # searchsorted(t, on, 'left') on the grid
        roll = [None] * len(t)
        run = 0.0
        for i in range(len(t)):
            run += q[i]
            if i >= ROLL1H_BARS:
                run -= q[i - ROLL1H_BARS]
            if i >= ROLL1H_BARS - 1:
                roll[i] = run
        pk = max((roll[i] or 0.0) for i in range(ion, j + 1))
        out['vol_decay'] = (roll[j] / pk) if (roll[j] is not None and pk > 0) else None
        # spot share change — p1 = roll1h(j); p24 = perp quote volume of the bars opened in [T − 25 h, T − 1 h)
        if T - 25 * HOUR_MS < t[0]:
            out['why'] = "the 5m window does not hold 25 h"
            return out
        jp = (T - 25 * HOUR_MS - t[0] + BAR_MS - 1) // BAR_MS
        p24 = sum(q[jp: j - ROLL1H_BARS + 1])
        if has_spot and roll[j] is not None:
            ssc, n1, n24 = spot_share_chg(spot_rows, T, roll[j], p24)
            out.update(spot_share_chg=ssc, spot_n1=n1, spot_n24=n24)
        out.update(ok=True, why="")
        return out
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        out.update(ok=False, why="feature computation failed")
        return out


def decide(f: Dict, th, min_vol: Optional[float] = None) -> Tuple[bool, Optional[str], str]:
    """(trade, block code, reason) for a features() dict. Order: data → the signal (re-read on the quote-volume klines) → 24 h volume → spot
    market → spot-share scorable → vol_decay → spot-share change. Fail-closed everywhere. 🌐 (585) min_vol = the episode universe's floor
    (WIDE: exhaustion_wide_min_vol_usd); None → exhaustion_min_vol_usd."""
    p = dict(exhaustion_params(th))
    if min_vol is not None and _fin(min_vol) is not None:
        p['min_vol'] = float(min_vol)
    if not f or not f.get('ok'):
        return False, B_NO_DATA, f"inputs unreadable: {(f or {}).get('why') or 'no data'} (fail-closed)"
    if not f.get('cross'):
        return False, B_NO_SIGNAL, (f"RSI re-read on the exchange klines: {_r(f.get('rsi_prev'))} → {_r(f.get('rsi'))} — no cross below "
                                    f"{p['rsi_level']:g}")
    if f.get('vol24') is None or f['vol24'] < p['min_vol']:
        return False, B_VOL24, f"24 h volume ${(f.get('vol24') or 0) / 1e6:.1f}M < ${p['min_vol'] / 1e6:.0f}M"
    if not f.get('has_spot'):
        return False, B_NO_SPOT, "no Binance SPOT USDT market — unscored (the study never kept these)"
    if f.get('spot_share_chg') is None:
        return False, B_NO_DATA, (f"spot share unscorable ({f.get('spot_n1', 0)} spot bars in the last hour, {f.get('spot_n24', 0)} in the "
                                  f"24 h window; need {SPOT_MIN_1H} / {SPOT_MIN_24H}) (fail-closed)")
    vd = f.get('vol_decay')
    if vd is None or vd < p['vol_decay_min']:
        return False, B_VOL_DECAY, f"vol_decay {_r(vd, 3)} < {p['vol_decay_min']:g}"
    if not f['spot_share_chg'] < p['ssc_max']:
        return False, B_SPOT_SHARE, f"spot_share_chg {f['spot_share_chg']:+.4f} ≥ {p['ssc_max']:+g}"
    return True, None, (f"RSI {_r(f.get('rsi_prev'))} → {_r(f.get('rsi'))} · vol_decay {_r(vd, 3)} · spot_share_chg {f['spot_share_chg']:+.4f} · "
                        f"ATR {_r(f.get('atr_pct'), 2)} %")


def _r(v, d=1) -> str:
    x = _fin(v)
    return "n/a" if x is None else f"{x:.{d}f}"


def in_window(spike_ms, T, th) -> bool:
    """the signal close T lies in [spike close, spike close + exhaustion_max_hours_after_spike]."""
    try:
        return int(spike_ms) <= int(T) <= int(spike_ms) + int(round(exhaustion_params(th)['max_h'] * HOUR_MS))
    except (TypeError, ValueError):
        return False


# ── 🧯 EXH_SSC_OIVOL entry filter (DECISION_LOG 582 — operator, DECLARED OVERRIDE) ──────────────────────────────────────────────────
# BLOCK a signal the rule passed when BOTH (a) spot_share_chg > exhaustion_ssc_oivol_ssc_min (−0.0366; the rule itself needs < −0.0066, so
# the block band is −0.0366 < ssc < −0.0066 — the spot share falls only a little) AND (b) oi_vol = OI_usd ÷ vol24 > exhaustion_ssc_oivol_oivol_min
# (0.128 — open interest is large against the day's turnover). Study reports/EXH_BADDAY_2026-11-18.md (builder sq/build.py L95-110, prep.py L21):
#   OI_usd  Binance metrics sum_open_interest_value of the latest 5m row whose create_time (the vision file's label) is ≤ T − 5 min and ≥ T − 30 min,
#           T = the decision time (the signal 15m bar close). Live: GET /futures/data/openInterestHist (period 5m) → sumOpenInterestValue; the
#           latest row with T − 30 min ≤ timestamp ≤ T − 5 min. The API `timestamp` is the SNAPSHOT time (never shifted); the vision metrics files
#           label rows 5 min EARLY (create_time = snapshot − 5 min) from 2024-05 to 2026-11-15 and correctly before / after (DECISION_LOG 614,
#           reports/OI_TS_AUDIT_2026-11-21.md). So the study read the snapshot at ≤ T (one period fresher than live, NO look-ahead; aligned
#           re-run: blocked cohort −0.63 → −0.56 %, still < 0 at 95 %) and live reads ≤ T − 5 min. The 11-18 parity check (BTCUSDT 11-17) matched
#           only because it fell after vision's 11-16 fix.
#   vol24   the rule's own 24 h quote volume (features()['vol24'] — the 288 closed 5m bars ending at the last closed bar = the study's vol24_k).
# Unreadable OI (error, empty, stale, non-positive) → FAIL-OPEN (trade), counted EXH_SSC_OIVOL_UNREAD. Strict cuts (> / >), as in the study.
OI_LAG_MS = 5 * 60_000                    # (582; DL 614) the API timestamp is the snapshot time → live reads the snapshot ≥ 5 min old
OI_MAX_AGE_MS = 30 * 60_000
OI_LIMIT = 12                              # rows asked for (1 h of 5m periods ending at T) — a weight-0 data endpoint


def ssc_oivol_enabled(th) -> bool:
    """the EXH_SSC_OIVOL switch (exhaustion_ssc_oivol_block_enabled); anything but True = off."""
    return getattr(th, 'exhaustion_ssc_oivol_block_enabled', False) is True


def oi_pick(rows, T) -> Tuple[Optional[float], Optional[int]]:
    """(OI_usd, its timestamp ms) of the latest openInterestHist row with T − 30 min ≤ timestamp ≤ T − 5 min (the API timestamp = the
    snapshot time; DECISION_LOG 614 — one 5m period older than the study's read in the 2024-05 … 2026-11-15 vision era, no look-ahead). rows = [{'timestamp': ms, 'sumOpenInterestValue': '…'}, …] (any order). (None, None) when no usable row
    (empty / stale / unreadable / non-positive). Never raises."""
    best = None
    try:
        T = int(T)
        for r in rows or []:
            try:
                ts = int(r.get('timestamp'))
                v = _fin(r.get('sumOpenInterestValue'))
            except (TypeError, ValueError, AttributeError):
                continue
            if v is None or v <= 0 or ts > T - OI_LAG_MS or ts < T - OI_MAX_AGE_MS:
                continue
            if best is None or ts > best[1]:
                best = (v, ts)
    except (TypeError, ValueError):
        return None, None
    return best if best is not None else (None, None)


def oi_vol(oi_usd, vol24) -> Optional[float]:
    """OI_usd ÷ the 24 h quote volume; None on a bad / non-positive input."""
    o, v = _fin(oi_usd), _fin(vol24)
    if o is None or v is None or o <= 0 or v <= 0:
        return None
    return o / v


def ssc_oivol_block(ssc, oi_usd, vol24, th) -> Tuple[bool, bool, Optional[float]]:
    """(block, unread, oi_vol) — block = spot_share_chg > oivol_ssc_min AND oi_vol > oivol_min (strict). unread = the OI ratio (or the
    spot-share change) is unreadable → never a block (FAIL-OPEN; the caller counts EXH_SSC_OIVOL_UNREAD when the filter is on). The switch
    is the caller's (the ratio is stamped whether or not the filter is on). Never raises."""
    p = exhaustion_params(th)
    ov = oi_vol(oi_usd, vol24)
    s = _fin(ssc)
    if ov is None or s is None:
        return False, True, ov
    return bool(s > p['oivol_ssc_min'] and ov > p['oivol_min']), False, ov


# ── 🌡⏱ EXH_BEAR80 + EXH_EARLY_SPIKE entry blocks (DECISION_LOG 650 — operator, DECLARED OVERRIDE) ───────────────────────────────────────
# FRENZY-universe signals only (the lines were built and backtested on FRENZY episodes; WIDE keeps its own DL 585 gate). Judged after every
# other RULE gate (execution refusals — book full / late / depth guard — come later and are not modelled), so a block = a signal the rule
# stack would otherwise have sent to the order path (what the revert scout prices). BEAR80: the market breadth
# (the scan's published breadth snapshot — the value stamped as entry_bear_pct, which the observe line read) > bear_max (80, strict); no
# snapshot ≤ 30 min old (restart / stalled scan) → None → FAIL-OPEN (counted EXH_BEAR80_UNREAD). EARLY_SPIKE: hours after the spike (rounded to 2 decimals, exactly the
# entry_frenzy_hours stamp) < min_h_spike (0.5, strict). BEAR80 is judged first (a signal in both zones is counted once, as BEAR80).

def bear80_enabled(th) -> bool:
    """the EXH_BEAR80 switch (exhaustion_bear80_block_enabled); anything but True = off."""
    return getattr(th, 'exhaustion_bear80_block_enabled', False) is True


def early_spike_enabled(th) -> bool:
    """the EXH_EARLY_SPIKE switch (exhaustion_early_spike_block_enabled); anything but True = off."""
    return getattr(th, 'exhaustion_early_spike_block_enabled', False) is True


def crowded_enabled(th) -> bool:
    """the EXH_CROWDED_SHORTS switch (exhaustion_crowded_shorts_block_enabled); anything but True = off."""
    return getattr(th, 'exhaustion_crowded_shorts_block_enabled', False) is True


# 🫂 (DECISION_LOG 694, operator 2026-12-09 at the B28 review, DECLARED OVERRIDE, PAPER) EXH_CROWDED_SHORTS — market-wide: while BTC's last SETTLED
# funding rate is below crowded_max (0: negative = the whole market crowded short), no EXHAUSTION_SHORT entry, every universe. Theory: crowded shorts
# everywhere are squeezed as the market recovers, so a single exhausted coin is lifted with the market instead of fading. Backtest 2024–26 (today's
# exit): zone 426 · 46 % · +0.03 vs 1,876 · +1.01, day-clustered 90 % CI −1.50 … −0.48, worse in 5 / 5 half-years; blocking it DCR +1.119 → +1.142 %/day,
# max DD −55.3 → −39.7 %. B28 (in-sample) 5 · 0 W · −4.92. Unreadable → FAIL-OPEN (counted EXH_CROWDED_SHORTS_UNREAD).
def crowded_block(btc_funding, th) -> Tuple[Optional[str], bool, str]:
    """(block code or None, unread, reason) for BTC's last settled funding (a decimal per settlement). Switch off → (None, False, ""). Never raises."""
    try:
        if not crowded_enabled(th):
            return None, False, ""
        f = _fin(btc_funding)
        if f is None:
            return None, True, "BTC settled funding unreadable — EXH_CROWDED_SHORTS skipped (fail-open)"
        cut = exhaustion_params(th)['crowded_max']
        if f < cut - 1e-12:
            return B_CROWDED, False, (f"BTC funding {f * 100:+.4f} % < {cut * 100:+.4f} % — the market is crowded short (DL 694 declared override, shadow-priced)")
        return None, False, ""
    except Exception:
        return None, True, "crowded-shorts judge error (fail-open)"


# 🕯 (DECISION_LOG 747, operator 2026-12-12 "yes build E2 as filter", DECLARED OVERRIDE, PAPER) EXH_E2 — an EXH short that rolled over WITHOUT a
# fresh push (the coin rose ≤ 5 % over the 3 h before the signal) under an OLD 24 h high (set > 1 h before the signal): a stale top that can
# re-break up, not a fresh top rolling over. FRENZY universe only (the evidence is FRENZY-only; WIDE keeps its own gates). Backtest 1,672 EXH
# fills 2024–26 at today's exit: zone 39 · 33 % · −0.86 vs +1.20; blocking total +1,946 → +1,979, DCR +1.19 → +1.21 %/day, max DD −41.3 →
# −36.5 % (DESIGN 11 · −1.00, HOLDOUT 28 · −0.80). Locked bar misses only confidence (P 0.83 < 0.95) → declared override. The research read
# 1m bars (scripts/scout_exh_e2_741.py); live reads the 5m perp klines _exhaustion_judge already holds (same span, same max high; the high's
# bar open can be ≤ 4 min earlier). Unreadable → FAIL-OPEN (counted EXH_E2_UNREAD).
E2_MIN_BARS_24H, E2_MIN_BARS_3H = 270, 33    # real 5m bars (of 288 / 36) in the 24 h / 3 h before the signal; fewer → UNREAD


def e2_enabled(th) -> bool:
    """the EXH_E2 switch (exhaustion_e2_block_enabled); anything but True = off."""
    return getattr(th, 'exhaustion_e2_block_enabled', False) is True


def e2_features(rows, T) -> Tuple[Optional[float], Optional[float]]:
    """(run-up 3 h %, hours since the 24 h high) at the signal close T from the perp 5m klines ([open ms, o, h, l, c, …], closed bars only).
    Bars used: open in [T − 24 h, T) (grid5: CLOSED by T). run-up = the close of the last of them ÷ the open of the first bar opening ≥ T − 3 h,
    − 1, × 100. age = (T − the open of the bar holding the max high; the OLDEST bar if the max repeats, = np.argmax) ÷ 1 h. Fewer than
    E2_MIN_BARS_24H real bars in the 24 h or E2_MIN_BARS_3H in the 3 h → (None, None). PURE, never raises."""
    try:
        T = int(T)
        lo, lo3 = T - 24 * HOUR_MS, T - 3 * HOUR_MS
        real = set()
        for r in rows or []:
            t0 = int(r[0])
            if t0 % BAR_MS == 0 and lo <= t0 and t0 + BAR_MS <= T:
                real.add(t0)
        if len(real) < E2_MIN_BARS_24H or sum(1 for t0 in real if t0 >= lo3) < E2_MIN_BARS_3H:
            return None, None
        g = grid5(rows, T)
        if g is None:
            return None, None
        t, o, h, _l, c, _q = g
        idx = [i for i, t0 in enumerate(t) if t0 >= lo]
        i3 = [i for i in idx if t[i] >= lo3]
        if not idx or not i3:
            return None, None
        first3 = next((i for i in i3 if t[i] in real), None)   # a real bar's open (a filled gap bar has no open of its own)
        if first3 is None or not o[first3] or o[first3] <= 0:
            return None, None
        run = (c[idx[-1]] / o[first3] - 1.0) * 100.0
        hmax, ih = None, None
        for i in idx:
            if t[i] not in real:              # (747 review) a grid5 gap-filler carries the previous close (maybe from before the window) — skip it
                continue
            if hmax is None or h[i] > hmax:   # strict → the OLDEST bar wins a tie (np.argmax)
                hmax, ih = h[i], i
        age = (T - t[ih]) / HOUR_MS
        if not (math.isfinite(run) and math.isfinite(age)):
            return None, None
        return run, age
    except Exception:
        return None, None


def e2_block(runup, age, universe, th) -> Tuple[Optional[str], bool, str]:
    """(block code or None, unread, reason). Switch off or a WIDE episode → (None, False, ""). Unreadable → (None, True, why) — FAIL-OPEN.
    BLOCK iff run-up ≤ exhaustion_e2_runup_max_pct AND age > exhaustion_e2_high_age_min_h. Never raises."""
    try:
        if not e2_enabled(th):
            return None, False, ""
        if str(universe or UNIV_FRENZY).upper() != UNIV_FRENZY:
            return None, False, ""
        u, a = _fin(runup), _fin(age)
        if u is None or a is None:
            return None, True, "3 h run-up / 24 h high age unreadable — EXH_E2 skipped (fail-open)"
        p = exhaustion_params(th)
        if u <= p['e2_runup_max'] + 1e-12 and a > p['e2_age_min']:
            return B_E2, False, (f"3 h run-up {u:+.2f} % ≤ {p['e2_runup_max']:g} % under a 24 h high {a:.2f} h old > {p['e2_age_min']:g} h — "
                                 "no fresh push under a stale top (DL 747 declared override, shadow-priced)")
        return None, False, ""
    except Exception:
        return None, True, "EXH_E2 judge error (fail-open)"


def ddrsi_enabled(th) -> bool:
    """the EXH_DD_BTCRSI switch (exhaustion_ddrsi_block_enabled); anything but True = off."""
    return getattr(th, 'exhaustion_ddrsi_block_enabled', False) is True


def ddrsi_block(btc_dd30, btc_rsi5, universe, th) -> Tuple[Optional[str], bool, str]:
    """📉 (DECISION_LOG 760, declared override) (block code or None, unread, reason). btc_dd30 = BTC % under its 30-day high from the last CLOSED
    daily candle (services.distribution.btc_dd30, the engine's cached read) · btc_rsi5 = BTC RSI(14) on the last CLOSED 5m bar (fresh, else None).
    Switch off or a WIDE episode → (None, False, ""). Unreadable → (None, True, why) — FAIL-OPEN. BLOCK iff btc_dd30 ≤ exhaustion_ddrsi_btc_dd_max_pct
    AND btc_rsi5 ≥ exhaustion_ddrsi_btc_rsi_min (a BTC intraday bounce inside a deep drawdown = a relief-rally moment). Never raises."""
    try:
        if not ddrsi_enabled(th):
            return None, False, ""
        if str(universe or UNIV_FRENZY).upper() != UNIV_FRENZY:
            return None, False, ""
        d, r = _fin(btc_dd30), _fin(btc_rsi5)
        if d is None or r is None:
            return None, True, "BTC 30-day drawdown / BTC 5m RSI unreadable — EXH_DD_BTCRSI skipped (fail-open)"
        p = exhaustion_params(th)
        if d <= p['ddrsi_dd_max'] + 1e-12 and r >= p['ddrsi_rsi_min'] - 1e-12:
            return B_DDRSI, False, (f"BTC {d:+.1f} % under its 30-day high (≤ {p['ddrsi_dd_max']:g} %) and BTC 5m RSI {r:.1f} ≥ {p['ddrsi_rsi_min']:g} — "
                                    "a BTC bounce inside a deep drawdown (DL 760 declared override, shadow-priced)")
        return None, False, ""
    except Exception:
        return None, True, "EXH_DD_BTCRSI judge error (fail-open)"


def old_top_enabled(th) -> bool:
    """the EXH_OLD_TOP switch (exhaustion_old_top_block_enabled); anything but True = off."""
    return getattr(th, 'exhaustion_old_top_block_enabled', False) is True


def old_top_block(age, universe, th) -> Tuple[Optional[str], bool, str]:
    """🏔 (DECISION_LOG 832, declared override) (block code or None, unread, reason). age = hours since the 24 h high at the signal close (e2_features,
    stamped entry_exh_high_age_h; whole 5m bars). Switch off or a WIDE episode → (None, False, ""). Unreadable → (None, True, why) — FAIL-OPEN.
    BLOCK iff age > exhaustion_old_top_max_age_h (exactly the cut = traded): the top is old, so this RSI cross is a later, weaker bounce rolling
    over — not the exhaustion of the push that made the high. Never raises."""
    try:
        if not old_top_enabled(th):
            return None, False, ""
        if str(universe or UNIV_FRENZY).upper() != UNIV_FRENZY:
            return None, False, ""
        a = _fin(age)
        if a is None:
            return None, True, "24 h high age unreadable — EXH_OLD_TOP skipped (fail-open)"
        cut = exhaustion_params(th)['old_top_max_age']
        if a > cut + 1e-9:
            return B_OLD_TOP, False, (f"the 24 h high is {a * 60:.0f} min old > {cut * 60:g} min — a later bounce under an old top "
                                      "(DL 832 declared override, shadow-priced)")
        return None, False, ""
    except Exception:
        return None, True, "EXH_OLD_TOP judge error (fail-open)"


def squeeze_enabled(th) -> bool:
    """the EXH_SQUEEZE switch (exhaustion_squeeze_block_enabled); anything but True = off."""
    return getattr(th, 'exhaustion_squeeze_block_enabled', False) is True


def squeeze_needs_funding(oi_vol, ret_1h, universe, th) -> bool:
    """🧨 (838) True when the coin's settled funding still decides: switch on, FRENZY, and neither other leg already says no (an unreadable leg
    does not). The engine reads the funding only then — most signals cost no extra request. Never raises."""
    try:
        if not squeeze_enabled(th) or str(universe or UNIV_FRENZY).upper() != UNIV_FRENZY:
            return False
        o, r = _fin(oi_vol), _fin(ret_1h)
        return not ((o is not None and o > exhaustion_params(th)['squeeze_oivol_max'] + 1e-12) or (r is not None and r <= 0))
    except Exception:
        return False


def squeeze_block(funding, oi_vol, ret_1h, universe, th) -> Tuple[Optional[str], bool, str]:
    """🧨 (DECISION_LOG 838, declared override) (block code or None, unread, reason). funding = the coin's last SETTLED funding rate (a decimal per
    settlement, Binance's public history — not the running estimate) · oi_vol = open interest ÷ 24 h volume (EXH_SSC_OIVOL's stamp) · ret_1h =
    the coin's last hour, %. BLOCK iff funding ≤ exhaustion_squeeze_funding_max_pct AND oi_vol ≤ exhaustion_squeeze_oivol_max AND ret_1h > 0:
    the shorts are crowded and pay heavily while the price still rises = a squeeze still running, not a push that ran out. Switch off or a WIDE
    episode → (None, False, ""). Any leg that says no → no block, whatever the others are; else an unreadable leg → (None, True, why), FAIL-OPEN.
    Never raises."""
    try:
        if not squeeze_needs_funding(oi_vol, ret_1h, universe, th):
            return None, False, ""
        p, f, o, r = exhaustion_params(th), _fin(funding), _fin(oi_vol), _fin(ret_1h)
        if f is not None and f * 100.0 > p['squeeze_fund_max'] + 1e-9:
            return None, False, ""
        if f is None or o is None or r is None:
            return None, True, "coin funding / open interest / last hour unreadable — EXH_SQUEEZE skipped (fail-open)"
        return B_SQUEEZE, False, (f"funding {f * 100:+.2f} % ≤ {p['squeeze_fund_max']:g} %, OI/vol24 {o:.3f} ≤ {p['squeeze_oivol_max']:g} and the coin "
                                  f"{r:+.1f} % in the last hour — a squeeze still running (DL 838 declared override, shadow-priced)")
    except Exception:
        return None, True, "EXH_SQUEEZE judge error (fail-open)"


RALLY_1H_BARS, RALLY_DAYS = 2160, 1000   # 90 days of 1h highs · daily closes (the EMA200 needs ≥ 600 to settle)
ACCT_LAG_MS, ACCT_WIN_MS, ACCT_TOL_MS, ACCT_MAX_AGE_MS, ACCT_LIMIT = 600_000, 1_800_000, 600_000, 1_800_000, 24


def _ema_last(xs, n) -> float:
    e, k = xs[0], 2.0 / (n + 1)
    for x in xs[1:]:
        e += k * (x - e)
    return e


def btc_rally_inputs(h1, d1, hc) -> Optional[Dict[str, float]]:
    """🐂 (DECISION_LOG 865) BTC's readings at the full hour hc from its 1h klines (≥ 2,160, any order) and daily klines (≥ 600): r7 = 7-day change %,
    off90 = % under its 90-day high (≤ 0), up = 1h close > EMA50(1h), day_up = EMA50 > EMA200 on closed days. None on gaps / stale / short. Pure."""
    try:
        hc = int(hc)
        h = {int(r[0]): (float(r[2]), float(r[4])) for r in h1 or [] if int(r[0]) < hc}
        ts = sorted(h)
        d = {int(r[0]): float(r[4]) for r in d1 or [] if int(r[0]) + 86_400_000 <= hc}
        ds = sorted(d)
        if len(ts) < RALLY_1H_BARS or ts[-1] != hc - HOUR_MS or ts[-1] - ts[-RALLY_1H_BARS] != (RALLY_1H_BARS - 1) * HOUR_MS:
            return None
        if len(ds) < 600 or ds[-1] != hc // 86_400_000 * 86_400_000 - 86_400_000 or ds[-1] - ds[0] != (len(ds) - 1) * 86_400_000:
            return None
        c, dc = [h[t][1] for t in ts], [d[t] for t in ds]
        out = dict(r7=(c[-1] / c[-169] - 1) * 100, off90=(c[-1] / max(h[t][0] for t in ts[-RALLY_1H_BARS:]) - 1) * 100,
                   up=float(c[-1] > _ema_last(c, 50)), day_up=float(_ema_last(dc, 50) > _ema_last(dc, 200)))
        return out if all(math.isfinite(v) for v in out.values()) else None
    except Exception:
        return None


def acct_chg30(rows, T) -> Optional[float]:
    """🐂 (865) the change over 30 min of the top-trader long/short ACCOUNT ratio, from topLongShortAccountRatio 5m rows. The newest row used is the
    study's: its snapshot ≥ 10 min before T (≤ 30 min), minus the row nearest 30 min earlier (± 10 min). None when unreadable. Pure."""
    try:
        T = int(T)
        p = sorted((int(r['timestamp']), float(r['longShortRatio'])) for r in rows or [])
        p = [(t, v) for t, v in p if t <= T - ACCT_LAG_MS and math.isfinite(v) and v > 0]
        if not p or T - p[-1][0] > ACCT_MAX_AGE_MS:
            return None
        tgt = p[-1][0] - ACCT_WIN_MS
        t0, v0 = min(p, key=lambda x: (abs(x[0] - tgt), x[0]))
        return p[-1][1] - v0 if abs(t0 - tgt) <= ACCT_TOL_MS else None
    except Exception:
        return None


def rally_judged(universe, th) -> bool:
    """🐂 (865) True when EXH_RALLY judges this signal: exhaustion_rally_block_enabled is True and the episode is FRENZY."""
    return getattr(th, 'exhaustion_rally_block_enabled', False) is True and str(universe or UNIV_FRENZY).upper() == UNIV_FRENZY


def rally_on(x, th) -> Optional[bool]:
    """🐂 (865) BTC in a rally: 7 days ≥ +5 % ∧ ≤ 5 % under its 90-day high ∧ 1h close > EMA50(1h) ∧ daily EMA50 > EMA200. None = unread. Never raises."""
    try:
        if not x:
            return None
        p = exhaustion_params(th)
        return bool(x['r7'] >= p['rally_r7_min'] and x['off90'] >= -p['rally_off90_max'] and x['up'] > 0 and x['day_up'] > 0)
    except Exception:
        return None


def rally_block(x, chg, universe, th) -> Tuple[Optional[str], bool, str]:
    """🐂 (DECISION_LOG 865, declared override) (block code or None, unread, reason). x = btc_rally_inputs · chg = acct_chg30. BLOCK iff BTC is in a
    rally AND the top traders are not turning against the coin (chg ≥ exhaustion_rally_acct_chg_min): in a rally a strong coin keeps running unless
    they do. Switch off / WIDE / no rally → (None, False, ""). Unreadable BTC, or an unreadable ratio in a rally → (None, True, why), FAIL-OPEN.
    Never raises."""
    try:
        if not rally_judged(universe, th):
            return None, False, ""
        on = rally_on(x, th)
        if on is None:
            return None, True, "BTC 1h / daily candles unreadable — EXH_RALLY skipped (fail-open)"
        if not on:
            return None, False, ""
        c, cut = _fin(chg), exhaustion_params(th)['rally_acct_min']
        if c is None:
            return None, True, "top-trader account ratio unreadable in a BTC rally — EXH_RALLY skipped (fail-open)"
        if c >= cut - 1e-9:
            return B_RALLY, False, (f"BTC rally ({x['r7']:+.1f} % in 7 days, {x['off90']:+.1f} % from its 90-day high) and top traders not turning against the "
                                    f"coin (account ratio {c:+.3f} in 30 min ≥ {cut:g}) — DL 865 declared override, shadow-priced")
        return None, False, ""
    except Exception:
        return None, True, "EXH_RALLY judge error (fail-open)"


REV_1H_BARS, REV_MIN_BARS, REV_BACK_MS, REV_MIN_PAIRS = 499, 200, HOUR_MS, 30


def btc_reversal_inputs(h1, hc) -> Optional[Dict[str, float]]:
    """🔄 (DECISION_LOG 868) BTC at the full hour hc from its closed 1h klines (≥ 200 without a gap, any order): r4 = the change over the last 4 closed
    bars, %, atr = Wilder ATR(14) as % of the last close (ewm α = 1/14, the study's). None on gaps / stale / short. Pure."""
    try:
        hc = int(hc)
        b = {int(r[0]): (float(r[2]), float(r[3]), float(r[4])) for r in h1 or [] if int(r[0]) < hc}
        ts = sorted(b)
        if len(ts) < REV_MIN_BARS or ts[-1] != hc - HOUR_MS or ts[-1] - ts[0] != (len(ts) - 1) * HOUR_MS:
            return None
        c = [b[t][2] for t in ts]
        a = b[ts[0]][0] - b[ts[0]][1]
        for t, pc in zip(ts[1:], c):
            h, l, _ = b[t]
            a += (max(h - l, abs(h - pc), abs(l - pc)) - a) / 14.0
        out = dict(r4=(c[-1] / c[-5] - 1) * 100, atr=a / c[-1] * 100)
        return out if all(math.isfinite(v) for v in out.values()) and out['atr'] > 0 else None
    except Exception:
        return None


def bear_share_ago(ohlcvs, flat, back_ms=REV_BACK_MS) -> Optional[float]:
    """🔄 (868) the bearish share (% of the scanned coins whose 5m EMA20 fell by more than `flat` % over 3 bars — the [BREADTH] measure) `back_ms` ago,
    from the candles this scan already holds: the SAME coins as the current reading, so it needs no history and survives a restart. None when fewer
    than 30 coins, or under 80 % of them, can be read. Pure, never raises."""
    try:
        n = bear = 0
        for rows in ohlcvs or []:
            try:
                end = int(rows[-1][0]) - int(back_ms)
                c = [float(r[4]) for r in rows if int(r[0]) <= end]
                if len(c) < 60 or int(rows[len(c) - 1][0]) != end:
                    continue
                e = [c[0]]
                for x in c[1:]:
                    e.append(e[-1] + (x - e[-1]) * 2.0 / 21.0)
                v = (e[-1] - e[-4]) / e[-4] * 100
                if math.isfinite(v):
                    n += 1
                    bear += v < -float(flat)
            except Exception:
                continue
        return round(100.0 * bear / n, 1) if n >= max(REV_MIN_PAIRS, 0.8 * len(ohlcvs)) else None
    except Exception:
        return None


def reversal_judged(universe, th) -> bool:
    """🔄 (868) True when EXH_REVERSAL judges this signal: exhaustion_reversal_block_enabled is True and the episode is FRENZY."""
    return getattr(th, 'exhaustion_reversal_block_enabled', False) is True and str(universe or UNIV_FRENZY).upper() == UNIV_FRENZY


def reversal_block(x, bear_chg, universe, th) -> Tuple[Optional[str], bool, str]:
    """🔄 (DECISION_LOG 868, declared override) (block code or None, unread, reason). x = btc_reversal_inputs · bear_chg = the bearish share now − 60 min
    ago (points). BLOCK iff the market turns up with force: bear_chg ≤ −exhaustion_reversal_bear_drop_min AND BTC's 4 h change ≥
    exhaustion_reversal_btc_4h_min_pct AND BTC's 1h ATR ≥ exhaustion_reversal_btc_atr1h_min_pct (every cut inclusive). One readable leg that says no →
    (None, False, ""). Otherwise an unreadable leg → (None, True, why), FAIL-OPEN. Switch off / WIDE → never. Never raises."""
    try:
        if not reversal_judged(universe, th):
            return None, False, ""
        p = exhaustion_params(th)
        d, r4, atr = _fin(bear_chg), _fin((x or {}).get('r4')), _fin((x or {}).get('atr'))
        legs = [None if d is None else d <= -p['rev_drop_min'] + 1e-9, None if r4 is None else r4 >= p['rev_btc4h_min'] - 1e-9,
                None if atr is None else atr >= p['rev_atr1h_min'] - 1e-9]
        if False in legs:
            return None, False, ""
        if None in legs:
            return None, True, ("bearish share 60 min ago" if d is None else "BTC 1h candles") + " unreadable — EXH_REVERSAL skipped (fail-open)"
        return B_REVERSAL, False, (f"market turning up with force: bearish share {d:+.1f} points in 60 min, BTC {r4:+.2f} % over 4 h, BTC 1h ATR {atr:.2f} % "
                                   f"— DL 868 declared override, shadow-priced")
    except Exception:
        return None, True, "EXH_REVERSAL judge error (fail-open)"


def fresh_top_mult(age, universe, th) -> float:
    """🏔 (DECISION_LOG 832) the invest-mult factor of an EXHAUSTION_SHORT on a FRESH top: exhaustion_fresh_top_size_mult when the switch
    exhaustion_fresh_top_size_enabled is True, the episode is FRENZY and the 24 h high is ≤ exhaustion_old_top_max_age_h old; else exactly 1.0
    (off, WIDE, old or unreadable — never a wider size on a doubt). Never raises."""
    try:
        if getattr(th, 'exhaustion_fresh_top_size_enabled', False) is not True or str(universe or UNIV_FRENZY).upper() != UNIV_FRENZY:
            return 1.0
        a, p = _fin(age), exhaustion_params(th)
        return float(p['fresh_mult']) if (a is not None and 0.0 <= a <= p['old_top_max_age'] + 1e-9) else 1.0
    except Exception:
        return 1.0


def regime_block(bear_pct, T, sp, universe, th) -> Tuple[Optional[str], bool, Optional[str]]:
    """(block code or None, bear unread, reason). bear_pct = the market bearish % now (None = not computed) · T = the signal bar close ms ·
    sp = the spike ms (the hours read = round((T − sp) / 1 h, 2), the stamp) · universe = FRENZY / WIDE (WIDE → never blocked). Each switch
    is checked here. Never raises."""
    try:
        if str(universe or UNIV_FRENZY).upper() != UNIV_FRENZY:
            return None, False, None
        p = exhaustion_params(th)
        unread = False
        if bear80_enabled(th):
            b = _fin(bear_pct)
            if b is None:
                unread = True
            elif b > p['bear_max']:
                return B_BEAR80, False, f"market {b:.1f} % bearish > {p['bear_max']:g} % — DL 650 declared override, shadow-priced"
        if early_spike_enabled(th):
            h = round((int(T) - int(sp)) / 3_600_000, 2)
            if h < p['min_h_spike']:
                return B_EARLY_SPIKE, unread, f"{h:.2f} h after the spike < {p['min_h_spike']:g} h — DL 650 declared override, shadow-priced"
        return None, unread, None
    except Exception:   # (650 review) never raises — any bad input → no block
        return None, False, None


# ── EXIT (paper = live) ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def exit_levels(atr_pct, th) -> Tuple[Optional[float], Optional[float]]:
    """(TP %, SL %) price distances from the fill: min(tp_atr × ATR%, tp_cap) and min(sl_atr × ATR%, sl_cap). (None, None) on bad ATR."""
    a = _fin(atr_pct)
    if a is None or a <= 0:
        return None, None
    p = exhaustion_params(th)
    return round(min(p['tp_atr'] * a, p['tp_cap']), 6), round(min(p['sl_atr'] * a, p['sl_cap']), 6)


def row_levels(row, th) -> Tuple[float, float]:
    """the (TP %, SL %) THIS row runs — its stamps (entry_exh_tp_pct / entry_exh_sl_pct), restart-proof; a missing / bad stamp → the cap
    (the widest level the rule allows: the study's cap, never wider). Works on an Order or a cache dict."""
    g = (lambda k: row.get(k)) if isinstance(row, dict) else (lambda k: getattr(row, k, None))
    if g('entry_strategy') == ENCORE_SHORT:   # 🔁🩳 (870) its own levels — never clamped to EXHAUSTION's caps
        from services.encore_short import row_levels as _ens_levels
        return _ens_levels(row, th)
    p = exhaustion_params(th)
    tp, sl = _fin(g('entry_exh_tp_pct')), _fin(g('entry_exh_sl_pct'))
    tp = tp if (tp is not None and 0 < tp <= p['tp_cap'] + 1e-9) else p['tp_cap']
    sl = sl if (sl is not None and 0 < sl <= p['sl_cap'] + 1e-9) else p['sl_cap']
    return tp, sl


def short_move_pct(entry_px, price) -> Optional[float]:
    e, x = _fin(entry_px), _fin(price)
    if not (e and e > 0 and x and x > 0):
        return None
    return (1.0 - x / e) * 100.0


def exhaustion_exit_for(entry_px, price, held_minutes, th, row=None, resting_tp=False) -> Tuple[bool, str, Optional[float]]:
    """EXHAUSTION_SHORT's own exit → (close, reason, line) on PRICE levels from the fill (ssd_capped: stop first): price ≥ fill × (1 + SL %)
    → STOP_LOSS · price ≤ fill × (1 − TP %) → FRENZY_TP (resting_tp=True → the resting maker limit books it; the engine's resting-TP gate is
    the safety net) · held ≥ max hold → MAX_HOLD_TIME. The levels come from the row (row_levels)."""
    tp, sl = row_levels(row or {}, th)
    _hold = max_hold_minutes(th, (row.get('entry_strategy') if isinstance(row, dict) else getattr(row, 'entry_strategy', None)) if row is not None else None)
    try:
        mv = short_move_pct(entry_px, price)
        if mv is not None and mv <= -sl + 1e-9:
            return True, "STOP_LOSS", -sl
        if mv is not None and mv >= tp - 1e-9 and not resting_tp:
            return True, TP_REASON, tp
        if held_minutes is not None and float(held_minutes) >= _hold:
            return True, "MAX_HOLD_TIME", (mv if mv is not None else -sl)
        return False, "MAX_HOLD_TIME", -sl
    except (TypeError, ValueError):
        return False, "MAX_HOLD_TIME", None


def max_hold_minutes(th, strategy=None) -> int:
    if strategy == ENCORE_SHORT:   # 🔁🩳 (870) its own 5 days
        from services.encore_short import max_hold_minutes as _ens_hold
        return _ens_hold(th)
    return int(round(exhaustion_params(th)['max_hold_h'] * 60))


def rtp_net_tp(entry_px, entry_fee_pct, maker_fee_rate, tp_pct) -> Optional[float]:
    """the NET take profit whose maker limit rests at fill × (1 − tp %): 100·m − entry fee % − the maker fee on the exit notional (the
    services.flatbase.rtp_net_tp formula with the row's own TP). None on bad input."""
    e, ef, mk, t = _fin(entry_px), _fin(entry_fee_pct), _fin(maker_fee_rate), _fin(tp_pct)
    if not (e and e > 0 and t and t > 0) or ef is None or mk is None or ef < 0 or mk < 0:
        return None
    m = t / 100.0
    net = 100.0 * m - ef - mk * 100.0 * (1.0 - m)
    return round(net, 6) if net > 0 else None


# ── slippage model + the revert gate ────────────────────────────────────────────────────────────────────────────────────────────────

def model_slip_pct(notional, q5) -> Optional[float]:
    """the study's fitted taker slippage, % of price, floored at 0: max(0, −0.042 + 0.276 · √(notional ÷ Q5)). None on bad input."""
    n, q = _fin(notional), _fin(q5)
    if n is None or n < 0 or q is None:
        return None
    return max(0.0, SLIP_A + SLIP_B * math.sqrt(n / max(q, 1.0)))


GATE_N, GATE_SLIP_MAX = 20, 0.25


def exit_era_579(tp_stamp, atr_stamp=None) -> bool:
    """🎯 (DECISION_LOG 579) True when the fill ran the exit override (TP min(20 × ATR, 10 %) / SL min(1.5 × ATR, 6 %)). The shipped exit
    stamps TP = min(3 × ATR, 5 %): never above 5 % and never above 3 × ATR; the override stamps either > 5 % (ATR > 0.25 %) or 20 × ATR
    (> 3 × ATR) — an exact split whenever both stamps are readable. Both stamps are rounded to 6 decimals, so the 3 × ATR test carries a
    relative + absolute margin (shipped: tp ≤ 3a + 3e-6 after rounding; override: tp = 20a ≫ 3a). A missing TP stamp → False (not counted).
    ⚠ Hard-codes the shipped 3× / 5 % exit: a FUTURE exit change must give this rule a new era (the scouts' registry pins go ⚠ STALE; the
    dashboard gate in main.py reads this same rule). Pure."""
    tp, a = _fin(tp_stamp), _fin(atr_stamp)
    if tp is None or tp <= 0:
        return False
    if tp > 5.0 + 1e-4:
        return True
    return a is not None and a > 0 and tp > 3.0 * a * (1 + 1e-4) + 1e-4


ERA_609_TP_CAP = 7.0
ERA_609_FROM = "2026-11-21 20:25:00"   # UTC — the DL 609 commit time (deep review #6); no TP-7 fill opens earlier (the scouts also floor on the commit)


def exit_era_609(tp_stamp, atr_stamp=None, opened_at=None) -> bool:
    """🎯 (DECISION_LOG 609) True when the fill ran the TP-7 exit (TP min(20 × ATR, 7 %) / SL min(1.5 × ATR, 6 %)): an override-era stamp
    (exit_era_579) that is ≤ 7 %. A DL 579-era (TP-10) stamp is > 7 % whenever 20 × ATR > 7 % (ATR > 0.35 %); below that the two eras stamp
    the same 20 × ATR and are indistinguishable (rare on FRENZY coins; the scouts also floor on the DL 609 commit time). A row OPEN at the
    deploy keeps its TP-10 stamp (it ran TP 10, then the clamped cap) → not counted. opened_at (datetime / ISO text, UTC): a fill opened
    before ERA_609_FROM is never TP-7 era — closes the low-ATR gap (review); None skips the date check. Pure."""
    tp = _fin(tp_stamp)
    if opened_at is not None:
        try:
            if str(opened_at).replace("T", " ")[:19] < ERA_609_FROM:
                return False
        except Exception:
            return False
    return bool(exit_era_579(tp_stamp, atr_stamp)) and tp is not None and tp <= ERA_609_TP_CAP + 1e-4
TAKER_EXIT_FREE = (TP_REASON,)             # a resting maker TP pays no slippage (the study's TP: maker strictly through by 1 tick)


def entry_leg_slip(model_slip, depth_mode=None, walk_pct=None) -> Optional[float]:
    """📖📐 (DECISION_LOG 584, deep review I2) the ENTRY leg of the re-pricing: an impact-mode paper fill already booked its modelled book walk
    (walk_pct) in its entry price → only max(0, model_slip − walk) is still owed; any other row (pre-584, sweep) → the full model_slip."""
    s, w = _fin(model_slip), _fin(walk_pct)
    if s is None:
        return None
    if str(depth_mode or '').strip().lower() == 'impact' and w is not None:
        return max(0.0, s - w)
    return s


def gate_net_pct(pnl_pct, close_reason, slip_pct, entry_slip=None) -> Optional[float]:
    """a paper fill re-priced with the modelled slippage: pnl % − slip (entry) − slip (exit, unless the maker TP booked it). entry_slip
    (584): the entry leg when it differs (entry_leg_slip); None → slip_pct."""
    p, s = _fin(pnl_pct), _fin(slip_pct)
    if p is None:
        return None
    s = s or 0.0
    e = _fin(entry_slip)
    e = s if e is None else e
    taker_exit = str(close_reason or '').upper().split(' ')[0] not in TAKER_EXIT_FREE
    return p - e - (s if taker_exit else 0.0)


def exhaustion_gate(fills) -> Tuple[str, str]:
    """🔒 (DECISION_LOG 578) the EXHAUSTION_SHORT revert gate on CLOSED bot fills (operator-closed excluded by the caller): fills = iterable of
    (opened_at, pnl_percentage, close_reason, model_slip_pct[, entry_leg_slip — DL 584: impact-mode fills owe only slip − walk at entry]). FROZEN: the first 20 fills by OPEN time, each re-priced with the modelled
    slippage (gate_net_pct) → avg ≤ 0 → OFF · mean modelled slippage > 0.25 % → OFF · else KEEP (paper; a live step is a new decision).
    COLLECTING before 20. Alert-only (the operator switches). Never raises."""
    try:
        f = sorted([(t[0], float(t[1]), str(t[2] or ''), _fin(t[3]), (_fin(t[4]) if len(t) > 4 else None)) for t in (fills or [])
                    if t[0] is not None and _fin(t[1]) is not None], key=lambda x: x[0])
        n = len(f)
        tail = " (alert-only · operator switches · DECISION_LOG 578)"
        rule = f"gate: first {GATE_N} fills re-priced with the modelled slippage avg ≤ 0 → OFF · mean modelled slippage > {GATE_SLIP_MAX:g} % → OFF"
        nets = [gate_net_pct(p, r, s, e) for _, p, r, s, e in f]
        sl = [s for _, _, _, s, _ in f if s is not None]
        if n < GATE_N:
            run = (f" · so far avg {sum(nets) / n:+.3f}% re-priced · mean slip {(sum(sl) / len(sl)) if sl else 0:.3f}%" if n else "")
            return "COLLECTING", f"⏳ {n}/{GATE_N} closed{run} — {rule}{tail}"
        first = nets[:GATE_N]
        fs = [s for _, _, _, s, _ in f[:GATE_N] if s is not None]
        avg = sum(first) / GATE_N
        ms = (sum(fs) / len(fs)) if fs else 0.0
        head = f"📋 first {GATE_N}: avg {avg:+.3f}% re-priced (raw {sum(t[1] for t in f[:GATE_N]) / GATE_N:+.3f}%) · mean modelled slip {ms:.3f}%"
        if avg <= 0:
            return "OFF", head + " → avg ≤ 0: switch EXHAUSTION_SHORT off" + tail
        if ms > GATE_SLIP_MAX:
            return "OFF", head + f" → slippage > {GATE_SLIP_MAX:g} %: switch EXHAUSTION_SHORT off" + tail
        return "KEEP", head + " → keep (paper)" + tail
    except Exception:
        return "COLLECTING", "gate unreadable"


# ── 🌐 the WIDE universe (DECISION_LOG 585 — operator-approved PAPER run, DECLARED OVERRIDE; reports/LEADS_DEEP_2026-11-18.md L4) ──────────
# EXHAUSTION's own detector also tracks spikes by the SAME bar rule as the FRENZY flag (services.frenzy.frenzy_walk: 30-min return ≥
# frenzy_spike_ret_pct ∧ last-hour quote volume ≥ X × the pair's normal hour ∧ ≥ frenzy_spike_min_hour_usd, verified, ≤ frenzy_max_hours old)
# with X = exhaustion_wide_spike_vol_mult (15) instead of frenzy_spike_vol_mult (20), on coins whose 24 h quote volume is ≥
# exhaustion_wide_min_vol_usd ($5M) at the signal. A FRENZY-flagged episode is always universe FRENZY (its $20M floor unchanged). Everything
# else (RSI cross, vol_decay, spot market + spot share, DL 582, DL 609 exit (TP 7; DL 579 before), one position per pair, the 72 h window) is EXHAUSTION's.
UNIV_FRENZY, UNIV_WIDE = "FRENZY", "WIDE"
B_WIDE_READ_CAP = "EXH_WIDE_READ_CAP"      # WIDE shortlist coins not read on a 15m close (count only — no episode known yet)


def wide_enabled(th) -> bool:
    """the WIDE switch (exhaustion_wide_enabled); anything but True = off. Needs EXHAUSTION itself on (the caller checks both)."""
    return getattr(th, 'exhaustion_wide_enabled', False) is True


class _WideTh:
    """a read-only view of the thresholds with frenzy_spike_vol_mult replaced by the WIDE multiple (every other walk field unchanged)."""
    __slots__ = ('_th', '_vm')

    def __init__(self, th, vm):
        self._th, self._vm = th, vm

    def __getattr__(self, k):
        if k == 'frenzy_spike_vol_mult':
            return self._vm
        return getattr(self._th, k)


def wide_walk_th(th):
    """the thresholds services.frenzy.frenzy_walk reads for the WIDE detector (frenzy_spike_vol_mult → exhaustion_wide_spike_vol_mult)."""
    return _WideTh(th, exhaustion_params(th)['wide_vol_mult'])


def universe_min_vol(universe, th) -> float:
    """the 24 h quote-volume floor of an episode's universe: WIDE → exhaustion_wide_min_vol_usd · anything else → exhaustion_min_vol_usd."""
    p = exhaustion_params(th)
    return p['wide_min_vol'] if universe == UNIV_WIDE else p['min_vol']


def pick_episode(cands) -> Tuple[Optional[int], Optional[str]]:
    """cands = [(spike_ms, universe)] of the pair's TRACKING episodes whose window holds the bar → (spike_ms, universe): a FRENZY episode
    wins (always FRENZY when one is in its window — its later spike as the study's ep_of), else the latest WIDE one. (None, None) on none."""
    fz = [sp for sp, u in cands or () if u != UNIV_WIDE]
    if fz:
        return max(fz), UNIV_FRENZY
    wd = [sp for sp, u in cands or () if u == UNIV_WIDE]
    return (max(wd), UNIV_WIDE) if wd else (None, None)


def wide_shortlist(allp, skip, chg: float, vmin_wide: float, exclude=(), cap: int = 30) -> Tuple[List[str], int]:
    """the coins the WIDE detector reads on a 15m close beyond the FRENZY read: the FRENZY shortlist rule (|24 h change| OR 24 h low→high
    range ≥ chg — services.trading_engine.frenzy_shortlist) at the WIDE floor (24 h ticker quote volume ≥ vmin_wide), minus `exclude` (pairs
    already read), biggest move first, at most `cap`. → (taken, n qualifying). Pure."""
    def _mv(p):
        try:
            return max(abs(float(p.get('change_24h') or 0)), float(p.get('range_24h') or 0))
        except (TypeError, ValueError):
            return 0.0
    ex = set(exclude or ())
    q = []
    for p in allp or []:
        k = p.get('pair')
        try:
            v = float(p.get('volume_24h') or 0)
        except (TypeError, ValueError):
            v = 0.0
        if not k or k in ex or str(k).upper() in skip or not str(k).isascii() or v < vmin_wide or _mv(p) < chg:
            continue
        q.append(p)
    q.sort(key=lambda p: -_mv(p))
    return [p['pair'] for p in q[:max(0, int(cap))]], len(q)
