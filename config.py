"""
SCALPARS Trading Platform - Configuration
"""
from pydantic_settings import BaseSettings
from pydantic import BaseModel, field_validator
from typing import Dict, List, Optional
from enum import Enum
import json
import logging
import os


class ConfidenceLevel(str, Enum):
    NO_TRADE = "NO_TRADE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


class ConfidenceConfig(BaseModel):
    """Configuration for each confidence level"""
    enabled: bool = True
    trade_mode: str = "both"  # "long", "short", "both"
    leverage: float = 3.0
    investment_multiplier: float = 1.0  # Multiplier for investment size
    stop_loss: float = -0.4  # % of notional
    signal_active_sl: float = -0.40  # Wider SL used when entry signal is still active
    tp_min: float = 0.6  # % of notional
    pullback_trigger: float = 0.3  # % price pullback from peak
    gap_min: float = 0.08  # % minimum gap required (EMA5-EMA20)/price
    gap_max: float = 0.40  # % maximum gap allowed (filters overextended entries)
    gap_enabled: bool = True  # Whether to enforce gap requirement
    max_ema5_stretch: float = 0.12  # % max distance from EMA5 allowed for entry
    be_levels_enabled: bool = True  # Master toggle for break-even trailing stop levels
    # 3-Level Trailing Break-Even: progressive SL tightening as trade moves in favor
    be_level1_trigger: float = 0.08  # P&L % to activate Level 1 (micro-protection)
    be_level1_offset: float = -0.15  # SL once Level 1 active (reduce max loss)
    be_level2_trigger: float = 0.18  # P&L % to activate Level 2 (profit lock)
    be_level2_offset: float = 0.05   # SL once Level 2 active (small profit locked)
    be_level3_trigger: float = 0.25  # P&L % to activate Level 3 (full protection)
    be_level3_offset: float = 0.15   # SL once Level 3 active (meaningful profit locked)
    be_level4_trigger: float = 0.40  # P&L % to activate Level 4 (runner protection)
    be_level4_offset: float = 0.25   # SL once Level 4 active
    be_level5_trigger: float = 0.60  # P&L % to activate Level 5 (deep runner protection)
    be_level5_offset: float = 0.40   # SL once Level 5 active
    tp_trailing_enabled: bool = True  # Enable TP extension and trailing stop logic


class SignalThresholds(BaseModel):
    """Thresholds for signal generation"""
    # LONG conditions
    long_rsi_extreme: float = 30.0
    long_rsi_high: float = 30.0
    long_rsi_medium: float = 35.0
    long_rsi_low: float = 40.0
    
    # SHORT conditions
    short_rsi_extreme: float = 70.0
    short_rsi_high: float = 70.0
    short_rsi_medium: float = 65.0
    short_rsi_low: float = 60.0
    
    # ADX thresholds
    adx_extreme: float = 35.0
    adx_high: float = 25.0
    adx_medium: float = 20.0
    adx_low: float = 20.0
    
    # Volume threshold for EXTREME
    volume_multiplier: float = 1.5
    
    # Momentum signal thresholds (EMA5/EMA8 gap)
    ema_gap_threshold: float = 3.0  # % minimum EMA5-EMA8 gap for momentum signals (legacy fallback)
    ema_gap_threshold_long: float = 0.02  # Min EMA5-EMA8 gap for LONG entries
    ema_gap_threshold_short: float = 0.05  # Min EMA5-EMA8 gap for SHORT entries
    ema_gap_5_8_max: float = 0.0  # Max EMA5-EMA8 gap % for entry (0 = disabled) — DEPRECATED, kept for back-compat. Use ema_gap_5_8_max_long/_short below.
    # May 2: split EMA5-EMA8 max by direction (mirrors existing min split). When
    # both _long and _short are set, those override the legacy ema_gap_5_8_max.
    # Auto-migration in code: if legacy field is set and direction-split fields
    # are zero, populate both from legacy on first read.
    ema_gap_5_8_max_long: float = 0.0  # Max EMA5-EMA8 gap % for LONG entries (0 = disabled)
    ema_gap_5_8_max_short: float = 0.0  # Max EMA5-EMA8 gap % for SHORT entries (0 = disabled)
    adx_strong: float = 16.0  # ADX threshold for STRONG_BUY (SHORT)
    adx_very_strong: float = 30.0  # ADX threshold for VERY_STRONG (SHORT)
    adx_strong_long: float = 16.0  # ADX threshold for STRONG_BUY (LONG)
    adx_very_strong_long: float = 30.0  # ADX threshold for VERY_STRONG (LONG)
    momentum_adx_max_long: float = 100.0  # Max ADX for LONG entries (100 = disabled)
    momentum_ema20_filter_long: bool = True
    momentum_ema20_filter_short: bool = True
    momentum_ema20_slope_filter_long: bool = True
    momentum_ema20_slope_filter_short: bool = True
    momentum_ema20_slope_min_long: float = 0.0
    momentum_ema20_slope_min_short: float = 0.0
    # May 12: Range Position min filter (price position in 20-candle high-low range).
    # SHORT @ RP <2% = catastrophic pile-on zone (cross-batch: N=22, 32% WR, -$452).
    # 0 = disabled. Independent per direction.
    range_position_min_short: float = 0.0
    range_position_max_long: float = 100.0
    # May 24: BTC 1h Slope MAX guard. Block LONG entries when BTC 1h EMA20 slope
    # over the prior 3 hours exceeds the threshold — catches late-stage steep-rising
    # BTC trends where LONGs are mean-reversion candidates.
    # Cross-batch + today: slope > +0.15% LONG cohort N=26 / 30.8% WR / -$837 (today),
    # active-window pool also showed cliff at 0.12-0.15%. 0 = disabled.
    # SHORT side disabled by default (no clean cliff observed yet).
    # ⚖️ Aug-21 2026 (operator-directed; gate 56, DECISION_LOG 2026-08-21 (2)): LONG side
    # JSON 0.15 → 0 (OFF). The gate's May-24 founding evidence (N=26, mixed matched
    # population, pre-runner exits) was never re-adjudicated and it shipped with an
    # UNRESOLVED "over-block risk" watchlist tag. First-ever cohort isolation (Aug-19/21
    # +19% BTC rally, 109 sole-blocked screen-passing episodes, 14 distinct hours): 72%
    # armed (+0.40 before −0.70) — capacity-honest foregone ≈ $1,200-1,800/37h vs the
    # actual window's 1 trade. Largest single blocker of the rally (30.7% of 48h).
    # Climax protection intact via 70-100:40 cross + ADX>40 (both KEPT on their own data).
    # 🔒 REVERT (manual, no auto): fills with stamped entry_btc_1h_slope > 0.15 —
    # N≥10 across ≥4 dates, WR≤45% ∨ Σ<0 → restore 0.15. Falling-BTC tripwire shared
    # with gate 51. ⚠ Single-phase override, acknowledged (window-units: one bullish
    # phase); the SHORT cap (0.1) untouched.
    btc_1h_slope_max_long: float = 0.0
    btc_1h_slope_max_short: float = 0.0
    # Jun 3: minimum BTC 1h slope FLOOR (block entries when 1h slope is too steeply
    # NEGATIVE = shorting into a steep 1h crash = exhaustion/bounce). 0 = disabled;
    # a negative value activates. SHORT cross-batch: 1h slope < -0.60 = 0W/4L
    # (SEI, XRP, BTC, JTO). LONG left disabled (its loser zone is the FLAT band, not
    # the steep band — a different mechanism, not shipped here).
    btc_1h_slope_min_long: float = 0.0
    btc_1h_slope_min_short: float = 0.0
    # Jul 5: BTC 1h slope DEAD-BAND for LONGs — block a momentum LONG when |BTC 1h slope|
    # < this value (flat hourly = no macro carry → alt breakout has no sponsor → DOA).
    # The FLAT-band loser zone the Jun-3 comment above predicted, now measured: baseline
    # ML |1h|<0.05 = 7/43%WR/−0.19% avg vs flanks 27/93%WR (pullback flank is the shipped
    # 1hPullback 2× cell); fresh 07-05 both losers in-zone (RPL −0.016, ETHFI +0.024);
    # 6 of 8 cross-era losers, 6 pairs, monotone-worse toward 0, Fisher p≈0.01.
    # ⚠ N=9 discipline-override ship (operator-directed) — tight phantom revert:
    # PASS:LONG_BTC1H_DEADBAND ≥60% WR on N≥10 → set back to 0. 0 = disabled.
    long_btc_1h_deadband: float = 0.0
    # Jun 10: BTC 1h RSI FLOOR for SHORTs — block shorting when BTC's HOURLY RSI is already
    # deep-oversold (= shorting into the hourly bounce zone; the 1h twin of the 5m
    # climax-oversold block). Cross-batch matched shorts: 1hRSI<30 = -$940, 30-35 = -$382,
    # 35-40 = +$651 (monotonic; blocking <35 = NET +$1,322, helps 5 of 7 dates). 0 = disabled.
    btc_rsi_1h_min_short: float = 0.0
    # Jun 3: BTC-ACCELERATION CHASE filter (STATEFUL, evolution-vs-last-entry).
    # Blocks a LONG when the live BTC EMA20 slope is HIGHER than it was at the most
    # recent LONG that actually opened within `evo_chase_window_min` minutes — i.e.
    # BTC has accelerated since the last entry = chasing a maturing move = late.
    # Cross-batch (7-batch proxy, 30min): block cohort 30.8% WR / Σ-3.1% (net-losing,
    # the 4-loss clusters). Caught the 4 consecutive LONG losses on 06-03 (0/4) while
    # keeping both winners. LONG only; SHORT plumbed-but-disabled (untested side).
    evo_chase_filter_long_enabled: bool = False
    evo_chase_window_min: int = 30
    # May 10: minimum ADX delta (current ADX − ADX 1 candle ago).
    # Cross-sample validated 2-sample finding (May 4 224tr survivors + May 10 34tr):
    # ADXΔ <0.10 = ~17% WR / -0.42% Avg; ADXΔ ≥0.10 = ~62% WR / +0.03% Avg.
    # Independent per direction. SHORT side is essentially a no-op at 0.10
    # (only 1-2 trades affected per batch) — kept symmetric for simplicity.
    # 0 = disabled.
    min_adx_delta_long: float = 0.0
    min_adx_delta_short: float = 0.0
    # May 22: Entry Distance from EMA13 minimum filter (Pair Extension floor).
    # Block LONG entries with (price - ema13)/ema13 × 100 < min — these are
    # bottom-of-pullback bounce-buying entries that historically die at NP /
    # EMA13_CROSS_EXIT. Cross-batch evidence (153-trade LONG pool, 7 batches):
    # pair_ext < 0.20% = 9 trades / 7L / saves $250 / cuts $13 / ratio 19.82.
    # 0 = disabled. SHORT analog not yet validated.
    entry_dist_from_ema13_min_long: float = 0.0
    entry_dist_from_ema13_min_short: float = 0.0  # SHORT analog — uses abs(pair_ext_pct) when active. 0 = disabled.
    entry_dist_from_ema13_filter_enabled: bool = True  # Master toggle (May 22 UI ship).
    # May 2: per-pair EMA20 slope MAX filter (new). Block entry when
    # abs(pair_ema20_slope) > max — guards against over-extended pair trends.
    # 0 = disabled.
    momentum_ema20_slope_max_long: float = 0.0  # Max abs EMA20 slope % for LONG entries (0 = disabled)
    momentum_ema20_slope_max_short: float = 0.0  # Max abs EMA20 slope % for SHORT entries (0 = disabled)
    # May 2: BTC EMA20 slope MAX filter (new). Block entry when
    # abs(btc_ema20_slope) > max — guards against over-extended BTC trends
    # (late-cycle entries when BTC has already run too far).
    # 0 = disabled.
    btc_ema20_slope_max_long: float = 0.0  # Max abs BTC EMA20 slope % for LONG entries (0 = disabled)
    btc_ema20_slope_max_short: float = 0.0  # Max abs BTC EMA20 slope % for SHORT entries (0 = disabled)
    macro_trend_filter_enabled: bool = True
    macro_trend_neutral_mode: str = "both"  # "both" or "none"
    macro_trend_flat_threshold: float = 0.07  # DEPRECATED — kept for backward compat
    macro_trend_flat_threshold_long: float = 0.0  # % change below which EMA20 slope is NEUTRAL for longs (0 = any slope counts)
    macro_trend_flat_threshold_short: float = 0.02  # % change below which EMA20 slope is NEUTRAL for shorts
    momentum_long_rsi_min: float = 55.0  # Min RSI for momentum LONG (0 = disabled)
    momentum_long_rsi_max: float = 100.0  # Max RSI for momentum LONG (100 = disabled)
    momentum_short_rsi_max: float = 50.0  # Max RSI for momentum SHORT (100 = disabled)
    momentum_adx_max: float = 100.0  # Max ADX for momentum entries (100 = disabled)
    momentum_short_rsi_min: float = 30.0  # Min RSI for momentum SHORT - avoid shorting oversold (0 = disabled)
    btc_global_filter_enabled: bool = True  # Use BTC regime to gate all pairs (overrides per-pair regime)
    btc_rsi_min_long: float = 0  # Min BTC RSI to allow LONGs (0 = disabled)
    btc_rsi_max_long: float = 100  # Max BTC RSI to allow LONGs (100 = disabled)
    btc_rsi_min_short: float = 0  # Min BTC RSI to allow SHORTs (0 = disabled)
    btc_rsi_max_short: float = 100  # Max BTC RSI to allow SHORTs (100 = disabled)
    btc_adx_min_long: float = 0  # Min BTC ADX to allow LONGs (0 = disabled)
    btc_adx_max_long: float = 100  # Max BTC ADX to allow LONGs (100 = disabled)
    btc_adx_min_short: float = 0  # Min BTC ADX to allow SHORTs (0 = disabled)
    btc_adx_max_short: float = 100  # Max BTC ADX to allow SHORTs (100 = disabled)
    btc_rsi_min_long: float = 0  # Min BTC RSI to allow LONGs (0 = disabled)
    btc_rsi_max_long: float = 100  # Max BTC RSI to allow LONGs (100 = disabled)
    btc_rsi_min_short: float = 0  # Min BTC RSI to allow SHORTs (0 = disabled)
    btc_rsi_max_short: float = 100  # Max BTC RSI to allow SHORTs (100 = disabled)
    btc_adx_min_long: float = 0  # Min BTC ADX to allow LONGs (0 = disabled)
    btc_adx_max_long: float = 100  # Max BTC ADX to allow LONGs (100 = disabled)
    btc_adx_min_short: float = 0  # Min BTC ADX to allow SHORTs (0 = disabled)
    btc_adx_max_short: float = 100  # Max BTC ADX to allow SHORTs (100 = disabled)
    # SHORT-only BTC ADX block range (May 27, 2026 — see CLAUDE.md). Blocks SHORT entry when
    # btc_adx_block_min_short <= btc_adx < btc_adx_block_max_short. Both 0 = disabled.
    # Default 24/30 from cross-batch evidence (965-trade pool): BTC ADX 24-30 SHORT = 49% WR / -$16/tr.
    btc_adx_block_min_short: float = 0.0
    btc_adx_block_max_short: float = 0.0
    # 🛡 FAKE_BULL_GUARD — ✝ REVERTED 2026-08-16 by its own locked gate 47, 2 days after the
    # Aug-14 override ship (N=10 in-sample: 3W/7L·−$818). Forward replay of the first 12 blocked
    # would-be longs (price-stamped block logs → kline replay): 6W/6L = 50% would-be winners AND
    # phantom-net +4.65pp — BOTH revert legs tripped (already tripped at the first 6: 3W/3L,
    # net +1.37). The winner-rate leg is MODEL-FREE (+0.40 reached before −0.70). The mined
    # 4D pattern did not survive out-of-sample — textbook N=10 override fate; the tight gate
    # bounded the damage to ~2 days of phantom-only cost. Machinery kept (fields/UI/counter/
    # engine block) for a future re-hearing ONLY with N≥30 cross-batch evidence per the locked
    # promotion gates — do NOT re-enable on the original evidence. DECISION_LOG 2026-08-16.
    fake_bull_guard_enabled: bool = False
    fake_bull_guard_bull_pct_max: float = 71.0   # dormant (see revert note above)
    fake_bull_guard_tg_max: float = 0.01         # dormant (see revert note above)
    # BTC RSI band × BTC ATR conditional block (May 27, 2026 — A3 ship per CLAUDE.md).
    # Replaces the broad BTC RSI 65-70 block with a surgical "RSI band AND BTC ATR condition" filter.
    # Format per rule: "RSI_LO-RSI_HI:OP" where OP is "<X", ">X", or "X-Y". Multi-rule comma-separated.
    # Default "65-70:<0.10" blocks LONG when BTC RSI in [65, 70) AND BTC ATR < 0.10% (dead-tape top).
    # Cross-batch evidence (965-trade pool): 35 trades / 40% WR / -$1,118 / -$32/tr in this cell.
    # Save:cut ratio 3.99:1 (vs 1.91:1 for broad block) — preserves NEAR +$197 / GMT +$86 winners.
    btc_rsi_band_atr_block_long: str = ""
    btc_rsi_band_atr_block_short: str = ""
    btc_adx_dir_long: str = "both"  # BTC ADX direction filter for LONGs: "both", "rising", "falling"
    btc_adx_dir_short: str = "both"  # BTC ADX direction filter for SHORTs: "both", "rising", "falling"
    btc_trend_filter_enabled: bool = False  # BTC EMA20 vs EMA50 macro trend filter (May 5). Blocks countertrend entries: EMA20 > EMA50 blocks SHORTs, EMA20 < EMA50 blocks LONGs.
    adx_dir_long: str = "both"  # Pair ADX direction filter for LONGs: "both", "rising", "falling"
    adx_dir_short: str = "both"  # Pair ADX direction filter for SHORTs: "both", "rising", "falling"
    signal_lost_exit_enabled: bool = True  # Close when EMA5/EMA8 momentum reverses while in profit
    signal_lost_min_profit: float = 0.05  # Min P&L % (notional) to trigger signal-lost exit
    signal_lost_max_profit: float = 999.0  # Max P&L % for signal-lost exit (creates a range with min)
    signal_lost_flag_enabled: bool = True  # Flag trades at signal lost instead of exiting; let them run
    signal_lost_flag_security_min: float = -0.9  # Security gap lower bound for flagged trades
    signal_lost_flag_security_max: float = -0.7  # Security gap upper bound — flagged trades exit here if signal still lost
    # FL1 extension: flag STOP_LOSS_WIDE trades (instead of closing) and let them run to emergency backstop
    fl1_for_wide_sl_enabled: bool = True
    fl1_wide_sl_backstop: float = -1.2  # Emergency SL for FL1[WIDE_SL] trades (hit this → FL_EMERGENCY_SL)
    # FL2 double-flag: when a flagged trade hits the security gap, promote to FL2 with tighter recovery target
    fl2_enabled: bool = True
    fl2_recovery_target: float = -0.4  # Tight recovery target — close as FL_RECOVERED if P&L climbs back to this level
    fl2_deep_stop: float = -1.0  # Deep stop — close as FL_DEEP_STOP if P&L falls below this level
    ema5_slope_exit_enabled: bool = True  # Exit when EMA5 slope decelerates (momentum loss)
    ema5_slope_threshold: float = 0.01  # Min EMA5 slope % to stay in trade (0 = original behavior)
    pnl_trailing_trigger: float = 0.1  # Min peak P&L % to activate P&L trailing exit (0 = disabled)
    pnl_trailing_ratio: float = 0.5  # Ratio when signal lost (MOMENTUM_EXIT) -- tighter
    ema_gap_expanding_filter: bool = True  # Block entry if EMA5-EMA8 gap is compressing (current <= previous candle)
    # Jun 8: strictness mode for the gap-expanding filter. 'both' (legacy) = block unless the
    # EMA5-EMA13 gap beats BOTH prev1 AND prev2 candles (a fresh 3-bar expansion high — very
    # strict, the #1 entry blocker at 31% of all blocks). 'prev2_only' = block only if the gap
    # fails prev2 (tolerates a 1-candle pause within an intact trend; admits "MARGINAL" entries
    # the strict rule rejected). Trades admitted by prev2_only that would have failed prev1 are
    # tagged entry_gap_expand_marginal=True so the cohort's WR can be isolated. Default 'both'.
    ema_gap_expanding_mode: str = 'both'  # 'both' | 'prev2_only'
    # Jul 13: GAPFLAT PROBE — real-data A/B on the #1 entry blocker (PAIR_EMA_GAP_NOT_EXPANDING,
    # ~22% of all blocks, never counterfactual-tested; blocks aren't stored so no offline re-sim is
    # possible). When enabled, a momentum LONG failing ONLY the gap-expanding check (passes the whole
    # rest of the ladder + engine gates) opens as a REAL order at ~1x effective leverage (invest_mult
    # x lev_mult x 20x base), tagged cell_src=GAPFLAT_PROBE (own Multiplier-Cell row + CSV column;
    # EXCLUDED from screen anchors + the MARGINAL/STRICT relaxation A/B). Caps: only when the book is
    # light (last 2 slots always reserved for real signals), max_open concurrent, max_per_day budget.
    # LONG-only; shorts stay hard-blocked. 🔒 GATES (pre-committed): at N>=30 probes (>=10 dates) —
    # WR>=60% AND avg>=+0.15% => discuss relaxation (probe rows carry all entry columns for the
    # sub-cohort hunt); WR<=45% OR avg<0 => filter vindicated, probe off permanently.
    gap_probe_enabled: bool = False
    gap_probe_invest_mult: float = 0.5   # x equal-split invest (~$385 ticket)
    gap_probe_lev_mult: float = 0.05     # x 20x base = 1x effective leverage
    gap_probe_max_open: int = 3          # concurrent probes (Jul 13 PM operator: 1→3, and the per-day budget REMOVED — at ~$4/trade a daily cap only slows the N≥30 clock; slot guard + concurrency are the protections)
    # Jul 29: FLIPGATE PROBES (operator-directed after the flip-drought forensics). The flip
    # sleeve produced 0 trades since Jul-8; down-window cross-ref showed candidates DO exist
    # inside BTC down-windows (313 vetoes/7d in-window) but die on three June-fitted secondary
    # floors (QUALITY 85 / RSI_MIN 72 / TRENDGAP 54 = 67% of in-window kills; TRENDGAP's
    # registered Sole-growth reopen trigger fired). A flip-SHORT candidate sole-blocked by
    # exactly ONE gate listed below opens at gap-probe sizing (~1x eff) under its own cell tag
    # (FGP_QS / FGP_RSI / FGP_TG) — per-gate cohorts, per-gate locked N>=30 verdicts.
    flipgate_probe_enabled: bool = False  # ✝ PROBE FLEET RETIRED 2026-08-11 (operator: near-zero flow, no value; ADXMAX math-dead for its relaxation gate at 12W/13L). Gap-Expand Probe table deleted same day; engine gates stay dormant.
    flipgate_probe_gates: str = "FLIP_SHORT_QUALITY,FLIP_SHORT_RSI_MIN,FLIP_SHORT_BTC_TRENDGAP"
    flipgate_probe_max_open: int = 3     # concurrent FGP_* probes (shared across the 3 cohorts)
    # Jul 13 PM: GAPMIN PROBE — sibling of the GAPFLAT probe, on the #2 LONG blocker
    # (PAIR_EMA_GAP_MIN, 2,101 L blocks). A momentum LONG whose EMA5-8 gap sits in
    # [gapmin_probe_floor, ema_gap_threshold_long) — accelerating (passed gap-expanding)
    # but still SMALL = "young trend caught early" — opens as a 1x GAPMIN_PROBE. Cohort
    # purity: gap-flat candidates are excluded (GAPFLAT owns those; double-relaxation
    # candidates stay blocked). Shares gap_probe_invest_mult / gap_probe_lev_mult sizing
    # + the last-2-slots guard. Same 🔒 gates: N>=30 probes (>=10 dates) -> WR>=60% &
    # avg>=+0.15% = relaxation discussion; WR<=45% or avg<0 = filter vindicated, off.
    gapmin_probe_enabled: bool = False
    gapmin_probe_floor: float = 0.01     # band floor (Jul 14 operator: 0.02→0.01 — Funnel v2 [<floor] variant led the GAP_MIN sole split 57v32 ~half-day in; early open of the leading door, probe-scope risk only, [0.01-0.02) sliced as its own sub-band at verdict. Jul 13 PM: 0.04→0.02 "test it entirely"); below floor = blocked as always
    # Jul 14 — SLOPEGATE PROBE (operator-directed same-night ship). The BTC 5m flat
    # dead-band (macro_trend_flat_threshold_long/short = 0.02/0.03, Apr-14 calibration
    # on N=4) was measured killing ~133 signal-found candidates (~43 distinct
    # opportunities) per day in live logs — the true #1 marginal blocker, invisible to
    # Funnel v2 (engine gate). With the probe on, a candidate hit ONLY by this gate
    # (and passing every other engine gate) opens as a 1x-effective SLOPEGATE_PROBE
    # (shares gap_probe_invest_mult/lev_mult sizing; own max_open; last-2-slots guard).
    # 🔒 Gates per side at N>=30 (>=5 dates — flow is ~40/day so dates accrue fast):
    # WR>=60% & avg>=+0.15% -> dead-band relaxation discussion; WR<=45% or avg<0 ->
    # gate vindicated (its FIRST evidence-grade validation since April), probe off.
    slopegate_probe_enabled: bool = False  # ✝ PROBE FLEET RETIRED 2026-08-11 (operator: near-zero flow, no value; ADXMAX math-dead for its relaxation gate at 12W/13L). Gap-Expand Probe table deleted same day; engine gates stay dormant.
    slopegate_probe_max_open: int = 3    # concurrent SLOPEGATE probes (shared across both directions)
    # Jul 15 — RSIADX PROBE (probe #4, operator-directed day-2 early open of the locked
    # >=3-dates gate; transparent override, probe-scope risk). The Mar-27 short RSI×ADX
    # cross-filter ("30-35:25,35-50:30") is the #1 short-side sole blocker under the
    # uncensored Funnel v2 (840 soles = 66% of short soles in 2 days; [35-50:30] = 617)
    # with ~$6 of contested April evidence (Apr-17: "funnels entries into toxic
    # high-ADX zones — inverting good logic" vs Apr-9 "benign gate"). Candidates whose
    # ONLY ladder fail is this filter open as 1x RSIADX_PROBE (both directions; the
    # LONG rule 60-65:0-25 rides along at low flow). 🔒 Gates PER SIDE at N>=30
    # (>=5 dates): WR>=60% & avg>=+0.15% -> relaxation discussion (slice [35-50:30] vs
    # [30-35:25] vs LONG rule at verdict); WR<=45% or avg<0 -> filter vindicated
    # (first evidence-grade validation since March), probe off.
    rsiadx_probe_enabled: bool = False  # Jul 27 PM: verdict-closed/graduated (promotion package) — default matches ship state
    rsiadx_probe_max_open: int = 3       # concurrent RSIADX probes (shared across both directions)
    # Jul 20 — RSIADX·SHORT VERDICT EXECUTED (operator-directed early close at 20/30,
    # practically locked: 20·20%·−0.358% (Σ−7.16%) · 45% DOA · 4 dates — escape needs 10
    # straight wins averaging +0.72% (2x the typical short win) and even 10/10 only reaches
    # 46.7% WR. The Mar-27 cross-filter's SHORT rule is VINDICATED with real money.
    # Anatomy for the record: aligned-DOWN entries (BTC 5m & 1h both falling) 1W/8L —
    # mid-decline shorts are late; winners were bounce-fades (5m-up/1h-down 3/3) and
    # range-floor breaks. LONG side (12·50%) keeps collecting to its own N>=30.
    rsiadx_probe_short_enabled: bool = False
    # Jul 15 — DEADBAND PROBE (probe #5, operator-directed HALF-OPEN of the Jul-5
    # LONG_BTC1H_DEADBAND gate). The raw phantom revert gate technically fired
    # (24·63%·+0.145% >= "60% on N>=10") but was HELD: 20/24 single-day, ~4-5
    # independent episodes, 5 rows equity-perps (now untradeable), and the halves
    # split — flat-UP [0,+0.05) 14·79%·+0.284% vs flat-DOWN 10·40%·−0.05% — while
    # the HISTORICAL pool refutes flat-up (6·50%·−0.08%). Probe: LONGs with BTC 1h
    # slope in [0, +deadband) open as 1x DEADBAND_PROBE (every other gate still
    # applies; 0/14 phantom overlap with the 5m SLOPEGATE band); flat-down keeps
    # blocking + seeding PASS phantoms. 🔒 Gates at N>=30 (>=5 dates):
    # WR>=60% & avg>=+0.15% -> promote the half-open to FULL sizing (uncap);
    # WR<=45% or avg<0 -> band re-closes, probe off.
    deadband_probe_enabled: bool = False  # Jul 27 PM: verdict-closed/graduated (promotion package) — default matches ship state
    deadband_probe_max_open: int = 3     # concurrent DEADBAND probes (LONG-only by construction)
    # Jul 15 — RSICEIL PROBE (probe #6, operator-directed). The LONG RSI ceiling (65) was
    # last set May-4 (Phase-1c, PRE-UNMATCHED-only longs + old exit stack) and the zone
    # above it is DARK: N=2 lifetime trades with entry RSI 65-70. Current-era gradient
    # RISES toward the ceiling (55-60: 62% / 60-63: 77%·+0.26% / 63-65: 73%) — the filter
    # cuts where the book is strongest, on a dead configuration's evidence. Probe: LONGs
    # whose ONLY ladder fail is RSI in (65, ceiling] open as 1x RSICEIL_PROBE (every other
    # gate applies); RSI > ceiling stays blocked. 🔒 Gates at N>=30 (>=5 dates):
    # WR>=60% & avg>=+0.15% -> ceiling-raise discussion (65->70 full size);
    # WR<=45% or avg<0 -> ceiling vindicated, probe off. Verdict protocol applies
    # (slice 65-67 vs 67-70 x other probes' dimensions).
    rsiceil_probe_enabled: bool = False  # Jul 27 PM: verdict-closed/graduated (promotion package) — default matches ship state
    rsiceil_probe_max_open: int = 3      # concurrent RSICEIL probes (LONG-only by construction)
    rsiceil_probe_ceiling: float = 70.0  # probe band upper bound: RSI in (momentum_long_rsi_max, this]
    # Jul 20 — SLOPEGATE·LONG VERDICT EXECUTED (✗ VINDICATED, closed at 27/30 with the avg
    # arm mathematically locked: 27·44.4%·−0.376% — even 3 max-size wins leave avg<0; full
    # separation pass in DECISION_LOG 2026-07-18/20). LONG side of the probe is OFF (the
    # 5m dead-band gate resumes blocking LONGs normally); SHORT side keeps collecting (2/30).
    slopegate_probe_long_enabled: bool = False
    # Jul 20 — GMINFLAT PROBE (probe #7, operator-directed). Target = PAIR_EMA_GAP_MIN[flat]
    # sub-rule: gap in [floor, threshold) AND gap-flat — the "flat+small" cohort-purity class
    # both GAPFLAT and GAPMIN deliberately excluded. Funnel v2: 2,213 LONG soles (23% of ALL
    # long soles — the single biggest unprobed long blocker) + 511 short soles. Candidates
    # sole-blocked by [flat] open as 1x GMINFLAT_PROBE, BOTH directions. 🔒 Gates PER SIDE
    # at N>=30 (>=5 dates): WR>=60% & avg>=+0.15% -> relax discussion; WR<=45% or avg<0 ->
    # cohort-purity block vindicated, probe off.
    # ⚠ DEPENDENCY (code-review): the [flat] suppression is only reachable while BOTH
    # gap_probe_enabled (GAPFLAT) AND gapmin_probe_enabled are True — switching either off
    # (e.g. executing their verdicts) silently starves this probe to zero flow (candidates
    # stay safely blocked; nothing admits untagged). Re-check this flag at those verdicts.
    gminflat_probe_enabled: bool = False  # Jul 27 PM: verdict-closed/graduated (promotion package) — default matches ship state
    gminflat_probe_max_open: int = 3     # concurrent GMINFLAT probes (both directions combined)
    # Jul 20 — ADXMAX PROBE (probe #8, operator-directed; RSICEIL-clone). The pair-ADX
    # ceiling (L30/S35) is an old calibration with a DARK zone above it; Funnel v2 shows
    # 1,335 LONG + 1,148 SHORT soles, and the Jul-20 batch WR gradient RISES into the
    # ceiling (pADX 28-30 = 80% WR). Probe: candidates whose ADX sits in (per-side max,
    # per-side probe ceiling] open as 1x ADXMAX_PROBE; above the probe ceiling stays
    # blocked. 🔒 Gates PER SIDE at N>=30 (>=5 dates): WR>=60% & avg>=+0.15% ->
    # ceiling-raise discussion; WR<=45% or avg<0 -> ceiling vindicated, probe off.
    # Verdict slices 30-32 vs 32-35 (long) per protocol.
    adxmax_probe_enabled: bool = False  # ✝ PROBE FLEET RETIRED 2026-08-11 (operator: near-zero flow, no value; ADXMAX math-dead for its relaxation gate at 12W/13L). Gap-Expand Probe table deleted same day; engine gates stay dormant.
    adxmax_probe_max_open: int = 3       # concurrent ADXMAX probes (both directions combined)
    adxmax_probe_ceiling_long: float = 35.0   # LONG probe band: ADX in (momentum_adx_max_long, this]
    adxmax_probe_ceiling_short: float = 40.0  # SHORT probe band: ADX in (momentum_adx_max, this]
    # ADXMAX2 (Jul 21, 2026 — probe #10, LONG-only): SECOND rung of the LONG pair-ADX
    # ladder — band (adxmax_probe_ceiling_long, this] = (35, 40]. Parallel to (not instead
    # of) the 30-35 first rung: disjoint populations, separate cohort tag, each band faces
    # its own N>=30/>=5-date gates independently (no post-hoc merging). Rationale: batch
    # ADX gradient rises into the 35 ceiling (28-30: 80% / 30-33: 100% / 33-35: 100%;
    # ADXMAX·L first rung 3/3 W early) and >35 is fully dark for LONGs; theory two-sided
    # (very strong trend vs late/exhausted trend) — measure, don't assume. If the first
    # rung lands ✗ the gradient thesis dies and this band's tuition is accepted moot cost.
    adxmax2_probe_enabled: bool = False  # Jul 27 PM: verdict-closed/graduated (promotion package) — default matches ship state
    adxmax2_probe_max_open: int = 3           # concurrent ADXMAX2 probes (LONG-only)
    adxmax2_probe_ceiling_long: float = 40.0  # LONG band 2: ADX in (adxmax_probe_ceiling_long, this]
    # Jul 24 SPIKE_CHASE probe (#11, LONG-only, operator-directed): NEW ENTRY CLASS — chase a
    # single-candle 5m RSI explosion (jump >= rsi_jump pts in ONE candle with rsi_prev1 <= prev_max).
    # Calibrated on MIRA Jul-22 00:00 UTC: RSI 49->82 (+33) on the +1.84% discovery candle with
    # +17% still ahead; pre-pump chop never jumps >9. Bypasses the signal ladder BY DESIGN (these
    # candles have no fan yet; RSI>65 blocks all follow-ups). Fires only when the ladder produced
    # NO signal. Right-tail cohort — pre-registered read weights avg over WR (CURRENT_STATE #11).
    spike_chase_probe_enabled: bool = True   # ⚠ MISNOMER — since the Jul-27 graduation this is the MASTER TRIGGER for the full-size 🚀 chase/fade program (scanner pump branch + top-50 hook detection), NOT a probe slot. Aug-10 "retirement" to False silently killed all fades/chases (review-caught, reverted same day). Must stay True while the program runs; the frozen probe-era cohort row is display-only.
    # 🛑 Aug-21 2026 (operator-directed; DECISION_LOG 2026-08-21): dedicated CHASE kill-switch —
    # the species had NO own flag (its probe flag became the program master trigger at
    # graduation; disabling via the stretch-guard was rejected as semantic abuse — "more
    # professional"). Mirrors spike_fade_enabled / spike_bounce_enabled. JSON ships FALSE:
    # full-size chases 0W/3L −$632 (SYRUP/DODOX Jul-27 bear-hour · MORPHO Aug-21 in
    # HEALTHY_BULL through the 1.5×ATR guard — the "dormant at 1.5" claim was leaky), lifetime
    # honest 3W/8L, non-bull 0W/9L. Both entry sites gated (scanner + top-50 hook); every
    # would-be fire still logs [SPIKE_ROUTER_BLOCK] + counter SPIKE_CHASE_DISABLED, so revival
    # evidence accrues for free. FADE/BOUNCE untouched. Revival = fresh probe proposal (11b).
    spike_chase_enabled: bool = True   # default True = legacy; JSON carries the live value (False since Aug-21)
    spike_chase_probe_rsi_jump: float = 25.0     # min single-candle RSI(12) jump (pts)
    spike_chase_probe_rsi_prev_max: float = 55.0 # from-quiet condition: prev candle RSI <= this
    spike_chase_probe_rsi_prev_min: float = 35.0 # Jul 24 PM (FHE dead-cat fire): quiet FLOOR — prev RSI in
                                                  # [prev_min, prev_max] = resting band. FHE fired from RSI ~12
                                                  # (active markdown; bounce = knife-catch, not discovery).
                                                  # MIRA prev 49.1 (14-pt headroom); 35 not 40 keeps shakeout-
                                                  # wick launches (high-30s) alive.
    spike_chase_probe_min_vol_ratio: float = 5.0  # Jul 24 PM: discovery-candle volume >= this x its prior
                                                  # 20-candle avg ("attention arrived"). MIRA discovery 59.6x
                                                  # (12x headroom); pre-pump chop max 5.7x; USDCUSDT fire was
                                                  # 2.39x. Free from klines already fetched (col 5).
    spike_chase_probe_min_candle_pct: float = 0.5 # Jul 24 PM: discovery candle must MOVE PRICE >= this %.
                                                  # RSI is scale-free: USDCUSDT fired on a +0.01% wiggle
                                                  # (RSI 35->71 on stablecoin noise). MIRA's real discovery
                                                  # candle was +1.84% (3.7x headroom); pre-pump chop was
                                                  # +-0.1-0.3%. Kills flatline/stable noise, never real pumps.
    # Jul 24 PM FULL-UNIVERSE SPIKE SCANNER (operator-directed same day; ZERO-ENGINEERING-RISK
    # revert = this toggle OFF): extends the SPIKE_CHASE trigger beyond the top-50 to ALL
    # eligible USDT perps (same protective screens: new-listing days / Alpha / coin-only /
    # blacklist / no-trade). Rationale (MIRA forensics): pre-pump daily vol $1.2-4.4M = rank
    # ~200+, invisible to the top-50; the pump promotes the pair with one-pump lag. Extended
    # pairs get ONLY the spike door (never the ladder); fires route into the SAME
    # SPIKE_CHASE_PROBE cohort/caps/gates. Piggybacks the scan loop; fail-silent.
    spike_scanner_enabled: bool = True
    # ⚡ RAISED $1M→$2M 2026-08-04 PM (operator-directed): restores the STRUCTURAL floor that
    # existed pre-LIQ2 (0.1% cap × $100 min-investment made sub-$2M pairs unbuyable — B1 has
    # ZERO trades under $2M; the Aug-3 LIQ2 raise removed it by accident, admitting the $1-2M
    # sliver = 7 fires · 1W/6L · −$71 · worst avg −0.395%, incl. all three instant gap-throughs
    # FRAX 7s / SPELL 24s / GTC + the stablecoin-wobble class). $2M = the ONLY line whose
    # blocked side is negative everywhere it exists ($3M/$5M lines fail cross-batch: blocked
    # side POSITIVE in B2 +$30/+$36 — EGLD/KAS/QNT/KSM winners live at $2-3M). Cost: one
    # forfeited winner ever (IO +$8.89). NOT a fitted boundary. Transparency: shipped mid-
    # LIQ2-window — the gate's conditions are unchanged but its remaining fires get cleaner
    # by construction (logged in DECISION_LOG 2026-08-04 (4)).
    spike_scanner_min_vol_usd: float = 2000000.0  # dead-book floor: skip pairs under $2M 24h vol
    spike_scanner_max_pairs: int = 400            # universe cut (top-N by volume incl. the top-50)
    # ══ Jul 27 — 🚀 SPIKE FULL SHIP (operator-directed one-ship: both species full size).
    # Trigger fires (legs 1-5) then pair ADX ROUTES the direction (leg 6, 10/10 lifetime:
    # riders all <=20.2, duds all >=29.6): ADX <= max_adx -> SPIKE_CHASE LONG at full size;
    # ADX > max_adx -> SPIKE_FADE SHORT (4/4 backtest, avg +0.31, max adverse +0.49).
    spike_chase_max_adx: float = 30.0             # leg 6 router cut (empty 20-29 gap; default 30)
    spike_chase_max_stretch_atr: float = 1.5  # ✗ TRIPWIRE FIRED 2026-08-10: 5-fire Σ −$209 < 0 → mechanical revert 2.5→1.5 (MIRA −$228 @2.46×ATR = the driver); ALL 6 lifetime full-size chases entered 1.77-2.47 → species DORMANT at 1.5; revival = fresh probe proposal      # Jul 30 EXTENSION GUARD (0=off): block CHASE when
    # (price-EMA5)/EMA5 % > mult x pair ATR%. Chase-only — fade winners ARE the stretched ones
    # (PROM 3.4xATR +1.16). ⚡ RAISED 1.5→2.5 Aug-3 (operator-directed): the founding 0/8 evidence
    # was demolished by three confounds — 6/8 non-bull regime (router now seals it), AKT was an
    # old-exit clock-kill (trails to ≈+0.55 today), and ALL 8 entered via the 20s maker-delay
    # (fixed Jul-30 direct-taker; fill-stretch was delay-INFLATED, so the 1.5 line was calibrated
    # on contaminated data). Chase-as-currently-built has zero record; CloudWatch ledger since
    # Jul-30: 6 bull-eligible candidates blocked at ratios 1.7-3.9 (band ≤2.5 = 3 of 6, ~0.6/day).
    # 🔒 TRIPWIRE (mechanical): at N=5 post-raise chases, Σ pnl% < 0 → revert to 1.5.
    # 🔒 VERDICT: N>=15 · >=5 dates, slice 1.5-2.0 vs 2.0-2.5 — redraw the line from clean
    # taker-era data; WR≤45% ∨ avg<0 → guard re-tightens to 1.5. The Jul-30 post-guard eval
    # (N>=8 net-neg → probe size) still stands on top.
    spike_invest_mult: float = 2.0                # CHASE sizing: Inv 2x of equal-split base
    spike_lev_mult: float = 1.0                   # CHASE leverage mult (1.0 = confidence base 20x)
    spike_fade_enabled: bool = True               # master kill toggle for the fade species
    spike_fade_invest_mult: float = 2.0           # ⚠ OPERATOR OVERRIDE OF FIRED GATE 2026-08-05:
    # the Jul-30 tight-revert gate FIRED (EVAA −3.07% ≤ −1.0% single-fire condition → mechanical
    # 2x→1x executed) and the operator explicitly overrode it back to 2x same day, informed of the
    # tail math (EVAA at 2x+0.2%cap = −$255 vs ≈−$64 at 1x+0.1%) and that tripwire auto-disable is
    # now OFF (sizing = the only fade tail protection). Logged DECISION_LOG 2026-08-05.
    # 📋 WATCHLIST (operator directive Aug-5 PM: NO automatic gate — review item only): quant
    # FLAGS for operator decision on any single 2x fade ≤ −1.0% (gap-through class; −0.75 was
    # miscalibrated — ordinary thin-pair slippage lands −0.76/−0.82) or rolling-15 Σ pnl% < 0
    # (5-fire windows false-fire 8/18 in a +$267 era; 15-fire: 0/8). Note: 2x has NEVER bound —
    # every era fade was liquidity-cap-bound (marginal $0 in 22 fires); binds only >$36M-vol pairs.
    spike_fade_lev_mult: float = 1.0              # FADE leverage mult (1.0 = base 20x)
    spike_fade_sl_pct: float = -1.50              # FADE fixed SL — NO ATR widening. Aug-10: −0.70→−1.50
                                                  # (operator ship; −0.70 sat INSIDE the spike candle's wick:
                                                  # 8/9 stopped fades reverted after the stop, B1+B2 CF Δ+$400
                                                  # WR 74→84%, SUSHI −1.46% wick +1.6% revert = same-day OOS
                                                  # confirm; only CHIP-class continuation pays more. N=7 SL
                                                  # losers = DISCIPLINE-OVERRIDE, tight revert: saved-band
                                                  # (adverse ∈(−0.70,−1.5]) fresh N≥6 WR<50%∨Σ<0 → −0.70)
    # ⚙️ Aug-5 OPERATOR DIRECTIVE after the EVAA event ("re-enable it, and disable the
    # auto-disable feature"): tripwires are now ALERT-ONLY by default — a breach logs
    # CRITICAL [.._TRIPWIRE] but no longer flips the species off. Tail protection = the
    # bd13/bRSI gates + the override-class re-revert gates on 2x/0.2% (operator overrode the
    # fired sizing gates same day — at 2x+0.2% an EVAA-class fire costs ≈ −$255, not −$64).
    # Set True to restore the Jul-27 auto-disable behavior (applies to fade AND bounce).
    spike_tripwire_autodisable: bool = False
    # 🛡 Aug-10 FRESH-BREAKOUT GUARD (operator "ship B" after the fade deep-dive; zone leg on
    # watchlist): block a FADE when the pair spiked from a LOW-RSI base (rsi_prev < min) AND is
    # NOT a crash-extreme (EMA13-50 gap > pgap_min) — a low-base spike on a non-crashed pair is
    # the START of a move (fresh breakout / squeeze ignition), not an exhaustion; shorting
    # beginnings is how EVAA/ETHFI/DEEP/SAND happened (the DOA 6-40s death class lives here).
    # Stack-screened evidence: CUR blocked 17·41%·−$353 / after 26·69%·+$775; B1 blocked 3·+$9
    # (free); combined blocked 20·45%·−$344. Thresholds: 44 ≈ pooled rsi_prev median (B1 42.0 /
    # CUR 43.9); −0.40 = crash-extreme boundary (VANRY −0.89 / PIPPIN −0.57 kept).
    # 🔒 READS: ① post-ship fades N≥10 → WR≥65 ∧ Σ>0; ② blocked-side re-sim N≥8 → would-be
    # WR≥55 ∨ Σ>0 reverts. Counter SPIKE_FADE_FRESHBREAK (logs entry px). rsi_prev_min 0 = off.
    spike_fade_fb_rsi_prev_min: float = 44.0
    spike_fade_fb_pgap_min: float = -0.40
    # ⏱ Sep-24 FADE LATE-ARM (operator-directed DECLARED OVERRIDE at N=2 — below every locked bar, acknowledged;
    # DECISION_LOG 111). A SPIKE_FADE still unarmed `after_min` minutes after entry arms its runner trail at `peak`
    # instead of runner_trail_short_arm_peak (0.40), measured on the peak reached AFTER minute X (an early pop that
    # collapsed can never arm at X — that variant is a time stop, refuted). Floor = the live short formula on that
    # peak (≈ +0.20 at 0.30). Close reason RUNNER_TRAIL_LATE. Evidence (stamps, 61 kept fades): 54 close before
    # 15 min (untouched); rescues PROVE −1.53→≈+0.22 (+$310) and SENT −0.16→≈+0.27 (+$19); 7 late winners exposed
    # to an earlier trail, worst −$147 (path not stamped). History ex-PROVE +$19..−$129. Thesis: a fade that has
    # not faded by X is a slow move — bank a small bounce rather than wait for the 0.40 arm.
    # 🔒 TIGHT REVERT (read from the fade_late_base_* shadow columns — today's stack re-run after every late exit):
    # at the FIRST 8 RUNNER_TRAIL_LATE exits or 30 days, switch OFF (after_min → 0) if Σ(late − base)×size < 0, OR
    # cuts (base > late) outnumber rescues, OR any single cut costs > $100. CONFIRM at 20 late exits with Σ > 0 in
    # ≥2 batches. Resets SPIKE_FADE's readiness anchor (a rule fitted to fade fills). 0 = off. level ≥ 0.40 = off.
    spike_fade_late_arm_after_min: float = 0.0
    spike_fade_late_arm_peak: float = 0.30
    spike_fade_tripwire_pct: float = -2.5         # tripwire threshold: any fade closing <= this means the
                                                  # price GAPPED THROUGH the -1.50 stop (squeeze
                                                  # signature). Aug-10 review fix: -1.5 -> -2.5 after the
                                                  # SL widened to -1.5 (equal values = alarm on EVERY
                                                  # ordinary stop + a species-kill landmine if autodisable
                                                  # ever returns; ~1pp spacing restored, mirroring the old
                                                  # -0.70/-1.5 pair) -> flips species OFF only
                                                  # if spike_tripwire_autodisable (default Aug-5:
                                                  # CRITICAL alert-only, species stays on)
    # 🔒 SPIKE PROFIT LOCK (Aug-3, #24b variant-② verdict at fade-capture N=13: Saved $87 /
    # Killed $0, Saved>=2xKilled bar passed on BOTH measured species; winners' post-touch dips
    # bottom at -0.09 -> the -0.15 floor sits below the band with 6bp margin). Once a spike
    # trade's peak P&L touches the arm, its fixed SL (-0.70 fade/bounce, -1.2 chase) tightens
    # to the lock level; close reason SPIKE_LOCK L1 (SPIKE_ prefix = post-exit whitelists
    # auto-covered). ALL spike species uniformly — fade/bounce measured, chase =
    # mechanism-transfer (own tally row; 7/8 lifetime chases peaked 0.00 so it rarely arms).
    # REVERT GATE (pre-committed): at N>=10 SPIKE_LOCK fires — revert if >=60% of locked
    # trades' post-exit continuation recovers to >0 (peak-first) OR cumulative delta vs the
    # fixed-SL counterfactual < 0.
    spike_lock_enabled: bool = True
    spike_lock_arm_pct: float = 0.20              # arm when peak P&L touches this (0 = off)
    spike_lock_sl_pct: float = -0.15              # armed stop replaces the species fixed SL
    spike_lock_exempt_fade: bool = True           # Aug-10 PM (operator): FADES EXEMPT from the lock —
                                                  # under the −1.5 SL the lock's save class evaporated
                                                  # (its 2-saves record was vs dying at −0.70): belock-grid
                                                  # CF on all covered kept fades = 0 saves / 4 kills −$90
                                                  # (SENT +0.21→−0.15 · HOLO +0.79→−0.15 · ZEN +0.06→−0.15
                                                  # · PROM live −0.19 vs ~+0.5); no lock = best config
                                                  # (+$1,451 vs live +$1,390). Multi-wave pumps arm on
                                                  # wave-1 pullback and eject before the wave-2 wick the
                                                  # wide SL holds through. Chase/bounce keep the lock.
                                                  # 🔒 REVERT (→False) if ≥2 fresh fades arm ≥+0.20 then
                                                  # run to the full −1.5 (re-enable at floor −0.40 instead)
    # 🛡 Aug-11 BROKER BACKSTOP — resting exchange-side STOP_MARKET per LIVE position via the
    # Algo Order API (POST /fapi/v1/algoOrder; -4120 was Binance's MANDATORY conditional-order
    # migration, NOT an account defect — DECISION_LOG 2026-08-11 (6)). Dead-man's brake for
    # deploy/crash/WS-starve/ban windows: just beyond the bot's own stop, on the traded price (816): fires when
    # the bot cannot act, or on a fast spike through both stops. Fires reconcile as close_reason BACKSTOP_STOP (own row in
    # close-reason tables + post-exit regret whitelists — ANY live fire = check for an outage first).
    # Paper mode: fully dormant. Arm ONLY at go-live, after the testnet contract test passes.
    broker_backstop_enabled: bool = False
    broker_backstop_pct: float = 2.5   # trigger distance (% of entry px) ≈ caps bot-dead tail at ~50% of one slot's margin at 20x
    # 🛡 2026-10-14 (DECISION_LOG 292, go-live audit P7): a LIVE Binance position with no OPEN database row (fill booked, then the DB insert
    # died — the Aug-25 "ghost PROM" class) is now detected by the 60 s reconciler (seen on 2 consecutive passes): CRITICAL
    # [UNTRACKED_POSITION], counter UNTRACKED_POSITION, status-payload alert, and new entries on that symbol are BLOCKED until it is gone or
    # imported. "alert" (default) = never touch it (the operator closes it on Binance or imports it with Recover positions) · "flatten" =
    # also close it at market (reduce-only). Any other value reads as "alert". Paper: inert (no exchange positions).
    untracked_position_action: str = "alert"
    # 🛡 2026-10-12 (DECISION_LOG 271, operator): paper = live. The bot-side −2.2 % floor no longer touches FRENZY / WILLY exits (it was
    # live-only: WILLY's paper "no stop" was a hidden −2.2 % stop live and FRENZY's −3 became −2.2). Each sleeve's OWN stop applies in
    # both modes; the exchange safety stop rests per order just beyond it (order_backstop_pct: own stop + 0.5 %, ≥ this value, ≤ 92 % of
    # the liquidation distance at the order's leverage), so it fires when the bot cannot act (or on a spike through both, 816).
    # ⭐ OPTION-D 3-layer exit for SPIKE_CHASE longs (replaces the normal long exit stack):
    # L1 fixed SL (MIRA-1 wicked -0.71 pre +17.4; SWARMS breathed -0.75 pre +0.91 — two
    # documented winner-breaths through -0.70; dud premium ~0.5pp/fire accepted).
    spike_sl_pct: float = -1.2                    # L1 — fixed, NOT ATR-derived
    spike_rsi_cool_arm: float = 75.0              # L2 arm: 5m RSI(12) >= this after entry
    spike_rsi_cool_drop: float = 10.0             # L2 exit: RSI <= ride-max minus this (relative —
                                                  # pumps pin 82-98; -8..-12 plateau robust)
    # L3 insurance floors — SAME trigger:offset format as the book's Profit Floor Ladder
    # (floor = trigger − offset; parsed by services/hard_tp_ladder.py, ratchet-only, NEVER
    # a TP — collapse insurance). UNARMED (RSI never confirmed >= arm): tight normal rungs
    # (SWARMS live proof: the 1.25 rung took it at +1.0 floor).
    spike_ladder_unarmed: str = "1.25:0.25,1.5:0.30,2.0:0.40,3.0:0.60,4.0:0.80"
    # Jul 28 EXIT PATCH (operator-directed after full-size fires 0W/6L exposed two holes):
    # ① mid-zone trail — unarmed chases peaking in [arm, 1.25) had ZERO protection (AKT
    #   +0.83 peak → −0.45 NO_EXP). Once unarmed peak >= this, run the standard runner
    #   trail (1×ATR giveback, BE-lock +0.10 — reuses runner_trail_atr_mult/be_lock);
    #   RSI-arm hands off to the wide envelope so true tails keep their room. 0 = off.
    spike_trail_arm_pct: float = 0.40  # Aug-11: 0.45→0.40 (operator; alignment with the system-wide 0.40 trail arm — zero lifetime chases peaked in [0.40,0.45), pure consistency)
    # ② stale-spike kill — a spike with no follow-through is dead by construction, yet
    #   QTUM/KAS sat 3h at 0.00 peak bleeding to NO_EXP (−0.73/−0.95). Unarmed AND
    #   peak < +0.2 after this many minutes → exit at market (30 = six 5m candles;
    #   dial down to 20 at the read if zombies persist). 0 = off.
    spike_stale_kill_min: float = 30.0
    # Jul 28 REGIME ROUTER (operator-directed; leg-6 becomes regime-FIRST): fine BTC regime
    # decides the species before ADX. In a chase regime -> ADX router as before (<=max CHASE,
    # >max FADE). In ANY other regime -> FADE at standard fade sizing (1x/20x, SL -0.70,
    # tripwire armed). Evidence: 20 lifetime fires — non-bull chases 12/13 never reached
    # +0.45 honest across 3 distinct dates (gate-met for no-chase); routing the trigger to
    # FADE instead = discipline-override at fade N=4, bounded by the armed fade OFF-gate
    # (N>=8 WR<=50%/Σ<0) + tripwire −1.5 + 1x sizing. OFF = restore ADX-only router.
    spike_regime_router_enabled: bool = True
    spike_chase_regimes: str = "STRONG_BULL,HEALTHY_BULL"
    # ARMED (pump confirmed): the 27-rung MIRA breathing envelope (archived Jul-24-26
    # calibration string verbatim; e.g. peak 2.5 -> floor 0.5, peak 10 -> floor 5.8).
    spike_ladder_armed: str = ("2.5:2.0,3:2.5,4:1.8,5:2.8,6:3.5,7:3.8,8:4.2,9:4.2,10:4.2,"
                               "11:4.6,12:5,13:5.3,14:5.7,15:6.1,16:6.5,17:6.9,18:7.2,"
                               "19:7.6,20:8,22.5:9,25:9.9,27.5:10.8,30:11.8,"
                               "32.5:12.7,35:13.7,37.5:14.6,40:15.6")
    spike_no_expansion_exempt_armed: bool = True  # ZEREBRO: armed +66min, 3h clock closed a +3.47
                                                  # ride at -0.09; unarmed zombies KEEP the sweep
    # ══ Jul 27 PM — PROMOTION PACKAGE (operator-directed, discipline-override at N=9/8/8/5
    # acknowledged; tight revert gates in CURRENT_STATE). Five probe verdicts executed early:
    # NONEXP conditional admission + RSIADX breadth release + DEADBAND pos-half open +
    # RSICEIL 65->70 + ADXMAX2 off.
    # ① NONEXP_CALM3D: gap-flat / flat+small LONG candidates admitted at FULL SIZE when
    # BTC regime is in the list AND BTC ATR <= max (pooled cohort 9·77.8%·+0.213 at ship;
    # pre-registered branch-(b) decider; bypasses keep-only-unmatched per the Jul-20 spec).
    nonexp_calm3d_enabled: bool = True
    nonexp_calm3d_btc_atr_max: float = 0.147      # Jul-23 sweep #1 2D separator (calm-BTC)
    nonexp_calm3d_regimes: str = "STRONG_BULL"    # comma list; the SBULL cell is the evidence
    nonexp_calm3d_max_stretch: float = 0.06       # Jul-30 COILED-PAIR leg (0=off): admit only when
    # EMA5-stretch <= this. Pooled #24b read (door 10 + calm-probes 9 = N=19): stretch<=0.06 ->
    # 11W/1L +0.328% vs stretched 2W/5L -0.350%; door fires alone perfectly monotonic (6W all
    # <=0.06, 4L all 0.07-0.17). Mechanism: calm tape has no follow-through fuel — a stretched
    # pair mean-reverts, a coiled one drifts with the trend. Threshold fitted on N=19 (full
    # haircut). Ships as the Option-A alternative to the FIRED N=10/Σ<0 revert gate; fresh
    # TIGHTER gate: next N>=10 post-refinement fires WR>=60 ∧ Σ$>0 else door OFF for good.
    # Jul-31 RISING-HOUR leg (operator-directed at pooled N=15 coiled; acknowledged override):
    # admit only when BTC 1h EMA20 slope > this. The door's third identity condition — calm
    # BTC ∧ coiled pair ∧ RUNNING hourly engine ("quiet market, loaded spring, rising tide").
    # Coiled-cohort evidence (door+calm-probes): b1h>0 = 10·90% WR·+0.372%·+$288 (EUL/TAO/UNI
    # all here) vs b1h<=0 = 5·60%·−0.202%·−$65 (2 of 3 losses = ONE same-tick cluster —
    # acknowledged). Sign boundary, NOT fitted (0 canonical). Mechanism kin: W2×1h-rising,
    # deadband family. <= -98 = leg off; missing b1h fails open.
    nonexp_calm3d_b1h_min: float = 0.0
    # 🔒 SAME-PAIR RE-ENTRY COOLDOWN (Aug-4, operator-directed at 90min; acknowledged N=2
    # free-insurance ship, AGLD-class): the door's ONLY two current-admission losers are
    # same-pair re-fires <=57min after a prior CALM3D fire on that pair (ONDO 39min -$198,
    # HYPE 57min -$215 — the HYPE instance occurred AFTER the watch was pre-registered);
    # all 12 winners were first-of-episode (nearest same-pair winner gap 8.4h). Mechanism =
    # the door's own thesis: the edge is the FIRST release of a coil — a re-entry buys the
    # spent spring. Historically-free zone for the line: (57min, 8.4h); 90 = operator pick
    # (1.6x above the loser edge). Door-scoped ONLY (other books' same-pair re-fires WIN:
    # ADA/EGLD/SXT — do not generalize). 0 = off. Counter CALM3D_REENTRY; in-memory
    # tracker (resets on redeploy — known gap, revert surface covers it).
    # 🔒 REVERT ->0 if blocked re-entries' would-be record runs >=60% WR on N>=8 fresh.
    nonexp_calm3d_reentry_cooldown_min: float = 90.0
    # 🎯 Aug-10 DMI THRUST leg (5th leg, operator "ship A" after the +DI deep-dive the operator
    # drove): +DI(14) ≥ 28 ∧ pair-ADX ≥ 21 — the coil must already be directionally driven.
    # Evidence: CUR door (only 4-leg-door pool) keep 8·100%·+$874 vs blocked 12·33%·−$1,383;
    # B1 keep 2·100%·+$120, sacrifices 3 old-2-leg-door-era winners (+$165, discount on record);
    # combined +$994. +DI buckets CUR: [25,28)=17%·−$955, ≥30=100%·+$739; pADX≥21 removes the
    # PENGU 29.3/pADX-17.7 residual free of B1 cost (ADX = sweep #2 survivor, same DMI family).
    # 🔒 READS: ① post-ship door fires N≥10 → WR≥60 ∧ Σ>0, else leg re-reviewed; ② STEP-BACK:
    # [CALM3D_DMI] blocks log entry px — re-sim blocked DI∈[26,28) at N≥6: would-be WR≥60% →
    # threshold 28→26 (the B1 EUL/UNI mid-band pattern returning under the 4-leg door).
    # Cell stays 2× (kept cohort 100%/100% both pools at current sizing — the ✗ HARMFUL verdict
    # is executed as fix-the-losers, per the locked caps/multipliers rule). 0 = leg off.
    nonexp_calm3d_min_pos_di: float = 28.0
    nonexp_calm3d_min_pair_adx: float = 21.0
    # 🌫 Sep-27 BTC-ATR FLOOR (6th leg, operator-directed ARMED override at N=10 unique OOS setups < N≥15 bar;
    # DECISION_LOG 118): refuse a CALM3D admission when BTC 5m ATR% < this — a DEAD tape gives the coil nothing to
    # release into (the door's ceiling nonexp_calm3d_btc_atr_max keeps it calm; this keeps it alive). Evidence:
    # live master+B13 CALM3D 22·82%·+$1,292 → blocks 4 (1W/3L: NEAR +0.26 / B13 PUMP, PEPE, UNI) Δ +$557; replay OOS
    # blocked 10 setups·26%·−0.49% P(avg<0) 1.00 (10 windows, all 5 seeds negative), IS 3 setups·+0.19% (N=3,
    # contradicts). CALM3D-specific (other longs at BTC ATR<0.08 win). Rule = engine calm3d_btc_atr_floor_block;
    # strict <, fail-open on missing BTC ATR; judged LAST in the door (counter CALM3D_BTC_ATR_MIN = sole blocks,
    # log carries entry_px for the revert re-sim). 🔒 TIGHT REVERT: first 5 blocked candidates re-priced from the
    # log on 1m klines → would-be Σ > 0 ⇒ 0 (off). 0 = leg off (default).
    nonexp_calm3d_btc_atr_min: float = 0.0
    # 2026-10-06 (DECISION_LOG 225): 2.0 → 1.0 — its cell verdict fired (fresh 2× fires since Sep-23: 14·57%·−$416 as traded;
    #   TAO/SAND B17 −$354). Re-escalate only via the Pattern-W ladder on fresh 1× fires (N≥30·WR≥70%·avg≥+0.10%·Σ>0 → 1.5× first).
    nonexp_calm3d_invest_mult: float = 1.0        # (history below superseded 10-06, see above) Jul-31 RE-ESCALATED 1.0→2.0 with the b1h leg (operator-
    #   directed DOUBLE staging override: skips the locked 1.5×-first ladder AND the N>=30 W-bar —
    #   evidence = the refined cohort 10·90%·+0.372% (partially in-sample; legs discovered on it).
    #   🔒 TIGHT REVERT = the standard cell verdict machinery at N>=5 fresh 2× fires: ✗ HARMFUL
    #   (net-negative) → 1.0× · ⚠ DRAG → 1.5×; PLUS the door's own fresh N>=10 gate (reset at this
    #   ship: WR>=60 ∧ Σ>0 else door OFF) rules the cell itself.
    #   History: 2.0 original → 1.0 Jul-29 (✗ HARMFUL at 7/10, NIL-class 2× tails) → 2.0 Jul-31.
    nonexp_calm3d_lev_mult: float = 1.0
    # Jul-29 RSICEIL door re-scope (operator-shipped at 6/10 fires as experimental narrowing):
    # the graduated RSI (65,70] LONG band additionally requires pair-ADX >= this floor.
    # Evidence: door fires split 2W (pADX 30.3/34.4) vs 4L (19.4-29.1) + lifetime RSI65-70
    # x ADX>=30 positive / <30 all-negative + 11c clock mechanism (overbought needs trend
    # support). Blocked candidates counted under RSICEIL_DOOR_ADXMIN. 0 = off (band open).
    rsiceil_door_adx_min: float = 30.0
    # ② RSIADX breadth release: the Mar-27 RSI x ADX cross-filter releases a sole-blocked
    # LONG when market breadth (bull%) <= this — candidate flows the NORMAL pipeline and
    # inherits the UNMATCHED patron (2x / PVR ladder). Cohort at ship: 8·87.5%·+0.326.
    # 0 = off. Cohort reconstruction = CSV slice (cross-filter bands ∧ entry_bull_pct).
    rsiadx_breadth_admit_max: float = 63.6
    # ③ DEADBAND asymmetric split (operator-ratified option b): POSITIVE side opens
    # [pos, old-band) as normal flow (upper half 8·75%·+0.248 at ship); NEGATIVE side keeps
    # the full long_btc_1h_deadband width (flat-down unproven — DBDOWN probe keeps collecting).
    long_btc_1h_deadband_pos: float = 0.025       # block LONG when 1h slope in [0, this); neg side
                                                  # uses long_btc_1h_deadband (0.05) unchanged
    # Jul 20 — DBDOWN PROBE (probe #9, operator-directed): the FLAT-DOWN half of the 1h
    # dead-band, [−deadband, 0). The Jul-5 gate's locked phantom revert FIRED (95·60.0%·
    # +0.100%, 7 dates; fresh flat-down >=Jul-17: 51·65%·+0.154% meets BOTH arms; H.BULL
    # 41·71%·+0.225 = the payer) while the traded flat-UP half runs 11·55%·−$107 norm —
    # the halves invert (pullback-long > drift-long, matching baseline's 1h-down best
    # cohort 19·89%). Graduated execution of the fired gate: flat-down opens as 1x
    # DBDOWN_PROBE (own tag/row; flat-up DEADBAND_PROBE untouched, 11/30). PASS phantom
    # seeding dries up naturally (no half left blocked). 🔒 Gates at N>=30 (>=5 dates):
    # WR>=60% & avg>=+0.15% -> execute the fired revert (full open, consider H.BULL scope);
    # WR<=45% or avg<0 -> dead-band re-locks flat-down, phantom-revert-gate logged RESOLVED.
    dbdown_probe_enabled: bool = False  # ✝ PROBE FLEET RETIRED 2026-08-11 (operator: near-zero flow, no value; ADXMAX math-dead for its relaxation gate at 12W/13L). Gap-Expand Probe table deleted same day; engine gates stay dormant.
    dbdown_probe_max_open: int = 3       # concurrent DBDOWN probes (LONG-only by construction)
    # Jul 30 DEEPGAP probe (#13, SHORT-only) — graduated from the PASS:MOMENTUM_SHORT_DEEPGAP
    # phantom (final read at retirement: N=17 · 71% WR · Σ+1.85% · avg +0.109%; H.BULL 6·83%·+2.05
    # carries it). Momentum-SHORTs killed ONLY by the Jul-6 deep-gap floor (pair ≥1% below its 4h
    # trend) open at gap-probe sizing as DEEPGAP_PROBE instead of blocking. ALL regimes admitted
    # (operator + quant: regime-slicing N=17 at promotion = pre-fit; the regime read is the
    # VERDICT'S job). 🔒 Pre-registered verdict at N>=30 (>=5 dates): bull-family cohort
    # (S.BULL+H.BULL) WR>=70% & Σ>0 at N>=15 -> promote bull-scoped full size; overall WR<=45%
    # or Σ<0 -> floor re-locks, probe off. Phantom tracker retired same day (Jul 30).
    deepgap_probe_enabled: bool = False  # ✝ PROBE FLEET RETIRED 2026-08-11 (operator: near-zero flow, no value; ADXMAX math-dead for its relaxation gate at 12W/13L). Gap-Expand Probe table deleted same day; engine gates stay dormant.
    deepgap_probe_max_open: int = 3      # concurrent DEEPGAP probes (SHORT-only by construction)
    # Jul 30 MAJORS probe (#14, BOTH directions) — strategic scaling experiment: BTC/ETH
    # (no_trade_pairs, track-only since Jun 3) run the FULL normal ladder and a candidate whose
    # ONLY blocker is the no-trade list opens at gap-probe sizing as MAJORS_PROBE. Rationale:
    # the 0.1% liquidity cap already binds on alt-sized orders (TWT -75.5%) — majors are the
    # only pairs where the $1M-roadmap capital deploys; "does the edge transfer?" is the key
    # scaling unknown, answerable at ~$4/fire. ⚠ Expectation set at ship: the threshold stack
    # is alt-vol calibrated (BTC ATR ~0.10-0.15% vs alts 0.3-1%) — thin flow IS a finding
    # ("re-scale before judging the edge"), record fires/day alongside WR. Per-PAIR verdict
    # rows (BTC vs ETH judged separately). 🔒 Read protocol in CURRENT_STATE #35.
    majors_probe_enabled: bool = False  # ✗ RETIRED 2026-08-10 (operator): 0 fires in 11 days = the experiment's ANSWER — alt-calibrated thresholds never trigger on BTC/ETH; a majors sleeve needs its own calibration (separate project)
    majors_probe_max_open: int = 2       # concurrent MAJORS probes (~1 per major)
    # ── Jul 31 🏀 SPIKE_BOUNCE (third spike species — LONG the violent dump; operator-directed
    # full-size ship at N=0, acknowledged: two dead countertrend-long predecessors (BOUNCE_LONG
    # 2W/6L Jun-23, C7 falling-knife class) BUT neither was this trade — this is the fade
    # MIRRORED (violent single-candle trigger, fixed SL never widens, direct taker, tripwire).
    # Trigger (mirror of pump legs, same polled candles, zero extra API): RSI crash >= crash_pts
    # in one 5m candle, prev RSI in [prev_min, prev_max], candle <= -min_candle_pct, vol >=
    # min_vol_ratio x avg20, no normal signal. GUARDS (each side-specific evidence, NOT symmetry
    # aesthetics — operator-caught twice): ① dump cap (candle >= -max_dump_pct; deeper = news/
    # delist/hack, the -5/-6% liquidation post-mortem) · ② bRSI FLOOR >= min_btc_rsi (the TRUE
    # mirror of the fade's shipped bRSI<=50 ceiling: buy a dump only when BTC momentum state is
    # firm = idiosyncratic panic; cold BTC = cascade; pre-registered: winners cluster >=~53) ·
    # ③ crashed-pair exclusion (pair EMA13-50 gap > min_pair_gap; DEEPGAP N=17·71% direct
    # evidence that dumps on crashed pairs CONTINUE — deliberately NOT mirrored to the fade,
    # its book shows no separation and EVAA won in-zone) · ④ regime block STRONG_BEAR/
    # HEALTHY_BEAR (where BOUNCE_LONG died — dump in a bear trend = continuation).
    # Exits = fade-mirrored verbatim (cohort comparability): fixed SL -0.7 NO widen, arm 0.45 +
    # ~0.5xATR giveback (NOT 1x — atr05 beat atr10 on the fade cohort AND entry ATR is inflated
    # by the dump itself), floor ladder = tail-catcher, tripwire auto-disable, BE-lock capture
    # from fill #1, inherits the fade N>=12 three-way exit-read winner. Sizing: FULL Inv 1x/
    # Lev 1x, normal book rules — NO sleeve max-open, NO auto kill gate (operator: manual
    # review here; tally reported every read). 🔒 READ (locked): N>=10 · >=4 dates → WR>=55% ∧
    # Σ>0; slices per-regime/bRSI/dump-magnitude/rng, never pooled; thresholds frozen.
    spike_bounce_enabled: bool = False  # ✝ OFF FOR GOOD 2026-08-10 PM (operator): PGAP-window read mathematically failed at 0W/4L post-ship (SKY/NAORIS/BANANA/TA −$87; WR≥55 unreachable at N=8). Lifetime: every $ earned came from the 5 fit-sample trades (+$77), forward gave it back (−$78). B2 impact of removal ≈ $0 (8 kept · −$1). Revival = phantom-only read (rsi_prev≥48 healthy-base leg, watchlist 37)
    # ⚡ Aug-5 PM RE-ENABLED with the pgap window (operator ship after the theory review).
    # History same day: frozen-leg read FAILED at N=11·4 dates (45.5%·−$27, XMR counter-exampled
    # the alignment-split rescue) → species OFF AM; post-mortem found the pgap separator
    # (0W/4L blocked · all 5 winners kept) → re-entry as this probe-class ship. Read gate lives
    # on the spike_bounce_max_pair_gap line below; miss → OFF for good.
    spike_bounce_rsi_crash: float = 25.0     # RSI points DOWN in one 5m candle
    spike_bounce_rsi_prev_min: float = 45.0  # resting band before the crash (mirror of [35,55])
    spike_bounce_rsi_prev_max: float = 65.0
    spike_bounce_min_candle_pct: float = 0.5   # candle must move <= -this %
    spike_bounce_max_dump_pct: float = 3.0     # candle deeper than -this % = news class, NO trade
    spike_bounce_min_vol_ratio: float = 5.0    # discovery-candle volume vs avg20
    spike_bounce_min_btc_rsi: float = 50.0     # bRSI FLOOR (0=off; fail-open on missing)
    spike_bounce_min_pair_gap: float = -1.0    # pair EMA13-50 gap must be > this (0=off; DEEPGAP guard)
    # 🏀 PGAP WINDOW upper bound (Aug-5 re-enable ship): bounce fires only when the pair was
    # ALREADY mildly weak — gap ∈ (min, max]. N=11 post-mortem: pgap ≥ −0.10 = 0W/4L·−$106
    # (MEME/XMR/IMX/B2 — healthy-pair dump = news class, incl. the XMR alignment counter-example);
    # pgap ≤ −0.15 = ALL 5 winners (+$70). Threshold −0.125 frozen in the empty [−0.15,−0.10] gap
    # (sign < 0 is the theory; the extra magnitude is empirical — if the read fails, retest the
    # sign boundary before killing the mechanism). Single-pool post-hoc evidence, acknowledged.
    # 🔒 PRE-COMMITTED READ: at N≥8 post-filter fires — WR≥55% ∧ Σ>0 → keep; miss → species OFF
    # for good. Blocked side logs [SPIKE_BOUNCE_PGAP] with entry px (re-sim rows). ≥99 = off.
    spike_bounce_max_pair_gap: float = -0.125
    spike_bounce_blocked_regimes: str = "STRONG_BEAR,HEALTHY_BEAR"  # comma list; empty = no regime block
    spike_bounce_invest_mult: float = 1.0
    spike_bounce_lev_mult: float = 1.0
    spike_bounce_sl_pct: float = -0.70         # fixed, NEVER ATR-widened (the one dump law)
    spike_bounce_trail_atr_mult: float = 0.5   # runner-trail giveback N (LONG global is 1.0; bounce
                                               # frozen at 0.5 — atr05 beat atr10 on the fade cohort
                                               # and entry ATR is inflated by the dump candle itself)
    spike_bounce_tripwire_pct: float = -1.5    # close <= this → tripwire (gap-through); flips species OFF only if spike_tripwire_autodisable, else CRITICAL alert-only (Aug-5)
    # Jul 30 PM — FADE BTC-RSI CEILING (operator discipline-override ship at sub-cohort N=3,
    # below the pre-registered N>=5 bar; acknowledged). Block a SPIKE_FADE when BTC RSI at
    # entry > this: fading an alt spike while BTC's own momentum is hot = shorting into
    # market-wide beta (squeeze), not idiosyncratic exhaustion. Evidence at ship: 7/7 fade
    # winners entered bRSI <= 47.2; bRSI > 50 = 0W/3L (SNX 64.7 · ZEREBRO 53.7 · XPL 52.8
    # −$103 at 2x, XPL = out-of-sample post-freeze). Ceiling frozen at the pre-registered 50.
    # 🔒 REVERT SURFACE (phantoms retired -> blocked cohort logged instead): every block logs
    # [SPIKE_FADE_BRSI] with pair/price/bRSI; at N>=5 blocked candidates, re-simulate their
    # outcomes from 1m klines under the fade exit stack (fixed -0.7 SL / ladder) — blocked
    # cohort >=60% WR or Σ>0 -> ceiling OFF. 0 = disabled. Fail-open on missing bRSI.
    # ⚙️ Aug-5 TIGHTEN 50→45 (operator ship, evidence acknowledged watch-grade/one-pool):
    # zone [45,50) current batch = 8·3W/5L·38%·avg −0.617%·−$472 (EVAA/ICNT/PIPPIN/FRAX all
    # live here — the 4 highest-bRSI entries of the batch are its 4 biggest losers); B1 zone
    # only 2·1W/1L·−$33 = no cross-pool support; EVAA = 54% of blocked-$ (LIQ2-amplified;
    # de-sized Δ ≈ +$344). Shipped on operator call with a TIGHT pre-committed revert:
    # 🔒 at N≥6 blocked-in-[45,50) candidates (each logs [SPIKE_FADE_BRSI] with entry px),
    # price-replay them under the fade exit stack — WR≥55% ∨ Σ>0 → ceiling back to 50.
    # ✅ Sep-24 REVERT GATE FIRED → 50 (DECISION_LOG 112): 9 [SPIKE_FADE_BRSI] triggers in [45,50) (Sep-20→24, 7 windows,
    # 3 days) priced on TICKS under the live fade stack incl. late-arm (replica matched all 5 live fades on sign) =
    # 9·89%·Σ+6.42% (ex-DRIFT +4.76: 8·88%·+1.67). Checked against the LATER fade gates: 6/9 also clear BD13 +
    # FRESHBREAK = 6·100%·Σ+6.73% (HUMA, the one loser, dies at BD13 anyway). ≥50 stays blocked: 17·65%·Σ−4.69.
    # Fade frequency ≈ 1.2/day → ≈ 2.6/day. 🔒 TIGHT RE-REVERT: fresh fades opened at BTC RSI [45,50) (entry_btc_rsi
    # stamp) at N≥10 — WR<55% ∨ Σ<0 → back to 45. Window units: same-minute fires count once.
    spike_fade_max_btc_rsi: float = 50.0
    # 🔒 FADE 24h-VOLUME CEILING (Sep-14, operator DISCIPLINE-OVERRIDE — acknowledged; DECISION_LOG 55):
    # block a SPIKE_FADE when the pair's 24h USD volume at fire ≥ this. Evidence at ship (screened,
    # all eras): large-cap fades N=6 · 2W/4L · −$558 (DEXE/VTHO = the EMA13 tick-1 bug since fixed;
    # clean 2W/2L −$369: TAC/HEMI won, ZRO/龙虾 stopped) vs micro-cap 48·77%·+$1,273. Window units:
    # 3 (Aug-23 +, Aug-25 −, Sep-14 −). BELOW every locked block gate (N≥30, ≥3 consistent batches);
    # volume has no population-level signal (ρ −0.10, calibrated sweep: none). Mechanism on record:
    # large caps resolve in seconds with 3-4× the micro-cap squeeze/collapse amplitude — same geometry
    # as the 5-for-5 high-ATR micro-caps; outcome = which move arrives first (unknowable at entry).
    # 🔒 REOPEN (pre-committed): 30 days after ship (2026-10-14) → ceiling 0 + a NEW large-cap-only probe sizing field
    # (0.5×; the existing spike_fade_invest_mult is sleeve-wide and must NOT be halved for this) until
    # N≥10 clean fills adjudicate; OR sooner if ≥3 of the next 10 micro-cap fades (entry_pair_volume_24h_usd
    # < 20M) show the large-cap failure shape: closed_at−opened_at ≤ 45 s AND
    # (entry_price − post_exit_running_low)/entry_price ≥ 1.5% (45-min post-exit window). Blocked large
    # caps exist only as [SPIKE_FADE_MAXVOL] log rows — the 30-day counterfactual is a log replay.
    # 0 = off; fail-open on missing volume. UI stores whole $M (a JSON value <0.5M would round to 0 = off).
    spike_fade_max_vol_24h_usd: float = 20_000_000.0
    # 🔒 FADE BTC-DIST13 GATE (Aug-4, fade N>=25-30 read lead item executed): block a FADE
    # when BTC trades ABOVE its 5m EMA13 (dist13 > max). Blocked cohort lifetime = 0W/5L
    # -$304 across 4 dates / both batches (XPL/ZEREBRO/SNX B1 + ICNT/FRAX B2 — incl. the
    # worst fade loss ever, ICNT -$131 slip-through); zero winners ever forfeited (AGLD
    # free-insurance class). SIGN boundary (not fitted). Mechanism: BTC above its short-term
    # mean = market bid intact -> the alt pump gets beta tailwind and squeezes the short;
    # mirror-confirmed by the LONG species (ALL 10 bounce fires + both fresh chases had
    # dist13>0 — the long side LIVES there; FADE-ONLY scope is structural, do not extend).
    # Kin of the shipped bRSI<=50 ceiling (same family, mean-vs-level expression).
    # Sentinel >= 99 = off. Fail-open on missing BTC price/EMA13. Counter SPIKE_FADE_BD13.
    # 🔒 REVERT ->99 (off): blocked-candidate logs re-simmed from 1m klines (same surface
    # as the bRSI ceiling) — >=60% WR or Σ>0 at N>=8 -> off. Note: does NOT address the
    # SPELL crash-extreme class (BTC below EMA13 there — separate d6-band question at the
    # fade read).
    spike_fade_max_btc_dist13: float = 0.0
    # 🪤 Sep-29 FADE LAGGARD gate (DECISION_LOG 128; operator ARMED override at master N=10): block a fade when the pair is in
    # a DAILY downtrend (Wilder −DI(14), closed daily bars, > ndi_min) while BTC's 4h EMA50 is above its EMA200 (gap % >
    # btc_gap_min). Mechanism: a spike in a laggard while BTC is bid is a catch-up / squeeze, not exhaustion — the fade
    # fights it and takes the full −1.5 stop. Evidence: exhaustive-2D strict pass (3,926 survivors vs null 474), master
    # 10·50%·−0.468·−$562 over 9 windows (STORJ/CHIP/SAND/MANTA all −1.50; kept 61·90%·+0.484), backtest yr3 295 fills·55%·
    # −0.437, negative in 7/7 months and 5/5 seeds, 41% full-stop rate vs 21% for the rest; forgone wins avg +0.42, max +2.81.
    # Fail-open on a missing reading. Counter SPIKE_FADE_LAGGARD; stamps entry_pair_1d_ndi / entry_btc_4h_ema50_200_gap_pct.
    # 🔒 TIGHT REVERT (→ 0): first N≥10 blocked fades, re-simmed from klines under the live fade stack, WR ≥ 66% (sleeve
    # breakeven) OR Σ > 0 → off. Thresholds frozen (16.1 / 0.0) — never re-tuned on the data that set them.
    # Young listings (< 42 closed daily bars) have no −DI reading → never gated (fail-open by design; they are a fade staple).
    spike_fade_lag_ndi_min: float = 0.0           # 0 = off; JSON ships 16.1
    spike_fade_lag_btc_gap_min: float = 0.0       # BTC 4h EMA50/EMA200 gap % must exceed this (0 = EMA50 above EMA200)
    # 🖐 Sep-29 MANUAL sleeve: hard stop (price-move %) for FLOOR mode; past it a typed Custom stop only shows a warning (824) — a stop-less
    # position is never allowed (at 20× a −5% print is the whole margin). Operator research instrument; no systematic read uses it.
    manual_floor_sl_pct: float = -3.0
    # 🖐 / 📥 (DECISION_LOG 343, operator 2026-10-21): the "No stop" exit's EMERGENCY stop default — the % prefilled in the 🖐 and 📥 pop-ups
    # (each trade stores its own in Order.manual_emergency_stop_pct). PRICE move % (the safety-stop unit: trigger = entry × (1 − pct/100) for
    # a LONG), not the net-of-fees SL %. ONE closePosition stop on Binance, the row's only stop. Evidence: none needed — an operator risk cap,
    # not a strategy filter (IOST example: position ≈ 3.6× the account → −15 % ≈ −$1,620). Unticking it per trade = a true no stop.
    manual_emergency_stop_pct: float = 15.0
    gapmin_probe_max_open: int = 3       # concurrent GAPMIN probes (both directions combined)
    # Jul 13 PM (operator: "both ways"): the GAPMIN probe covers SHORTS too — band
    # [floor, ema_gap_threshold_short=0.08); the 0.06/0.08 thresholds predate most of the
    # current filter stack, so the whole excluded band is re-measured at 1x, per side.
    # EMA5-EMA20 Gap Filter (signal quality gate — separate for longs/shorts)
    ema_gap_5_20_enabled: bool = True  # Master toggle for EMA5-EMA20 gap requirement
    ema_gap_5_20_min_long: float = 0.15  # Min EMA5-EMA20 gap % for LONG entries
    ema_gap_5_20_min_short: float = 0.15  # Min EMA5-EMA20 gap % for SHORT entries
    ema_gap_5_20_max_long: float = 0.8  # Max EMA5-EMA20 gap % for LONG entries (overextended filter)
    ema_gap_5_20_max_short: float = 0.8  # Max EMA5-EMA20 gap % for SHORT entries (overextended filter)
    # EMA5 Stretch Filter (May 9 — moved from per-confidence-level to top-level per-direction min/max).
    # Tests: |price - ema5| / price * 100. Replaces per-confidence-level max_ema5_stretch.
    # Set min > 0 to require minimum stretch (decisive momentum). 0 = disabled. Cross-sample
    # confirmed (May 4 + May 9) that LONG stretch <0.16% is a structural loser zone.
    ema5_stretch_filter_enabled: bool = True
    ema5_stretch_min_long: float = 0.16  # Min EMA5 stretch % for LONG entries (0 = disabled)
    # Jul 10 SHIP (live JSON = 0.35): LONG stretch ceiling — chase-entry block. Zero-cost cut:
    # across the ENTIRE screened history every mom-long winner entered at stretch ≤ 0.34 (max
    # winner ACT 0.332); the only-ever occupants above 0.35 are losers (LDO 0.53 −$285,
    # TAC 0.37 −$132 — buying an already-exhausted burst, pair ADX rolling over).
    # 🔒 Revert → 0 if blocked stretch>0.35 longs run ≥60% WR on N≥8 fresh evidence.
    ema5_stretch_max_long: float = 0.0   # Max EMA5 stretch % for LONG entries (0 = disabled)
    ema5_stretch_min_short: float = 0.0  # Min EMA5 stretch % for SHORT entries (0 = disabled)
    ema5_stretch_max_short: float = 0.0  # Max EMA5 stretch % for SHORT entries (0 = disabled)
    # REMOVED May 15 PM — Stretch-based multiplier retired (UI panel + engine
    # lookup deleted). Fields kept here purely so old JSON files with these
    # keys still load without Pydantic errors. No code reads them anymore.
    # Historical trades with cell_multiplier_source = "STRETCH_*" retain their
    # attribution in the Multiplier Cell Performance table.
    ema5_stretch_multiplier_long: str = ""
    ema5_stretch_multiplier_short: str = ""
    # Trailing pullback confirmation (May 9): require N seconds of sustained
    # pullback before trailing exit fires. Catches single-tick noise wicks
    # (e.g. SAHARAUSDT 1-second wick on high-ATR pair). 0 = disabled (fire
    # immediately like before). Default 15s — short enough to add minimal
    # delay on real reversals (~0.05pp), long enough to filter <15s noise.
    trailing_pullback_confirmation_seconds: int = 15
    rsi_momentum_filter_enabled: bool = False  # Block LONG if RSI falling, block SHORT if RSI rising (vs 2 candles ago). Retired May-8; default now == live (False) because the Sep-29 scan fix makes this leg reachable again
    # 🧭 Sep-29 LOW-ADX RSI-MOMENTUM gate (DECISION_LOG 126; declared override — master N=10 < 15): block a momentum LONG when
    # RSI(12) < RSI two candles ago AND pair ADX < this value. Evidence: full-year replay yr3, both halves negative at 95 %
    # (Jan–Apr 41%·−0.349 over 38 windows · May–Sep 60%·−0.157 over 49 windows, 230 fills, every seed negative), monotonic
    # in the RSI-drop size, distinct DOA mechanism (master cohort 40 % never green vs 11 %); master 10·50%·−0.257·−$717 over 8
    # windows, same direction. The unscoped PAIR_RSI_MOMENTUM leg was retired May-8 as "redundant", never re-read. 0 = off.
    # 🔒 REVERT (tighter than standard): first 8 blocked LONG signals re-simulated from the log — WR ≥ 60 % ∨ net > 0 → 0.
    long_rsi_momentum_adx_max: float = 0.0
    rsi_momentum_exit_enabled: bool = True  # Exit LONG on 2 consecutive RSI drops, SHORT on 2 consecutive rises
    rsi_momentum_exit_min_profit: float = 0.05  # Min P&L % (notional) to trigger RSI momentum exit
    rsi_momentum_exit_max_profit: float = 999.0  # Max P&L % to trigger RSI momentum exit (caps to losers when set to 0)
    # EMA13 Cross Exit (May 6) — closes trade on first tick where price crosses EMA13
    # against trade direction (LONG: price < EMA13, SHORT: price > EMA13). Fires
    # in parallel to FL flags, RSI Handoff, trailing stop — first-to-fire wins.
    # Reuses the realtime cross detection from the Phase 1 shadow tracker.
    # Default OFF — flip to True to activate.
    ema13_cross_exit_enabled: bool = False
    # May 8: optional strict mode — when True, EMA13 cross only fires the
    # exit if EMA5/EMA8 stack has ALSO flipped against trade direction.
    # Filters single-candle wicks below EMA13 from triggering (real
    # reversals also flip the stack). Adds 1-3 candles of latency vs
    # EMA13-only. Fail-closed on missing EMA5/EMA8 data.
    ema13_cross_requires_stack_flip: bool = False
    # Jun 7: per-direction gates for EMA13 cross exit (under the master
    # ema13_cross_exit_enabled toggle). When a side is False, the EMA13 cross
    # does NOT close that side — instead it records a PHANTOM (phantom_ema13_cross_pnl/_at)
    # of where it would have exited, and the trade rides to its real exit. Lets us
    # measure "disable EMA13 cross for LONGs" live (phantom vs held CF) at zero
    # blind risk. Both default True = fire for whichever direction the master enables.
    ema13_cross_exit_long_enabled: bool = True
    ema13_cross_exit_short_enabled: bool = True
    # EMA Stack Cross Exit (May 6) — closes trade when EMA5 crosses EMA8 against
    # trade direction (LONG: ema5 < ema8, SHORT: ema5 > ema8) past the configured
    # TP level.  Mirrors RSI Handoff architecture: at current_tp_level >= level,
    # SUPPRESSES trailing pullback and becomes the exclusive natural exit until
    # the EMA stack inverts.  Faster than RSI 2-drop (~5min lag vs ~15min).
    # Default OFF; level default 2 (peak >= tp_min*2 to activate).
    ema_stack_cross_exit_enabled: bool = False
    ema_stack_cross_exit_level: int = 2
    # May 7: Tier-aware trailing pullback widening. Effective pullback at
    # current_tp_level N = pullback_trigger + pullback_widening_per_level * (N - 1).
    # Default 0.0 = flat trailing (current behavior, no change). Set to 0.10 to
    # add +0.10% room per TP level (L1=0.20, L2=0.30, L3=0.40 with base 0.20).
    # Rationale: bigger winners get more room to ride; small winners stay tight.
    pullback_widening_per_level: float = 0.0
    # May 7 (Phase 1): ATR-normalized trailing pullback floor.
    # effective_pullback = max(fixed_pullback, entry_atr_pct × trailing_atr_multiplier).
    # Default 0.50 = "give the trade half a normal candle of noise". Volatile
    # pairs (high ATR) get wider pullback; calm pairs use the fixed pullback.
    # Set to 0.0 to disable ATR floor entirely.
    trailing_atr_multiplier: float = 0.50
    # Jun 8: trailing min-profit GATE. The price-drop trailing stop only fires when its
    # exit level (peak_pnl − effective_pullback) is ≥ this. Below it, the trailing is
    # SUPPRESSED (dormant) — it does NOT realize a loss/sub-min exit; the trade rides on
    # the hard SL until the peak climbs enough to lock ≥ this, then the trailing re-arms
    # and trails the new peak normally. Fixes high-ATR L1 whipsaws where the ATR-widened
    # pullback exceeds the peak (e.g. peak +0.45 − pullback 0.67 = −0.22 → exits red on a
    # pair that recovers). Default −99 = disabled (current behavior, fires at any level).
    # Cross-batch (9-pool+batch, N=16 whipsaw trades): suppress+ride = +$1,506 vs +$190.
    trailing_min_profit_to_fire: float = -99.0
    # May 22: ATR-adjusted SL floor (analog of trailing_atr_multiplier but for SL).
    # Widens the hard SL on high-ATR pairs to prevent wicks from stopping trades
    # whose signal is still valid. Only WIDENS (more negative); never tightens.
    # effective_sl = min(stop_loss, -(entry_atr_pct × sl_atr_multiplier))
    # 0.0 = disabled. 1.5 default = "1.5 candles of noise breathing room."
    # Cross-batch evidence (May 22): 68 STOP_LOSS_WIDE trades, 19% had post-peak
    # ≥+0.60% (heavy regret). LONG heavy-regret avg ATR 1.165% vs right-exits 0.631%.
    # SHORT heavy-regret avg ATR 0.633% vs right-exits 0.500%. Projected save:
    # ~$700-1000 across pool after in-sample bias haircut.
    sl_atr_multiplier: float = 1.5
    # 🛡 Aug-19 2026: QUIET-PAIR CONDITIONAL SL (gate 53; operator-directed OVERRIDE ship —
    # N=18 real stops below the locked observe gate, acknowledged; tighter-than-standard
    # revert in CURRENT_STATE gate 53). Momentum LONGs from quiet pairs (entry ATR% <
    # threshold): the fixed −0.70 stop is a ≥2.3-ATR flash move that mean-reverts — real
    # eligible stops 6/8 armed (+0.40 before −2.0); 138-episode dose-response 71%→31% arm
    # by ATR bucket, eligible split positive all 7 months, shuffle P=0.09. Hot pairs keep
    # the −0.70/ATR-widened chain (their stop IS information — same mechanism that refuted
    # the flip wide SL 5/7). N×ATR scaling REJECTED on data (widens exactly the blown
    # class: all clamp variants −18 to −30pp vs +4.1 two-regime). Width −2.0 = interior
    # optimum (−1.5 sits inside the quiet-flush zone: BONK/AVAX blown at −1.5, armed at
    # −2.0; curve decays past −2.0). Wired in BOTH SL paths (realtime + monitor, ROSE-fix
    # lesson). BE floors, FL1/FL2, fast exits all unchanged — hard FLOOR, not a hold
    # guarantee. threshold 0 = OFF (instant revert). 🔴 LIVE-CUTOVER: OFF at live start.
    momentum_long_sl_atr_threshold: float = 0  # entry ATR% below this = quiet class → wide stop. 0 = OFF. ROLLED BACK 2026-09-14 (gate 53, operator-directed early exercise of its revert; DECISION_LOG 59): 9 fills · 89% · one blow (BCH −$500 at 2×); measured recovery 9/12 dips; edge ≈ +0.16 pt/dip before slot cost; one 2× blow ≈ 13 dips of edge. Was 0.45 (Aug-20 → Sep-14).
    momentum_long_sl_quiet_pct: float = -2.0      # quiet-class hard SL (negative)
    # 🌊 Aug-21 2026: BULL-RUN CONTINUATION SLEEVE (gate 57). Regime-gated dip-buy LONGs on the
    # top-N COIN pairs, active ONLY while the Bull-Run Monitor is GREEN. Derivation (Aug 19-21
    # +19% episode + 8.7-month false-positive scan, 6,169 windows): the regime signature is
    # trend EFFICIENCY (|net|/Σ|moves| ≥0.10) — every historical trap-rally (Dec-3/4, Feb-7/8,
    # Feb-26, Mar-4/5) peaked at eff 0.065-0.082 despite r72 up to +12.9%; a real accumulation
    # run travels orderly. Composite ON(r72≥5 ∧ above≥56 ∧ eff≥0.10) fired exactly 3× in 8.7
    # months (Jan-5 4h −0.29%, Jun-15 6h −1.36%, Aug-19 41h+ +11.92%). Sleeve replay on the
    # founding episode (COIN top-10, GREEN-gated, 3 slots, wide exits, fees): N=76 · 67% WR ·
    # +$1,443 (haircut expectation ≈ +$700-900/72h GREEN). Live alt exits REFUTED for this
    # class (BE 0.4→0.1 + 1×ATR: avg trade +0.046% < 0.09% fee toll → −$2,003 same entries);
    # arm sweep monotone 0.4→1.5, plateau 0.8-1.2 → arm 1.0 (plateau middle, not the edge).
    # TradFi perps (EQUITY/COMMODITY underlyingType) 40% WR −$5,043 vs COIN 66% +$7,014 —
    # universe rides coin_underlying_only + rank ≤ size. 🔒 KILL BAR (manual, no auto): first
    # 10 fills WR≤45% ∨ Σ<0 → toggle OFF. Sizing frozen 1×/1× until ≥2 profitable episodes.
    bullrun_sleeve_enabled: bool = True    # master toggle (kill switch — entries only; monitor keeps computing)
    # Sep-19 (episode-2 read, DECISION_LOG (88)): 5/4 → 10/8. The sleeve is a CONTINUATION engine and
    # only pays in real runs: live windows at r72≥10 = 3-of-4 positive +$2,225 (Aug, r72 13-22) vs
    # r72<10 = 1-of-6 positive −$1,316 (Sep drift at ~7 = the whole B9 sleeve loss −$1,136). Replay:
    # founding trade list IDENTICAL at 10 (a real run blows through both bars → entries NOT delayed;
    # zero out-of-sample cost — same shape as the Aug-23 eff-band ship); 13 starts cutting winners.
    # Era-confound acknowledged (window units 4 vs 6). One-day BTC spikes stay momentum/bounce-door
    # territory by design (72h lookback dilutes them; trap-rally signature).
    # 🔒 revert: first GREEN window that 5/4 would trade and 10/8 skips → re-sim under the full
    # stack; skipped cohort net-positive → back to 5/4. REARM door unaffected (own legs).
    bullrun_green_r72_on: float = 10.0     # GREEN turn-ON: BTC 72h return ≥ this %
    bullrun_green_r72_off: float = 8.0     # GREEN stay-ON floor (Schmitt band)
    bullrun_green_above_on: float = 56.0   # GREEN turn-ON: % of 5m bars above EMA20 ≥ this
    bullrun_green_above_off: float = 53.0  # GREEN stay-ON floor
    bullrun_green_eff_on: float = 0.10     # GREEN turn-ON: trend efficiency ≥ this (THE load-bearing leg)
    # Aug-23 (16): stay band raised 0.08 → 0.10 (= the ON threshold; efficiency loses its hysteresis, r72/above keep
    # theirs). Stale-GREEN detector: every fill taken with eff < 0.10 lost — live 12·17%·−$997 across 3 windows incl. all
    # six post-gate losers; the founding window never traded below 0.10 (zero out-of-sample cost by construction).
    # Counterfactual this episode: GREEN ends Aug-22 15:25 UTC (brief re-arms 17:05-18:40, 19:10-20:05), dark from 20:05.
    # Before/after: ex-ONG/ETH 31·42%·+$515 → 19·58%·+$1,512. Sleeve switch (window units) — acknowledged override.
    # 🔒 revert: next GREEN episode close → scripts/bullrun_replay.py with stay 0.08 vs 0.10; 0.10 net-worse → back to 0.08.
    # Sep-18 (DECISION_LOG 2026-09-18 (75)): STAY buffer 0.10 → 0.095 (switch-ON stays 0.10). The efficiency leg was the only
    # one without hysteresis and flickered ON/OFF all evening at 0.0976/0.1001/0.0994. Full-gate sleeve replay Jan-2024→Sep-2026
    # (ten majors, every current gate, slot-aware; reports/BULLRUN_sleeve_replay_2024-2026_trades_2026-09-18.csv): 0.10/0.10
    # 572·51%·+0.136%·+78.0pp·167 switch-ons → 0.10/0.095 612·52%·+0.148%·+90.3pp·82 switch-ons; deeper stays degrade (0.09 +79.8 ·
    # 0.085 +70.6 · 0.08 +58.9 — consistent with the Aug-23 removal of the 0.08 band); lower switch-ON is worse (0.095/0.095 +74.1).
    # In-sample pick among 8 variants → haircut ≈ +6-8pp; the certain benefit is mechanical (half the flicker).
    # 🔒 REVERT: first 10 sleeve fills entered with entry_br_eff in [0.095, 0.10): WR ≤45% ∨ Σ<0 → back to 0.10.
    bullrun_green_eff_off: float = 0.095   # GREEN stay-ON floor (0.08 at ship → 0.10 Aug-23 → 0.095 Sep-18)
    bullrun_latch_r6h: float = -3.0        # crash-latch: BTC 6h return ≤ this → instant OFF (also price < 1h EMA50)
    bullrun_amber_r24: float = 6.0         # AMBER alert (24h tight variant) — display/log only, never arms
    bullrun_amber_above: float = 65.0
    bullrun_amber_eff: float = 0.12
    bullrun_pvr_max: float = 1.2           # 2026-08-25 (operator override, OBSERVE-FIRST acknowledged): refuse sleeve entries with pair-vol ratio > max; evidence B3+B4 blocked cohort 7·14%·−$350 (below N≥30 gate — phantom seeding RETIRED Jul-30 — cohort scored via the blocked_pvr episode counter instead (Sep-7 fix); tight revert gate in CURRENT_STATE). 0 = off.
    bullrun_universe_size: int = 10        # sleeve trades scan-rank ≤ N (COIN-only universe; rank 11-20 refuted: 50% WR −$1,933)
    bullrun_dip_atr_mult: float = 0.3      # entry: dip ≥ N×ATR(14,5m) below 5m EMA20, then close reclaims
    bullrun_pair_spacing_hours: float = 2.0  # min hours between sleeve fires on the same pair
    bullrun_max_slots: int = 10             # 🧺 DL 542 (operator 11-13): no per-sleeve limit — 10 = the book count ceiling (was 4) · sleeve concurrency cap — history: operator-directed Aug-21 matched max_open_positions (4), no separate sleeve throttle; global max_open remains the real bound
    bullrun_invest_mult: float = 1.0       # Inv Mult (same cell plumbing as other sleeves)
    bullrun_lev_mult: float = 1.0          # Lev Mult
    bullrun_base_sl_pct: float = -0.7      # sleeve base SL; widened by the existing sl_atr_multiplier/floor chain
    bullrun_be_arm_pct: float = 1.0        # BE arms at peak ≥ this (must clear ~2×ATR dip-entry noise band)
    bullrun_be_lock_pct: float = 0.2       # BE floor once armed
    bullrun_trail_atr_mult: float = 2.0    # trail giveback = N × entry ATR% from peak (plateau 2.0-2.5)
    # Sep-21 (57i SHIPPED, DECISION_LOG (99)): REARM-door trail. 0 = use the GREEN multiplier above.
    # Evidence (1m-path sim, calibrated sim +$1,986 vs actual +$2,176, corr 0.94): armed REARM fills
    # 1.0x $719 > 1.25x $621 > 2.0x $527; armed GREEN the reverse (2.0x $2,601 > 1.0x $1,613) so GREEN
    # is untouched. Ship bar met on all three legs: 3/3 REARM windows positive (+$172/+$122/+$125),
    # 19 armed REARM fills (>=10), direction-consistent; 17 fills changed, 15 improved / 2 worse,
    # top-1 share 11%. The ARM component of the same 57i package FAILED (3/4 windows) and did NOT ship.
    # 🔒 revert: first 2 REARM windows after this ship where the 1.0x cohort underperforms its 2.0x
    # counterfactual (scripts/bullrun_exit_sweep.py) -> back to 0.
    bullrun_rearm_trail_atr_mult: float = 1.0
    # 🎯 11-10 (DECISION_LOG 519, operator declared override — "yes build it", below the 57i bar): REARM-door fixed take-profit, net %.
    # A REARM bounce peaks ≈ +1–1.5 % and fades; banking at +1.0 beat today's 1.0×ATR trail on the 14 REARM fills today's gates keep
    # (1m paths, sim corr 0.99): +$338 (9 better / 4 worse; Sep-20 +$204, Sep-21 +$135) — ONE REARM episode, in-sample. GREEN untouched
    # (every fixed TP on GREEN loses −$213 … −$1,906: it cuts the runners). 0 = off. 🔒 REVERT: either of the next 2 REARM episodes where
    # the TP closes book less than the trail would have (the scout, retired with the revert below) → 0, no further vote. [historical]
    # ⛔ REVERTED the same day (DECISION_LOG 521, operator-approved test "B"): the 14 REARM fills it rested on could not open under today's
    # GREEN bar (r72 10/8 — their GREEN ran on the old 5/4), and on the yr6 backtest's 144 REARM fills TP +1.0 is worse than the trail on all
    # 3 seeds (−3.1 pts / seed, days 4 negative / 1 positive / 1 unchanged, P(Δ > 0) 0.10; +1.5 ≈ neutral −0.6). Mechanism kept, OFF.
    bullrun_rearm_tp_pct: float = 0.0
    # Aug-21 (day-1 post-mortem, DECISION_LOG 2026-08-21 (11)): PULLBACK-PHASE GATE — no sleeve entry while
    # BTC sits more than N% below its 24h high. The one variable that separated the founding replay's
    # winners from losers (top of 21, 3/3 per-day): off24h ≤ −1.6% → −$1,679·50% WR vs near the high
    # +$2,985·84%. 8.7-month regime validation inside uptrends (N=1,167, 23 distinct days): fwd-6h −0.33%
    # / P(dd≤−1%) 53-62% when >1.6% under the high vs +0.05% / 34% within 0.8%; no effect outside
    # uptrends (= specifically the pullback phase of a run). Mechanism-aware re-sim at −2.0: +$2,649 →
    # +$3,770, thrust days untouched. All 5 day-1 live losers fired at −2.5..−3.3%. Plateau −1.6..−2.0;
    # −1.0 kills thrust-day entries. Refused dips stay ALIVE (consuming them cost −$925 on the founding
    # window — DECISION_LOG 2026-08-21 (13)). 0 = disabled (the ONLY off value; a positive value is normalized to its
    # negative with a warning — a sign slip must never silently disable the gate). Stamped per fill as entry_br_off24h.
    bullrun_btc_off24h_max: float = -2.0
    # Aug-21 (15) HIGH-RUNG PROFIT LOCK (operator-directed after the PEPE +4.37 → +2.52 exit). Empirical retrace
    # study (two 30-path cohorts): after reaching +2/+3 a runner goes on to the next +1% in 93-100% of cases but
    # pulls back a MEDIAN 1.2-1.4% first (p80 1.8-3.0) → mid-level rungs stop the continuers (refuted: rungs from
    # +2 lose in both cohorts). Past +4 continuation decays (84%) and the retrace grows → a lock there is positive
    # in BOTH cohorts (+$136 / +$100; PEPE 2.53 → 3.50). Floor = max(2×ATR trail line, rung floor); below the
    # first rung nothing changes. "peak:floor" pairs. 🔒 REVERT: at N≥8 trades reaching +4, if ladder-exited
    # trades underperform their trail counterfactual (peak/exit recorded) → clear the string. "" = off.
    bullrun_ladder: str = "4.0:3.5, 5.0:4.5, 6.0:5.5, 8.0:7.0, 10.0:9.0, 12.0:11.0, 15.0:13.5, 20.0:18.0, 25.0:22.5, 30.0:27.0"
    # Aug-22: sleeve-scoped pair blacklist (comma-separated). ONG: 0/5 across v1+v2 (−$760), every loss a −1.2 stop —
    # its entry ATR (1.1-1.9%) puts the floored SL at ~1× ATR (majors sit at 2-4×). Discipline-override ship (founding
    # replay had ONG winning); 🔒 revert: if the non-ONG ATR>1.0 sleeve cohort wins (N≥5, Σ>0) re-admit + fix the floor.
    # Aug-22 (2): ETH added — replay (founding + live windows) shows ETH fills ≈ zero expectancy (+0.06%/t, 13 fills) while
    # its freed slot pays in BOTH windows (+$163 / +$702); live v2: 2 fills 0W peak 0.00. Mechanism: ATR 0.3-0.5 → runner
    # capped below the ladder, stops cost the same = slot-hog. BTC NOT blacklisted (its fills won the founding window).
    # 🔒 revert ETH: low-ATR (≤0.5%) sleeve fills avg ≥ +0.30%/t on N≥8 in the next GREEN episode.
    # Sep-21: +ONEUSDT,ZECUSDT — OPERATOR OVERRIDE, acknowledged BELOW the registered trigger.
    # ONE 0W/4L −$749 (trigger was 0-of-5 OR Σ≤−$760: $11 and one fill short) · ZEC 1W/6L −$489 (has a
    # win, so it never had a bar). Both are crash-tourist/high-ATR pairs: ONE entered at ATR 1.19-4.49
    # and is 48% of the ATR>=1.2 cohort's losses. Current batch effect: 28·68%·+$286 vs 33·58%·−$401
    # as traded (5 fills blocked, ZERO winners). DECISION_LOG (99).
    # 🔒 TIGHT REVERT (tighter than standard, per the discipline-override rule): if EITHER pair would
    # have won on N>=3 blocked candidates re-simmed from 1m klines under the BR exit stack -> re-admit it.
    bullrun_pair_blacklist: str = "ONGUSDT,ETHUSDT,BTCUSDT,ONEUSDT,ZECUSDT"  # ONG 0/5 · ETH 0/4 · BTC added 2026-08-25 (operator ship): 0W/4 · −$342, every one a full stop; leader-self-reference thesis; frees a br_rank slot
    # Aug-22 (3): BTC-leader gate — no sleeve entry while BTC is BELOW its own 5m EMA13 (an alt reclaim without BTC's
    # reclaim = alt moving without its leader). Only BTC variable losing in EVERY window: live 6·33%·−$545, founding
    # replay 8·38%·−$220, replay-live 5·40%·−$65 (pooled N=14, 36% WR, −0.35%/t). Discipline-override (N<30).
    # Live 25·48%·+$989 → 19·53%·+$1,534; founding 59·63%·+$3,033 → 51·67%·+$3,252. DECISION_LOG 2026-08-22 (15).
    # 🔒 revert: re-run scripts/bullrun_replay.py at the next GREEN episode close — blocked cohort net-positive → off.
    bullrun_btc_ema13_required: bool = True
    # Aug-23 (18): BTC 1h-EMA20 slope gate — no sleeve entry while BTC's 1h slope ≤ this (0.0 = the tested cut; blank = off).
    # Live 13·23%·−$979 removed (4 windows; monotone: <−0.02 → 23% WR, 0-0.05 → 25%, >0.3 → 64%·+1.27/t); replay-live
    # removed 5·20%·−$561; founding window had zero cases. Shipped WITH the 0.10 stay band (overlap 9 fills; each adds
    # 3-4 losers the other misses): ex-ONG/ETH 31·42%·+$515 → 15·67%·+$1,918. Discipline-override (N<30).
    # 🔒 revert: next GREEN episode close — blocked cohort (replay or live entry_btc_1h_slope ≤ min) net-positive → off.
    bullrun_btc_1h_slope_min: Optional[float] = 0.0
    # Sep-19 (57c, OPERATOR-FOUND): market-breadth minimum — no sleeve entry while bull breadth < this
    # (blank/0 = off). The GREEN monitor is BTC-only; this is the missing 'are alts participating?' leg
    # (the REARM door always had one). Blocked cohort (<60) negative in 8 of 10 windows it ever fired;
    # current-config cohort 41·51%·+$1,491 → kept 19·74%·+$2,305 / blocked 22·32%·−$814; B3 historic =
    # zero cost (no admissible fill below 60); any cut 60-70 blocks the same fills, 60 = loosest.
    # Pre-registered ship bar (one more confirming GREEN window) met Sep-19 (08:05 −$127 · 13:03 −$107).
    # Fail-open while breadth uncomputed (bull+bear both 0 = scan warm-up). DECISION_LOG 2026-09-19 (79).
    # ⚠ SHIPS OFF (operator, Sep-19 pre-commit): open <60 fills with breadth RISING looked good live —
    # a static level may over-block; review at the weekend with the journal's new breadth series
    # (SCAN now logs bull/bear every ~2 min → Δbreadth / breadth∧X candidates become computable).
    # 🔒 arming review (end of weekend): re-run the window ledger on the new data; static ≥60 confirmed
    # → toggle on; rising-breadth exception supported → ship Δbreadth variant instead.
    # Sep-19 late night — ARMED AT FLOOR LEVEL (operator, after the REARM-door hole was located):
    # enabled=true, min 40. Door-specific rationale: every GREEN fill at r72>=10 entered at breadth
    # 73-91 (floor costs GREEN nothing, and no GREEN exists below r72 10 anyway); REARM is the only
    # door with NO market-strength gate and its one live window went 2W/5L incl. a bull 28 / bear 63
    # fill. Static-60 vs delta-breadth for GREEN stays a weekend-review question on the journal series.
    # Warm-up split (same commit): uncomputed breadth (0/0 post-restart) fails OPEN for GREEN,
    # CLOSED for REARM (B4: 5 of 7 REARM fills entered blind, 4 lost).
    # LOCKED revert: blocked cohort net-positive over the next 2 windows with fills -> floor off (enabled=false).
    bullrun_breadth_enabled: bool = True
    bullrun_breadth_min: Optional[float] = 40.0
    # 🛡 Sep-19 (57f) — ENTRY-DISLOCATION GUARD (bullrun-only; 0 = off): skip the entry when ① the
    # maker limit would rest > this % from the current/mid price (gapped book: ONE −$225 in 0.996s —
    # limit −3.2% via the paper tick-ladder bug, fixed same commit) or ② the taker-fallback would fill
    # > this % from the signal price (ran-away chase: ONG×3/ENA class). Master pool 531 fills: |slip|
    # 0.1-0.3 = 87·71%·+$3,077 (keep) vs ≥0.3 = 12·25%·−$977 (cliff AT 0.3, 5 eras); sleeve subset
    # 6·0W·−$876; CURRENT-CONFIG effect: master +$75 (ONG already blacklisted) / B9 +$353, 0 winners
    # cut anywhere. Momentum unaffected by evidence (5·3W·−$86) → scope stays bullrun. N=6 sleeve =
    # declared execution-mechanism override (precedent: spike direct-taker, stretch guard).
    # 🔒 revert: blocked-dislocation cohort re-simmed (1m klines, BR exit stack) net-positive at N≥8 → loosen to 0.5 or off.
    # 🚦 (DL 661, operator) the FALLBACK leg is one-sided (services.frenzy.entry_moved_against): only a price that ran AGAINST the trade
    # during the maker wait refuses; the PLACEMENT leg (a resting limit > X % from the mid = a gapped book) stays two-sided.
    bullrun_max_entry_dislocation_pct: float = 0.3
    # Aug-23 (20): RE-ARM DOOR — second trigger while the 72h composite is OFF (it detects continuation late and
    # cannot re-arm after a pullback: eff needs +3.9% straight-line). ON = BTC ADX ≥ adx_min AND rising vs 30 min ago
    # AND alts leading (median universe 6h return > alt_r6h_min %, ≥ alt_above_pct % above their 1h EMA50) AND
    # EMA13>EMA20>EMA50 AND BTC > 1h EMA50. OFF = BTC < 1h EMA50 | ADX < adx_off | max_hours | composite GREEN.
    # Replay Aug-13→23 (sleeve entries/exits, composite-OFF only): 14·79%·+$2,338 (ex-ETH 13·77%·+$1,497), no losing
    # window, skipped the 3 fake bounces (Aug-17 15:05, Aug-18 14:25, Aug-22 night); Aug-19 14:10 = 6·6W·+$2,045 six hours
    # before the composite confirmed. Caveats: 3 windows with fills, late by construction. In REARM the off-24h gate is
    # bypassed (bounce from a ≥2% low); EMA13 + 1h-slope gates apply. Watchlist ship (operator).
    # 🔒 REVERT (manual): ≤1 winning window of the first 3 REARM windows with fills → bullrun_rearm_enabled=false.
    bullrun_rearm_enabled: bool = True
    # Aug-23 (23): 40 → 35 — replay at 30/35/40 opens the SAME 5 windows (no new fakes; the alts-leading + fan + 1h-EMA50
    # legs exclude them); ADX only times the arm: 40 arms Aug-19 50 min later (6/6 +$2,044 vs 8/8 +$2,507) and misses Aug-23.
    # 30 = 35 in outcomes; 35 keeps a margin above the stay level. In-sample tuning on 5 windows — revert gate unchanged.
    # Aug-24 (31): 35 → 30 (operator; live case 14:50 UTC — 7/8 legs green, alts 100% above 1h EMA50, ADX 30.9 rising the
    # only blocker). Replay grid: entry ≥30 = ≥35 exactly (same 5 windows, 17·82%·+$2,853; the alt/fan/1h legs gate).
    # Stay floor unchanged (30); 'rising' remains the timing discriminator. In-sample caveat: 5 windows.
    bullrun_rearm_adx_min: float = 30.0        # entry: BTC ADX(14, 5m) ≥ this AND > its value 30 min ago
    bullrun_rearm_adx_off: float = 30.0        # stay: ADX ≥ this
    bullrun_rearm_alt_r6h_min: float = 1.0     # entry: median universe-pair 6h return > this %
    bullrun_rearm_alt_above_pct: float = 80.0  # entry: ≥ this % of universe pairs above their 1h EMA50
    bullrun_rearm_max_hours: float = 24.0      # hard off (door LIFE — see the entry-age gate below, which is the one that binds)
    # 🕐 Sep-21 (57l) REARM ENTRY-AGE GATE — refuse NEW sleeve entries once the REARM door has been open
    # this many minutes. The door is NOT closed (that would churn: `bullrun_rearm_max_hours` has no re-arm
    # cooldown, so an age-expired door re-arms on the very next tick with a fresh clock — see the RE-ARM
    # arm/stay branches in _update_bullrun_monitor). Evidence (log-derived door episodes #40/#42/#44 from web.stdout.log [BULLRUN_MONITOR] state
    # transitions, current entry stack): fills at door-age <60min = 14·93%·+$952 · ≥60min = 20·35%·−$1,108.
    # WITHIN episode #44 alone (one door, 23 fills, 6h38m — no day/regime/door confound) the running P&L
    # peaked +$562 at 31 minutes and closed −$358; the 0-60m bucket was 4·100%·+$562 and the 6h+ bucket
    # 5·0%·−$689. All 3 episodes direction-consistent. Per-pair concentration of the blocked cohort = 46%
    # top-2 (below the 60% blacklist trigger, 10 distinct pairs) and the edge survives dropping either worst
    # pair (ex-NEAR +$677, ex-ENA +$773). GREEN is untouched by construction (REARM-only). 0 = disabled.
    # DECISION_LOG 2026-09-21 (104).
    bullrun_rearm_max_entry_age_min: float = 60.0
    # Anti-flap: a REARM door that re-arms within this many minutes of the previous REARM ending KEEPS the
    # old age clock (mirrors the GREEN flap-merge at trading_engine ~L4833). Without it a flapping door
    # hands out a fresh 60-minute entry window on every flap, which is the hole that sinks the naive fix.
    # A GREEN episode always supersedes the clock (a post-GREEN re-arm is a NEW episode, never a flap).
    # 0/blank restores 30 in the UI save handler — anti-flap must not be disablable by a blanked field.
    bullrun_rearm_flap_merge_min: float = 30.0
    # Aug-23 (24): POST-GREEN leg — the door may only ARM within this many hours after a GREEN episode ended (0 = any time).
    # 8.7-month backtest (Nov-25→Aug-23, 10-pair universe, full sleeve stack): door at ANY time = 160 windows, 123 with
    # fills, 87 losing (71%), 489·37%·−$7,834 — a generic bounce-catcher that loses in 8 of 10 months; restricted to
    # ≤48h after a GREEN end = 6 windows, 4 with fills, 0 losing, 12·100%·+$1,037 (Apr-9/10 after the Apr-8 episode,
    # Aug-23 10:45/13:25 after the Aug-19→22 episode). Mechanism = persistence of a CONFIRMED run, not bounce-catching.
    # Evidence: 2 clusters (watchlist-grade) but the downside is bounded by construction. DECISION_LOG 2026-08-23 (24).
    bullrun_rearm_after_green_hours: float = 48.0

    # 🐻 Sep-15, 2026 — gate 60: BEAR-RUN SHORT sleeve (operator-directed after the Sep-15 zero-trade bear day:
    # every momentum SHORT was refused by the BTC macro gates while BTC fell 4%; a 1m-bar replay of the refused
    # signals ran 39·87%·+$1,299 and random shorts on the same tape 84%·+$1,404 → the edge was the REGIME, not the
    # signal). Year-to-date study (reports/BEAR_SLEEVE_STUDY_2026-09-15.md, 15 alts, 5m bars, worst-ordering exit
    # replica): a 24h BTC monitor (r24 ≤ −4% ∧ bars-below-EMA20 ≥ 50% ∧ 24h trend-efficiency ≥ 0.15) → 14 windows,
    # momentum-short proxy 269·75%·+0.28%/fill vs random +$4.0k of +$8.2k, 9/14 windows signal>random, same rule with
    # the monitor OFF = 66% / +0.07 (nothing). The 72h bull-run mirror was REJECTED (covered 5 of the 14 worst BTC days,
    # never Sep-15). Bull-run exit set REJECTED for shorts (58% WR, 4/14 windows). PVR ceiling REJECTED (−$3.3k, −2 windows).
    # MECHANISM: while the monitor is ON, momentum SHORT candidates BYPASS the listed BTC macro gates only — every
    # pair-level gate (quality score, promo router, weak-cap, pair ADX dir), the BTC ADX ≥18 floor and the ADX ≤40
    # ceiling still apply. A fill is a sleeve fill ONLY if a bypass actually happened (tag BEARRUN_SHORT; otherwise it
    # is a plain momentum short). Exits = the LIVE momentum-short stack, unchanged. Shares the global max_open slots
    # (operator: no separate cap). ⚠ ON RECORD: thresholds chosen from a 70-config sweep (selection bias), 5 of 14
    # historical windows negative, replica ≈ +0.10%/fill optimistic — the first live windows are the out-of-sample test.
    # 🔒 SHIPPED 22:30 UTC as a 1× PROBE (lev 0.05); ARMED 1.0 the same evening (operator override, see bearrun_lev_mult).
    # KILL BAR (manual, display-only verdict): first 10 fills WR ≤ 45% ∨ Σ < 0, or 2 consecutive net-negative windows →
    # bearrun_sleeve_enabled false. De-arm (0.05) is one field if the first windows disappoint. TO REMOVE: grep "BEARRUN" / "bearrun".
    bearrun_sleeve_enabled: bool = True          # master kill switch (entries + bypass only; the monitor keeps computing)
    bearrun_r24_on: float = 4.0                  # turn-ON: BTC 24h return ≤ −this % (study: 4; neighbours 3 agree)
    bearrun_r24_off: float = 3.0                 # stay-ON (Schmitt band) while ≤ −this %
    bearrun_below_on: float = 50.0               # turn-ON: % of last-24h 5m bars closed below EMA20 ≥ this
    bearrun_below_off: float = 47.0              # stay-ON floor
    bearrun_eff_on: float = 0.15                 # turn-ON: 24h trend efficiency |net|/Σ|Δ| ≥ this (0.10 = signal ≈ random; 0.20 = 3 windows/yr)
    bearrun_eff_off: float = 0.15                # stay-ON floor
    bearrun_latch_r6h: float = 3.0               # squeeze latch: BTC 6h return ≥ +this % → instant OFF (positive; 0 = off)
    bearrun_latch_ema50: bool = True             # squeeze latch: BTC price above its 1h EMA50 → instant OFF
    bearrun_btc_off24lo_max: float = 2.0         # no bypass while BTC is more than this % ABOVE its 24h low (mirror of the bull-run off-24h-high gate; operator chose 2.0 over the 1.0 variant — the 1–2% band is logged as BEARRUN_REFUSED_OFF24LO for the review)
    bearrun_bypass_gates: str = "BTC_ADX_BLOCK_SHORT,BTC_RSI_ADX_CROSS,BTC_1H_5M_RSI_DIR_GATE,BTC_SLOPE_GATE,BTC_1H_RSI_MIN_GATE"  # the BTC macro gates the sleeve passes through while ON (comma list; edit to shrink); a bypass takes precedence over the (currently off) SLOPEGATE probe fork — the sleeve is the newer experiment
    # Sep-19 (bull-run 57c lesson mirrored same week, DECISION_LOG (92)): bypass breadth floor - no
    # bear-run bypass unless bear breadth >= this (0 = off). The bypass strips 5 BTC macro gates;
    # sub-floor bear breadth while BTC prints -4%/24h = BTC falling alone = squeeze, not a run.
    # 40 mirrors the bull floor (sub-40 bull breadth had zero winning history; bear side has ZERO
    # armed fills - this ships as pre-emptive structure, evidence bar registered, not evidence-won).
    # Warm-up (breadth uncomputed post-restart) fails CLOSED for the bypass (B4 REARM lesson).
    # LOCKED revert: refused-BREADTH cohort (BEARRUN_REFUSED log lines) re-simmed net-positive at
    # N>=8 across >=2 windows -> floor off. Read with the first armed bear window.
    bearrun_breadth_min: float = 40.0
    bearrun_pair_blacklist: str = "BTCUSDT,ETHUSDT"  # the leader and its twin never ride the sleeve (bull-run lesson: leader self-reference 0/4)
    bearrun_pair_spacing_hours: float = 2.0      # per-pair spacing between sleeve fills (DB-backed — restart-proof)
    bearrun_invest_mult: float = 0.2             # = live (DL 360 0.2; DL 545 keeps it: 0.2 × 1×). investment multiplier (absolute-assign: never re-multiplied by pattern cells)
    bearrun_lev_mult: float = 0.05               # DL 545 (2026-11-13, operator): 1× — disable candidate, sized like FRENZY_LONG (0.2 × 1×). leverage multiplier (× 20× base; engine floor 0.05, then round): 0.05 = 1× probe · 0.25 = 5× · 1.0 = ARMED 20×. 2026-10-08 (DECISION_LOG 252) OPERATOR DECLARED OVERRIDE 0.05 → 0.25 (5×) at ONE live window (XLM/UNI Oct-7, +0.40 / +0.68 %). Evidence AGAINST on record: yr4+yr5 tick replay 7 windows −0.24 %/window, 3/7 positive (reports/SURGE_BEARRUN_REVIEW_2026-10-04.md). 🔒 TIGHT ROLLBACK: Σ of window-mean pnl % over the first 3 complete 5× windows < 0 → back to 0.05 (windows chained like the (200) gate, fills ≤ 180 min apart; counted from the "(DECISION_LOG 252)" commit + 10 min) (scout "🐻 BEARRUN 5× rollback (252)"). The (200) arm gate (≥ 5 windows, ≥ 3 positive ∧ Σ > 0 → 1.0) still decides FULL size; the kill bar is unchanged. Code default was 1.0 (= 20× if the JSON key ever went missing) — inconsistent with the engine / UI / main.py fallbacks (0.05) and the live value; set to the live 0.25. History: Shipped 0.05 (1× probe) 2026-09-15 22:30 UTC; ARMED the same evening by operator decision (DISCIPLINE OVERRIDE on record: arm bar was 'first 3 windows ≥2 positive'; evidence = ONE window, 8 fills · 100% · +0.61%/fill on the first live evening). Worst case at 20×: stop −0.7..−1.2% × ~$12k notional = $84-144/fill, 4 slots ≈ $576 ≈ 19% of a $3.1k book in one squeeze. Kill bar applies from fill 1.
    bearrun_window_merge_minutes: float = 180.0  # Sep-15 post-deploy: ON stretches separated by ≤ this many minutes are ONE window (the study's merge unit; the first live evening flickered 7× in 3.7h on the efficiency leg). 0 = every ON stretch is its own row
    # ⚡ Sep-30 SURGE sleeves (DECISION_LOG 146–148) — BTC-spike followers. Operator (after 7 manual spike trades): "something like
    # BULLRUN, but short-term, triggered by the BTC spike"; both built at normal size (operator decision; SURGE_LONG FAILED the grid
    # bar → discipline override, tighter kill bar). Evidence: scripts/surge_sleeve_design.py / surge_short_design.py, 1m candle-path
    # walk validated on the operator's trades, 65 / 148 BTC events Jan–Sep, control = same cell 1 day earlier:
    #   SURGE_LONG  (HI_ATR_LEADER · entry at the trigger · Bull-Run exit 1×ATR): +0.32 %/event, CI −0.15…+0.89, top-3 events 113 %.
    #   SURGE_SHORT (HI_ATR · entry +20 min · Bear-Run exit = momentum-short stack): +0.176 %/event, CI +0.10…+0.26, WR 65 %, top-3 22 %.
    #   → exit replaced 2026-09-30 by surge_short_exit_for (same stop/trail/ladder, NO EMA13 / momentum-only exits): +0.222 %/event,
    #     CI +0.13…+0.31, WR 73 % (the momentum stack closed 39 % of entries on the first tick live: SOON / MOVR).
    # Trigger = the last CLOSED BTC 5m bar, recomputed from a fresh 300-bar fetch every scan (no warm-up state — bull-run lesson).
    # KILL BARS (automatic, surge_tripwire): first 10 closed fills of a side since it was enabled —
    #   LONG ≤ 3 winners ∨ mean ≤ −0.30 % · SHORT ≤ 4 winners ∨ mean ≤ −0.20 %  → that side's *_enabled is switched OFF and logged.
    # KEEP BAR (manual): ≥ 8 distinct trigger windows, per-window mean > 0, no window/pair ≥ 50 % of P&L → then raise lev. TO REMOVE:
    # grep "SURGE_" / "surge_".
    surge_long_enabled: bool = True              # SURGE_LONG master switch (entries only; the trigger keeps computing)
    surge_short_enabled: bool = True             # SURGE_SHORT master switch
    surge_btc_move_pct: float = 0.3              # (Oct-4 option B, was 1.0) trigger: |BTC 30-min return| ≥ this % on the last closed 5m bar (positive; sign by side)
    surge_btc_vol_mult: float = 5.0              # (Oct-4 option B, was 3.0) trigger: that bar's quote volume ≥ this × the median of the prior 288 bars (0 = off)
    # 🌊 Oct-4 (operator, DECISION_LOG 202): SURGE_LONG trigger also needs the MARKET's volume on the trigger bar ≥ this × normal (the bot's
    # global_volume_ratio: top-50 Σ bar volume ÷ Σ 48-bar mean, the FRENZY reading). Year grid (scripts/surge_trigger_grid_report.py, 1-s
    # walks, today's picks + exit): market volume < 1 lost in EVERY trigger variant (today's rule's variant cells −0.42…−0.50 %/trigger,
    # CI fully < 0); ≥ 1 ≈ +0.02…+0.07. Unreadable = no window (fail-closed). A refused trigger does NOT use the spacing (gate before the
    # cooldown — operator: the 17:40 0.74× refusal must not block the 19:00 2.67× trigger). 0 = off.
    surge_long_gvol_min: float = 1.0
    # 📐 Oct-13 (operator-approved ARMED filter, DECISION_LOG 287): refuse a SURGE_LONG entry when the pair's 5m EMA13 − EMA50 gap (%)
    # is BELOW this — the exact value stamped as entry_pair_ema20_ema50_gap_pct (column misnamed: it holds EMA13−EMA50; never rename).
    # None (blank in the UI) = OFF; 0.0 = armed at 0 (block when EMA13 < EMA50). Strict <: a gap equal to the threshold passes.
    # FAIL-OPEN: an unreadable gap (None / NaN / ±inf) never blocks — counted SURGE_LONG_EMA_GAP_FAILOPEN. Rule = services.surge
    # .surge_long_ema_gap_block (shared with scripts/build_master_pool.py and tests). Each block logs [SURGE_LONG_EMA_GAP] with pair,
    # gap, the would-be entry price and the trigger bar (the revert gate re-prices those candidates).
    # Evidence — two-year engine replay (yr6a 2025 + yr6 2026, re-priced to today's config; reports/YR6_WL_OTHERS.md,
    # scripts/study_yr6wl_others_*.py): SURGE_LONG fills with gap < 0 lose in all three regimes (2025 BULL −0.43 vs kept −0.07 ·
    # 2026-H1 BEAR −0.16 vs −0.01 · 2026-H2 BULL −0.50 vs +0.91 %/fill); discovered in H2 and confirmed in 2025 OOS (P 0.93), split at 0
    # (no fitted threshold), holds in the 2025 top-50 subset, per seed, leave-one-month-out 22/22, no pair > 6 % of the zone loss; passes
    # the locked expectancy bar pooled (WR 25.1 % vs breakeven 31.5 %, 95 % day-bootstrap upper −0.137, 85 windows); +36 %-pts/seed
    # over 2 years, +18…+25 after the 30–50 % haircut. Caveat: no live SURGE_LONG fills yet (no real-fill check).
    # 🔒 REVERT GATE (pre-committed): re-price the blocked candidates from the [SURGE_LONG_EMA_GAP] log (1m klines / ticks, the
    # SURGE_LONG exit); revert (field → off) if ≥ 10 blocked over ≥ 5 windows show WR ≥ 31.5 % AND avg > 0.
    surge_long_min_ema13_50_gap_pct: Optional[float] = None
    surge_long_require_24h_high: bool = True     # LONG trigger also needs the bar to CLOSE at/above the prior 24 h high (breakout)
    surge_short_require_24h_low: bool = False    # SHORT trigger also needs a close at/below the prior 24 h low (tested weaker: 0/72 cells)
    surge_trigger_spacing_hours: float = 4.0     # a new trigger of the same side needs this long since the last one (DB-backed)
    # ⏱ Oct-4 (operator option B, DECISION_LOG 202): the spacing runs from the last trigger that OPENED a position — a trigger that bought
    # nothing (no pair passed ATR / leader) never blocks the next one. Year grid (0.3 % · 5× · market vol ≥ 1): 131 triggers +0.01 %/trigger
    # (vs +0.05 with the plain spacing); today it is the only rule that caught the 19:00 GTC run (+7.4 %, the 18:10 no-pick trigger had spent the 4 h).
    surge_spacing_after_fill: bool = True
    surge_universe_size: int = 20                # candidates = top-N TRADEABLE pairs by 24 h volume (br_rank: blacklists never use a slot)
    surge_atr_min_pct: float = 1.5               # pair 5m ATR(14) % ≥ this (the HI_ATR selection — both sides)
    surge_long_require_leader: bool = True       # LONG: the pair's own 30-min return over the trigger bar > BTC's (outrunning BTC)
    surge_short_require_leader: bool = False     # SHORT: pair 30-min return < BTC's (the backtest winner did NOT need it)
    surge_long_entry_delay_min: float = 0.0      # minutes after the trigger bar CLOSES before a LONG may open
    surge_short_entry_delay_min: float = 20.0    # minutes after the trigger bar closes before a SHORT may open (short the bounce)
    surge_entry_window_min: float = 5.0          # entries allowed from delay to delay + this (then the trigger is spent)
    surge_max_slots: int = 10                     # 🧺 DL 542 (operator 11-13): no per-sleeve limit — 10 = the book count ceiling (was 4) · max fills PER TRIGGER and open PER SIDE (also count against max_open_positions).
    # 3 → 4 (operator, 2026-09-30) = the general book size: the study never capped (SHORT averages 4.6 picks/dump; cap 3 kept Σ +80 %
    # of +122 %), but equal_split sizing gives each fill ¼ of the book at max_open_positions=4, so a 5th full-size fill can't fund.
    # 4 = SURGE may take the WHOLE book on an empty-book trigger: momentum then gets NO_BALANCE (only leftover-margin redeploy fills)
    # until a SURGE fill closes, ≤ surge_max_hold_minutes — operator's call. DECISION_LOG 148.
    # per-side sleeve blacklists (operator 2026-09-30, mirror of bullrun_/bearrun_pair_blacklist): both start with BTC/ETH only (the
    # trigger + its twin). Bull-Run's repeat losers (ONG/ONE/ZEC) are NOT carried over — observed on SURGE fills first (operator).
    surge_long_pair_blacklist: str = "BTCUSDT,ETHUSDT"
    surge_short_pair_blacklist: str = "BTCUSDT,ETHUSDT"
    # sizing PER SIDE (operator 2026-09-30; absolute-assign, never re-multiplied by cells): 1× = normal trades. Raise a side only after
    # ITS keep bar — the two sides have different evidence (LONG failed the grid bar, SHORT passed).
    surge_long_invest_mult: float = 0.2           # DL 545 (2026-11-13, operator): 0.2 × 1× — disable candidate, sized like FRENZY_LONG (was 1.0 × 8×: one trigger could lock the whole book's margin at 1×)
    # ⚡📏 2026-10-27 (DECISION_LOG 396, operator): trading_config 0.4 → 8× (was 20× = one fill ≈ 5× the account, −$570 at a −1.2 % stop);
    # the default stays 1.0 (a missing key keeps the code's historic 1×). Back up only via the SURGE_BRACKET Pattern W bar.
    surge_long_lev_mult: float = 0.05             # DL 545: 20 × 0.05 = 1× (was 0.4 = 8×, DL 396)
    surge_short_invest_mult: float = 1.0
    surge_short_lev_mult: float = 1.0
    surge_long_trail_atr_mult: float = 1.0       # SURGE_LONG exit = the Bull-Run exit (bullrun_base_sl_pct / be_arm; be_lock + ladder only if surge_long_exit_no_lock is off)
                                                 # with THIS trail (1× ATR = the REARM trail the grid tested)
    # 🎯 Oct-5 (operator, DECISION_LOG 203): SURGE_LONG exit WITHOUT the +0.2 % break-even lock and the profit ladder — once the trade
    # reaches bullrun_be_arm_pct (+1 %) the line is peak − surge_long_trail_atr_mult × entry ATR, floored only at the initial stop. Year
    # grid (1-s ticks, scripts/surge_bearrun_review.py BR_NO_BE_LOCK): option B +0.008 → +0.395 %/trigger (CI −0.06…+0.99, H1 +0.34 /
    # H2 +0.43), 0.5 % rule +0.11 → +0.69, old 1 % rule −0.03 → +0.29 — fill WR ~48 % → ~34 % (fewer, bigger winners). False = the lock.
    surge_long_exit_no_lock: bool = True
    surge_max_entry_dislocation_pct: float = 0.3  # skip the fill when price moved > this % AGAINST the trade from the decision (one-sided since DL 660; was the bull-run 57f two-sided guard)
    surge_max_hold_minutes: int = 240             # close after this many minutes (the study's 4 h walk; 0 = the global max hold)
    # ENGINE-WRITTEN (never sent by the UI save): the kill bar's one-time verdict per side ("PASS …" / "KILLED …"). Non-empty = judged;
    # an operator re-enable after a kill stays. Clear it by hand only to re-run the bar on a new cohort.
    surge_long_kill_verdict: str = ""
    surge_short_kill_verdict: str = ""
    # 🛑 Oct-5 (operator: "I don't want an automatic kill bar, never", DECISION_LOG 202): the SURGE and RECOVERY HOLD kill bars still JUDGE
    # once and write their verdict (FAILED … / PASS …) for review, but switch NOTHING off unless this is True. The decision stays the operator's.
    auto_kill_enabled: bool = False
    # 🔥 Oct-2 FRENZY sleeve (DECISION_LOG 176; operator-directed ARMED override, below every promotion gate). A pair is FLAGGED after
    # a volume spike and followed ≤ frenzy_max_hours; FRENZY_LONG opens when the "staircase" state turns on (≥ 2 h after the spike ∧ an
    # hour of 5m closes ≥ the spike-anchored VWAP ∧ last-hour volume ≥ 100× normal) and the 5m ATR is ≤ frenzy_max_atr_pct. Shorts are
    # OBSERVE-ONLY (every EMA50 / EMA200 break of a flagged pair is logged, no trade — five year tests found no short rule).
    # Evidence, strict ruler (1m bars, gap-aware fills, 0.10 % slippage, costs, funding; scripts/frenzy_long_followup.py):
    #   (original cut — the limit is 2.5 since DECISION_LOG 179, see frenzy_max_atr_pct below)
    #   ATR ≤ 2 % · stop 3 · trail 5/1.5: ≥ $100M pairs 357 trades · 44 % won · +0.25 %/trade (+0.39 / +0.10) · by day [−0.14, +0.65];
    #   $20–100M pairs (never seen by the cut) 235 · 39 % · +0.10 (+0.27 / −0.09) · [−0.42, +0.61]. Without the ATR gate: +0.05 / −0.08.
    #   NOT established (ranges span zero). Size 2× is the operator's call: one stop ≈ 32 % of the account at 4 slots × 20×.
    # NO automatic off (operator: paper mode). Review at 40 closed fills. Rules: services/frenzy.py. grep "FRENZY" / "frenzy_".
    frenzy_long_enabled: bool = False            # FRENZY_LONG master switch (default OFF in code; the JSON arms it)
    frenzy_short_observe: bool = True            # log EMA50 / EMA200 breaks of flagged pairs (never trades)
    frenzy_spike_ret_pct: float = 5.0            # spike: 30-min return ≥ this % on a closed 5m bar
    frenzy_spike_vol_mult: float = 20.0          # spike: last-hour volume ≥ this × the pair's normal hour
    frenzy_spike_min_hour_usd: float = 2000000.0  # spike: last-hour volume ≥ this many USD
    frenzy_state_vol_mult: float = 100.0         # long setup: last-hour volume ≥ this × normal (the tested level)
    frenzy_min_hours: float = 2.0                # long setup: earliest, hours after the spike
    frenzy_max_hours: float = 96.0               # the flag ends this long after the spike (or 24 h without the setup)
    frenzy_min_volume_usd: float = 20000000.0    # 24 h volume floor for the shortlist and the entry
    frenzy_shortlist_change_pct: float = 15.0    # shortlist: |24 h change| OR 24 h low→high range ≥ this % (Oct-3: range added — MOVR missed), plus pairs already flagged
    # Oct-2 (DECISION_LOG 179, operator: "2 % seems too low a cap for frenzy pairs"): 2.0 → 2.5. Both sets, strict ruler
    # (scripts/frenzy_atr_cap_test.py): ≤ 2 % 591 trades +0.20 %/trade (+0.35 / +0.02) · ≤ 2.5 % 1,103 · +0.16 (+0.21 / +0.12) ·
    # ≤ 3 % 1,517 · +0.06 · no limit −0.01. The 2–2.5 % band is positive on both sets (+0.06 / +0.19); 2.5–3 % loses on both.
    # Chosen on the same data → optimistic. 0 = no ATR gate.
    # Oct-8 (operator DECLARED OVERRIDE, DECISION_LOG 250): trading_config.json runs 3.0 (this code default stays 2.5) AGAINST the recommendation of
    # reports/FRENZY_ATR_CAP_STUDY_2026-10-08.md (keep 2.5): with bearish days blocked (frenzy_bearish_day_block) the study's year book at 3.0 was
    # $10,000 / max DD −38 % vs $11,055 / −28 % at 2.5. Consumers: FRENZY_LONG's ATR gate (frenzy_long_status) and so WIDE's cohort (WIDE takes
    # FRENZY's ATR / green refusals; its hold-green leg admits green setups with ATR ≤ this, FRENZY_WIDE_ATR_HIGH above it); the monitor / config
    # report lines; the scout's WIDE_BY_CODE classification (era-aware since Oct-8). NOT the frozen scout constants (LITE_ATR_CAP 2.5, GC V2's
    # "ATR ≤ 2.5 implied") — those stay at their registration value by design. FRENZY_LITE has no ATR filter.
    frenzy_max_atr_pct: float = 2.5             # entry only when 5m ATR(14) ≤ this % (the 3 % stop ≥ 1.2 ATR)
    # Oct-2 (DECISION_LOG 180, operator "arm it"): the long opens only when its signal bar closed at or below its open. Deep dive of
    # 46 entry features on 1,103 trades (scripts/frenzy_long_separators.py) — the ONE separator that repeats: after a red / flat bar
    # 517 trades · 45 % won · +0.47 %/trade (+0.46 / +0.49) · by day [+0.15, +0.82]; after a green bar 586 · 38 % · −0.11. Holds out of
    # sample both ways (halves, volume groups); threshold 0 not fitted; best of 46 features → 92nd percentile of the search's luck bar.
    # As a FILTER it is below the expectancy bar (the blocked cohort's range spans zero) → an armed override; the bar's return is
    # stamped on every fill (entry_frenzy_bar_ret_pct). False = enter after any bar.
    frenzy_long_skip_green_bar: bool = True
    frenzy_stop_pct: float = 3.0                 # stop, % of the position (positive number)
    # 🛑 2026-10-19 (DECISION_LOG 317, operator DECLARED OVERRIDE "build LONG -4 live"): FRENZY_LONG's OWN stop (positive %), used ONLY for
    # FRENZY_LONG fills (services.frenzy.frenzy_stop_for); 0 / blank = the shared frenzy_stop_pct. FRENZY_WIDE / FRENZY_LITE /
    # FRENZY_LITE_RETRY and the MANUAL "FRENZY" exit stay on frenzy_stop_pct (LITE's real −3 touches recovered 0/8). The LONG exchange
    # backstop follows it (order_backstop_pct: own stop + MANUAL_BACKSTOP_MARGIN_PCT 0.5 → 4.5 %, liquidation-capped). Evidence:
    # scripts/scout_long_stop4.py / reports/FRENZY_REALFILLS_EXIT_RUNNER_2026-10-19.md (LONG −3 touches recover often — the LONG_STOP4 watch).
    # 🔒 REVERT to 0 (−3) if, among the first 10 FRENZY_LONG fills that touch −3, fewer than 3 recover to the TP before −4; or if after 20
    # such touches on ≥ 8 UTC days the live −4 result is net negative vs the −3 walk on the same fills. Code default 0; trading_config.json 4.0.
    frenzy_long_stop_pct: float = 0.0
    frenzy_trail_arm_pct: float = 5.0            # the trailing exit arms at this peak %
    frenzy_trail_giveback_pct: float = 1.5       # … and closes this % of price below the best point
    # 🎯 Oct-4 (operator, DECISION_LOG 196): FRENZY_LONG / FRENZY_WIDE fixed take-profit at this net % (0 = off → the trail above). Real-tick year,
    # 850 quiet-market fills (old accounting: price levels − 0.11): fixed +4/−3 +0.211 %/trade · 48 % won vs the +5/1.5 trail +0.169 · 42 % (Δ +0.04, 5 of 9 months, CI spans 0).
    # Also on the MANUAL "FRENZY" exit (operator; closes MANUAL_TP). Oct-4 (DECISION_LOG 199, operator) JSON 4 → 3: bot-exact tick re-run (net
    # levels, 0.09 % fees) +3/−3 +0.192 · 53 % won vs +4/−3 +0.187 · 46 % (tie, Δ +0.005, 6/9 months) — same expectancy, higher win rate.
    # (the +4/−3 revert gate (199) is RETIRED.) Oct-5: DORMANT while frenzy_lock_arm_pct > 0 (DECISION_LOG 205) — kept as the revert target.
    frenzy_tp_pct: float = 0.0
    # 🎯 2026-10-12 (DECISION_LOG 284, operator "keep LITE TP in 3%"): FRENZY_LITE's OWN fixed take profit; > 0 overrides frenzy_tp_pct for
    # FRENZY_LITE only (services.frenzy.frenzy_tp_for), ≤ 0 = follow frenzy_tp_pct. JSON 3.0 while LONG / WIDE run +1.5 (283). Evidence:
    # LITE never "bounces then collapses" — B19 7 winners all reached +3, 6 losers peaked ≤ +0.68 → +1.5 rescues none and halves every
    # winner: B19 LITE +$123 (+3) → −$550 (+1.5) at today's size · master LITE +$425 → −$259 · year 546 fills +0.267 → +0.030 %/fill.
    frenzy_lite_tp_pct: float = 0.0
    # 🎯 2026-10-15 "LITE C" (operator, DECISION_LOG 301 — ARMED, DISCIPLINE-OVERRIDE ship below the locked gates; tight revert gate in
    # CLAUDE_CURRENT_STATE.md): every NEW FRENZY_LITE fill decides its take profit ONCE at entry (services.frenzy.frenzy_lite_c_tp) from the
    # SAME values stamped on the order — ZONE = entry_frenzy_vol_mult ≥ frenzy_lite_c_vol_mult ∧ entry_btc_1h_slope > frenzy_lite_c_btc_slope_min
    # → the normal LITE TP (frenzy_lite_tp_pct); otherwise (either value missing / NaN — fail to the LOWER TP) → frenzy_lite_c_tp_pct. Stored on
    # Order.frenzy_lite_tp_used (+ lite_c_zone); the exits, the resting TP limit and the sweeps read it; NULL (pre-301 order / switch off at
    # entry) = the config TP. Stop −3 / 12 h / size / slots unchanged; other sleeves untouched. Off → exactly the pre-301 behaviour.
    # Evidence (scripts/scout_lite_c.py study, 2026-10-15): backtest 2025 Δ +0.116 %/LITE fill (day-bootstrap P 0.99), 2026 +0.019
    # (P 0.63); master 20 fills +3.00 pts (BTW saved +5, HEMI / MET capped −1 each); live 4 fills +4.63 (EPIC saved +5.43, DEEP capped −0.80).
    frenzy_lite_c_enabled: bool = False
    frenzy_lite_c_vol_mult: float = 20.0          # zone: entry volume multiple ≥ this (×)
    frenzy_lite_c_btc_slope_min: float = 0.0      # zone: entry BTC 1h EMA20 slope (%) STRICTLY above this (0 exactly = outside)
    frenzy_lite_c_tp_pct: float = 2.0             # outside the zone: this take profit, net % (≤ 0 / blank → the normal LITE TP, never "no TP")
    # 🎯 Oct-5 (operator, DECISION_LOG 205): LOCK-THEN-TRAIL exit for FRENZY_LONG / FRENZY_WIDE and the manual "Frenzy" mode. Once the
    # trade's net P&L peak reaches +lock_arm, the stop jumps to +lock_floor and then trails lock_trail POINTS below the peak (never below the
    # floor); before that the −frenzy_stop_pct stop. While lock_arm > 0 the fixed TP above is NOT used (set lock_arm 0 to go back to it).
    # Real-tick year, bot accounting (scripts/frenzy_trail_v2.py, 850 quiet-market fills): +3 → +2 / trail 2 = +0.234 %/trade vs fixed
    # +3/−3 +0.192 (Δ +0.042, day-CI −0.05…+0.15, 5 of 9 months); trail 1 −0.035 · 1.5 +0.007 · 2.5 +0.016 · 3 −0.010; lock +2.5 −0.007;
    # ATR trails no better. Without its 5 best trades Δ −0.011 → the gain is ~5 giant runners a year (RLC +17.9 % Oct-5): declared
    # operator override. 🔒 REVERT: first 20 FRENZY + WIDE fills re-priced on ticks with fixed +3/−3 — +3/−3 averages better → lock_arm 0.
    # Oct-8 (operator, DECISION_LOG 250): trading_config.json lock_arm 3 → 0 — FRENZY_LONG / FRENZY_WIDE / FRENZY_LITE and the manual "FRENZY"
    # exit are back on the FIXED +frenzy_tp_pct (3.0) take profit / −frenzy_stop_pct stop. The 205 revert gate above is moot (scout trackers keep running).
    # 🎯 2026-10-12 (DECISION_LOG 283, operator DECLARED OVERRIDE "Ship all as asked", against the year evidence): trading_config.json
    #   frenzy_tp_pct 3.0 → 1.5 — FRENZY_LONG / FRENZY_WIDE (LITE too until DECISION_LOG 284 gave it frenzy_lite_tp_pct 3) AND the manual "FRENZY" exit mode; stop
    #   −3 and the 12 h cap unchanged; WILLY keeps its own exit. Per-fill avg % (+3/−3 → +1.5/−3; yr5 cohort, today's walker): LONG B19
    #   −1.368 → +0.276 · master −1.671 → −1.503 · year −0.039 → −0.130 (H1 −0.265 / H2 +0.047, P(Δ>0) 0.19); WIDE B19 −1.003 → −0.001 ·
    #   master −0.006 → −0.002 · year −0.047 → −0.149 (H1 +0.097 / H2 −0.487, P 0.24); LITE B19 +0.270 → −0.549 · master +1.506 → +0.383 ·
    #   year +0.267 → +0.030 (H1 +0.078 / H2 −0.013, P 0.01). 🔒 REVERT to 3.0 (Scout FRENZY_TP_REVERT, scripts/scout_frenzy_tp_revert.py,
    #   frozen 2026-10-12): pooled LONG+WIDE (LITE out since 284) and per sleeve, at N ≥ 20 counted fills on ≥ 8 UTC days, decided ONCE — the old +3/−3/12 h
    #   re-walked on the same fills beats +1.5 (mean paired Δ > 0 at day-bootstrap P ≥ 0.90, no fill > 50 % of ΣΔ, walker parity ≥ 90 %)
    #   OR the new exit's average < 0 while the old averages higher on the same fills. Never frozen on a failed parity / integrity check; provisional fills hold the freeze.
    frenzy_lock_arm_pct: float = 0.0
    frenzy_lock_floor_pct: float = 2.0
    frenzy_lock_trail_pct: float = 2.0
    frenzy_max_hold_minutes: int = 720           # 12 h cap (0 = the global max hold)
    frenzy_max_slots: int = 10                    # 🧺 DL 542 (operator 11-13): no per-sleeve limit — 10 = the book count ceiling (was 2) · max FRENZY_LONG open at once (they also count against max open positions)
    # Oct-2 (DECISION_LOG 177, operator): a ceiling on entries per pair per UTC day. Attempts read (pre-ATR-gate cut, after the fact):
    # 1st attempt −0.11 %, 2nd +0.14, 3rd +0.92; a cap of 1 was the worst cell, 3 keeps ~97 % of the tested entries. 0 = no cap.
    frenzy_max_entries_per_pair_day: int = 3
    frenzy_long_invest_mult: float = 1.0         # absolute-assign, never re-multiplied by cells (Oct-3 operator: JSON 1.0 · lev 0.32 → 20×→6×, one 3 % stop ≈ 5 % of the account; was 2.0/1.0 ≈ 31 %, 90-day MC median −100 %) · live JSON 0.2 since DL 289 (BLOCKER size, see below)
    frenzy_long_lev_mult: float = 0.1            # DL 280: 2× code default = the SAFE fallback (a missing key never sizes above 2×); live JSON 0.05 = 1× since DL 289 (0.1 = 2× under DL 280 / 286, 10× under DL 283 for one day); 0 = the 0.05 floor
    # 🧱 2026-10-14 (DECISION_LOG 289, operator-approved): FRENZY_LONG / FRENZY_WIDE → BLOCKER SIZE. trading_config.json frenzy_long_lev_mult
    #   0.1 → 0.05 (2× → 1×) and frenzy_long_invest_mult 1.0 → 0.2; frenzy_wide_invest_mult 1.0 → 0.2 (WIDE lev already 0.05 = 1×); strong bump
    #   stays 0. Position at a ~$700 slot: LONG ~$1,520 → ~$140, WIDE ~$704 → ~$140. Evidence: two-year LONG/WIDE-off replay
    #   (reports/YR6_LWOFF_AB.md): their OWN trades −$1,783 (LONG −$1,290 at 2×, WIDE −$493 at 1×) vs ≈ $1,950 of LITE losses avoided by
    #   blocking (18 LITE fills at today's +1.5 TP; LONG holds 19 of the 21 blocks) — the block works at ANY size (one position per pair), so
    #   shrink their own P&L ~10× (LONG) / ~5× (WIDE) and keep the block. WIDE-off-only replay pending (WIDE may be switched off later).
    #   ⚠ MIN SIZE: the 0.2 margin is clamped UP to min_investment_size ($100), never refused, when 0.2 × the equal-split slot < $100 — i.e. sizing
    #   equity below ≈ $2,050 (4 slots, 2.5 % fee reserve) the blocker fills at $100 (1×) instead of 0.2 × slot; a fill is refused only when
    #   tradeable < $100 (every sleeve alike) → the LITE block never silently disappears on balance alone.
    #   🔒 REVERT (pre-committed): LONG 0.1 (2×) / WIDE 0.05 (1×) with invest 1.0 again if a FRENZY_LONG / WIDE setup is refused or skipped
    #   for SIZE (the blocker failed to open). Size cannot change which coins are blocked, so the LITE average (vs +0.33 %/fill on 18 fills)
    #   is only a REVIEW FLAG (one-sided day-bootstrap 90 %), never an automatic revert.
    # 💪 Oct-4 (operator ARMED override, DECISION_LOG 197): a FRENZY_LONG whose signal bar shows ADX rising (3-bar Δ > 0) ∧ +DI above −DI
    # (entry_frenzy_adx_delta > 0 ∧ entry_frenzy_di_spread > 0, both read on the closed bar) uses THIS leverage multiplier instead (JSON 0.5 →
    # 20×→10×, ≈ 1.67× the normal 6×). FRENZY_WIDE never. Unreadable readings = normal size. 0 = off. Year (ticks, fixed +4/−3, quiet market):
    # FRENZY kept +0.572 vs rest +0.240 (6/9 months, every exit, Δ CI spans 0); sim 1× +38 % → 2× +60 % median 90 d. 🔒 REVERT: first 10
    # sized-up fills average below the other FRENZY_LONG fills of the same period, or below 0 → 0.
    frenzy_long_lev_mult_strong: float = 0.0
    # ⚖️ 2026-10-12 (DECISION_LOG 280, operator): trading_config.json frenzy_long_lev_mult 0.32 → 0.1 (~2×) and the strong bump 0.5 → 0 (off);
    #   frenzy_wide_lev_mult 0.2 → 0.05 (~1×). OBSERVATION size: year edge ≈ 0 (LONG −0.04 / WIDE −0.05 %/fill, 320 / 204 fills) — at 6× / 4×
    #   they cost the compounding book (year, WILLY new exit 10×: LONG/WIDE 6×/4× $24,880 vs 2×/1× $42,716) yet keep a side effect worth keeping:
    #   an open LONG blocks a LITE entry on the same coin (one position per pair) and those LITE entries lost 8 of 10 on the year. Strong-gate
    #   (197 / 262, 7 / 20 on the revert side) superseded. 🔒 Re-size up only via Pattern W at ≥ 30 fresh fills (WR ≥ 70 % ∧ avg ≥ +0.10 %).
    #   ↩ 2026-10-13 (DECISION_LOG 286, operator rollback): LONG 0.5 → 0.1 (2×) and WIDE 0.5 → 0.05 (1×) — yr6 2026 re-priced to today
    #   FRENZY book $508 at LONG / WIDE 10× vs ≈ $20.8k at 2× / 1× (seed 1, reports/ENGINE_REPLAY_YR6_TODAY.txt variants); LITE 10× / WILLY 10× and the +1.5 LONG / WIDE TP unchanged.
    # ⚖️ 2026-10-12 (DECISION_LOG 283, operator DECLARED OVERRIDE "Ship all as asked" — the DL 280 Pattern-W re-size bar is overridden):
    #   trading_config.json frenzy_long_lev_mult 0.1 → 0.5 (2× → 10×), frenzy_wide_lev_mult 0.05 → 0.5 (1× → 10×), frenzy_lite_lev_mult
    #   0.4 → 0.5 (8× → 10×); strong bump stays 0 (off); invest 1.0. Engine leverage = max(1, round(20 × 0.5)) = 10×; resting exchange
    #   backstop (order_backstop_pct) = 3 % stop + 0.5 margin = 3.5 % (liquidation ≈ 9.5 % at 10×, cap 80 % of it not binding). 10×
    #   multiplies the $ of LONG / WIDE's negative year edge (−0.130 / −0.149 %/fill at +1.5/−3) by 5× / 10× vs 2× / 1×. LONG / WIDE stay ON
    #   (an open LONG still blocks bad LITE entries on the same coin). 🔒 REVERT (per sleeve) LONG / WIDE → 0.1 / 0.05 (2× / 1×), LITE → 0.4
    #   (8×): the first 20 fills of that sleeve at 10× average < 0, OR any UTC day whose FRENZY (LONG + WIDE + LITE) fills lose > 25 % of the book.
    frenzy_max_entry_dislocation_pct: float = 0.95  # skip the fill when the live price is > this % WORSE than the decision price (LONG above / SHORT below; a better price never refuses — DL 660)
    #   1.0 → 0.95 (DL 667, operator DECLARED choice, below the bar; whole FRENZY family): real HT on today's filters 25 → 24 (TAG 11-29 only), backtest 252 → 251 (1 loser); 0.95–1.0 vs 1.0–1.5 "same bag" but the dose is flat (luck p 0.78). 🔒 first 5 priced refusals in (0.95, 1.0] avg > 0 → back to 1.0 (scout_blocked_filters § 🚦)
    frenzy_pair_blacklist: str = "BTCUSDT,ETHUSDT"
    # 🔥🌐 Oct-3 FRENZY-WIDE (operator; DECISION_LOG 193): the FRENZY first candle FRENZY itself refuses ONLY for its ATR cap or a green
    # signal candle (everything else identical: flag, hour above the average, volume ≥ frenzy_state_vol_mult, ≥ min hours, 24 h volume,
    # lateness, dislocation, per-pair day cap, the FRENZY exit). Year backtest (1-min-late entry, real costs): 1,455 entries ≈ 5.7/day,
    # +0.054 %/trade (+0.052 / +0.056 by half), 6 of 9 months up, day-bootstrap 95 % [−0.14, +0.24] → UNPROVEN, small size, review at 40.
    # Volume 75× / rising variants all worse (−0.02 to −0.08). Own tag FRENZY_WIDE, own size, own slots.
    # ⛔ 2026-10-14 (DECISION_LOG 291, operator-approved): trading_config.json frenzy_wide_enabled true → false (WIDE OFF; FRENZY_LONG stays ON
    #   at blocker size, DL 289). Two-year WIDE-off-only A/B (reports/YR6_WIDEOFF_AB.md, seed 1): C − A cleaned +$1,661 (95 % day-bootstrap
    #   [+$69, +$3,386], P(C worse) 0.02), +$1,254 with today's SURGE gap gate (P 0.04); positive in every regime. WIDE own 443 trades 63 % WR
    #   −0.157 %/fill (breakeven 67 %); its pair-blocking hit WINNERS (2 LITE +$210, 5 SURGE +$911 / +$504 after the gap gate) — the bad-LITE
    #   protection is LONG's (19 blocks −$2,371, unchanged with WIDE off). ≈ +$400–550 after haircut at blocker size. While OFF the engine counts /
    #   logs each setup WIDE would have taken (services.frenzy.frenzy_wide_shadow → counter + log tag FRENZY_WIDE_OFF, no trade).
    #   🔒 REVERT (pre-committed): re-enable WIDE if, at N ≥ 15 LITE / SURGE fills on coins where WIDE would have fired (FRENZY_WIDE_OFF log)
    #   over ≥ 8 windows, their average ≤ −1.0 %/fill.
    frenzy_wide_enabled: bool = False
    frenzy_wide_invest_mult: float = 1.0         # absolute-assign like FRENZY_LONG · live JSON 0.2 since DL 289 (blocker size, gate at frenzy_long_lev_mult)
    frenzy_wide_lev_mult: float = 0.05           # DL 280: 1× code default = the SAFE fallback; live JSON 0.05 = 1× again since DL 286 (10× under DL 283 for one day)
    frenzy_wide_max_slots: int = 10               # 🧺 DL 542 (operator 11-13): no per-sleeve limit — 10 = the book count ceiling (was 2) · max FRENZY_WIDE open at once (they also count against max open positions)
    # 🌀 Oct-5 (DECISION_LOG 215 — shipped OBSERVE-ONLY, JSON 0: the deep review found the study's fresh bar lagged the engine's, and on the
    # bars the engine trades the cohort did not separate; frozen candidate 67.8 pending re-validation). FRENZY_WIDE skips a CHOPPY / FADING pump — at most this % of the episode's 5m
    # closes since the spike held at / above the spike-anchored VWAP (services.frenzy.frenzy_wide_choppy; counter FRENZY_WIDE_CHOPPY).
    # Year, 617 WIDE first entries: blocked 124 · 40 % WR · −0.87 %/trade (9/9 months negative); kept 493 · +0.35 vs all +0.11; out-of-sample
    # −0.40 % with the day CI through 0 → declared override. 🔒 REVERT: the first 15 blocked WIDE signals re-priced with the live FRENZY exit
    # (scout gate WIDE_CHOPPY) average ≥ 0 → set 0. Frozen at 67.8 — never re-fit. 0 = off.
    frenzy_wide_above_share_min: float = 0.0
    # 🟢 Oct-6 (DECISION_LOG 231 — operator DISCIPLINE-OVERRIDE probe, lev unchanged 0.2): when > 0, FRENZY_WIDE opens ONLY "hold-green"
    # setups — FRENZY refused them solely for a green signal candle (ATR ≤ frenzy_max_atr_pct) AND price had already closed above the spike
    # VWAP for MORE than this many 5m closes in a row (services.frenzy.frenzy_wide_hold_green_block; counters FRENZY_WIDE_ATR_HIGH /
    # FRENZY_WIDE_RECLAIM). Year (tradeable engine cohort, live lock): kept 124 · +0.43 %/fill, day CI −0.15…+1.01, top 5 days 96 % of the net
    # (post-hoc, selection-adjusted p 0.87 — NOT proven); dropped ATR_HIGH −0.53 % (CI < 0) and green reclaim −0.66 %. Book @0.2 $13.5k vs WIDE
    # as-is $1.2k / WIDE off $9.7k. 🔒 REVERT (WIDE off): mean ≤ −1.0 % at 20 fills, ≤ 0 at 40, or ≤ 0 without its top 5 at 60. 0 = off.
    frenzy_wide_hold_green_streak: float = 0.0
    # 🪶 Oct-7 FRENZY_LITE (operator ARMED as a DECLARED EXCEPTION below the locked gates, DECISION_LOG 243): FRENZY without the ≥
    # frenzy_state_vol_mult setup volume, limited to the first frenzy_lite_max_hours of the episode — a verified flagged episode NOT in the
    # FRENZY state whose price closed at / above the spike VWAP for ≥ frenzy_lite_min_above_closes 5m closes in a row while the last-hour volume
    # is < frenzy_state_vol_mult, frenzy_min_hours ≤ hours ≤ frenzy_lite_max_hours (services.frenzy.frenzy_lite_status). ONE JUDGEMENT per
    # above-VWAP stretch: its first signal bar decides — refused by any later filter / the open path = stretch done, no retry (engine parity:
    # retrying until a fill = 1,992 fills at −0.005 %/trade, reports/FRENZY_LITE_ABOVE_CLOSES_6_VS_12_2026-10-07.md). Same universe / 24 h volume / red-candle / market-volume / dislocation /
    # pair-day cap as FRENZY, FRENZY's exit; NO ATR filter (ATR stamped only — scout LITE_ATR splits ≤ / > frenzy_max_atr_pct). Own tag
    # FRENZY_LITE, own size, own slots (they also count against max open positions). Evidence: reports/HOLD_LOWVOL_EARLY_FRENZY_FILTERS_2026-10-06.md
    # "STACK minus F1": 724 fills, +0.163 %/trade at live timing (12 s late, real costs), day CI [−0.107, +0.421], halves +0.156 / +0.168 →
    # UNPROVEN; REACHABLE by the engine (243 review): the FRENZY shortlist (|24 h change| or range ≥ frenzy_shortlist_change_pct, ≤ 25 pairs)
    # cannot reach 21 of the 724 fills (avg +1.49 %, ~26 % of the P&L) and the engine's pair-level stretch id refuses 8 re-anchor fills
    # (avg −1.23 %) → reachable ≈ 696 fills at +0.134 %/trade BEFORE the 30–50 % in-sample haircut (≈ +0.07…+0.09); exit = FRENZY lock (HOLD_LOWVOL_EARLY_EXITS_ROUND2_2026-10-06.md); ticks
    # HOLD_LOWVOL_EARLY_TICK_CHECK_2026-10-06.md. NO automatic off: review at ≥ 40 fills on ≥ 15 days; avg < 0 at ≥ 20 fills → flagged for
    # operator review (scout FRENZY_LITE watch line).
    frenzy_lite_enabled: bool = False
    frenzy_lite_invest_mult: float = 1.0         # absolute-assign like FRENZY_WIDE
    frenzy_lite_lev_mult: float = 0.2            # 20× → 4× (= FRENZY_WIDE): one 3 % stop ≈ 3 % of the account; never the strong-size bump
    #   🪶 Oct-7 (DECISION_LOG 247, operator override at 3 fills): trading_config.json runs 0.32 (= FRENZY_LONG normal, ~6×); the default stays
    #   0.2. Scout splits LITE by size era; review FLAG (never an auto-revert) if the first 10 fills at 0.32 average < 0.
    #   ⚖️ 2026-10-12 (DECISION_LOG 277, operator DECLARED OVERRIDE — Pattern W (WR ≥ 70 %) cannot pass for a +3/−3 sleeve at 54 % WR):
    #   trading_config.json 0.32 → 0.4 (~8×), invest stays 1.0. Evidence (B19 review): LITE positive in all three blocks (B19 11 · +0.27 %,
    #   master B18 4 · +1.51 %, year 546 · +0.27 % both halves); LITE-alone year book 6× $9,236 (DD −48 %) → 8× $10,757 (−59 %) → 10× $11,142
    #   (−68 %) — 8× ≈ the growth optimum; B19 +$100 → +$134. 🔒 REVERT to 0.32: the first 20 LITE fills at 0.4 average < 0, OR any UTC day
    #   whose LITE fills lose more than 25 % of the book (re-derived before deploy: at 8× the year's LITE
    #   days < −15 % happen 7× in 216 days, < −25 % once).
    #   ⚖️ 2026-10-12 (DECISION_LOG 283, operator DECLARED OVERRIDE): trading_config.json 0.4 → 0.5 (8× → 10×) together with frenzy_tp_pct
    #   3 → 1.5 (LITE year +0.267 → +0.030 %/fill at the new exit). The 277 gate is superseded by the 283 gates (frenzy_long_lev_mult
    #   comment): revert LITE to 0.4 if its first 20 fills at 10× average < 0 or a UTC day's FRENZY fills lose > 25 % of the book; the TP via
    #   Scout FRENZY_TP_REVERT.
    frenzy_lite_max_slots: int = 10               # 🧺 DL 542 (operator 11-13): no per-sleeve limit — 10 = the book count ceiling (was 2) · max FRENZY_LITE open at once (they also count against max open positions)
    frenzy_lite_max_hours: float = 16.75         # episode age window end (h after the spike) — the study's "first ~17 h" (≤ frenzy_min_hours → 16.75 used)
    frenzy_lite_min_above_closes: int = 12       # (≤ 0 → 12 used) consecutive 5m closes at / above the spike VWAP (the study's 12 = FRENZY's hour; 6 vs 12 under study)
    # 🔁 2026-10-19 FRENZY_LITE_RETRY (operator DECLARED OVERRIDE below the locked gates, DECISION_LOG 316): a LITE stretch refused ONLY for a
    # GREEN signal candle (FRENZY_LITE_GREEN_BAR) records ONE pending retry; the first red / flat closed 5m bar within
    # frenzy_lite_retry_wait_minutes of the green bar's close on which the SAME stretch is still LITE-READY (services.frenzy.frenzy_lite_retry_step)
    # opens FRENZY_LITE_RETRY through every LITE open filter (WILLY hold, pair held, LITE-family pair-day cap, market volume, lateness, 1 %
    # dislocation, bearish day, global caps) — any refusal there ends it. LITE's exit (LITE C TP decided at entry, −frenzy_stop_pct, 12 h,
    # backstop, resting TP). NO sleeve slot limit (operator); never consumes LITE's frenzy_lite_max_slots. Evidence BOTH ways
    # (reports/LITE_GREEN_RETRY_DEEP_2026-10-19.md): real era S15r 43 added fills +0.34 %/fill +$380 (P 0.78, LODO 16/18 days, in-sample
    # best of 10 cells → 30–50 % haircut) vs the two-year backtest S15r 1,711 added fills −0.089 %/fill (P 0.09) — REFUTED there; the
    # operator distrusts the backtest. 🔒 Gates (frozen, operator decides): EARLY KILL Σ pnl% of FRENZY_LITE_RETRY fills ≤ −6 pts → off ·
    # FIRST READ at 10 fills avg < 0 → off · MAIN READ at 20 fills on ≥ 10 UTC days: avg > 0 ∧ ≥ same-period live FRENZY_LITE avg → lev 0.4
    # (8×), else off. Never re-fit the 15 minutes. Code default OFF; trading_config.json arms it.
    frenzy_lite_retry_enabled: bool = False
    frenzy_lite_retry_wait_minutes: float = 15.0  # (≤ 0 / blank → 15) window after the green bar's close (5–60 accepted on save; the frozen rule is 15)
    frenzy_lite_retry_invest_mult: float = 1.0   # absolute-assign like LITE
    frenzy_lite_retry_lev_mult: float = 0.2      # 0.2 = 4× (LITE runs 0.4 = 8×); step-up to 0.4 only through the MAIN READ gate above
    # 🎲 Oct-8 FRENZY_WILLY (operator-directed DECLARED EXCEPTION, DECISION_LOG 251 — armed AGAINST the evidence): LONG only, NO filters (no
    # market-volume / ATR / bearish-day gates). Entry A "NEW FLAG" = the pass bar a pair becomes FRENZY-flagged for an episode (engine flag set,
    # episode = spike_ts; once per episode, judged before the open whatever the outcome; restart-proof via BotState JSON 'willy_seen' + the
    # FrenzyFlag seed + a DB backstop; "warm" per pair — the pair was judged by this process on the previous bar, else only a spike on the bar
    # just closed counts). Entry B "ON NOT TAKEN" = an episode's fresh ON bar on which FRENZY_LONG / FRENZY_WIDE / FRENZY_LITE did not open (any
    # refusal), decided AFTER them in the same pass, never on a bar where A was attempted; one B fill per episode. Universe = the FRENZY flagged
    # list (coin-only, ≥ 90 d, non-Alpha, blacklists); refused while the pair holds ANY open position (FRENZY_WILLY_PAIR_HELD), own slots
    # (FRENZY_WILLY_MAX_SLOTS), FRENZY's dislocation (FRENZY_WILLY_DISLOC) and lateness (FRENZY_WILLY_LATE) guards. Own exit
    # (services.frenzy.frenzy_willy_exit_for): fixed TP +1 % net (FRENZY_TP; operator Oct-8 change from the specified +2; a missed +1 peak closed
    # at a loss = FRENZY_TP_LATE) · NO STOP LOSS (operator Oct-8 — superseded by DECISION_LOG 271: −4 in paper and live; then: paper none at all; live: the resting exchange backstop is kept and the
    # software line sits just inside it) · 120-min time cap (MAX_HOLD_TIME; operator Oct-8 change from 60). 🔒 GLOBAL HOLD (operator Oct-8; switch frenzy_willy_global_hold — OFF since 2026-10-21, DL 340):
    # while ANY FRENZY_WILLY is open NO other automated trade opens — every sleeve, pair, direction, other WILLY entries included (one choke
    # point: TradingEngine._willy_hold_block in open_position, + _frenzy_open so FRENZY / WIDE / LITE / WILLY name it); MANUAL opens are never
    # blocked; unreadable → refuse (fail-closed). Counter FRENZY_WILLY_HOLD (+ _UNREAD) + one persisted row per (WILLY, pair, direction, sleeve)
    # in willy_hold_blocks (repeats counted) — the scout's "cost of the hold". Evidence says ≈ 0 or NEGATIVE:
    # reports/FRENZY_NEW_FLAG_X_STUDY_2026-10-07.md, FRENZY_FLAG_TRADE_MATH_2026-10-08.md, FRENZY_SECONDS_DELAY_STUDY_2026-10-08.md — flag-moment
    # entries have no edge; the best similar cell TP +2 / SL −3 / 1 h ≈ −0.04…−0.08 %/trade; TP +1 / SL −3 / 60 min cells on the flag cohort
    # ≈ −0.01…−0.08 %/trade (1m-resolved, FRENZY_FLAG_TRADE_MATH / x30d) — still ≈ 0 or negative; the no-stop / 120-min variant was NOT studied.
    # Size 1 × 1.0 = 20× at the 20× base: a win ≈ +$100–125 on a ~$630 ticket; with no stop a −3 % move ≈ −$380 (≈ 14 % of a $2,650 account)
    # and the loss is bounded only by the 120-min cap (live: the backstop; at 20× a ≈ −5 % move is near liquidation). NO automatic off —
    # scout FRENZY_WILLY: first 20 closed fills average < 0 → "REVERT (operator decision)"; first 10 fills closed at the 120-min cap at a loss
    # > 50 % → "REVIEW". Entry waits for the first RED 5m candle (frenzy_willy_red_max_wait_minutes below). Code default OFF; trading_config.json arms it (operator).
    frenzy_willy_enabled: bool = False
    frenzy_willy_entry_a: bool = True             # entry A — new flag
    frenzy_willy_entry_b: bool = True             # entry B — fresh ON bar not taken by FRENZY / WIDE / LITE
    # Oct-8 (operator, DECISION_LOG 256): trading_config.json turns entry B OFF — tick year (reports/FRENZY_TP3_VS_TP4_TICKS_2026-10-08.md):
    # B −0.244 %/trade with no stop, −0.325 [−0.59, −0.07] with the live ≈ −2.2 % backstop (it buys exactly the setups the FRENZY filters reject);
    # A +0.135 / +0.004. Code default unchanged (the json value wins).
    frenzy_willy_invest_mult: float = 0.5         # absolute-assign (never the strong bump). DL 487 (operator 11-06, "reduce size of frenzy willy, to reach Nov 30 without risk of running out of paper money"): 1.0 → 0.5 = HALF the notional at the same 5× (= "2.5×": 20 × 0.125 would round to 2× — leverage is an integer), a −4 stop ≈ −$150 instead of ≈ −$300 (≈ 2.4 % of the account). % results unchanged → every WILLY watch line keeps counting. Revert gate in CURRENT_STATE (WILLY_GAP checkpoint). default = the 0.5 it ran until DL 669 (a missing key never re-arms more). 📈 DL 669 (operator 2026-11-29 "HT to 0.75 now" · "Willy to 0.75 too", DECLARED OVERRIDE ahead of HT's 30 kept fills): JSON 0.5 → 0.75, HT follows (frac 1.0) → a −4 stop ≈ 2.5 % → 3.7 % of the account; real kept fills HT 24 · 79 % · +3.96 · PF 5.6, WILLY 27 · 93 % · +1.29 · PF 6.5, batch HT 12 · 67 % · +2.62 (Kelly at the pessimistic WR 0.82 of a slot), HT backtest 260 · PF 0.99 (caveat). Reverts: scripts/scout_willy_size_669.py (first 8 fills per sleeve)
    frenzy_willy_lev_mult: float = 0.25           # DL 425: 5× at the 20× base (operator, bridge while WILLY win vs loss is open; DL 280 was 0.5 = 10×); default = live so a missing key never re-arms more. HT follows it. Gate: scripts/scout_willy_5x_watch.py
    frenzy_willy_tp_pct: float = 1.25             # DL 281: +1.25 (was 1.0); fixed take profit, net % (≤ 0 / blank → 1.0 used by frenzy_willy_levels)
    frenzy_willy_stop_pct: float = 4.0            # stop, % (DECISION_LOG 271: −4, same in paper and live) — must be > 0: 0 / blank is refused on save and reset to 4.0 on load (DECISION_LOG 292 ⑤)
    # 🛡 2026-10-12 (DECISION_LOG 271, operator): trading_config.json 0 → 4.0. Paper "no stop" was a hidden −2.2 % stop live; the B19
    # review (reachable yr5 532 fills): −4 beats real-money no-stop (liquidation at 20×) by +0.076 %/fill (P 0.995), both halves, every
    # leave-one-month-out; B19 14 fills +$659 (only BAT stops). Same stop in paper and live.
    frenzy_willy_max_hold_minutes: int = 90       # DL 281: 90 (was 120); time cap (< 1 / blank → 120 used; never the global hold) — NOT a stop
    # ⚖️ 2026-10-12 (DECISION_LOG 281, operator DECLARED OVERRIDE — exit chosen among ~15 cells on the same year): trading_config.json
    #   frenzy_willy_lev_mult 1.0 → 0.5 (10×), frenzy_willy_tp_pct 1.0 → 1.25, frenzy_willy_max_hold_minutes 120 → 90 (stop stays −4, DL 271).
    #   Evidence (yr5 live-reachable 532, re-sequenced): +1/−4/120 +0.054 → +1.25/−4/90 +0.124 %/fill (H1 +0.150 / H2 +0.094); B19 14: +0.404 →
    #   +0.447. 20× compounds negatively (−19.5 % of the book per −4 stop) and sits inside liquidation at MMR ≥ 1.5 % ($0 on the year);
    #   10× safe at any MMR ≤ 2.5 %. Year book (LITE 8×, LONG 2×, WIDE 1×): $42,716 vs today's $3,185 — in-sample, caps not modelled.
    #   🔒 REVERT the TP / cap (not the 10×): at the first 20 WILLY fills on ≥ 8 days after this deploy, if the old exit (+1/−4/120, Scout shadow
    #   OLD_EXIT) beats the new one by mean paired Δ > 0 at day-bootstrap P ≥ 0.90, OR the new exit's average < 0. 60-min cap read by Scout T125C60.
    frenzy_willy_max_slots: int = 10               # 🧺 DL 542 (operator 11-13): no per-sleeve limit — 10 = the book count ceiling (was 1) · history: max FRENZY_WILLY open at once was 1 (THE one-WILLY-at-a-time guard since the global hold is OFF, DL 340)
    # 🔓 2026-10-21 (DECISION_LOG 340, operator: "we should revert it asap"): switch for the GLOBAL HOLD above. The hold was built for a 20×
    # WILLY with NO stop (a −3 % move ≈ 14 % of the account); since DL 271/280 WILLY runs a −4 % stop at 10×. Hold record (reports/
    # SCOUT_WILLY_HOLD.csv, priced at their then-exits): 13 setups blocked 10-09 → 10-17 — 5 were WILLY entries (still blocked by WILLY's own
    # slot: 5 · 80 % · +0.05 %/trade) and the 8 NON-WILLY setups this switch frees came to 8 · 50 % · −0.56 %/trade · Σ −4.5 pts (10-09 →
    # 10-12, ≈ one market window; one SPIKE_FADE priced at its sleeve mean) — small N, inconclusive: if anything the freed fills LOST. This is
    # an OPERATOR OVERRIDE BELOW THE EVIDENCE BAR (no evidence the hold costs money; its 20×-no-stop reason is gone). OFF → _willy_hold_block never blocks / counts / records; every WILLY-own
    # guard stays (own slots FRENZY_WILLY_MAX_SLOTS — a pending entry stays armed while they are full, as it did under the hold —, pair held
    # FRENZY_WILLY_PAIR_HELD, lateness / dislocation, turnover filter) and open_position's one-position-per-pair rule (PAIR_HELD) still keeps
    # every other sleeve off a WILLY's pair. Code default True (the shipped semantics); trading_config.json sets false (operator).
    # 🔒 REVERT gates, alert-only (scripts/scout_willy_hold_off.py): (a) a UTC day on which ≥ 1 non-WILLY bot fill was OPENED while a WILLY
    # was open (≥ deploy) and that day's bot P&L ≤ −10 % of the account → switch back on + review · (b) the first 8 non-WILLY bot fills opened while a
    # WILLY was open (≥ the DL 340 deploy, frozen) average < 0 AND Σ ≤ −4 pts → review turning the hold back ON.
    frenzy_willy_global_hold: bool = True
    # 🎲¼ 2026-10-21 FRENZY_WILLY_HT (DECISION_LOG 341, operator option B "build it" — alert-only gates, no auto-off): a QUARTER-size sleeve for
    # the WILLY setups the turnover filter ALONE refuses (measured 24 h volume / mcap ≥ frenzy_willy_max_vol_mcap_ratio; never "unreadable";
    # any other refusal — hold, WILLY slot, pair held, lateness, dislocation — → no HT). ≈ 30 % of WILLY setups are turnover-blocked
    # (reports/WILLY_TURNOVER_REPRICE_2026-10-19.md: blocked 477 · 72.5 % · −0.24 vs kept 1,093 · 79 % · +0.08, under today's live entry +
    # exit — walker prices, in-sample): HT turns that shadow-only evidence into real fills. Same entry / guards as WILLY and the SAME exit
    # (TP +1.25 resting maker · −4 stop · 90-min cap · late TP @30 · exchange backstop); own tag FRENZY_WILLY_HT, own slot, size = this
    # fraction × the margin WILLY would have opened at the SAME leverage (= ¼ of the notional). NOT a WILLY for the WILLY slot, the hard
    # single-WILLY guard or the global hold (never a hold trigger; as a blocked sleeve it follows the generic hold rule). Gates (scout
    # scripts/scout_willy_ht.py + the FRENZY table row; ALERT only): Σ ≤ −8 pts → review · first 10 avg < 0 → review · main read at 30 fills on
    # ≥ 10 days vs full-size WILLY same period: HT ≥ WILLY → recommend turnover ratio 0 + HT off · HT ≤ WILLY − 0.20 → filter confirmed,
    # HT off · else re-read at 60. Code default ON (operator).
    frenzy_willy_ht_enabled: bool = True
    # 🎲 2026-11-18 PLAIN WILLY ENTRIES (DECISION_LOG 587, operator 11-18 "WILLY off, WILLY_HT on", PAPER, operator-declared): False = the WILLY
    # machinery (frenzy_willy_enabled: arming A / B, the red-candle wait, the turnover read) keeps running so FRENZY_WILLY_HT can open, but a
    # setup that PASSES turnover — a plain FRENZY_WILLY — is refused (WILLY_PLAIN_OFF, counted + journaled) and its pending entry ends.
    # Evidence for HT-only: reports/HT_TP6_WL_2026-11-18.md (real HT fills 93 % WORKED, 73 % reach +6) · WILLY_EXIT_V2_2026-11-18. Code
    # default True (plain WILLY entries as before); trading_config.json False. Alert-only gates in scripts/scout_willy_ht_lines.py (re-based).
    frenzy_willy_plain_entries_enabled: bool = True
    frenzy_willy_ht_size_frac: float = 0.5        # × WILLY's margin at WILLY's leverage (0 < f ≤ 1; else 0.25 used). DL 487: 0.25 → 0.5 with WILLY's margin halved — HT's $ size UNCHANGED (operator: HT left alone); on the DL 365 ladder this reads as rung 0.5 of a half-size WILLY = the same notional as rung 0.25 before
    # 🎚 Dec-10 HT OWN LEVERAGE (DECISION_LOG 717, operator 2026-12-10 "set HT to 8x, keep the rest at 5x" — DECLARED OVERRIDE, PAPER): same scale
    # as every *_lev_mult (leverage = round(20 × mult): 0.25 = 5×, 0.4 = 8×); 0 / blank = HT follows WILLY's leverage (frenzy_willy_lev_mult —
    # the behaviour before DL 717, this code default). HT's margin stays WILLY's margin × frenzy_willy_ht_size_frac → at frac 1.0 HT = 0.75 ×
    # 8×. Evidence (B28): HT 19 kept fills · 74 % WR · PF 4.03 · +3.32 %/fill; one HT stop ≈ 3.8 % → 6.1 % of the account; whole book
    # +5.70 → +7.11 %/day, worst day unchanged −11.1 %; reports/SIZING_THREE_LIMITS_2026-12-10: liquidation limit ≈ 14× (validation refuses
    # > 0.7). Caveat: the 2-year backtest is −0.12 %/trade. 🔒 alert-only revert (scripts/scout_ht_lev8_717.py): first 15 HT fills after the
    # deploy avg net % < 0, or a UTC day losing > 20 % of start-of-day equity → back to 0 (WILLY's 5×). WILLY / EXH / ENCORE / DIST / Flatbase unchanged.
    frenzy_willy_ht_lev_mult: float = 0.0
    # 💰 Dec-10 HT OWN INVEST (DECISION_LOG 718, operator 2026-12-10 "the Inv in HT should also be a different configuration than WILLY, same as
    # we did with leverage"): same scale / semantics as every sleeve's *_invest_mult (a share of one slot, absolute-assign, clamped to
    # [0.1, rsi_adx_multiplier_hard_cap], then the min-size clamp). > 0 = HT's OWN margin — WILLY's invest mult and frenzy_willy_ht_size_frac
    # are then NOT used for HT (the fraction only matters while this is 0); the min-margin guards judge HT at its own size. 0 / blank = HT's
    # margin = WILLY's margin × frenzy_willy_ht_size_frac (the behaviour before DL 718, this code default). trading_config.json 0.75 = today's
    # HT margin (WILLY 0.75 × frac 1.0) → NO size change at deploy; the operator sets it from there.
    frenzy_willy_ht_invest_mult: float = 0.0
    # 🎯 Nov-12 HT OWN TAKE PROFIT (DECISION_LOG 537, operator declared override in PAPER, below the study bar): T_used = max(this, the spike-high
    # target). Study reports/WILLY_HT_EXIT_STUDY_2026-11-12.md: kept master HT 8 fills +3.0 pts (4 better / 0 worse) + B26 3 fills +2.25, but luck
    # p 0.64 and the WILLY backtest −15.7 (19 of 609 reach +1.25 then stop, mostly Jul–Sep 2026). 🔒 revert (scripts/scout_willy_ht_exit_lines.py):
    # first 8 HT fills Σ (live − the +1.25 exit) < 0 → 0; at 15 Σ ≤ 0 → 0. 0 = HT follows WILLY's base TP (the code default).
    # 🎯 DL 587 (operator 11-18, operator-declared): the JSON arms 5.0 (was 2.0) and, with the HT-only fields below (high target OFF, late TP
    # OFF, 1440-min cap), HT runs a FLAT +5 net take profit (resting maker) / −4 stop / 24 h. The DL 537 TP2 revert lines
    # (scripts/scout_willy_ht_exit_lines.py) are RETIRED with this change.
    # 🎯 DL 608 (operator 11-21 "build 1", operator-declared): the JSON arms 6.0 (was 5.0). Evidence reports/HT_EXIT_RERUN_2026-11-21.md:
    # +6 pays only if P(reach +6 | reached +5) > ≈ 90 % (a miss ≈ −9 pts, a hit +1) — real kept fills 16 / 16, backtest 118 / 131 = 90 %
    # (= breakeven, long-run ≈ 0 … +0.06 %/fill); master (12, today's filters) +3.63 → +4.46, batch (12) +0.45 → +0.95 %/fill; DL 587's +5 was
    # an operator pick between +2 and the study's +6. 🔒 REVERT (alert only, scripts/scout_ht_tp6_608.py): the first 10 HT fills that reach
    # +5 net → Σ (booked − 5) < 0 → REVERT to 5.0.
    frenzy_willy_ht_tp_pct: float = 0.0
    # 🎲 HT-ONLY EXIT (DECISION_LOG 587, operator 11-18, operator-declared): a plain TP +5 / SL −4 / 24 h for FRENZY_WILLY_HT; WILLY's own
    # fields untouched. Evidence reports/HT_TP6_WL_2026-11-18.md: on the rebuild 29 % of HT trades reach +6 before −4 within 90 min vs 36 %
    # within 24 h (the 90-min cap and the +0.25 late TP from minute 30 cut the target). Code defaults keep today's behaviour; JSON false / false / 1440.
    frenzy_willy_ht_late_tp_enabled: bool = True      # False → the WILLY late take profit never applies to HT (no TP drop, no resting-limit re-price)
    frenzy_willy_ht_high_target_enabled: bool = True  # False → HT's TP is a FLAT frenzy_willy_ht_tp_pct, not max(it, the spike-high target)
    frenzy_willy_ht_max_hold_minutes: float = 0.0     # 0 = WILLY's frenzy_willy_max_hold_minutes; 1 – 10,080 → HT's own time cap (minutes)
    # 🧱 2026-11-19 WILLY_HT NEAR-SPIKE-HIGH FILTER (DECISION_LOG 594, operator-declared override, PAPER): refuse a FRENZY_WILLY_HT long whose
    # DECISION price (flag live price, else the signal close) is < X % below the episode's spike high H (frenzy_walk's peak = the highest 5m
    # high from the spike bar through the red signal bar = entry_frenzy_willy_spike_high). The DL 580 NEAR_SPIKE_HIGH line, armed. Evidence:
    # backtest HT (+5 / −4 / 24 h) zone dip < 1.4 %: 117 trades · 108 days · WR 34 % (breakeven 44.4 %) · avg −0.96 %, day-block CI
    # [−1.74, −0.08]; skip-if-dip<1.4: 26-H2 161 · −0.21 → 122 · +0.19; master 49 real fills +0.54 → 44 · +0.86. Caveat: found by the
    # 11-18 screen (null not cleared — partly in-sample). An armed watch line (services/watch_filters WILLY_HT_NEAR_HIGH): counter
    # FRENZY_WILLY_HT_BLOCK_WILLY_HT_NEAR_HIGH + a blocked_signals row + a WILLY journal event; the pending entry ENDS (HT's one-shot rule).
    # Unreadable H → fail-open (WILLY_HT_NEAR_HIGH_UNREAD). 🔒 revert (alert-only, scripts/scout_blocked_filters.py): first 15 priced blocked
    # HT trades on ≥ 8 days, avg net on HT's exit ≥ 0 → REVERT (set 0). Code default 0 = OFF; trading_config.json 1.4 (2026-11-19) →
    # 0.7 (DECISION_LOG 678, operator 2026-12-01, declared override: two rebuilds 0.7–1.4 % union 100 · 38 % · −0.24, CI −1.07 … +0.63; < 0.7 % −2.0 … −2.3 stays refused;
    # 🔒 first 10 zone fills avg ≤ 0 or WR ≤ 40 % → back to 1.4, alert only: scripts/scout_ht_dip_zone_678.py).
    frenzy_willy_ht_min_dip_pct: float = 0.0
    # 💥 2026-11-21 WILLY_HT BURST-REJECTION FILTER (DECISION_LOG 619, operator-declared override — it FAILS the locked bar): refuse a
    # FRENZY_WILLY_HT long when, on the 1m bars CLOSED before the decision minute, pre_vol15_vs60 > 1.60 (the last 15 bars traded > 1.6× the
    # 60 before) AND cloc15 < 0.50 (those 15 bars closed in the lower half of their range) — a volume burst sold back before we buy. Cuts
    # FROZEN in services/watch_filters (HT_BURST_PRE_VOL_MIN / HT_BURST_CLOC_MAX — never re-fit; only this switch is config). Evidence
    # (DL 618, reports/WILLY_HT_THEORY_2D_2026-11-21.md, pre-registered V4): real 24 → 3 blocked, all −4.10 (master 12 · +4.46 → 11 · +5.24;
    # batch 12 · +0.95 → 10 · +1.96); backtest HOLDOUT 267 · +0.02 → 229 · +0.12 (38 blocked · −0.62). Fails: P(mean<0) 0.78 < 0.95, 3 real
    # blocked < 15, luck p ≈ 0.20 (best-of-6 0.61), flips at the 0.60 cut, 25-H2 blocked were winners. Counter
    # FRENZY_WILLY_HT_BLOCK_WILLY_HT_BURST_REJECTION + a blocked_signals row + a WILLY journal event; the pending entry ENDS (HT's one-shot rule).
    # 1m bars: a rolling in-memory buffer per candidate coin (~0 ms), else one read capped at 1.5 s; unreadable → fail-open
    # (WILLY_HT_BURST_REJECTION_UNREAD). 🔒 TIGHT revert (alert-only, scripts/scout_blocked_filters.py): first 10 priced blocked HT trades on
    # ≥ 5 days, avg net on HT's exit ≥ 0 → REVERT (set false). Code default False = OFF; trading_config.json true.
    frenzy_willy_ht_burst_rejection_enabled: bool = False
    # 🫧 2026-12-21 WILLY_HT PREMIUM-GAP FILTER (DECISION_LOG 804, operator-declared override — PAPER): refuse a FRENZY_WILLY_HT long when the
    # Binance futures PREMIUM INDEX of the last 5m bar CLOSED before the decision minute (premiumIndexKlines close × 100) sits in (−1.0, −0.5] % —
    # futures trading 0.5–1.0 % below spot at entry. Band FROZEN in services/watch_filters (HT_PREMIUM_GAP_LO / _HI, pre-registered in
    # reports/HT_GAP_ENTRY_2026-12-21_PREREG.md — never re-fit; only this switch is config). Evidence (reports/HT_GAP_ENTRY_2026-12-21.md):
    # pooled 27 fills · 22 % WR · −1.86 %/fill in the band, locked bar 8/8 — but IN-SAMPLE (the bands were seen before freezing). Counter
    # FRENZY_WILLY_HT_BLOCK_WILLY_HT_PREMIUM_GAP + a blocked_signals row + a WILLY journal event; the pending entry ENDS (HT's one-shot rule).
    # One read (weight 1, burst client) capped at 1.5 s; unreadable → fail-open (WILLY_HT_PREMIUM_GAP_UNREAD). Stamps entry_ht_premium_pct /
    # entry_ht_premium_read_ms. 🔒 revert (alert-only, scripts/scout_blocked_filters.py): EARLY Σ priced net ≥ +12 points at any read, or
    # FINAL at the 8th priced refusal avg > 0 → REVERT (set false); else KEEP. Code default False = OFF; trading_config.json true.
    frenzy_willy_ht_premium_gap_enabled: bool = False
    # 🌫 2026-12-27 WILLY_HT FLAT-QUIET FILTER (DECISION_LOG 850, operator-declared override — LIVE): refuse a FRENZY_WILLY_HT long when BTC has no
    # trend (1h ADX(14) of the last closed hour ≤ frenzy_willy_ht_flat_quiet_btc_adx_max) AND the coin is quiet (highest high vs lowest low of its
    # last 24 closed 1h candles ≤ frenzy_willy_ht_flat_quiet_range24h_max_pct). Evidence (reports/HT_LOSERS_2026-12-27.md): backtest 71 of 336 fills
    # · 23 % · −1.82 %/fill, −0.20 → +0.12 %/day; real 7 of 51 · 43 % · −1.12; 785 independent refused signals: zone 118 · −1.00 vs −0.35. Found in a
    # search (luck p 0.65), 2025-H1 the wrong way. Judged last; undecidable → the trade goes ahead (WILLY_HT_FLAT_QUIET_UNREAD). Counter
    # FRENZY_WILLY_HT_BLOCK_WILLY_HT_FLAT_QUIET + a blocked_signals row + a WILLY journal event. Stamps entry_ht_btc_adx1h / entry_ht_rng24h_pct.
    # 🔒 ALERT (scripts/scout_blocked_filters.py, frozen once): the first 5 priced refusals average > 0 → tell the operator.
    frenzy_willy_ht_flat_quiet_enabled: bool = False
    frenzy_willy_ht_flat_quiet_btc_adx_max: float = 20.0
    frenzy_willy_ht_flat_quiet_range24h_max_pct: float = 40.0
    frenzy_willy_ht_max_slots: int = 10            # 🧺 DL 542 (operator 11-13): no per-sleeve limit — 10 = the book count ceiling (was 1) · FRENZY_WILLY_HT open at once (its OWN slot; WILLY's slot never counts HT)
    # 🩳 2026-10-22 FLATBASE_SHORT (DECISION_LOG 348 — operator DISCIPLINE OVERRIDE: the study FAILED its ship bars; alert-only gates, no
    # auto-off). Short a FRENZY episode whose coin was FLAT for the 14 days before the spike (14-d close range ≤ flatbase_flat_max at the base
    # bar, 30 min before the spike bar's close, ≥ 90 % of the 5m bars present, read once per episode — the study's exact 4,032 5m closes),
    # entering on the study's S4: the FIRST 5m close on a UTC 4-hour boundary ≥ 4 h after the spike bar with close < the spike-anchored VWAP,
    # 24 h volume ≥ $20M, ≤ 96 h after the spike; one per episode (DB + the flatbase_episodes ledger, restart-safe; a missed boundary is never
    # caught up). Turnover (24 h volume / mcap) > 1 → trade; ≤ 1 → observe-only shadow (ledger SHADOW); unknown mcap → trade. Exit = price
    # −8 % (resting maker TP) · +15 % stop (bot + exchange backstop) · 72 h. Size = the momentum-long mults (0.2 margin at 0.25 lev → ≈ $100 margin /
    # $500 notional at 5×, floor-bound below ≈ $2,050 equity), own cap flatbase_max_open, NOT counted in max_open_positions (⟶ DL 515: shares the slots, flatbase_shares_bot_slots). Evidence (reports/FRENZY_FLATBASE_SHORT_2026-10-22*.md): closest
    # cell S4 · TP −8 · 72 h · stop 15 = +0.93 %/trade in 2026 [+0.28, +1.53], walk-forward unstable, fair-random p 0.050; turnover > 1
    # cohort +1.65 in-sample (2026-H2 held out +1.25 [−0.1, +2.4] — the OOS lift CI touches 0). 🔒 Gates (scripts/scout_flatbase_short.py +
    # the FRENZY table row, ALERT only): 3 stop-outs in a row or Σ ≤ −30 pts → review · first 10 avg < 0 → review · main read at 30 fills
    # on ≥ 10 days: avg ≥ +0.5 % → step the size up · < 0 → switch off · else re-read at 60 · observe cohort vs real after 30 real fills.
    flatbase_short_enabled: bool = False   # ⛔ OFF 2026-12-22 (DL 810, operator; was True): batch 11-18 → 12-22 20 fills · 40 % · −4.11 % as traded, today's filters 22 · 59 % · −1.47; no study found a fix. An open Flatbase short keeps its own exit
    flatbase_flat_max: float = 0.444              # 14-day close range at the base bar, a fraction (0.444 = 44.4 %; study tertile 44.39 %)
    flatbase_min_vol_usd: float = 20e6            # 24 h quote volume at the entry bar (kline volume × typical price)
    flatbase_turnover_min: float = 1.0            # trade when 24 h volume / mcap > this; ≤ → observe-only shadow; unknown mcap → trade
    # 🔁 (DECISION_LOG 408, operator 2026-10-28, paper, below the DL 390 gate — acknowledged override): +8 / −15 → +5 / −10. B25 re-walk (9 priced
    # fills): avg −4.88 → −1.76 %/fill, hold 5:23 → 2:50, DCR −1.96 → −0.67 %/day (KAT 71 % of the Δ); backtest Δ −0.23 / −0.73 / −0.61 per half
    # (the caveat). 🔒 Switch-back gate (scout_flatbase_short FBX): the first 10 fills after the switch, +8 / −15 re-walk ahead by ≥ 1 pt → revert;
    # at 15 fills on ≥ 8 days keep only if +5 / −10 ≥ +8 / −15 on avg % AND $ (actual notional), else revert.
    flatbase_tp_pct: float = 5.0                  # take profit: price −5 % from the fill (resting maker limit; DL 348 shipped −8)
    flatbase_stop_pct: float = 10.0               # stop: price +10 % from the fill (bot stop; exchange backstop beyond; DL 348 shipped +15)
    flatbase_max_hold_hours: float = 72.0         # time exit
    flatbase_min_hours_after_spike: float = 4.0   # S4: the boundary bar opens ≥ this long after the spike bar's open (48 bars)
    flatbase_max_hours_after_spike: float = 96.0  # … and ≤ this long (1,152 bars; ≤ 100 — the 5m window must hold the spike bar)
    # ✅ FB_CONFIRM (DECISION_LOG 428, operator 2026-11-02 "ship FB_CONFIRM with the revert gate", paper — DECLARED OVERRIDE below the DL 417 bar,
    # 4 of 15 signals): a TRADE-routed S4 signal places NO order; the short opens at the first 4-h close BELOW the S4 close within this many
    # hours, else the episode is SKIPPED. B25 (20 fills, today's +5 / −10 re-walk; 16 of the 20 were the line's own registration signals):
    # 60 % · −1.08 %/trade → 16 taken · 94 % · +4.00, real-path DCR −0.54 → +1.22 %/day (without ORDER +70 of +85 pts); fresh 4 signals −2.58
    # → +3.70 (3/3 won, 1 skipped); 2026 backtest +1.25 → +1.30 %/trade (total lower, holds longer) — the caveat. 🔒 Revert gate
    # (scripts/scout_flatbase_confirm_watch.py): first 8 confirmed fills avg < 0 OR ≥ 3 of them stopped → revert to 0. 0 = enter at the S4 bar.
    flatbase_confirm_hours: float = 24.0
    # 🔺 FLATBASE_HIGHER_HIGH (DECISION_LOG 540, operator 2026-11-13 — DECLARED OVERRIDE: theory + backtest, not a passed filter): at the FB_CONFIRM
    # close, no order when the confirm 4-h candle printed a HIGHER high than the S4 signal candle (the pump restarted after the signal — BARD 11-13
    # −10.09). Backtest 1,002 traded-like trades (2024-11 → 2026-10): 91 · 64 % · −0.46 %/trade · 33 % stopped vs 911 · 72 % · +0.91 · 24 % —
    # worse every half-year, but still positive in 2026 (+0.30 / +1.70: skipping cost ≈ 49 pts this year; +42 pts over the whole span, day-boot
    # P 0.74). Real trades 3 (BARD lost, LIGHT / ARK won). 🔒 REVERT gate (scripts/scout_flatbase_confirm_watch.py): skipped trades priced as
    # if traded, in skip order, within the FIRST 5 — Σ > +10 pts → OFF early · at 5: Σ ≥ 0 → OFF, else KEEP (final; the scout keeps printing
    # Σ over every later skip as a watch line). Runs only on the FB_CONFIRM path (flatbase_confirm_hours > 0, TRADE-routed signals).
    # Code default off; trading_config.json on.
    flatbase_higher_high_block: bool = False
    # 📏 FLATBASE_NEAR_BASE (DECISION_LOG 577, operator 2026-11-17 "build it with piece 1 at 0.5x 5x"): at the FB_CONFIRM close, no order when the
    # confirm close sits ≤ this many % above the pre-pump base (the close 30 min before the spike bar's close) — the −5 % target would need the old
    # floor to break. Two independent 2-year rebuilds (2024-07 → 2026-11, today's rules, 0.10 % slippage, real funding): kept 619 · 74 % · +0.97
    # %/trade (Kelly at the Wilson floor +0.117) vs blocked 290 · 63 % · −0.30; master (B24–B27) 28 · 93 % · +3.87 → 20 · 95 % · +4.20 (skips 7 W
    # / 1 L; one-size DCR +1.61 → +1.25 %/day). Unreadable base → fail-open, counted (FLATBASE_NEAR_BASE_UNREAD). Runs on the FB_CONFIRM path only.
    # Code default 0 (off); trading_config.json 2.09.
    flatbase_min_dist_above_base_pct: float = 0.0
    # 💸 FLATBASE_FUNDING_ABOVE_BASE (DECISION_LOG 601, operator 2026-11-20 declared override: "WE DO NOT WANT A BREAKEVEN BOT"): no order when
    # the entry funding rate (per settlement, the premiumIndex rate stamped as entry_funding_rate) is STRICTLY above this cut — longs still pay
    # more than Binance's base +0.005 % to hold (demand still there). Exactly 0.00005 trades. ONE flat cut for every settlement interval: 8 h coins
    # at their own +0.01 % base are blocked (21 / 69 of the backtest blocked cohort, 62 % · −1.12 — they lose too), 1 h coins pass up to 4× their
    # base. Evidence (reports/DIST_FB_LOSERS_2026-11-20 §7.2,
    # cut frozen on DESIGN): backtest 614 (NEAR_BASE-kept rebuild, today's exit, real funding) +0.87 → +1.14 %/trade (DCR +0.31 → +0.38);
    # blocked 69 · 59 % vs breakeven 68 % · −1.24, worse in 5 / 5 half-years, P(mean < 0) 0.92 (below the 95 % bar → declared override);
    # real master + batch 31 · +3.02 → 27 · +3.84 (blocks BTR W, TAC W, DODOX L, PHAROS L; LOO without DODOX Δ 0). Unreadable rate → fail-open,
    # counted (FLATBASE_FUNDING_UNREAD). 🔒 Tight revert gate (scripts/scout_flatbase_confirm_watch.py): the first 8 priced skips on ≥ 5 windows,
    # avg ≥ 0 → REVERT candidate (alert only); the first 4 skips all winners → REVIEW. Code default off; trading_config.json on at 0.00005.
    flatbase_funding_above_base_block: bool = False
    flatbase_max_entry_funding_rate: float = 0.00005
    # 💸 FLATBASE_STOP_COUNTS_FUNDING (DECISION_LOG 607, operator 2026-11-21 "yes, build it for flatbase"): ON = the +10 % stop reads the price
    # move MINUS the funding PAID so far (% of the entry notional; received funding never widens it) — KERNEL #25 booked −11.7 % on a −10 % stop
    # (1.6 % hourly funding). Study reports/FUNDING_STOP_2026-11-21.md: real 28 · +3.09 → +3.14 (gain = KERNEL only) · backtest 545 · +1.14 → +1.15
    # %/fill, max drawdown −41.3 → −37.5 %, 74 saved / 1 cut; a risk-cap guard, ≈ 0 expectancy after the haircut. EXH / DIST NOT (their ~6 % stops:
    # cuts > saves). 🔒 Revert gate (alert only, scripts/scout_flatbase_confirm_watch.py FS lines): the first 5 funding-fired stops vs the price-only
    # stop on the same fill — Σ Δ < 0 → REVERT · any CUT (the price-only stop would have ended in profit) → REVIEW. Code default off.
    # ⛔ REVERTED 2026-12-02 (DECISION_LOG 685, operator "revert the funding stop now"): the first 4 priced funding-fired stops Σ Δ −21.8 pts,
    # 2 cut winners (LAYER +4.4, MOVE +0.5 on the price-only stop); batch 11-18 → 12-02 Flatbase Σ −66.0 → −45.6, DCR −1.10 → −0.76 %/day.
    # trading_config.json OFF (the price-only +10 % stop); the code stays for a re-open.
    flatbase_stop_counts_funding: bool = False
    # 💸 FLATBASE_TP_COUNTS_FUNDING (DECISION_LOG 653, operator 2026-11-27 "yes build the net take profit"): ON = the take profit moves out by
    # the NET funding PAID so far (0.05 % steps; a net receipt never moves it in) — the resting maker limit sits at fill × (1 − (tp + paid) %),
    # re-priced by the resting-TP sweep after each accrual write (≤ ~65 min after a settlement: on hourly coins about one settlement behind). Evidence: backtest 545 · +1.155 → +1.224 %/fill (161 changed: 156 better / 5 worse;
    # DESIGN +0.17 · HOLDOUT +0.05) · real kept fills (17 master + 5 batch) +2.06 → +2.18, 6 changed, all better (POWR +3.12 → +4.93);
    # DL 616's family-wise p 0.46 (many cells). 🔒 Revert (scripts/scout_fb_net_tp_653.py, alert only, frozen once): the first 20 closed FB
    # fills from the commit, each walked under the old price TP on its own path → Σ (net-TP − price-TP) < 0, or ≥ 3 fills that hit the price
    # TP but stopped under the net TP → flag REVERT. Code default OFF; trading_config.json ON.
    flatbase_tp_counts_funding: bool = False
    flatbase_invest_mult: float = 0.2             # DL 668 (operator 2026-11-29: size step-down 0.5 → 0.2; a −10 stop ≈ 6.2 % → 2.5 % of the account; batch 10 kept · −4.09, DL 363 ladder at OFF) · was 0.5 DL 577 (operator 2026-11-17 "piece 1 at 0.5x 5x": the full-history Kelly-after-clustering size, ≈ 0.45–0.5× notional) · was 0.4 DL 528 C5 (5 % cap: one −10 stop ≈ 4.8 % of the account) · was 0.2 = momentum_long_invest_mult (DL 298): the margin share
    flatbase_lev_mult: float = 0.05               # × the STRONG_BUY leverage (20 × 0.05 = 1×, DL 780 operator 2026-12-18 "reduce leverage to 1x": batch 19 · 42 % · −4.03 as traded, today's stack 21 · 62 % · −1.15; one −10 stop ≈ 0.5 % of the account) · was 0.25 (20 × 0.25 = 5×; DL 544 operator early revert of the DL 533 8× step: one −10 stop at 8× ≈ 7.8 % of the account > the 5 %-per-trade limit, at 5× ≈ 4.9 % at invest 0.4–0.5, ≈ 2.5 % at 0.2 DL 668) — its own field; 8× is its MAX (−10 stop, backstop 10.5 % ≤ the 11.04 % liquidation-share cap; liquidation ≈ 12.0 %)
    # its OWN optional open cap ON TOP of the shared bot slots (DL 515), 0 = no cap. Operator decided 10 on 2026-10-22 (the DL 348 no-slot lane): the study's bursts reached 24 open
    # (≈ $1.5k margin ≈ 46 % of the account at today's size) — a refusal at the cap ends that episode (FLATBASE_MAX_OPEN).
    flatbase_max_open: int = 0                  # operator 2026-10-22: cap 10 open; DL 515 (operator 11-09): 0 = no cap of its own — FLATBASE shares the bot slots below
    # 🧺 2026-11-09 SHARED SLOTS (DECISION_LOG 515, operator: "flatbase not being part of the normal slots will not make sense" → "yes build the flatbase
    # shared slots change"): True = a FLATBASE_SHORT holds a bot slot like every other sleeve — the SAME ceiling (max_open_positions 4, or
    # max_open_positions_hard 10 while redeploy_leftover_enabled is on — 10 today; free margin + the gross cap limit it in practice) (refused when the book is full →
    # FLATBASE_BOOK_FULL, the episode ends REFUSED; may open in the redeploy band like any slot); False = the DL 348 lane (no slot). Evidence (B25,
    # 25 fills): ≤ 3 open at once, 0 of 25 opened with ≥ 4 open, ≤ 7 of 250 other fills would have met a full book. Why now: the 5 % per-stop
    # re-size (DL 502 / 514) makes the slot count THE risk budget; a separate 10-open lane at ×2.05 on top of the bot's 10 would double it.
    # 🔒 Revert to False if, at the first 15 FLATBASE episodes after the deploy, FLATBASE_BOOK_FULL refused ≥ 3 that the shadow prices as winners
    # (net Σ > 0) — scout line FLATBASE_BOOK_FULL. No own sub-cap (operator 11-09: no other sleeve has one); watch: days with ≥ 3 FLATBASE open.
    flatbase_shares_bot_slots: bool = True
    # 🪫 2026-11-18 EXHAUSTION_SHORT (DECISION_LOG 578 — operator-approved PAPER run, DECLARED OVERRIDE: reports/SPOT_SHARE_DEEP_2026-11-17.md
    # stamped the rule OBSERVE; no fresh holdout, the 5 % / 5 % exit was picked post-hoc among 54 exits). Pure rules: services/exhaustion.py.
    # On a coin in a FRENZY episode (≤ 72 h after the spike bar, 24 h quote volume ≥ $20M, the FRENZY universe rules, a Binance SPOT USDT
    # market required): on the CLOSED 15m bar whose Wilder RSI(14) falls from > 70 to ≤ 70 (the study's RSI14X short), SHORT at market when
    # vol_decay (last hour's quote volume ÷ the episode's peak hourly volume) ≥ 0.6366 AND spot_share_chg (spot share of volume, last hour vs
    # the 24 h before) < −0.0066. Exit TP min(3 × ATR14-15m, 5 %) (resting maker limit) · SL min(1.5 × ATR, 5 %) · 24 h. Evidence (study,
    # every period already seen, modelled $1k slippage): R4 C +0.53 / A +0.61 / DESIGN +0.66 / B +0.97 %/trade; the capped 5 / 5 / 24 h exit
    # pooled 3,862 trades · 52.1 % WR · +0.43 %/trade, every half-year +0.13 … +0.86, best-5 % removed +0.19, +0.28 at a flat 0.10 % slip.
    # 🔒 REVERT (scripts/scout_exhaustion_short.py; 🔁 re-based by DL 579 — counts only override-era fills): the first 20 fills re-priced with the modelled slippage (−0.042 + 0.276 · √(notional ÷
    # 5m quote volume), floored at 0) average ≤ 0 → OFF · mean modelled slippage > 0.25 % → OFF. Code default OFF; trading_config.json ON.
    exhaustion_short_enabled: bool = False
    exhaustion_rsi_period: int = 14               # Wilder RSI on 15m closes (the study's RSI14X)
    exhaustion_rsi_level: float = 70.0            # the signal: RSI(previous closed 15m bar) > this ≥ RSI(this bar)
    exhaustion_vol_decay_min: float = 0.6366      # KEEP when the last hour holds ≥ this share of the episode's peak hourly quote volume (R4)
    exhaustion_spot_share_chg_max: float = -0.0066   # KEEP when spot-share change (last hour − the 24 h before) < this (the spot filter, R0)
    exhaustion_tp_atr_mult: float = 3.0           # TP distance = min(this × ATR14-15m %, exhaustion_tp_cap_pct) below the fill (price %)
    exhaustion_tp_cap_pct: float = 5.0
    exhaustion_sl_atr_mult: float = 1.5           # SL distance = min(this × ATR14-15m %, exhaustion_sl_cap_pct) above the fill (price %)
    exhaustion_sl_cap_pct: float = 5.0
    exhaustion_max_hold_hours: float = 24.0       # time exit
    # 🎯 2026-11-18 EXIT OVERRIDE (DECISION_LOG 579 — operator-approved, PAPER, DECLARED OVERRIDE; the code defaults above stay the
    # shipped study exit): trading_config.json runs TP min(20 × ATR, 10 %) ≈ 10 % (exactly 10 % for ATR ≥ 0.5 %) · SL min(1.5 × ATR, 6 %) · 24 h.
    # Evidence reports/EXH_EXIT_GRID_2026-11-18.md (396 exits, 1m paths, entries frozen): +0.65 vs +0.46 %/trade, worst half-year +0.17,
    # fresh holdout 2023-H1 +0.46 vs +0.11; after a 5 % TP fill price fell a median 7.1 % further within 24 h. It FAILS the family-wise null
    # (p 0.37) → override. 🔒 REVERT (scripts/scout_exh_exit_override.py, alert only): read once at 40 · 80 · 120 fills → the 90 % upper
    # bound of the paired Δ (this exit − the shipped exit re-priced on the same fills) < 0 → flag REVERT to 3 / 5 / 1.5 / 5 (on a flat book).
    # ⛔ that DL 579 revert gate is RETIRED by DL 609 (the sleeve no longer runs TP 10).
    # 🎯 2026-11-21 TP 7 (DECISION_LOG 609, operator "build … 2 with TP 7", operator-declared): trading_config.json exhaustion_tp_cap_pct
    # 10 → 7 (TP min(20 × ATR, 7 %); SL / 24 h unchanged). Evidence reports/TP_GRID_2026-11-20_EXH.md (FRENZY ∪ WIDE 4,307 fills): TP 7
    # Δ −0.06 %/fill vs 10 (CI −0.16 … +0.03), daily compound 0.95 vs 0.97, max DD −58 vs −72 %, worst day −28 vs −40 %; holds ≈ 40 % shorter
    # (less funding); batch 10 fills +2.27 → +3.88 (one knife-edge RARE). A risk / hold-time choice at ≈ equal return, NOT an edge.
    # 🔒 REVERT (alert only, scripts/scout_exh_tp7_609.py): the first 20 fills walked at TP 7 vs TP 10 on 1m → the one-sided 90 % upper
    # bound of mean Δ < 0 (TP 7 shown worse) → REVERT to 10. Open rows at the deploy are clamped to the new cap (row_levels) — intended.
    # 🎯 2026-12-19 TP 6 (DECISION_LOG 793, operator "yes build EXH TP 6", operator-declared, PAPER): trading_config.json exhaustion_tp_cap_pct
    # 7 → 6 (TP min(20 × ATR, 6 %); SL / 24 h / 0.5 × 5× unchanged). Evidence reports/EXH_TP6_2026-12-19.md: batch 61 fills +1.15 → +1.22 /
    # fill (+1.22 → +1.32 %/day; max DD −17.9 → −20.5 %, worst day same; near-misses 11 % vs the ≈ 10 % breakeven) but backtest 1,649 fills
    # −0.13 / fill (95 % −0.23 … −0.02; 69 saved +615 vs 830 trimmed −830) — the report's verdict was NO CHANGE; a declared override decided on
    # fresh fills. NOSPOT_SHORT shares the cap (off). 🔒 REVERT (alert only, scripts/scout_exh_tp6_793.py): first 30 fills on ≥ 10 days at TP 6
    # vs TP 7 on 1m → one-sided 80 % upper bound (tighter than the standard 90 %) of mean Δ < 0 → flag back to 7. Open rows clamped (row_levels).
    exhaustion_max_hours_after_spike: float = 72.0   # the signal bar must close ≤ this long after the spike bar's close (≤ 100)
    exhaustion_min_vol_usd: float = 20e6          # 24 h quote volume (Σ of the 288 5m bars ending at the signal bar, exchange quote volume)
    exhaustion_invest_mult: float = 0.5           # absolute-assign margin share — the Flatbase size (DL 577)
    exhaustion_lev_mult: float = 0.25             # × the STRONG_BUY leverage (20 × 0.25 = 5×), the Flatbase leverage; a fill holds a bot slot
    # 🧯 2026-11-18 EXH_SSC_OIVOL entry filter (DECISION_LOG 582 — operator "yes build it", DECLARED OVERRIDE: family-wise luck p 0.45).
    # At a signal the rule passed, BLOCK when spot_share_chg > exhaustion_ssc_oivol_ssc_min (−0.0366; with the rule's < −0.0066 the band is
    # −0.0366 < ssc < −0.0066) AND OI ÷ the 24 h quote volume > exhaustion_ssc_oivol_oivol_min (0.128). OI = openInterestHist
    # sumOpenInterestValue of the latest row with T − 30 min ≤ timestamp ≤ T − 5 min (API timestamp = the snapshot time; the study's vision read was one period fresher — DL 614); unreadable
    # → FAIL-OPEN (EXH_SSC_OIVOL_UNREAD). Evidence reports/EXH_BADDAY_2026-11-18.md: blocked 630 of 3,998 (16 %), 31 % WR, −0.43 %/trade; DCR at
    # 0.183 × equity +0.356 → +0.399 %/day (2023-07 → 2026-11); design 511 · −0.49, unseen 2026-H2 119 · −0.16 (P(avg<0) 0.63); blocked
    # negative in 5 of 7 half-years (2023-H2 +0.66, 2024-H1 +0.26). 🔒 REVERT (scripts/scout_exh_ssc_oivol.py, alert only, frozen, read once):
    # the first 30 priced blocked signals spanning ≥ 10 UTC days, each priced with the live exit → blocked mean > 0 → flag REVERT.
    # Code default OFF; trading_config.json ON. The OI stamps (entry_exh_oi_usd / entry_exh_oi_vol) are written on every fill, on or off.
    exhaustion_ssc_oivol_block_enabled: bool = False
    exhaustion_ssc_oivol_ssc_min: float = -0.0366   # block only when spot_share_chg is ABOVE this (a small spot-share fall)
    exhaustion_ssc_oivol_oivol_min: float = 0.128   # … and OI ÷ 24 h quote volume is ABOVE this (strict)
    # 🌡⏱ 2026-11-27 EXH_BEAR80 + EXH_EARLY_SPIKE entry blocks (DECISION_LOG 650 — operator "yes build it", DECLARED OVERRIDE below the
    # locked gates: their observe lines (DL 644 / 648) had 2 / 15 and 1 / 15 forward zone fills; the case is the operator's "we do not want a
    # breakeven bot" rule). FRENZY-universe signals only, judged after every other gate: BLOCK when the market breadth (the bot's own
    # _market_bear_pct, = the entry_bear_pct stamp) is > exhaustion_bear_pct_max (80) · BLOCK when the signal comes < exhaustion_min_hours_after_spike
    # (0.5 h, = entry_frenzy_hours) after the spike. Evidence (reports/BATCH28_REVIEW_2026-11-27 + EXH_SPIKE_AGE / EXH_BREADTH): 2-year
    # backtest at TP 7, both zones 482 · 42 % · −0.15 %/fill (BEAR80 336 · −0.04 · EARLY 166 · −0.36); blocking both: DCR 1.03 → 1.12 %/day,
    # max DD −62.7 → −55.3 % (HOLDOUT −62.7 → −41.5), worst day −26.6 → −24.1 %; COST in the latest half-year 2026-H2 (DCR 2.44 → 2.09) and the
    # zones are ≈ 0 since 2025-H2 (BEAR80 +0.15, EARLY −0.04). Batch 11-18 → 11-27 (4 of 7 zone fills in-sample): 22 fills −0.19 → 15 fills
    # +1.44 %/fill, DCR −0.52 → +1.32 %/day. 🔒 REVERT (scripts/scout_exh_regime_650.py, alert only, frozen once per line): the first 10 priced
    # blocked signals on ≥ 5 UTC days (live exit, modelled slip) → blocked mean ≥ the kept EXHAUSTION fills' booked mean over the same window
    # (≥ 5 kept fills; else ≥ +0.66, the 2-year sleeve mean) → flag REVERT. Code default OFF; trading_config.json ON.
    exhaustion_bear80_block_enabled: bool = False
    exhaustion_bear_pct_max: float = 80.0           # block when the market bearish % is ABOVE this (strict)
    exhaustion_early_spike_block_enabled: bool = False
    exhaustion_min_hours_after_spike: float = 0.5   # block when the signal comes LESS than this many hours after the spike (strict)
    # 🫂 (DECISION_LOG 694, operator 2026-12-09 at the B28 review, DECLARED OVERRIDE, PAPER) EXH_CROWDED_SHORTS — no EXHAUSTION_SHORT entry (every universe)
    # while BTCUSDT's last SETTLED funding rate < exhaustion_crowded_shorts_btc_funding_max (decimal per settlement; 0 = the market crowded short).
    # Backtest 2024–26 (today's exit, 2,302 EXH): zone 426 · 46 % · +0.03 vs 1,876 · +1.01, day-clustered 90 % CI −1.50 … −0.48, worse in 5 / 5 half-years;
    # blocking: DCR +1.119 → +1.142 %/day, max DD −55.3 → −39.7 %. B28: EXH 50 · +0.80 · +0.95 %/day · DD −19.4 → 45 · 60 % · +1.44 · +1.69 · −12.8 (blocked
    # 5 · 0 W · −4.92 — in-sample). The zone is BREAKEVEN, not losing: armed on the operator's "no breakeven bot" DCR / DD rule. Non-monotonic (funding
    # < −0.005 % was GOOD, 94 · +1.87; luck over 8 cuts p 0.31) — stated. Unreadable → fail-open (EXH_CROWDED_SHORTS_UNREAD). 🔒 Alert
    # (scripts/scout_exh_crowded_694.py): the first 8 windows of priced blocked signals Σ > 0 ∧ > half positive → REVIEW.
    exhaustion_crowded_shorts_block_enabled: bool = False
    exhaustion_crowded_shorts_btc_funding_max: float = 0.0
    # 🕯 (DECISION_LOG 747, operator 2026-12-12 "yes build E2 as filter", DECLARED OVERRIDE, PAPER) EXH_E2 — no FRENZY-universe EXHAUSTION_SHORT entry
    # when the coin rose ≤ exhaustion_e2_runup_max_pct over the 3 h before the signal AND its 24 h high was set > exhaustion_e2_high_age_min_h hours
    # before the signal (a roll-over without a fresh push under a stale top). Read from the perp 5m klines the judge already holds (no extra request).
    # Backtest 1,672 EXH fills 2024–26 at today's exit: zone 39 · 33 % · −0.86 vs +1.20; blocking total +1,946 → +1,979, DCR +1.19 → +1.21 %/day,
    # max DD −41.3 → −36.5 % (DESIGN 11 · −1.00, HOLDOUT 28 · −0.80; neighbouring round cells agree, DL 745). EXH backtest same-day parity with live
    # confirmed 12-12 (DL 740: live +0.15 %/fill better, 47 / 47 same exits). Locked bar misses only confidence (P 0.83 < 0.95) → declared override.
    # Round cuts FROZEN (DL 745), never refit. Unreadable → fail-open (EXH_E2_UNREAD). WIDE never blocked. 🔒 Revert alert
    # (scripts/scout_exh_e2_747.py): the first 10 priced blocked signals Σ net > 0 → REVERT ALERT (operator decides) · else KEEP.
    exhaustion_e2_block_enabled: bool = False
    exhaustion_e2_runup_max_pct: float = 5.0        # block when the 3 h run-up is AT OR BELOW this (%)
    exhaustion_e2_high_age_min_h: float = 1.0       # … AND the 24 h high is OLDER than this many hours (strict)
    # 📉 (DECISION_LOG 760, operator 2026-12-14 "arm it as declared override", DECLARED OVERRIDE, PAPER) EXH_DD_BTCRSI — no FRENZY-universe
    # EXHAUSTION_SHORT entry while BTC is ≤ exhaustion_ddrsi_btc_dd_max_pct under its 30-day high (last CLOSED daily candle — the DIST crash read)
    # AND BTC's 5m RSI(14) on the last closed bar is ≥ exhaustion_ddrsi_btc_rsi_min (a BTC bounce inside a deep drawdown: relief flow re-pumps tired
    # pumps). Pre-registered (reports/EXH_DD_BTCRSI_2D_2026-12-14_PREREG.md; found on B30, disclosed): backtest 1,672 EXH fills at today's exit:
    # zone 23 · 30 % · −1.32 (16 days, 13 episodes) vs rest +1.20; blocking total +1,946 → +1,976, DCR +1.154 → +1.178 %/day, max DD −41.3 unchanged;
    # negative in every half-year with ≥ 5 zone fills; dose ≤ −25 % 10 · −3.91. 5 / 6 legs — misses only confidence (95 % day CI −3.54 … +1.60) →
    # declared override. B30 batch (in-sample): blocks 20 · −1.21, total +57.4 → +81.5, DCR +1.18 → +1.77, max DD −15.5 → −9.7. Round cuts, never
    # refit. Unreadable → fail-open (EXH_DD_BTCRSI_UNREAD). WIDE never blocked. NOSPOT_SHORT has its own switch (DL 761) and reads THESE two cuts.
    # 🔒 Revert alert (scripts/scout_exh_ddrsi_760.py): the first 10 priced blocked signals Σ net > 0 → REVERT ALERT (operator decides) · else KEEP.
    exhaustion_ddrsi_block_enabled: bool = False
    exhaustion_ddrsi_btc_dd_max_pct: float = -20.0  # block when BTC is AT OR BELOW this % under its 30-day high …
    exhaustion_ddrsi_btc_rsi_min: float = 60.0      # … AND BTC's closed-bar 5m RSI is AT OR ABOVE this
    # 🏔 (DECISION_LOG 832, operator 2026-12-24 "why half size on old tops vs disable it ?" · "yes, build it", DECLARED OVERRIDE, LIVE) EXH_OLD_TOP —
    # no FRENZY-universe EXHAUSTION_SHORT entry when the coin's 24 h high is OLDER than exhaustion_old_top_max_age_h at the signal (the stamp
    # entry_exh_high_age_h). The trade fades the exhaustion of a push; an old top means that push already ended and this RSI cross is a later bounce.
    # Evidence (reports/EXH_AB_OOS_2026-12-24.md, today's rules + exit + funding), old vs fresh tops, %/fill: unseen 2020-09 → 2024-05 233 · 40 % ·
    # −0.16 vs 790 · +0.48 (p 0.049) · 2024-06 → 2026-11 429 · 50 % · +0.26 vs +1.15 (p 0.001) · worse in 11 of 13 half-years · B28 13 · +0.46 vs +1.31.
    # Skipping: unseen +0.108 → +0.134 %/day, 2024–26 +0.917 → +0.875, all years +0.420 → +0.420; max DD −49.4 → −44.8. BELOW the locked filter
    # bar: old tops are breakeven (+0.11 over all years), not negative → declared override for the smaller drawdown. Unreadable → fail-open
    # (EXH_OLD_TOP_UNREAD); WIDE and NOSPOT never blocked (not studied).
    # 🔒 Revert alert (scripts/scout_exh_old_top_832.py): first 20 priced skips on ≥ 8 days, mean > 0 ∧ ≥ the kept EXH fills' mean → REVERT ALERT.
    exhaustion_old_top_block_enabled: bool = False
    exhaustion_old_top_max_age_h: float = 0.75      # block when the 24 h high is OLDER than this many hours (strict; 0.75 = 45 min; never refit)
    # 🏔 the bigger size on FRESH tops (≤ the cut above): exhaustion_invest_mult × this. OFF — the operator decides once 20 live fresh-top fills are
    # positive overall. Skip + 1.25× in the same study: unseen +0.108 → +0.159 %/day · 2024–26 +0.917 → +1.069 (max DD −44.2).
    exhaustion_fresh_top_size_enabled: bool = False
    exhaustion_fresh_top_size_mult: float = 1.25
    # 🧨 (DECISION_LOG 838, operator 2026-12-26 "yes, build it", DECLARED OVERRIDE, LIVE) EXH_SQUEEZE — no FRENZY-universe EXHAUSTION_SHORT entry when
    # the coin's last SETTLED funding ≤ the first cut AND its open interest ÷ 24 h volume ≤ the second AND it rose over the last hour: the shorts are
    # crowded, pay heavily and the price still rises = the squeeze is running, not exhausted. = the DL 674 line EXH_SQUEEZE_RISING, cuts unchanged.
    # Evidence (reports/EXH_WATCH_COMBO_2026-12-26.md; today's rules + exit + funding): 2024-06 → 2026-11 18 · 28 % · −3.14 vs +1.21 (0.875 → 0.914
    # %/day) · 2020-09 → 2024-05 9 · 22 % · −2.69 vs +0.51 (0.134 → 0.144) · B28 2 · both won at today's exit (1.136 → 0.962). About 7 a year. The cell
    # was found on most of this data (2 trades never used before, both lost) and the older years hold 9 < 15 → declared override. Unreadable →
    # fail-open (EXH_SQUEEZE_UNREAD); WIDE and NOSPOT never blocked.
    # 🔒 Alert (scripts/scout_exh_squeeze_838.py): the first 5 priced skips, Σ > 0 (funding included) → tell the operator, who decides.
    exhaustion_squeeze_block_enabled: bool = False
    exhaustion_squeeze_funding_max_pct: float = -1.5   # % per settlement; at or below = crowded shorts
    exhaustion_squeeze_oivol_max: float = 0.075        # open interest ÷ 24 h volume; at or below
    # 🐂 (DECISION_LOG 865, operator 2026-12-28 "yes, build the EXH rally filter", DECLARED OVERRIDE, LIVE) EXH_RALLY — no FRENZY-universe EXHAUSTION_SHORT
    # entry while BTC is in a rally (7 days ≥ +5 % ∧ ≤ 5 % under its 90-day high ∧ 1h close > EMA50(1h) ∧ daily EMA50 > EMA200) UNLESS the coin's top
    # traders turn against it (account long/short ratio down more than 0.05 in 30 min). Evidence (reports/ALL_MARKETS_READINESS_2026-12-28.md, re-priced with this
    # code): skipped 142 · 39 % · −0.64 (2023-25 −0.44, 2025-26 −1.16) vs 110 kept in rallies · +1.37; EXH 2025-02 → 2026-11 1,005 · +1.21 → 966 · +1.31,
    # 2023-07 → 2025-02 524 · +1.01 → 421 · +1.37; whole account +2.70 / −57 → +2.74 / −53 and +1.02 / −34 → +1.06 / −25; B28 and live: no trade in a
    # rally. Weak points: luck 6.6 %, a small gap on refused signals, and the result depends on how old the ratio row is (row 5 min younger: skipped
    # 188 · −0.10 vs +1.44) → the study's row age is kept.
    # Unreadable → fail-open (EXH_RALLY_UNREAD); WIDE and NOSPOT never blocked.
    # 🔒 Alert (scripts/scout_exh_rally_865.py): the first 5 priced skips, Σ > 0 (funding included) → tell the operator, who decides.
    exhaustion_rally_block_enabled: bool = False
    exhaustion_rally_btc_7d_min_pct: float = 5.0       # BTC's 7-day change, %; at or above
    exhaustion_rally_btc_off90_max_pct: float = 5.0    # BTC at most this % under its 90-day high
    exhaustion_rally_acct_chg_min: float = -0.05       # 30-min change of the top-trader account ratio; at or above = not turning
    # 🔄 (DECISION_LOG 868, operator 2026-12-28 "yes, build the EXH reversal filter", DECLARED OVERRIDE, LIVE) EXH_REVERSAL — no FRENZY-universe
    # EXHAUSTION_SHORT entry while the market turns up with force: the bearish share fell ≥ 5 points in 60 min ∧ BTC up ≥ 0.25 % over its last 4 closed
    # 1h bars ∧ BTC 1h ATR(14) ≥ 0.75 % of price. Evidence (reports/EXH_BEAR_DIRECTION_2026-12-28.md): skipped 132 · 34 % · −1.09 vs +1.09, negative in
    # 2020-23 / 2023-25 / 2025-26, 111 days, each leg needed; B28 8 · 38 % · −1.45 vs +1.69; on top of EXH_RALLY the whole account +2.74 → +2.76 and
    # +1.06 → +1.10 %/day. Weak points: small account gain, signals other filters refused show no gap (62 · +0.17 vs +0.15), fades at a looser ATR cut.
    # Unreadable → fail-open (EXH_REVERSAL_UNREAD); WIDE and NOSPOT never blocked.
    # 🔒 Alert (scripts/scout_exh_reversal_868.py): the first 5 priced skips, Σ > 0 (funding included) → tell the operator, who decides.
    exhaustion_reversal_block_enabled: bool = False
    exhaustion_reversal_bear_drop_min: float = 5.0       # points the bearish share fell in 60 min; at or above
    exhaustion_reversal_btc_4h_min_pct: float = 0.25     # BTC's change over its last 4 closed 1h bars, %; at or above
    exhaustion_reversal_btc_atr1h_min_pct: float = 0.75  # BTC's 1h ATR(14), % of price; at or above
    # 🪫🌐 2026-11-18 EXHAUSTION WIDE universe (DECISION_LOG 585 — operator-approved PAPER run, DECLARED OVERRIDE: reports/LEADS_DEEP_2026-11-18.md
    # L4 stamped OBSERVE — it fails B1, 3 of 7 half-years < 0 after DL 582; the frozen cell is the plateau PEAK → 30–50 % haircut). An EXTENSION of
    # EXHAUSTION_SHORT, not a new sleeve: its own detector also tracks spikes by the SAME bar rule at a volume multiple ≥ this (15×, not 20×) on
    # coins with 24 h quote volume ≥ exhaustion_wide_min_vol_usd ($5M, not $20M); a FRENZY-flagged episode is always universe 'FRENZY'
    # (entry_exh_universe). Everything else is EXHAUSTION's rule, filter (DL 582) and exit (DL 579). Evidence (L4, 2023-07 → 2026-11, the
    # walk slip model): ADDED kept by DL 582 939 trades · 0.8/day · 38.7 % WR · +0.55 %/trade · +0.20 at 0.20 % slip · best-5 %-out +0.06 ·
    # Kelly floor +0.028; plateau 9/9 cells > 0 with DL 582; union DCR +0.382 → +0.450 %/day, max DD −22.0 → −25.1 %; old data 2022+ +0.57 (111).
    # 🔒 REVERT (scripts/scout_exh_wide_585.py, alert only, frozen once): the first 30 WIDE fills spanning ≥ 10 days → the one-sided 80 %
    # UPPER bound of their mean net (day-block bootstrap) < 0 → flag "switch exhaustion_wide_enabled off". Code default OFF; JSON ON.
    exhaustion_wide_enabled: bool = False
    exhaustion_wide_spike_vol_mult: float = 15.0   # WIDE spike: last-hour quote volume ≥ this × the pair's normal hour (FRENZY: frenzy_spike_vol_mult 20)
    exhaustion_wide_min_vol_usd: float = 5e6       # WIDE: 24 h quote volume floor at the signal (and for the WIDE read shortlist) — FRENZY: exhaustion_min_vol_usd
    # 🚫🔭 2026-12-11 NOSPOT_SHORT (DECISION_LOG 727 — operator-approved PAPER sleeve, "yes build it"; size operator 12-11: 0.5 inv × 0.25 lev, same as EXH, independent config; 12-17 DL 770: 0.2 inv = Flatbase's). Pure rules: services/nospot.py.
    # The EXHAUSTION signal on a coin EXH refuses with EXH_NO_SPOT (no Binance spot market; EXH's row + counter unchanged) is judged as its OWN short when
    # vol_decay ≥ exhaustion_vol_decay_min AND ≥ nospot_vol_decay_min (0.9685: the last hour still at its post-spike volume peak) AND the global long/short
    # ACCOUNT ratio rose over the last hour (glA_chg1h ≥ nospot_gla_chg1h_min, 0 %: the crowd is adding longs); 24 h volume ≥ the EXH universe floor, one position
    # per coin; NO SSC_OIVOL / BEAR80 / EARLY_SPIKE / CROWDED_SHORTS gate (the evidence never applied them). EXIT = EXHAUSTION's, read from the exhaustion_* fields
    # (no exit config of its own). Evidence reports/NOSPOT_CELL_2026-12-11.md: picked on 12 REAL in-sample setups (75 % · +3.71) · BACKTEST HOLDOUT 483 · 52.8 % ·
    # +0.90 (CI +0.34 … +1.46, luck p 0.006) · BTC-crash backtest ≈ breakeven (+0.09 on 49) · DESIGN Kelly@floor < 0 · capacity ≈ $8k / setup.
    # 🔒 ALERT-ONLY gates (scripts/scout_nospot_short_727.py): REVERT at the first 20 closed fills if WR ≤ 45 % or avg ≤ 0 · GO-LIVE READ at ≥ 30 fills on ≥ 8 days.
    # Runs only while exhaustion_short_enabled is on (it rides EXH's signal). Code default OFF; trading_config.json OFF since 2026-12-18 (DL 779, operator: first 8 fills 1 win · −3.85 % net; the 20-fill revert needs 9 of the next 12 to win, ≈ 7 % at a 50 % WR).
    nospot_short_enabled: bool = False
    nospot_invest_mult: float = 0.2               # absolute-assign margin share, its OWN field (never read from exhaustion_*) — 12-11 EXH's 0.5 → 0.2 = Flatbase's size (operator 12-17, DL 770: batch 6 fills · 17 % WR · −3.43 %, today's stack 4 · −2.71)
    nospot_lev_mult: float = 0.25                 # × the STRONG_BUY leverage (20 × 0.25 = 5×); a fill holds a bot slot
    nospot_vol_decay_min: float = 0.9685          # KEEP when vol_decay ≥ this (the cell's frozen cut; on top of exhaustion_vol_decay_min)
    nospot_gla_chg1h_min: float = 0.0             # KEEP when the global long/short account ratio's 1 h % change ≥ this (unreadable → no trade)
    # 📉 (DECISION_LOG 761, operator 2026-12-14 "apply it to non spot too !", DECLARED OVERRIDE, PAPER) NOSPOT_DD_BTCRSI — EXH's DL 760 block on NOSPOT:
    # no NOSPOT_SHORT entry while BTC is ≤ exhaustion_ddrsi_btc_dd_max_pct under its 30-day high AND BTC's closed-bar 5m RSI ≥ exhaustion_ddrsi_btc_rsi_min
    # (the SAME cuts — one place), both universes. Evidence BELOW the bar (reports/DIST_NOSPOT_DD_BTCRSI_2D_2026-12-14.md, PREREG Addendum 1): backtest
    # 543 NOSPOT fills, zone 14 · 43 % · −0.31 vs +0.94 (15 needed — "too few to judge"), DCR +0.244 → +0.247, max DD unchanged, 3 / 6 legs;
    # RSI ≥ 55 sensitivity 24 · −1.04; B30 2 zone fills both lost (−4.86). Unreadable → fail-open (NOSPOT_DD_BTCRSI_UNREAD).
    # 🔒 Revert alert (scripts/scout_nospot_ddrsi_761.py): the first 10 priced blocked signals Σ net > 0 → REVERT ALERT (operator decides) · else KEEP.
    nospot_ddrsi_block_enabled: bool = False
    # 🔁💰 2026-12-01 ENCORE_LONG (DECISION_LOG 677 — operator-approved PAPER run, DECLARED OVERRIDE). Pure rules: services/encore.py. A WILLY_HT setup (bought, or
    # refused by HT's own filters) that touched +6 net before −4 and then closes a 5m candle ≥ +10 % above HT's entry is bought AGAIN as its own sleeve when the coin
    # traded ≥ $130M in 24 h and is not in the CHURN zone (market buys ≤ 50.3 % ∧ 24 h volume > 1.613 × its week). −10 net stop, 5 × ATR(1h) trail, 5 days; the
    # open-interest exit (−8 % / 4 h once the best gain ≥ +100 %) is OFF, shadow-stamped (operator 12-01). Evidence reports/ENCORE_OOS_2026-12-01.md · ENCORE_FINAL_2026-12-01.csv (turnover ≥ 1, this exit, one position per coin): 2025–26 109 · 33 % ·
    # +10.4 (without best 3 +4.7; in-sample) · 2021-12 → 2024-12 48 · 50 % · +6.5 (+3.3; optimistic — CHURN was confirmed on those rows, first unseen look 54 · +5.0,
    # +2.1) · + unknown supply 158 · +2.4 (+0.7). FAILS: the first unseen read was MIXED (wider group: bootstrap 0.74–0.90), CHURN p 0.30 on the HT-like group alone,
    # 2024 ≈ 0 or negative before the skip, giants carry it, losing streaks ≥ 10. 🔒 REVERT (alert only, services.encore.revert_gate):
    # average ≤ 0 at 15 fills, or Σ ≤ −60 % earlier → operator review. Code default OFF; trading_config.json ON.
    encore_long_enabled: bool = False
    encore_include_refused: bool = True             # also the setups HT's own filters refused (tagged REFUSED, judged apart)
    encore_up_pct: float = 10.0                     # the 5m close above HT's entry that buys
    encore_min_vol_usd: float = 130e6               # 24 h quote volume floor at the decision
    encore_churn_taker_max: float = 0.503           # CHURN skip: 24 h market-buy share ≤ this (0 = skip rule off) …
    encore_churn_vol_mult: float = 1.613            # … AND 24 h volume > this × its 7-day daily mean
    encore_stop_pct: float = 10.0                   # net stop
    encore_atr_trail_mult: float = 5.0              # × ATR(1h) below the best price
    encore_oi_exit_min_gain_pct: float = 100.0      # the open-interest exit is read once the best gain reached this
    encore_oi_exit_drop_pct: float = 0.0            # open interest (coins) down ≥ this % in 4 h → exit; 0 = OFF (operator 12-01: shadow only, "we want to catch the EVAAs")
    encore_max_hold_hours: float = 120.0
    # 🫗 (DL 689, operator 12-03 after RIVER +62 → +6, DECLARED OVERRIDE, PAPER) buyers-fade exit: once the best gain ≥ this %, sell on a 15m close when the best
    # high is ≤ 15 min old, the close is above the close 12 h earlier and net market buying of the last 4 h < half of the 4 h before (> 0) — the DL 677 frozen cell
    # cvd_div@30, confirmed on 2021–24 unseen (+0.53, p 0.05). Live-rule cohort (R ≥ 1, CHURN skip): 2025–26 109 +10.40 → +11.65 (w/o best 3 +4.67 → +6.40, DCR
    # +0.84 → +1.12 %/day, 8 fires 7 helped), 2021–24 48 +6.52 → +6.76 (4 fires 3 helped); RIVER +6.7 → +51.3. 0 = OFF (the 5 × ATR trail alone, DL 677).
    # 🔒 REVERT alert (scripts/scout_encore_fade_689.py): first 5 fires Σ (booked − today's trail on the same path) < 0, or one fire cutting > 30 points → operator review.
    encore_fade_exit_min_gain_pct: float = 30.0
    # 🕐 (DL 848, operator 12-27 "yes, build it", LIVE, DECLARED OVERRIDE) hourly EMA exit: a trade whose price is under its entry is sold at market when an hourly
    # candle closes below the EMA of this many hours (and below the entry); the −10 stop stays. Never sells a trade in profit. 151 backtest trades (per trade,
    # 2021–24 / 2025 / 2026): +6.69 / +5.79 / +21.40 → +7.10 / +6.21 / +22.20, max DD −38 / −43 / −53 → −24 / −43 / −36 %, 50 trades change (43 better, 7 worse),
    # 23 of 24 giants kept; the one cell of 15 that passed the frozen rule, P(gain ≤ 0) 0.10, EMA 13 … 50 all positive (reports/ENCORE_STOP_2026-12-27.md).
    # B28 +3.64 → +5.66 (7 trades, 2 change). 0 = OFF.
    # 🔒 REVERT alert (scripts/scout_encore_long_677.py): first 5 such sales Σ (sale − the exit without this rule, same path) < 0, or one cutting > 30 points → review.
    encore_ema_exit_hours: float = 20.0
    # 🌋 (DECISION_LOG 693, operator 12-09 at the B28 review: "entering LONG during a crash makes no sense at all" · "yes build it"; DECLARED OVERRIDE, PAPER)
    # MARKET_CRASH long guard (services/market_crash.py): no NEW FRENZY_WILLY / FRENZY_WILLY_HT / ENCORE_LONG entry while ① BTC ≥ drop % under its
    # `hours` high ∧ ② BTC 1h close < its 1h EMA`ema` ∧ ③ BTC daily EMA50 < EMA200 ∧ (④ BTC 24 h vol ≥ panic × its 30-day median ∨ ⑤ ETH ≥ eth_drop % under its
    # 24 h high) — closed bars only; unreadable → fail-open (counted MARKET_CRASH_UNREAD). Evidence: ON 1.8 % of hours, 34 windows since 2025-11; blocked HT
    # backtest 2025–26 6 · 33 % · −0.74 · HT real 8 · 0 % · −3.96 · WILLY real 6 · −1.01 · ENCORE real 2 · −10.18 (WILLY's old-exit backtest disagrees, +0.49);
    # B28 all longs +2.00 → +4.05 %/day, max DD −28.7 → −3.7 % (in-sample). 🔒 Alert (scripts/scout_market_crash_693.py): over the first 8 crash windows
    # with priced blocked setups, Σ > 0 with > half the windows positive → operator review. Shorts and open positions untouched.
    market_crash_guard_enabled: bool = True
    market_crash_btc_drop_pct: float = 5.0
    market_crash_drop_hours: float = 24.0
    market_crash_btc_ema: float = 50.0
    market_crash_panic_mult: float = 2.0
    market_crash_eth_drop_pct: float = 5.0
    encore_invest_mult: float = 0.5                 # 📉 DL 853 operator 12-27 (LIVE; 0.75 from DL 783, 0.5 from DL 751, 0.3 from DL 681, 0.2 from DL 677): 0.5 × 5× (notional ≈ 61 % of the account, a −10 stop ≈ 6.1 %; 0.75: 9.1 %); on the DL 848 exit, 151 backtest re-buys: 0.75 +0.57 %/day, max DD −52 % → 0.5 +0.43 / −38. DL 783: backtest 2025–26 at 0.75 × 5×: +0.99 %/day, max DD −54 %, worst day −18.5 % (0.5: +0.77 / −39 / −12); leverage kept at 5× (8× puts liquidation ≈ 1.5 pts past the −10 stop, DL 716 cap 7.7×)
    encore_lev_mult: float = 0.25
    # 🔁🩳 2026-12-29 ENCORE_SHORT (DECISION_LOG 870 — operator "yes, build Short ENCORE", LIVE). Pure rules: services/encore_short.py. After an EXHAUSTION_SHORT
    # closed at its take profit: the first 5m candle within 24 h that closes ≥ down % below EXHAUSTION's entry → SHORT again when the coin pumped off a FLAT base
    # (5m closes 10 to 4 days before, or the 3 days before the pump: range ≤ 25 % and the price still ≥ 30 % above the median), BTC is not up over 4 closed hours
    # and the 24 h volume is ≥ $20M. +10 % net take profit (resting maker limit, switch resting_tp_exhaustion_enabled) / −10 % net stop / 5 days.
    # Evidence reports/SHORT_ENCORE2_2026-12-29.md (1m exits, all costs): 132 · 64 % · +2.56 (2020–mid 23 +4.41 · mid 23–24 +2.50 · 2025–26 +2.10); whole account
    # 2025–26 +2.76 → +2.90 %/day, 2023–25 +1.10 → +1.16, same drawdowns. In-sample candle / base / exit → plan on +1.5–2 %.
    # 🔒 Alert only: the first 10 closed trades average < 0 → full review (scripts/scout_encore_short_870.py).
    encore_short_enabled: bool = False
    encore_short_down_pct: float = 10.0             # the 5m close below EXHAUSTION's entry that sells (= 4 points past its 6 % target)
    encore_short_base_range_max_pct: float = 25.0   # flat base: highest ÷ lowest 5m close of the window
    encore_short_base_above_min_pct: float = 30.0   # the price is still at least this far above the base's median
    encore_short_btc4h_max_pct: float = 0.0         # BTC change over the last 4 closed hours ≤ this (unreadable → no trade)
    encore_short_min_vol_usd: float = 20e6          # 24 h quote volume floor
    encore_short_tp_pct: float = 10.0               # net take profit
    encore_short_stop_pct: float = 10.0             # net stop
    encore_short_max_hold_hours: float = 120.0
    encore_short_invest_mult: float = 0.5           # 0.5 × 5×, as ENCORE_LONG: a stop ≈ 6.1 % of the account (Kelly at the WR floor 57 % vs breakeven 51 %)
    encore_short_lev_mult: float = 0.25
    # 📉 2026-11-18 DISTRIBUTION_SHORT (DECISION_LOG 586 — operator-approved PAPER run, DECLARED OVERRIDE: reports/LEADS_DEEP_2026-11-18.md L1
    # stamped OBSERVE — fails B1 (26-H1 −0.01), B2 best-5 %-out −0.08 and B4 Kelly −0.010 at T5A). Pure rules: services/distribution.py.
    # On a FRENZY-universe coin tracked by EXHAUSTION (≤ 72 h after the spike, 24 h quote volume ≥ $20M): a CLOSED red 15m candle whose quote
    # volume is ≥ distribution_vsw_vol_mult × the mean of the 20 candles before it (the study's VSW15) while the TOP-TRADER POSITION long/short
    # ratio fell by ≥ 0.01097 over 4 h (metrics sum_toptrader_long_short_ratio = /futures/data/topLongShortPositionRatio, rows ≤ T − 5 min)
    # → SHORT at market. Exit B (operator) = EXHAUSTION's live exit: TP min(20 × ATR15, 10 %) resting maker · SL min(1.5 × ATR15, 6 %) · 24 h.
    # Evidence (L1, 2023-07 → 2026-11): 4,811 trades · 3.9/day · +0.17 %/trade at T5A; at Exit B 4,649 · 35.6 % WR · +0.30 · Kelly floor
    # +0.0016; plateau 15/15 cells > 0; contrast VSW while positions RISE −0.36; 2023-H1 (new data) +0.36. 🔒 REVERT
    # (scripts/scout_distribution_586.py, alert only, frozen once): first 30 fills spanning ≥ 10 days → the one-sided 80 % UPPER bound of the
    # mean net (day-block bootstrap) < 0 → flag OFF. Code default OFF; trading_config.json ON.
    distribution_short_enabled: bool = False
    distribution_pos_chg_4h_max: float = -0.01097   # top-trader position L/S ratio change over 4 h must be ≤ this (the frozen L1 cell)
    distribution_vsw_vol_mult: float = 5.0          # VSW15: the red 15m candle's quote volume ≥ this × the mean of the 20 candles before it
    distribution_min_vol_usd: float = 20e6          # 24 h quote volume at the signal (the study's pool floor)
    distribution_max_hours_after_spike: float = 72.0   # the signal candle closes ≤ this long after the spike candle (the study's window; ≤ 100)
    distribution_tp_atr_mult: float = 20.0          # Exit B = EXHAUSTION's live exit (DL 579): TP min(this × ATR15 %, cap) below the fill
    distribution_tp_cap_pct: float = 10.0
    # 🧱 THE 24 h FLOOR TARGET (DECISION_LOG 829, operator 12-24, DECLARED OVERRIDE — "i want at least 5% above the floor"): the TP never sits
    # closer than distribution_tp_floor_margin_pct above the lowest price of the 24 h before the entry (96 closed 15m candles, the signal candle
    # included); a signal with < distribution_tp_floor_min_room_pct of room down to that line is not traded (DIST_FLOOR_ROOM). Evidence: NOT a
    # proven gain — backtest 1,483 → 1,461 fills, +0.658 → +0.645 %/day, max DD −59 → −61 %; B28 real ticks +0.262 → +0.408 %/day, all from
    # one trade. It buys reachable targets (a target under the line was hit 19 % of the time vs 39 % for the rest). Reconsider after 10 live
    # trades with a lowered target (read by hand vs the Exit B target; alert only). Code default OFF; JSON ON.
    distribution_tp_floor_enabled: bool = False
    distribution_tp_floor_margin_pct: float = 5.0
    distribution_tp_floor_min_room_pct: float = 2.0
    distribution_sl_atr_mult: float = 1.5           # SL min(this × ATR15 %, cap) above the fill
    distribution_sl_cap_pct: float = 6.0
    distribution_max_hold_hours: float = 24.0
    # 📈 SIZE (OPERATOR-DECLARED 11-18): operator 11-18 chose 0.5 × 5× WITH the RSI1h filter (below); on the kept cohort at 0.61 × equity the
    # history shows max DD −65 %, worst day −22 %, Kelly/day +0.056; in-sample Kelly notional 1.15 × / 0.71 × (30 % haircut) / 0.43 × (50 %
    # haircut) (reports/DIST_WL_2026-11-18.md). Unfiltered L1 fills at Exit B: Kelly at the 95 % Wilson WR floor +0.0016; per-stop % equity =
    # stop × 0.61 = 2.2 % at the median stop (3.67 %), 3.7 % at the 6 % cap.
    distribution_invest_mult: float = 0.5           # JSON 0.5 again since DECISION_LOG 807 (0.75 × 8× ran with the trail below, 12-19 → 12-22)
    distribution_lev_mult: float = 0.25             # × the STRONG_BUY leverage (20 × 0.25 = 5×; JSON 0.4 = 8× 12-19 → 12-22 only, DL 792 → 807); a fill holds a bot slot (only the shared book binds)
    # ↩ ROLLED BACK 2026-12-22 (DECISION_LOG 807, operator): JSON false → Exit B. The 1m replica behind DL 792 could not arm and sell inside one
    # minute: real ticks −0.35 %/fill (31 fills), worst-order backtest −0.30 (0 / 7 half-years) — reports/DIST_EXIT_REDO_2026-12-22.md.
    # 🪢 DIST TRAIL (DECISION_LOG 792, operator 12-19 "build it", DECLARED OVERRIDE in PAPER — reports/DIST_TRAIL_HT_2026-12-19.md): a NEW
    # DISTRIBUTION_SHORT fill (switch on, entry ATR stamp readable) stores k on the row (distribution_trail_k) and runs the momentum-long trail
    # mirrored for a short instead of Exit B's TP: no take profit (no resting limit) · arms once its best net P&L ≥ distribution_trail_arm_pct ·
    # line = max(best − k × entry_atr_pct, distribution_trail_floor_pct) net → DIST_TRAIL (market exit) when P&L ≤ line · its own price stop
    # (row's entry_dist_sl_pct) and 24 h unchanged. Rows opened before / without k keep Exit B. Evidence: whole-account backtest book
    # (2025-02 → 2026-11, 4 positions) +2.78 → +3.21 %/day, max DD −64 → −55 %; batch +6.24 → +7.11 %/day, worst day −23.8 → −19.9 % — at
    # HT size (0.75 × 8×). FAILS two pre-registered legs (equal-risk half-years 3 / 7; depth fills the full HT notional on 19 % of DIST fills
    # at a $10k account — the entry depth guard shrinks the rest) and was framed after the DIST-alone read (30–50 % haircut). 🔒 REVERT (alert
    # only, scripts/scout_dist_trail_792.py, frozen once): the first 20 trail fills on ≥ 8 UTC days, booked − the Exit B walk on the same
    # path: one-sided 90 % UPPER bound of the mean Δ (day-block bootstrap) < 0 → flag REVERT (operator decides). Code default OFF.
    distribution_trail_enabled: bool = False
    distribution_trail_arm_pct: float = 0.40        # arms once the best net P&L ≥ this % (momentum-long runner arm)
    distribution_trail_atr_mult: float = 1.0        # line = best − this × entry_atr_pct (the fill's 5m ATR %)
    distribution_trail_floor_pct: float = 0.10      # once armed the line never sits below this net % (0 ≤ floor < arm)
    # 🔒 RSI1h ENTRY FILTER (DECISION_LOG 586, operator 11-18, DECLARED OVERRIDE — reports/DIST_WL_2026-11-18.md): KEEP a DISTRIBUTION signal only
    # when the 1h RSI(14) at entry (the last closed 1h bar; = entry_dist_rsi1h) ≥ this; unreadable → BLOCKED (DIST_RSI1H_UNREAD, fail-closed).
    # Evidence: DESIGN +1.05 vs base +0.38 · HOLDOUT kept +0.79 vs blocked −0.00 (Δ +0.53, 95 % CI +0.20…+0.86) · 7/7 half-years · both BTC
    # regimes · +0.63 at 0.20 % slip · mechanism = entry (NEVER_WORKED 6 % vs 14 %); ≈ 1.3 trades/day (1,548 of 4,649). FAILS: the family-wise
    # null (t 3.24 vs 5.62) and the expectancy bar (the blocked side is breakeven, +0.01, upper bound +0.18 — not a loser). 🔒 REVERT (alert
    # only, scripts/scout_distribution_586.py, frozen once): ≥ 60 kept fills over ≥ 10 days mean net ≤ +0.30 → flag disarm / review · ≥ 30
    # blocked signals over ≥ 10 days priced with Exit B: one-sided 80 % lower bound > +0.30 → flag "blocks winners". Code + JSON 74.07 (review I1: a missing / invalid value keeps the cut); OFF only by an explicit 0.
    distribution_rsi1h_min: float = 74.07
    # 📉🌡 2026-11-27 DIST_CRASH_FUNDING (DECISION_LOG 651 — operator "yes build it"; passes the locked Pattern-C bar): BLOCK a DIST signal
    # (after the RSI1h filter) when BTC's last closed daily close is ≤ distribution_crash_btc_dd_pct (−20 %) below the max daily high of the
    # 30 closed days ending with it AND the coin's funding at the decision ≥ distribution_crash_funding_min (+0.005 %: longs still pay). Evidence
    # reports/DIST_DEEP_DIVE_2026-11-27.md: backtest blocked 43 · 23 % (BE 35.6 %) · −2.01 %/fill, DESIGN −2.30 / HOLDOUT −2.00, 8 / 9 crash
    # episodes negative, family-wise luck p 0.026, sleeve DCR 0.56 → 0.61 %/day, max DD −61.9 → −56.9 %; live batch 11-19 → 11-27 (out of
    # sample): 4 blocked, all losers (−5.65 avg), kept 6 · +2.08 %/fill. BTC drawdown unreadable → trade; crash known + funding unreadable after the retry / ≤ 1 h cache → BLOCKED fail-closed (both counted DIST_CRASH_FUNDING_UNREAD, DL 770). 🔒 REVERT
    # (scripts/scout_dist_crash_funding_651.py, alert only, frozen once): the first 15 priced blocked signals on ≥ 3 UTC days, Exit B →
    # blocked mean ≥ 0 → flag REVERT. Code default OFF; trading_config.json ON.
    distribution_crash_funding_block_enabled: bool = False
    distribution_crash_btc_dd_pct: float = -20.0       # BTC % below its 30-day high at or under which the crash state holds
    distribution_crash_funding_min: float = 0.00005    # block when the coin's funding (fraction per settlement) is AT or ABOVE this
    # 🔥 DIST_HOT_SMALL (DECISION_LOG 835, operator 12-25 "yes, build it", DECLARED OVERRIDE): no DIST short when the 1h RSI ≥
    # distribution_hot_small_rsi1h_min AND the red signal candle fell less than |distribution_hot_small_red_pct| (exactly −3 % trades): the coin
    # is still going straight up. Evidence: backtest 19 of 1,456 fills · 26 % · −1.96 (before 2026 7 · +0.58, 2026 12 · −3.44), +0.543 →
    # +0.564 %/day; B28 one fill (MEME −6.2), +0.315 → +0.429; the same RSI with a bigger candle 17 · +2.30. P(blocked mean < 0) 0.90, worse
    # than the kept side 0.97. Two watch-list cuts combined AFTER seeing the data → not a proven filter. 🔒 ALERT (scripts/
    # scout_dist_hot_small_835.py, frozen once): the first 5 priced blocked signals, Σ net > 0 → tell the operator. Code default OFF; JSON ON.
    distribution_hot_small_block_enabled: bool = False
    distribution_hot_small_rsi1h_min: float = 95.0
    distribution_hot_small_red_pct: float = -3.0
    # 🫥 DIST_FLAT_BTC (DECISION_LOG 849, operator 12-27 "yes, build the DIST filter", DECLARED OVERRIDE): no DIST short when BTC has no trend (1h
    # ADX ≤ distribution_flat_btc_adx1h_max) AND ETH's 24 h move ≤ distribution_flat_btc_eth24h_max_pct. Evidence: backtest 130 of 1,431 fills ·
    # 28 % · −1.20 (2023-24 −1.08, 2025 −2.07, 2026 −0.34), +0.60 → +0.69 %/day, DD −58 → −50; B28 27 → 25 fills, +0.67 → +0.86; live 7 → 5,
    # +0.66 → +1.68 (4 skipped, 4 lost). Weak points: found in a wide search, the ADX side fades at 22-25, separate signals −0.23 vs +0.04.
    # 🔒 ALERT (scripts/scout_dist_flat_btc_849.py, frozen once): the first 5 priced blocked signals, Σ net > 0 → tell the operator.
    distribution_flat_btc_block_enabled: bool = False
    distribution_flat_btc_adx1h_max: float = 20.0
    distribution_flat_btc_eth24h_max_pct: float = -0.5
    # 🎯 2026-10-15 RESTING TAKE-PROFIT (DECISION_LOG 296, operator-armed DECLARED EXCEPTION — below the usual evidence bar): a reduce-only,
    # post-only (GTX) LIMIT rests on Binance at the price that books the SAME net TP with the MAKER exit fee (services/resting_tp.py +
    # exec_shadow.resting_tp_price). Evidence: live TP give-back 4/4 (WILLY ZK +1.12 / BLUR +1.09 / RLC +1.08 vs +1.25, LITE DEEP +2.80 vs
    # +3 → −0.13…−0.22); the 295 shadow on the live export: all 4 would have filled at the target. N = 4 live TPs; the tick study's Q1 was
    # a wash on prints (queue / partial fills are only measurable live). While a resting TP is alive the software TP is the SAFETY NET only:
    # it fires once the price has been ≥ resting_tp_through_ticks ticks THROUGH the limit for ≥ resting_tp_grace_s (cancel → market-close the
    # rest → blended booking). Every other exit cancels the limit first. Paper = live: paper books at the limit (maker fee) only when the
    # price trades ≥ 1 tick through it. OFF = paper and live exactly as before.
    # 🔒 REVERT per sleeve (switch OFF): after 15 armed WILLY TPs (LITE: 10), mean booked TP net % ≤ the 295-style market counterfactual,
    # OR any booked resting-TP close shows an accounting mismatch vs Binance.
    resting_tp_willy_enabled: bool = True         # FRENZY_WILLY (operator 2026-10-15: armed)
    resting_tp_lite_enabled: bool = True          # FRENZY_LITE (operator 2026-10-15: armed; none while frenzy_lock_arm_pct > 0 — no fixed TP then)
    resting_tp_lite_retry_enabled: bool = True    # 🔁 FRENZY_LITE_RETRY (DECISION_LOG 316): LITE's resting TP, own switch for attribution (same revert gate as LITE's)
    # 🎯 2026-10-19 (DECISION_LOG 310, operator "do it"): the same resting limit for EVERY fixed take-profit line. Evidence: AGT MANUAL FIXED
    # +2 (10-19, 10×, $5k notional) — software TP on the +2.00 touch, market sell filled 0.61 % lower → +1.38 booked; post-296 WILLY/LITE maker
    # fills booked the target exactly (ZIL +1.27, DUSK +2.00, AVA +2.02) vs the pre-296 taker give-back 0.08–0.22. Target read from the ROW
    # (services/resting_tp.rtp_row_target) — restart-proof; an operator TP edit re-prices at once (withdraw → place), a switch away from a fixed
    # TP withdraws. 🔒 REVERT per switch: after 10 armed fills, mean booked TP net % ≤ the market counterfactual, or any accounting mismatch vs Binance.
    resting_tp_manual_enabled: bool = True        # MANUAL trades in FIXED or FLOOR mode with a TP > 0 (MANUAL_TP; FRENZY / BULLRUN / MOMENTUM = none)
    resting_tp_override_enabled: bool = True      # a bot trade whose exit the operator overrode with a TP > 0 (OVERRIDE_TP; an override with no TP = none)
    resting_tp_frenzy_long_enabled: bool = True   # FRENZY_LONG (fixed frenzy_tp_pct; none while frenzy_lock_arm_pct > 0) — never FRENZY_WIDE (off)
    resting_tp_flatbase_enabled: bool = True      # 🩳 FLATBASE_SHORT (DECISION_LOG 348): its −8 % price TP rests as a maker limit (the study's TP level; own switch)
    resting_tp_exhaustion_enabled: bool = True    # 🪫 EXHAUSTION_SHORT (DECISION_LOG 578): its min(3 × ATR, 5 %) price TP rests as a maker limit (the study's maker TP)
    resting_tp_distribution_enabled: bool = True  # 📉 DISTRIBUTION_SHORT (DECISION_LOG 586): its min(20 × ATR, 10 %) price TP rests as a maker limit (Exit B)
    resting_tp_flip_fan_enabled: bool = False     # 🎯 FAN flip fixed TP (DECISION_LOG 563): the row's flip_fan_tp_pct rests as a reduce-only post-only maker limit; off → the software TP closes at market
    resting_tp_grace_s: float = 3.0               # safety net: seconds the price must stay through the limit (0–60)
    resting_tp_through_ticks: int = 2             # safety net: ticks THROUGH the limit (1–50)
    # ⏰ 2026-10-15 WILLY LATE TAKE-PROFIT (DECISION_LOG 297, operator-armed DECLARED EXCEPTION — reports/WILLY_DURATION_30MIN_RESTUDY_2026-10-15.md
    # finds NO candidate): a FRENZY_WILLY order aged ≥ frenzy_willy_late_tp_minutes takes profit at frenzy_willy_late_tp_pct net (WILLY_LATE_TP)
    # instead of the WILLY TP; stop −4 / time cap 90 unchanged. Evidence: 2026 tick backtest +0.025 %/fill (P 0.85, 617) · 2025 −0.016 (P 0.20,
    # 899) · 2026-H2 ≈ 0 · master B19–B21 2 rescued / 0 killed · live DUSK would have exited +0.25 vs −3.43. With a resting TP alive the +1.25
    # limit is swapped for a late limit at the late minute (cancel first; already through → market now). ≤ 0 (either) = off = today's exit.
    # 🔒 ROLLBACK: day-2 operational review (any correctness error) · first 5 changed trades (WILLY open at the late minute) < −6 points net vs
    # the old +1.25/−4/90 exit · or the first 10 changed trades on ≥ 5 days net < 0.
    frenzy_willy_late_tp_minutes: float = 30.0    # order age (minutes since the fill) from which the late TP applies (≤ 0 = off)
    frenzy_willy_late_tp_pct: float = 0.25        # late take profit, net % (≤ 0 = off; must be below frenzy_willy_tp_pct)
    # 🎲² 2026-10-23 WILLY EXIT V2 (DECISION_LOG 356) → 🎲²ᵇ V2b (DECISION_LOG 358, operator: the profit floor REMOVED — no off switch kept;
    # services/frenzy.py frenzy_willy_high_target). FRENZY_WILLY + FRENZY_WILLY_HT. Decided ONCE at entry, stored on the row:
    #  TP = max(frenzy_willy_tp_pct, min(frenzy_willy_high_tp_max_pct, the NET % at spike high × (1 − frenzy_willy_high_k_pct %))) (maker exit);
    #  stop −frenzy_willy_stop_pct throughout · the late TP (frenzy_willy_late_tp_*) for every order · time cap. Switch off → TP +1.25 (pre-356).
    # Evidence: reports/WILLY_HIGHTARGET_2026-10-23.md variant H1_k1 (= this exact exit): backtest 2026 Δ vs the +1.25 exit +0.10 %/fill
    # [−0.03, +0.24] (3/4 halves), master +0.24, live +0.07 — vs WITH the floor: backtest −0.03 (F 1.0) / +0.02 (F 0.5), live negative at every F.
    # The study's BTC-falling −2.5 stop was NOT shipped (backtest 2026 Δ −0.003; WILLY_BTC1H gate governs the falling side).
    # 🔒 FROZEN gates (scripts/scout_willy_exit_v2.py, verdict persisted, counted from the DL 358 deploy on RUNNER fills = target > +1.25):
    # early alert — first 10 runner fills average < the today-exit shadow − 0.15 · REVERT to +1.25 (this switch false) — at 15 runner fills on
    # ≥ 6 UTC days Σ(live − shadow) < 0 · at 25 runner fills Σ(live − shadow) < 0.
    frenzy_willy_high_target_enabled: bool = True  # on (False = TP frenzy_willy_tp_pct, exactly the pre-356 exit)
    frenzy_willy_high_k_pct: float = 1.0          # target price = spike high × (1 − k %) (0–20)
    frenzy_willy_high_tp_max_pct: float = 8.0     # cap on the net target (≥ frenzy_willy_tp_pct, ≤ 50)
    # 🏃 2026-11-13 WILLY RUNNER (DECISION_LOG 541, operator declared override in PAPER; services/frenzy.py frenzy_willy_runner_*): FRENZY_WILLY only
    # (never HT) on coins whose 1h EMA20 < EMA200 at the fill → at the target it does not sell; it trails at max(peak − k × entry ATR %,
    # +floor, −stop) → WILLY_RUNNER_TRAIL; no resting TP on those rows. Decided at the open, stored on the row (frenzy_willy_runner_k).
    # Evidence: backtest 115 falling + mild WILLY fills Δ +88.7 pts vs today with the +0.10 floor (+134 without it, but 16 target-hit trades
    # turned into losses), master 7 fills Δ +33.2; rising coins no gain. 🔒 REVERT (scripts/scout_willy_runner_watch.py, priced vs today's exit
    # on every runner fill): Σ Δ < −5 pts at any point → off · at the first 10 runner fills Σ Δ < 0 → off · else keep. Code default OFF.
    frenzy_willy_runner_enabled: bool = False
    frenzy_willy_runner_atr_k: float = 2.0        # trail distance = k × the fill's ATR % below the peak (0 < k ≤ 10)
    frenzy_willy_runner_floor_pct: float = 0.10   # once the target is touched the exit line never goes below this net % (0 ≤ floor < WILLY TP)
    # 🟥 Oct-8 (operator): A / B no longer open on the trigger bar — the trigger ARMS a pending entry that opens on the FIRST closed RED 5m bar
    # (close < open; unreadable ≠ red; a red trigger bar opens at once) within this many minutes of the trigger bar while the episode lasts;
    # else FRENZY_WILLY_RED_EXPIRED (no entry, the episode's A / B one-shot stays used). Guards are judged at the red bar; a global-hold /
    # pair-held refusal keeps it pending. Fills stamp entry_frenzy_willy_wait_bars. Pending entries persist in BotState ('willy_pending').
    frenzy_willy_red_max_wait_minutes: int = 60   # (blank / < 0 → 60; 0 = the trigger bar only)
    # 🕒 Oct-8 (operator-approved fix): entry A for a COLD pair — one this process did not judge on the previous bar (it joined FRENZY's
    # shortlist late, a restart, FRENZY paused). Evidence: GTCUSDT 2026-10-08 — spike bar closed 17:30 UTC, the pair entered the shortlist
    # (|24h change| / range ≥ 15 %) only on the 17:40 pass → "already flagged … no entry A" (missed). A cold pair now fires A while its spike
    # bar closed ≤ this many 5m bars before the bar just closed (k bars late; armed on THAT pass, the red-candle wait counts from arming).
    # Every episode already seen (persisted willy_seen + FrenzyFlag seed + the DB fill check) still never fires; older than the window never.
    frenzy_willy_a_cold_max_bars: int = 3         # (blank / < 0 → 3 = 15 min; 0 = the old rule: only a spike on the bar just closed; clamped to ≤ 12 = 1 h)
    # 🧭 2026-10-23 R_NOMISS (DECISION_LOG 350, operator-approved fix): a cold pair read PAST the late window above still gets entry A when NO red
    # 5m bar (close < open, strictly — WILLY's red rule; flat is not red) closed from the spike bar up to the bar just read: the late read missed
    # nothing, so the entry bar is the one an on-time WILLY takes. Armed as the on-time A (red wait counted from the SPIKE, so the first red bar
    # must still come ≤ frenzy_willy_red_max_wait_minutes after the spike); the $ 24 h-volume floor (frenzy_min_volume_usd) is re-checked at the
    # red bar; turnover routing (WILLY / WILLY_HT ¼), hold, slots, pair held, lateness, dislocation unchanged. One A per episode (seen map +
    # DB backstop). Fills stamp entry_frenzy_willy_nomiss = True. Evidence: BTRUSDT 10-22 (spike 17:30, all green until the first red 18:05,
    # first read 18:05 via the $20M floor → refused by the 3-bar window though its entry bar was identical); reports/WILLY_VOLUME_FLOOR_2026-10-23.md
    # § R_NOMISS: 62 routed trades in 94 weeks (≈ 0.66 / week) · 69.4 % WR · −0.525 %/trade vs on-time WILLY −0.456 → Δ −0.07 (day-boot CI
    # −0.81 … +0.63): statistically indistinguishable from WILLY. 🔒 Gate (alert-only, scripts/scout_willy_nomiss.py): at the first 15 R_NOMISS
    # fills, avg < the same-period normal WILLY avg − 0.30 pts → review switching this off. False = the old rule (refused, logged, counted _OFF).
    # Lateness of an R_NOMISS entry is bounded ONLY by frenzy_willy_red_max_wait_minutes (from the spike), not by the cold window's bar cap —
    # raising that wait above 60 min lets R_NOMISS arm later too (every bar since the spike must still be green). (DL 350 review)
    frenzy_willy_a_nomiss: bool = True
    # 🔄 Oct-8 TURNOVER FILTER (operator DECLARED OVERRIDE, DECISION_LOG 251; reports/FRENZY_VOL_MCAP_STUDY_2026-10-08.md — "24 h volume must be
    # below the market cap"): a WILLY entry (A and B) opens only while R = the pair's 24 h quote volume (the value stamped entry_pair_volume_24h_usd)
    # / its market cap (services.mcap_service.get — in-memory cache, its staleness rule) is BELOW this. Judged at the RED-bar open with the
    # other guards (arming ignores it); a refusal keeps the entry armed until its wait ends (R can drop), recorded once per pending entry.
    # FAIL-CLOSED: mcap / volume missing, stale or ≤ 0 → no entry (FRENZY_WILLY_TURNOVER_UNREAD); R ≥ cut → FRENZY_WILLY_TURNOVER. Every order
    # (all sleeves) stamps entry_vol_mcap_ratio. The study priced the OLD WILLY exit (−3 / 60 min / immediate entry) — below the locked
    # gates = declared override. 🔒 REVERT (scout WILLY_TURNOVER_BLOCKED, frozen at the first crossing): the first 15 turnover-blocked entries on
    # ≥ 8 days, priced as if opened under WILLY's live exit, average > 0 % → set 0. 0 = off (code default); trading_config.json 1.0.
    frenzy_willy_max_vol_mcap_ratio: float = 0.0
    # 🌊 Oct-3 (operator ARMED override, DECISION_LOG 194): FRENZY_LONG and FRENZY_WIDE open only while the market's volume on the signal bar
    # (top-50 by 24 h volume: Σ bar volume ÷ Σ 48-bar mean, CLOSED bar, read at the close) is BELOW this. Year (1,455 first candles, 1-min-late
    # entry, real costs): < 1.0 +0.225 %/trade (both halves +, random-subset luck 3 %, every leave-one-month-out +), ≥ 1.0 −0.185 (both halves −);
    # FAILS the 95 % expectancy bar (blocked-side day CI [−0.49, +0.15]) → declared override. Unreadable = no entry. 0 = off.
    # 🔒 REVERT: first 20 FRENZY + WIDE fills opened under it average < 0 % → set 0.
    # Oct-9 (operator, DECISION_LOG 263): trading_config.json 1.0 → 0 (gate OFF for FRENZY_LONG / WIDE / LITE) at 17/20 let-through fills · −1.27 %
    # (the revert gate was heading to fire) — every fill is taken and scout GVOL_SPLIT measures fills with market volume ≥ 1.0 vs < 1.0 (stamp, else
    # the scout's engine-gvol rebuild); re-arm 1.0 only if the HIGH side meets the expectancy bar and is below LOW (operator decides).
    frenzy_gvol_max: float = 0.0
    # 🐻 Oct-8 BEARISH-DAY BLOCK (operator DECLARED OVERRIDE, DECISION_LOG 250; definition frozen at the DECISION_LOG 239 observe line): FRENZY_LONG
    # (fresh ON and catch-up), FRENZY_WIDE and FRENZY_LITE do not open while BTC's last closed daily return < 0 ∧ BTC's 5m trend gap (EMA13 −
    # EMA50) < 0 — EXACTLY the values the fill would be stamped with (entry_btc_1d_ret_pct / entry_btc_trend_gap_pct; services.frenzy.
    # frenzy_bearish_block, judged in _frenzy_open after every other gate, so a counted block is a trade that would otherwise have opened). LITE:
    # a refusal AFTER the stretch is judged (no retry — like any LITE refusal). Counters FRENZY_BEARISH_DAY / FRENZY_WIDE_BEARISH_DAY /
    # FRENZY_LITE_BEARISH_DAY. A leg unreadable (and the other not already ≥ 0) → FAIL-OPEN (the entry proceeds; FRENZY_BEARISH_UNREAD counted once
    # per bar + logged): a stamp outage must not silently switch the sleeves off. Evidence: year engine cohort FRENZY + WIDE, bearish days
    # blocked at the 2.5 ATR cap → book $10,254 → $11,055, max DD −48 % → −28 %, both halves improve; FRENZY_REGIME_REVIEW bearish 59 · −0.06 %
    # vs other +0.53 %; LITE year 215 · −0.01 % vs 509 · +0.24 %; live Oct 3–8: 8 bearish fills, 2 won, −1.76 %/fill (−$583) vs 11 other −0.10 %.
    # Gap CI spans 0 → below the locked expectancy bar = declared override. 🔒 REVERT (scout FRENZY_BEARISH_BLOCKED): at ≥ 15 counted blocked
    # signals on ≥ 8 days priced as if opened (fixed +3 / −3), blocked mean > 0 → turn this off. False = off.
    frenzy_bearish_day_block: bool = False
    # 🧱 (DECISION_LOG 527, 2026-11-11, operator: "ship this filters, and track the block trades") ARMED WATCH-LINE FILTERS — a DECLARED
    # OVERRIDE: the best-case lines armed before their clean checkpoints (only WILLY_GAP had PASSED clean; in-sample, 30–50 % haircut). Rules +
    # frozen cuts: services/watch_filters.py (one definition for engine / master builder / best case / tests); an unreadable input never blocks.
    # Every refusal is counted (<SLEEVE>_BLOCK_<lines>), journaled (decisions BLOCK row) and recorded in blocked_signals (decisions BLOCKED row,
    # bl_* columns) — the blocked trades are priced by scripts/scout_blocked_filters.py (today's exit, 8 s + ≥ 0.10 slip). Evidence (B25 best case,
    # one size, current batch / master %/day): WILLY GAP + FAILED_SPIKE −1.68 → +0.20 / +1.73 → +1.77 · HT FAILED_SPIKE +0.12 → +0.31 · RETRY_BTC1H
    # −0.21 → +1.56 · LITE_BTC_EMA20_DOWN +1.96 → +2.34 · LONG_WEAK_FRENZY −0.05 → +0.00 · fade OBS-F1 +0.19 → +0.76 · ML_MKT_HOT + ML_BULL90
    # +0.01 → +0.12. 🔒 REVERT per line (pre-committed): at 15 blocked signals on 8 UTC days, the blocked trades priced on today's exit average
    # above 0 OR better than the same sleeve's kept fills over the same period → that line off (operator; never automatic). False = off.
    watch_block_willy_gap: bool = False                 # FRENZY_WILLY: coin ADX > 55 or EMA8−13 gap ≤ 0.90 % (DL 414)
    watch_block_willy_failed_spike: bool = False        # FRENZY_WILLY: signal bar at / below the spike VWAP (DL 509)
    watch_block_willy_ht_failed_spike: bool = False     # FRENZY_WILLY_HT: the same (DL 511)
    watch_block_retry_btc1h: bool = False               # FRENZY_LITE_RETRY: BTC 1 h EMA20 slope ≤ 0 (DL 415)
    watch_block_lite_btc_ema20_down: bool = False       # FRENZY_LITE: BTC 5 m EMA20 slope ≤ 0, raw slope (DL 522)
    # 🧱 (DECISION_LOG 554, operator "ship it with 70" — DECLARED OVERRIDE): FRENZY_LITE refused while BTC RSI ≥ 70 (overbought). Master LITE
    # by BTC RSI: < 70 ≈ +1 %/fill · 70–75 2 · 50 % · −0.85 · ≥ 75 2 · 0 % · −1.59 + live SHELL −3.31 (3 market windows, far below the 15 / 8
    # bar); other long sleeves win there (WILLY / FRENZY_LONG / Bull-Run). 🔒 Revert: first 5 priced blocked signals avg > 0 OR ≥ 3 winners → off.
    watch_block_lite_btc_rsi_hot: bool = False
    # 🧱 (DECISION_LOG 556, operator "ship it" — DECLARED OVERRIDE): FRENZY_LITE refused when the price spent ≤ 50 % of the episode's 5m
    # closes above the spike VWAP (entry_frenzy_above_share — no defended base, the "second push" bet fails). Master + live 16 · 50 % · −0.01
    # (−0.15 at live stop cost) vs kept 32 · 75 % · +1.51; backtest (3 seeds, today's LITE filters) −0.11 / −0.08 / −0.05 vs +0.21 / +0.23 / +0.21.
    # 🔒 Revert: first 8 priced blocked signals avg > 0 → off.
    watch_block_lite_weak_hold: bool = False
    watch_block_long_weak_frenzy: bool = False          # FRENZY_LONG: frenzy volume ≤ 119× normal (DL 525)
    watch_block_fade_late_weak: bool = False            # SPIKE_FADE OBS-F1: BTC 1 d EMA50 > EMA200 ∧ +DI ≤ 48.5 ∧ ≤ 1.80 % above EMA13 (DL 384)
    watch_block_ml_mkt_hot: bool = False                # MOMENTUM LONG: > 50 % of the rolling top-100 up over 4 h (DL 416 / 489)
    watch_block_ml_bull90: bool = False                 # MOMENTUM LONG: ≥ 90 % of the scanned coins bullish (DL 523)
    # 🧱 (DECISION_LOG 555, operator "ship it" — DECLARED OVERRIDE): MOMENTUM LONG refused when its trend is weak (entry_gap ≤ 0.27) AND the
    # market is quiet (global volume < 0.70 — the VOL_GATE's own long threshold, so only its big-coin rescue let these in). Master: 20 · 50 % ·
    # −0.25 %/fill on 11 days / 17 pairs (both eras negative, gap cut robust 0.25–0.36), ML +0.24 → +0.34 %/fill, one-size DCR +0.66 → +0.79;
    # day-boot P(mean<0) 0.92 (< 0.95 bar); backtest (Oct-13 stack) shows no separation. 🔒 Revert: first 8 priced blocked signals avg > 0 → off.
    watch_block_ml_weak_rescue: bool = False
    # 🧱 (DECISION_LOG 559, operator "ship it" after −$1,310 on 8 live momentum longs — DECLARED OVERRIDE): two momentum-LONG lines.
    # ML_WEAK_MARKET: market breadth weak (bull % ≤ 64.1) ∧ BTC trend weak (BTC ADX ≤ 21.71) — master full-size 8 · 38 % · −0.15 (6 days; with
    # the probe fills 34 · 38 % · −0.28 on 15 days); live: AVAX / ARB / INJ (Sunday 13:23 cluster). ML_FADING_QUIET: the coin's ADX falling at
    # entry ∧ quiet coin (ATR ≤ 0.38 %) — master 11 · 64 % · −0.08 (weak); live: XRP / AVAX / DOGE (Monday 07:54 cluster). Both: master 124 · 77 %
    # · +0.24 → 107 · 79 % · +0.29, DCR +0.66 → +0.69; live 8 · 25 % · −$1,310 → 2 · 50 % · −$235. 🔒 Revert per line: first 8 priced blocked
    # signals average > 0 → off.
    watch_block_ml_weak_market: bool = False
    watch_block_ml_fading_quiet: bool = False
    # 🧱 (DECISION_LOG 561, operator "ship rule A" — DECLARED OVERRIDE): MS_REGIME_ENDS — momentum SHORT refused while BTC's daily trend is up
    # (1 d EMA50 > EMA200, last closed bar; the fade OBS-F1 read) AND its quality score is at an end: ≤ 2 (nothing on the coin confirms the
    # drop) or ≥ 5 (already oversold / exhausted) — scores 3–4 trade in any regime. Master full-size 49 · 78 % · +0.20 → 40 · 88 % · +0.31,
    # DCR +0.28 → +0.36 (blocked 9 · 33 % · −0.30 on 6 days, all in Sep–Nov; the 6 losers are one week, Sep 27–30); 2-year backtest blocked
    # worse than kept in 3 / 3 seeds (P 0.95 / 1.00 / 0.98, 41–45 days); live 3 · −$638 → 0. Not refitted on the 3 October winners (rule B
    # = observe only). 🔒 Revert: first 8 blocked signals priced on the momentum-short exit average > 0 → off (read at each batch review).
    watch_block_ms_regime_ends: bool = False
    # 💸 (DECISION_LOG 566, operator "ship it" — DECLARED OVERRIDE, a cost guard): FUNDING GUARD — every bot entry is skipped when the next
    # funding payment is AGAINST it (short & rate < 0 · long & rate > 0), |rate| ≥ funding_guard_rate_min_pct % and it settles within
    # funding_guard_minutes (Binance premiumIndex, cached ≤ 60 s; unreadable → no block). Live INIT 11-16: FAN flip opened 96 s before an
    # HOURLY −0.183 % payment ($33.46). Study (reports/FUNDING_GUARD_EXIT_DEPTH_STUDY_2026-11-16.md): 0.05 % · 15 min blocks 1 of 564 master
    # + live fills (INIT); extreme-funding fills are otherwise winners (58 · 86 % · +2.35 %) → narrow cut, frozen. 🔒 Revert: the first 5
    # blocked signals priced by hand at batch review average > 0 → off.
    funding_guard_enabled: bool = False
    funding_guard_rate_min_pct: float = 0.05
    funding_guard_minutes: float = 15.0
    # 🔓 (DECISION_LOG 662 → OFF since DL 663) True = FRENZY LONG sleeves (LONG / WIDE / LITE / RETRY / WILLY / WILLY_HT) skip the funding
    # guard. A close call, operator's choice: HT fills that pass today's filters 21 · +3.67 % (DL 664; in-sample: the
    # filters and the +6 exit were chosen on them) vs the 2-year backtest 260 · −0.02 %, against a ≈ 0.05–0.11 % payment; the 6 HT setups the guard refused (5 backtest stops, 1 real TP)
    # carry no weight (N = 6; the wider next-funding ≥ 0.05 % backtest cohort is 73 · +0.87 %). With the guard on, refusals are still priced (FUNDING_GUARD blocked rows) — re-open on those. False = every sleeve guarded.
    funding_guard_exempt_frenzy_long: bool = False
    # ⏪ Oct-6 FRENZY CATCH-UP (operator-approved build): FRENZY_LONG / FRENZY_WIDE get ONE chance per setup — the 5m bar it turns ON. When that
    # bar closed while no pass judged (bot paused, restarting after a deploy, an outage) the pair showed "ON (entry bar passed)" forever. Live case:
    # NMRUSDT 2026-10-06, fresh bar closed 13:40 UTC (streak 25, 2.0 h, vol 343×, ATR 2.1 %) while the bot was paused 13:25→13:53. NOTE (deep
    # review): its market volume on that bar was 1.93× → frenzy_gvol_max 1.0 refuses it on BOTH paths (FRENZY_GVOL_HIGH) — the catch-up
    # recovers the unjudged bar with the SAME decision (no gain is claimed for NMR). When > 0, the first pass after such a gap judges that ON bar as if fresh (ATR, candle, 24 h volume,
    # market volume all read ON THAT BAR) if it is ≤ this many 5m bars old, and opens only if the live price is not more than
    # frenzy_max_entry_dislocation_pct above the ON bar's close (one-sided since DL 660) (FRENZY_CATCHUP_MOVED otherwise; FRENZY_CATCHUP_STALE when older). Never on a
    # bar a completed pass judged, never on the first pass after a cold start (no stored bar), once per ON bar. Entering on ANY later ON bar is
    # refuted (−0.49 %/trade, reports/FRENZY_STAIRCASE_STUDY_2026-10-06.md) — this recovers only the unjudged fresh bar. Fills stamped
    # entry_frenzy_catchup (+ _bars, _move_pct). Evidence (reports/FRENZY_REENTRY_NEW_ANGLES_2026-10-06.md, angle E): late vs skip at ≤ 1 %
    # move — k=1 +0.46, k=3–6 ≈ 0 (harmless, NOT positive); k ≤ 6 goes beyond the evidence. 🔒 PRE-REGISTERED (§4): review at 20 catch-up
    # fills — bars ≥ 3 average ≤ 0 → 2; all catch-up fills average < 0 → 0. 0 = off.
    frenzy_catchup_max_bars: int = 0
    # 🩹 Oct-2 RECOVERY HOLD (operator-directed ARMED override below every promotion gate; DECISION_LOG 172). A momentum LONG that
    # reaches STOP_LOSS / STOP_LOSS_WIDE while BTC RSI(14, CLOSED 5m bars) is ≥ its entry value ∧ inside [rsi_min, rsi_max] is flagged
    # and held, not closed. Held trades close only on: RH_HARD_STOP (stop − room) · RH_PREMISE_EXIT (RSI < min or < entry, or
    # unreadable) · RH_TIME_EXIT (time_min held ∧ below entry, or max_min) · release at peak ≥ release_pct → normal exit stack, close
    # reason RH_-prefixed. Evidence (services/recovery_hold.py, scripts/recovery_hold_design.py — IN-SAMPLE, band chosen on the same
    # 13 live master stops): hold vs stop +1.75 pts total, +0.31 without ZRO (the trade that prompted it), 7 better / 5 worse; the
    # year replay does NOT confirm (60–66 band: 16–27 % back above entry vs 26 % for all stops).
    # KILL BAR (automatic, rh_tripwire): 3 RH_HARD_STOP in a row, or the first 10 holds Σ(final − at trigger) < 0 → enabled=False.
    recovery_hold_enabled: bool = False          # master switch (the JSON arms it)
    recovery_hold_rsi_min: float = 60.0          # BTC closed-bar RSI at the stop ≥ this …
    recovery_hold_rsi_max: float = 66.0          # … and ≤ this (above = stretched: XEC −4.1 %, PUMP −2.1 % after the stop)
    recovery_hold_room_pct: float = 0.5          # hard stop = the stop that was hit − this (the most a hold can add to the loss)
    recovery_hold_time_min: float = 30.0         # held this long and still below entry → RH_TIME_EXIT
    recovery_hold_max_min: float = 240.0         # absolute cap on a hold that never released
    recovery_hold_release_pct: float = 0.40      # peak P&L ≥ this → the hold ends, the normal runner logic takes over
    recovery_hold_kill_verdict: str = ""         # written by the engine (PASS … / KILLED …); empty = not judged yet
    # 🔂 Nov-11 MOMENTUM LONG SECOND CHANCE (operator-directed ARMED ship in PAPER, DECISION_LOG 532; services/ml_second_chance.py).
    # Zone: MOMENTUM LONG with pair ADX falling at entry (entry_adx_delta ≤ adx_delta_max). When today's RUNNER_TRAIL / HARD_TP_LADDER
    # would close at L, the trade is held: SC_FLOOR at L − floor_pct · SC_TRAIL at (highest P&L since the trigger) − trail_atr_mult ×
    # entry ATR % · SC_CLOCK at clock_min from entry. Evidence (in-sample, reports/ML_SC_REFINE_2026-11-11*): master 123 kept ML fills
    # +33.1 → +44.9 pts (one-size DCR 0.57 → 0.77 %/day; +11.0 from winners), B25 +10.7 → +17.8, 2-year backtest +12.1 pts
    # (+0.022/fill, CI [−0.003, +0.049]). Settings sit on a plateau (floor 0.3 / 0.4 / 1×ATR ≈ equal; tighter or wider trail worse).
    # 🔒 REVERT GATE (pre-committed): after 15 changed exits Σ(pnl_percentage − sc_base_pnl) ≤ 0 → off; early stop: the first 8
    # changed exits Σ < −1.5 pts → off (scripts/scout_ml_second_chance.py). Paper only until the gate passes.
    ml_second_chance_enabled: bool = False        # master switch (the JSON arms it)
    ml_second_chance_adx_delta_max: float = 0.0   # zone: entry_adx_delta ≤ this (ADX falling at entry)
    ml_second_chance_floor_pct: float = 0.30      # SC_FLOOR = L − this (the most it can cost vs today's exit, gaps aside)
    ml_second_chance_trail_atr_mult: float = 1.0  # SC_TRAIL giveback = this × entry ATR % from the post-trigger high (½ and 1.5× were worse)
    ml_second_chance_clock_min: float = 180.0     # SC_CLOCK: trade age (min from entry) — the study's clock (today's no-expansion window)
    # 📈 Nov-11 MOMENTUM LONG RISK CAP (DECISION_LOG 533, services/ml_risk_cap.py) — shipped WITH the B26 leverage step (ML 10× → 15×): at a new
    # MOMENTUM LONG entry, Σ open momentum longs' risk at their CURRENT exit line (0 once the trail is armed / in the second chance; the
    # recovery-hold hard stop while held; else the widest pre-BE stop: max(conf stop, signal-active stop, 1.5 × ATR) clamped at −1.2) + this
    # trade at its own worst stop > this % of the account (the slot-sizing total) → shrink to fit; below the min margin → skip (ML_RISK_CAP,
    # blocked-signal record). Master: ≥ 3 open at entry = 3 of 123 fills (33 % · −0.45). 0 = off (the JSON arms it).
    ml_risk_cap_pct: float = 0.0
    # May 23: ATR-SL widening floor cap. The sl_atr_multiplier formula
    # produces effective_sl = -(atr × mult). On extreme-ATR pairs (e.g.,
    # ATR 2.3%) this gives -3.47% — effectively no SL. Today's COSUSDT
    # trade ran to -1.52% before EMA13 caught it (~$75 worse than base
    # -0.70 SL would have produced). This field clamps the WIDENING:
    # if (atr × mult) > |floor|, effective_sl is capped at floor.
    # Negative value = active cap. 0.0 = disabled (no cap, current behavior).
    # Default -1.20 chosen from cross-batch: cap engages for ATR > 0.80%,
    # zero winners killed (all high-ATR winners had trough > -0.68%).
    # See CLAUDE.md May 23 entry for full rationale.
    sl_atr_widen_floor_pct: float = -1.20
    # Jun 1, 2026 — RUNNER STRETCH-TRAIL (scoped high-ATR LONG runner exit).
    # Once a high-ATR LONG proves itself a runner (peak ≥ arm_peak), HAND OFF
    # from the tight price-trailing to a loose STRETCH-trail: hold until live
    # |price−EMA5| stretch collapses to runner_trail_k × the peak stretch.
    # Lets IDU-class runners run (shadow strpk +6.80 vs tight +1.47 on IDU);
    # faders are excluded because they never reach the 0.70 arm. Backstops
    # (ATR-widened hard SL −1.20 floor + EMA13 strict cross) stay live — the
    # stretch-trail only governs the profit-taking side. See CLAUDE.md Jun 1.
    # Validated: shadow-armed LONG arm-0.70 strpk net +4.57 vs actual −1.36 (N=16).
    runner_trail_enabled: bool = True
    runner_trail_atr_min: float = 0.0    # Jun 24: 1.0→0.0 (no ATR gate, mirror the SHORT runner) when porting the short exit to longs
    runner_trail_arm_peak: float = 0.40  # ⚡ 0.45→0.40 Aug-5 (operator; [0.40,0.45) peak band = 1W/3L·−$287
    # across ALL THREE pools — AAVE/baseline, XLM/B1, WLD −$214 CALM3D Aug-5 — one loser per pool,
    # three different cells; CF at arm 0.40 (trail floor = max(peak−ATR, +0.10 lock)) saves all three
    # to ≈+0.10, MIRA the lone winner unaffected. Clip bound: current-era captured tr30 = 9/10 winners
    # never near +0.10 post-0.30. 🔒 REVERT →0.45 if at N≥8 band-armed trades the trail Δ vs no-arm CF < 0.
    # (Mechanic: peak P&L ≥ this swaps tight→stretch/ATR-floor trail. History: Jun-24 0.70→0.45, Aug-5 0.45→0.40.)
    runner_trail_k: float = 0.5          # exit when live stretch ≤ k × peak stretch (unsigned, matches shadow strpk) — fallback when use_atr=false
    # Jun 24 — LONG-runner parity with the SHORT runner (operator-directed): give longs the SAME
    # ATR-floor (chandelier) + BE-ratchet + give-back-cap machinery the shorts run, on independent
    # runner_trail_* fields (so longs can be tuned tighter — the VELVET shadow showed long peaks are
    # smaller, ATR give-back too wide). Direction-agnostic P&L math, applied in indicators.py's LONG
    # runner branch. Mirrors runner_trail_short_{use_atr,atr_mult,be_ratchet_enabled,be_lock_pct,giveback_frac}.
    # OBSERVATION caveat: shipped ON ahead of the N≥30 Leash-Shadow strpk-LONG gate (operator call);
    # affects non-flip LONG sleeves (BULL_LONG, MOMENTUM long, normal longs). Flip-LONGs (is_flip) keep
    # their existing exit — deferred (the dormant idle-insurance sleeve, build with its source). REVERT:
    # turn off if armed long runners net WORSE than the `actual` long baseline on N≥10 fresh closes.
    runner_trail_use_atr: bool = True            # true = ATR-floor (chandelier) trail; false = K×peak_stretch ratio trail
    runner_trail_atr_mult: float = 1.0           # N — give back N×ATR% from peak before exit (hard SL still backstops). Jun 29: 0.5→1.0 (LONG-only field; shorts use runner_trail_short_atr_mult, untouched at 0.5). Evidence: leash-shadow atr05-vs-atr10 across 10 batches, unmatched-longs N=31 → atr10 (1.0×) beat atr05 (0.5×) +0.231%/tr (+7.2 cum%), outlier-robust (drop ACTUSDT +0.144, ex-high-ATR<1.3 +0.105, drop-top-3-winners +0.053). 1.0 NOT 1.5 (1.5 over-widens, gives back even ≥2.0 ATR). FLAT not ATR-conditional (non-monotonic = confound). Right-tail edge: bounded-SL give-back vs open runner upside. REVERT if atr05≥atr10 over next N≥20 fresh armed longs.
    runner_trail_be_ratchet_enabled: bool = True # (LONG) Jul 13: RE-ENABLED (was operator-disabled Jun 25) — armed long runners' exit floor clamps to >= be_lock_pct (+0.10). Evidence: gate fired 8/8 fresh armed longs (cum +0.70pp, zero negatives); full baseline N=38 armed-long head-to-head atr10+BE +18.35% vs lockless atr10 +17.62% (+0.73pp) vs actual +15.17%. atr05 (tighter N) refuted 3x — the floor rescues sagging winners WITHOUT the runner tax. REVERT if actual-vs-lockless-atr10-shadow cum Δ < 0 on N≥10 fresh armed longs (≥3 dates).
    runner_trail_be_lock_pct: float = 0.10       # min P&L an armed long runner may give back to (the ratchet lock)
    runner_trail_giveback_frac: float = 0.0      # cap give-back at frac×peak (0 = off, raw N×ATR). Off to start, mirror current short
    # Jun 12 — SHORT-side runner stretch-trail (DISCIPLINE-OVERRIDE ship, N=20<30).
    # Evidence: shadow strpk on current-stack book shorts = Δ+5.1pp/+$996 vs actual
    # (N=20, 13/7 better); recent era (Jun 9+) 8/0 better, +$979. Shorts are
    # capitulation cascades — live exits fire on the first micro-bounce.
    # Params MUST match the measured leash sim: arm at peak>=0.45 (leash ACT),
    # NO ATR gate (atr_min=0 — book shorts enter at ATR 0.4-1.0), K=0.5.
    # Once armed: tight trailing suppressed AND the EMA13-short cross records a
    # phantom instead of closing (the sim's uplift comes from riding through it).
    runner_trail_short_enabled: bool = True
    runner_trail_short_atr_min: float = 0.0   # 0 = no ATR gate (shadow had none)
    runner_trail_short_arm_peak: float = 0.40 # matches leash ACT + live trailing arm
    runner_trail_short_k: float = 0.5         # shadow strpk K=0.5 (stretch-ratio trail — fallback when use_atr=false)
    # Jun 16 — ATR-floored give-back trail (chandelier). Root cause of strpk early exits: the
    # K×peak_stretch ratio collapses to ~0 width on a freshly-armed (tiny) peak, so a first
    # bounce trips it before the move develops. The ATR-floor gives a VOLATILITY floor: exit
    # only when P&L retraces > atr_mult × entry_atr_pct from peak — a normal bounce (<1 ATR)
    # can't trip it; only a real reversal does. Applies to ALL flip shorts running strpk.
    # N=1.0 robust default (would have held AERO/HYPE/STG); shadow tests 0.5/1.0/1.5.
    runner_trail_short_use_atr: bool = True   # true = ATR-floor trail; false = K×peak_stretch ratio trail
    runner_trail_short_atr_mult: float = 0.5  # N — give back N×ATR% from peak before exit (hard SL still backstops). Jun 17 PM: REVERTED 1.0→0.5 — live sim showed N=1.0 captured LESS than N=0.5 (good batch +10.18% vs +15.37%; the N=1.0 shadow win was post-exit-continuation inflated). N=0.5 preserves the low-ATR winners (PORTAL 2.70 vs 1.96).
    # Jun 17 — BREAKEVEN RATCHET (min floor under the ATR-floor). Root cause of "peaked +0.5% then
    # closed negative": on high-ATR/modest-peak shorts (EVAA ATR1.89 peak0.59, VELVET ATR1.59 peak0.76)
    # the give-back N×ATR EXCEEDS the peak, so the chandelier floor (peak − N×ATR) sits BELOW breakeven —
    # it permits a full round-trip into a loss (or to the −0.70 SL). FIX: once ARMED, the effective exit
    # floor = max(peak − N×ATR, be_lock_pct). Only binds when peak − N×ATR < lock (the broken set); by
    # construction it CANNOT touch a runner (its floor stays well above the lock). be_lock 0.10 ≈ net-flat
    # after the 0.09% roundtrip fee. Sim (23 armed): converts the 5 broken trades from −0.02/−1.20 to ~+0.10.
    runner_trail_short_be_ratchet_enabled: bool = True  # true = clamp the armed exit floor to >= be_lock_pct
    runner_trail_short_be_lock_pct: float = 0.10        # min P&L an armed runner may give back to (the ratchet lock)
    # Jun 17 PM — GIVE-BACK CAP. On high-ATR pairs N×ATR exceeds any realistic peak, so the floor pins at
    # the lock and the trail surrenders the WHOLE runner to breakeven (AGT ATR3.9 peak+2.42 -> closed +0.10).
    # FIX: give_back = min(N×ATR, giveback_frac × peak) — never give back more than a fraction of the peak,
    # so the floor RISES with the peak instead of sticking at the lock. Binds only when frac×peak < N×ATR
    # (the high-ATR/modest-peak case); normal-ATR runners unaffected (ATR-floor stays tighter). 0 = off.
    # frac 0.35 from the good-batch sweep + noise-stop constraint (tighter over-fits / re-introduces noise-stops).
    runner_trail_short_giveback_frac: float = 0.35      # Aug-14 RE-ENABLED (operator; the Jun-17 disable's OWN re-enable condition met: 3 armed shorts round-tripped peak→≤0 — AAVE −0.40 fr +0.44 · IDOL −0.13 fr +0.83 · BICO −0.06 fr +0.58). giveback = min(0.5×ATR, 0.35×peak): the floor can never surrender >35% of the running peak NOR go negative (retires the negfloor class structurally). 4-pool assumption-free CF: BASE +$647 · B1 +$73 · B2 +$94 · batch +$114 = +$928 on 41 lifted trades, zero made worse in CF (floor-only construction). Known cost class: SKYAI-type dip-past-floor-then-re-run (the Jun-17 1-sample disable) — bounded: BASE tick-shadow incl. those cuts still +$487. LONGS refuted for this (tick shadows −$1,411; tails own long P&L) — long frac stays 0. 🔒 REVERT: exits log bound='cap' — at N≥12 fresh armed shorts, if cap-bound exits underperform their would-be atr floors cum, OR a SKYAI-class clip (cap exit then ≥+1.5pp continuation) appears twice → back to 0.
    # May 7 (Phase 2): early-arm trailing zone. Trailing activates with a tight
    # pullback when peak is between this threshold and tp_min (the regular L1
    # arming point). Locks in profit on moderate-momentum trades that peak in
    # the +0.30% to +0.50% range and reverse before reaching L1. Default 0.30
    # arms at peak ≥ +0.30%; set to 0.0 to disable.
    trailing_early_arm_threshold: float = 0.30
    # Pullback used in the early-arm zone (peak between early_arm_threshold
    # and tp_min). Tight by design — only fires on real reversals, not noise.
    trailing_early_arm_pullback: float = 0.10
    # May 7: Pair Trend Filter (pair-level analog of BTC Trend Filter).
    # Compares pair EMA13 vs EMA50 (5m candles, ~65min vs ~250min). Blocks
    # countertrend entries:
    #   pair_ema13 < pair_ema50 → pair in 4hr downtrend → block LONGs
    #   pair_ema13 > pair_ema50 → pair in 4hr uptrend → block SHORTs
    # Defensive ship — same primitive operating one level down from BTC,
    # Pair Trend Filter — pair EMA13 vs EMA50. Jun 13: SPLIT per-direction.
    # SHORT side: block when pair gap >= pair_trend_short_gap_max (default 0 =
    # EMA13>EMA50 = pair not yet below its 4hr trend → shorting before the
    # breakdown confirms → bounces). Book shorts gap>=0: 0% WR -$247 (N=6 book /
    # 39 all-pool, all May8-Jun1 while this was OFF). Watchlist: tighten the
    # threshold toward -0.2 (the -0.2..0 mild zone = 43% WR -$192).
    # LONG side: kept OFF — gap<0 unmatched longs are N=67, 58% WR, -$27 (≈breakeven),
    # not worth blocking. Legacy `pair_trend_filter_enabled` retired into these two.
    pair_trend_filter_long_enabled: bool = False
    pair_trend_filter_short_enabled: bool = True
    pair_trend_short_gap_max: float = 0.0  # block SHORT when pair (EMA13-EMA50)/EMA50% >= this
    # Jul 6: DEEP-GAP FLOOR (GIGGLE post-mortem) — block a momentum-SHORT when pair gap ≤ this
    # (already ≥1% below the 4h trend = selling after the crash → bounce). Pair-level twin of
    # btc_1h_slope_min_short (−0.60, shipped N=4, same mechanism). Baseline zone (all ≤−1.5):
    # 3·33%·−$224; band −1.5..−1.0 EMPTY (threshold in clean space); mild pullback −1.0..−0.6 =
    # 2·100%·+$164 untouched. Ship impact MS $526→$750. ⚠ N=3 operator-directed override.
    # 🔒 REVERT (→0 off) if PASS:MOMENTUM_SHORT_DEEPGAP phantoms hit ≥55% WR on N≥8 fresh.
    # 0 = disabled; negative activates. Counter MOMENTUM_SHORT_DEEPGAP.
    momentum_short_pair_gap_min: float = 0.0
    tick_momentum_exit_enabled: bool = False  # Real-time tick-based momentum exit via WebSocket
    tick_momentum_exit_min_profit: float = 0.05  # Min P&L % to trigger tick momentum exit
    tick_momentum_exit_min_profit_flagged: float = -0.10  # Min P&L % for flagged trades (Signal Lost Flag system)
    tick_momentum_exit_min_delta: float = 0.05  # Min % price drop across each window to confirm fade (fallback)
    tick_momentum_exit_min_deltas: str = ""  # Per-window deltas, comma-separated (overrides min_delta when set)
    tick_momentum_exit_windows: str = "15,30,60"  # Comma-separated rolling window sizes in seconds
    regime_change_exit_enabled: bool = True  # Close positions when BTC macro regime flips against trade direction
    # Phase 1d-ExitTest (May 2): RSI handoff at high TP levels. When ON, disables
    # trailing-stop pullback past `rsi_handoff_level` and enables 2-drop RSI
    # momentum exit (any P&L) at that level instead. Tests "RSI is the better
    # winner-exit signal once trade has proven itself." Default OFF — feature
    # ships inert; user enables via UI when ready to test live.
    rsi_handoff_active: bool = False  # Master toggle for RSI handoff at high TP levels
    rsi_handoff_level: int = 3  # Promote-past level at which trailing disables and RSI takes over
    rsi_adx_filter_long: str = ""  # RSI x ADX cross-filter for LONGs, e.g. "55-60:18,60-65:25" (empty = allow all)
    rsi_adx_filter_short: str = ""  # RSI x ADX cross-filter for SHORTs, e.g. "30-35:25,35-50:30" (empty = allow all)
    # Aug-18 2026 BAND RELAXATION (operator-directed, gate 51; DECISION_LOG 2026-08-18 (2)):
    # JSON "50-55:99-100,55-60:20-25,70-100:40" → "50-55:15-40,55-60:15-30,70-100:40" (review I1: first cut used 18-floors, silently blocking RSI-50-60×ADX-15-18 ≈5.4% of tape vs the new 15 floor).
    # ① 50-55 was a TOTAL block (requires ADX 99-100 = impossible), shipped Jun-1 on PRE-UNMATCHED
    # mixed-flow evidence under the retired exit stack; 18-40 = no-op vs the global ADX gate
    # (band neutralized, handle kept). ③ 55-60 ADX window 20-25 → 18-30 (May-18 Option B, same
    # era caveats). 70-100:40 climax rule KEPT (weakest relaxation case). Three-pillar docket:
    # retired exits (breakeven WR 50→32%) · retired population (pre-Jun-9 keep-only-unmatched)
    # · phased replays (blocked cohorts armed 58-76% by band, phases 1-2). ⚠ Gate-49's
    # falling-BTC phase-3 SKIPPED by operator decision — the live flow IS phase-3 at full size;
    # 🔒 reverts in gate 51 (CURRENT_STATE), incl. the falling-BTC tripwire.
    btc_rsi_adx_filter_long: str = ""  # BTC RSI x ADX cross-filter for LONGs (empty = allow all). JSON 2026-09-15: gate-51 bands ① and ③ RESTORED by the locked falling-BTC tripwire (first −2% BTC day after the Aug-18 ship: that day's band fills 1·0%·−$359 龙虾 ≤ −$250) → "50-55:99-100,55-60:20-25,70-100:40" (① total block back, ③ window back to 20-25; ② was reverted Sep-14). Reopen only via the phase-3 falling-BTC replay at a batch review (DECISION_LOG 61).
    btc_rsi_adx_filter_short: str = ""  # BTC RSI x ADX cross-filter for SHORTs (empty = allow all)
    # ADX Delta x BTC ADX cross-filter (May 11, 2026 — pooled-data finding, see CLAUDE.md).
    # Format per rule: "<deltaLo>-<deltaHi>:<btcAdxLo>-<btcAdxHi>" (block when both ranges match).
    # Example: "1.0-2.0:18-25" blocks LONG entries when pair ADX delta in [1.0,2.0) AND BTC ADX in [18,25).
    # Multi-batch evidence: catastrophic loser zone (N=49 pooled, 31% WR, -$267).
    adx_delta_btc_adx_filter_long: str = ""
    adx_delta_btc_adx_filter_short: str = ""
    # May 18: master toggle for the cross-filter. When False, rules are stored
    # but not enforced — lets the operator disable for A/B testing without
    # losing the rule definitions.
    adx_delta_btc_adx_filter_enabled: bool = True
    # Range Position × ADX Delta 2D Cross-Filter (May 18 PM).
    # Catches the "bottom/top-fishing into momentum acceleration" pattern that
    # the existing filters don't cover. Range Position alone blocks only <2%
    # (too tight), ADX Delta filters only block LOW delta (wrong direction).
    # This 2D rule blocks entries where price is at the EXTREME of recent
    # range (5-10% for SHORTs, 90-95% for LONGs) AND ADX Δ is in the
    # accelerating-but-not-extreme zone (1.0-2.0).
    # Format per rule: "<rngposLo>-<rngposHi>:<adxDeltaLo>-<adxDeltaHi>".
    # Block when range_position in [rngposLo, rngposHi] AND ADX Δ in [adxDeltaLo, adxDeltaHi).
    # Cross-batch evidence (today + May 16+): N=10, 30% WR, -$359 SHORT.
    # Captures 4 of 4 May 18 SHORT cluster losers (1000PEPE/TON/SUI/BTC).
    rngpos_adx_delta_filter_long: str = ""
    rngpos_adx_delta_filter_short: str = ""
    # Master toggle for the RngPos × ADX Δ cross-filter. Same A/B pattern.
    rngpos_adx_delta_filter_enabled: bool = True
    # EMA Fan Acceleration (fan_ratio) dead-zone filter (May 29, 2026).
    # fan_ratio = abs(EMA5-EMA8 gap%) / abs(EMA8-EMA13 gap%). Measures whether the
    # EMA fan front is still widening (>1 accelerating) or compressing (<1).
    # May 29 batch (N=83) discovery: the MID-fan band is a clean loser dead-zone in
    # BOTH directions (mature/fully-developed trend = entering late, no edge):
    #   SHORT fan [1.02,1.65) = 0W/5-6L this batch (CLEAN, 0 winners killed).
    #   LONG  fan [0.85,1.70) = 25L/10W this batch (effective but kills 10 winners).
    # Symmetric mechanism = strong evidence it's structural, NOT single-batch luck.
    # CAVEAT: fan_ratio is UNVALIDATED cross-batch — entry_ema_gap_8_13 column only
    # exists from May-27 onward (FULL/4-batch pools have it NULL), so no historical
    # validation is possible yet. Next post-May-27 batch is the validation gate.
    # Rule format: "lo-hi" band(s), comma-separated. Block when fan_ratio in [lo, hi).
    # Empty = that direction inactive (observation-only).
    # SHIPPED May 29: SHORT active. LONG promoted to active same day (operator call —
    # N=35 killed/batch is significant despite single batch; symmetric mechanism). LONG
    # cut [0.85,1.70) kills ~10 winners but the 25 losers dominate 3.4:1.
    fan_ratio_block_long: str = "0.85-1.70,5.0-99"   # dead-zone block (May 29) + >5.0 flat-base cap (May 31)
    fan_ratio_block_short: str = "1.00-1.90"  # SHORT dead-zone block (floor 1.02->1.00 May 31; upper 1.65->1.90 Jun 1, spares 2.076 winner)
    fan_ratio_filter_enabled: bool = True     # master toggle (same A/B pattern)
    # === Flip Entry sleeve (Jun 14) — promote a proven Phantom-Flip cell to a LIVE
    # naked mean-reversion entry. When a listed filter BLOCKS an entry, open the
    # OPPOSITE direction (block LONG -> SHORT, block SHORT -> LONG). Jun 14 (REVERTED to
    # the EXIT FALLBACK after the momentum stack lost money): flips exit via the FLAT
    # phantom-replica model `_eval_flip_exit` (hard SL -0.70 / arm +0.45 / trail 0.25 /
    # 45min) — the exact exit the +0.175% edge was measured under. Bypasses the momentum
    # exit stack entirely (its ATR-widened trailing gave back 0.25-0.36 on moderate-peak
    # reversions -> -$243 / 46% WR). Exit reasons FLIP_-prefixed (FLIP_STOP_LOSS L1 etc.).
    # Entry is NAKED = NOT re-checked vs the opposite direction's filters. Tagged
    # entry_strategy="FLIP:<SOURCE>". Registry: comma-separated "SOURCE:size_mult" — a
    # SOURCE present = active (both sides); size_mult scales per-trade investment vs base.
    # FAN_RATIO_GATE shipped on N=97/39-pair/Top6%/WR69%/+0.175% phantom (in-sample).
    flip_entry_enabled: bool = True                       # master kill-switch for the whole sleeve
    flip_entry_sources: str = "FAN_RATIO_GATE:1.0:0.5"  # SOURCE:size:lev (lev optional→1.0; final flip lev mult = registry lev × any flip cell lev, a cell at 1.0 = no change). 2026-10-08 (DECISION_LOG 252, operator): FAN lev 1.0 → 0.5 = 20× → 10× at STRONG_BUY (bracket cap after) — a RISK CUT, not a filter: since 09-15 FAN flips 8 · 50 % · −0.36 %/trade · −$370 vs a breakeven WR ~63 %; all history 33 · 82 % · +0.26 % · +$881. 🔒 RESTORE 20× (lev 1.0) if the next 15 FAN flips WR ≥ 63 % ∧ avg ≥ +0.20 %; REVIEW the sleeve (sleeve-kill checklist first, no auto-off) if they average < 0 (scout "🔄 FAN flips 10× (252)"). Jun 23: PAIR_RSI_OB DISABLED (removed from sources) — every lever exhausted (gap/pADX/regime/ATR/fast-exit/dist-from-EMA13 all in-sample or already captured); under the full current stack the survivors are a zero-edge breakeven (N=22/64%WR/+0.003%), with no positive edge to recover (fast-exit can't help: 76% of losers go straight-to-SL/peak<0.2%; dist-from-EMA13 is 74% redundant with the gap filter + adds 0 over the full stack). Phantom seed keeps tracking for a future re-enable IF a cross-batch-stable separator ever emerges. Jun 22: PAIR_RSI_OB DE-LEVERED 1.0→0.05 (=20×→1× obs) — sleeve failed its locked revert gate decisively (live 33/42%WR/−0.32%, cross-batch N=136 net-neg) AND every entry/exit lever exhausted (gap/pADX/RSI/regime/ATR all in-sample-only); kept firing at 1× for observation (phantom + live data) instead of bleeding at 20×. Re-lever only if a cross-batch-stable separator emerges. Jun 20: PAIR_RSI_OB lev 0.05→1.0 = full 20× (operator N=9 override, paired with the ADX≥33 floor — winner cell only). Jun 19: was @1x size × 0.05 lev = 1× live observation (S.BULL-only). Jun 16 PM: RE-ACTIVATED PAIR_RSI_OB. Jun 17 PM: LONG_UNMATCHED_ONLY DISABLED (live off, phantom-only) — live N=0 both batches + phantom N≈8/38%WR/-0.190% ✗ whipsaws = starved & losing; phantom seed is decoupled (always fires) so it keeps tracking for a future re-enable. FAN_RATIO DE-MUXED 2x→1x Jun 15 (multiplier gate ✗ HARMFUL: live N=24/50%WR/-0.24%/-$912). RE-ENABLE LONG_UNMATCHED_ONLY only if its phantom clears WR≥55% AND net-positive on N≥20. [phantom prior PAIR_RSI_OB N=11/82%WR/+0.405%]
    # ── FAN_RATIO_GATE flip filter section (Jun 16, 76-trade batch). Source-namespaced
    #    (`flip_fan_*`); future sources get parallel `flip_unmatched_*`/`flip_pairsi_*` sets,
    #    evaluated independently in _flip_filters(). All fail-open. Block reasons FLIP_FAN_*.
    flip_fan_stretch_min: float = 0.12        # block FAN flip if entry EMA5 stretch < this (thin fuel, batch N=10/10%WR/-$495). 0 = off
    flip_fan_block_btc_rsi: float = 60.0      # block FAN flip if BTC RSI >= this AND BTC ADX >= flip_fan_block_btc_adx (fade into strong un-exhausted bull: N=19/47%WR/-$416). 0 = off
    flip_fan_block_btc_adx: float = 30.0      # paired with flip_fan_block_btc_rsi
    flip_fan_pair_adx_min: float = 21.0       # block FAN flip-SHORT when entry pair ADX < this (0=off). FAN flips BYPASS the momentum short system's pair-ADX floor (Pair ADX Dir rising + ADX-Strong>20) → they fire weak-trend fades (pADX 15-19) with no follow-through that chop/gap back. Restore it. Cross-batch 3 batches (J20/J22a/J22b, deduped N=89): pADX>=20 = 42/71%WR/+$482 vs <20 = 47/51%WR/-$850 (the entire drain); KEEP>BLOCK + WR up EVERY batch; loss diffuse (top-2 pairs 28% → dimension not blacklist). Counter FLIP_FAN_PAIR_ADX. RAISED 20→21 (2026-06-23): 4-batch deduped FAN-S re-sim (J20-23, N=92 non-blacklisted) — the pADX 20-21 band = N=6/50%WR/-2.31% (incl. BICO -1.22 straight-to-SL gapper), so the 20 floor leaked it; floor 21 = 36/75%WR/+0.207avg/+7.47 vs floor 20 = 42/71%/+0.123/+5.16. Do NOT go to 22: the 21-22 band is net-POSITIVE (+1.99, incl. ORDI +2.80 runner). In-sample N=6 marginal → 30-50% haircut. TIGHT REVERT: →20 if 20-21-band FAN shorts come back ≥55% WR on N≥8 fresh; →0 if pADX>=21 flips ≤60% WR on N≥15 fresh
    flip_fan_pair_adx_exempt_regimes: str = 'STRONG_BEAR'  # 2026-06-30: regimes where the pADX<min floor does NOT apply. The pADX<20 zone LOSES in HEALTHY_BEAR (N=7/29%WR/-$383, floor correct) but WINS in STRONG_BEAR (N=9/78%WR/+$310; ex-top-2-pairs still +$58/4-of-5). Mechanism: in a strong bear even a weak-pADX pump deflates because macro is down → the fade follows through. Matches SCREENED_BASELINE (STRONG_BEAR = best flip-short regime, 5/5). Recovers +$310/+9 trades (flip baseline 34/74%/+$392 → 43/74%/+$702). N=9/one-bear-window (06-15→20) DISCIPLINE-OVERRIDE → TIGHT REVERT: clear the exemption (→'') if STRONG_BEAR pADX<min flip-shorts net-negative on N≥10 fresh. Counter still FLIP_FAN_PAIR_ADX (just not fired in the exempt regimes). Empty = no exemption (filter universal).
    # U3 (Jun 20, N=14/1-weekend DISCIPLINE-OVERRIDE): block FAN flip-short when BTC ATR% < this — the
    # weekend thin-liquidity regime (20× gap-through-SL fat tails). FAN-only (PAIR_RSI_OB returns early).
    # Jun20 Sat sub-0.10 cell = N=14/36%WR/-$775, all gaps; weekday Jun17/18 never dipped <0.109 = regime
    # is weekend-only. Counter FLIP_FAN_LOATR. 0 = off. TIGHT REVERT: →0 if next weekend's sub-0.10 phantom ≥45% WR on N≥6.
    flip_fan_btc_atr_min: float = 0.10
    # Jun 17 — 2D regime×ADXΔ block for flip-SHORTS (ALL sources). Block a short flip when entry
    # ADXΔ < adxd_max AND BTC regime ∈ regimes set. Cross-batch (76+39+11 pool, deduped) the cell
    # BULL/CHOP ∧ ADXΔ<0 = N=38 / 40%WR / -0.34% / -$1070; 96% of its losers peak < 0.45 arm so the
    # give-back cap can't save them → entry block, not exit. Orthogonal to regime alone (ADXΔ sign
    # is ~50/50 within each regime). Counterfactual: last(bear) batch -$63 [dormant], current(bull)
    # batch -$611→-$5. Discipline-override (literal NP gate 13%<60%; saveability analysis overrides).
    # TIGHT REVERT: re-open if these cells flip to WR>45% on N>=15 fresh. Empty regimes = OFF.
    flip_short_regime_block_adxd_max: float = 0.0   # block flip-SHORT when entry ADXΔ < this (0.0 = the ADXΔ<0 cut)
    flip_short_regime_block_regimes: str = "HEALTHY_BULL,CHOPPY_FLAT"  # CSV of BTC regimes to block flip-SHORTS in (ADXΔ<adxd_max gate); empty = filter OFF. Jun 19: STRONG_BULL REMOVED (carve-out — see below).
    # Jun 28 — UNIVERSAL (all-regime) collapsing-pair-ADX block for flip-SHORTS. Distinct from the
    # regime-scoped gate above: flip shorts BYPASS the momentum-short `Pair ADX Dir S: rising` filter,
    # so a flip-SHORT can fire into a pair whose ADX is COLLAPSING (ADXΔ << 0 = the very trend that
    # justified the fade is dying → no downward follow-through → never arms → 20× gaps the SL). The
    # strongest flip-short loser-separator cross-batch (the standing re-eval candidate). 06-28 BEL
    # (STRONG_BEAR, ADXΔ −1.02) = −$195 is the fresh confirm; on that batch the cut blocks 1 (BEL),
    # 0 winners touched, +$195. Block flip-SHORT when ADXΔ < this. SENTINEL −99.0 = OFF (code default);
    # json ships −0.5 (LIVE). Counter FLIP_SHORT_ADXD. ⚠ DISCIPLINE-OVERRIDE: forward N=1 (BEL) — TIGHT
    # REVERT: set back to −99 if would-be-blocked flip-shorts hit ≥50% WR on N≥8 fresh.
    flip_adx_delta_min: float = -99.0
    # Jun 17 (B2) — regimes where flip-SHORTS lose REGARDLESS of ADXΔ → block any-ADXΔ. (Jun 19: EMPTIED.)
    # STRONG_BULL was blocked here on PHANTOM evidence; cross-batch S.BULL FAN-short is actually a WINNER
    # (Jun18 9/78%/+0.46, Jun19 11/82%/+0.24 — two independent windows; H.BULL stays a real live loser).
    # The dangerous S.BULL fades are already fenced by stretch≥2 + fan-spike≥10 + BTC RSI≥60/ADX≥30, so
    # this regime gate was redundant belt-and-suspenders over-blocking the milder (winning) S.BULL fades.
    flip_short_regime_block_any_adxd_regimes: str = "CHOPPY_FLAT"  # CSV; empty = OFF. Block flip-SHORT in these regimes regardless of ADXΔ. Jun 19: emptied (un-block S.BULL FAN-short). Jun 23: ="CHOPPY_FLAT" (operator) — block ALL CHOP FAN-shorts (was only ADXΔ<0 via _regs; the ADXΔ≥0 slice LEAKED and lost). Mechanism: a fade needs downward follow-through; CHOP provides none → never arms → 20× SL whipsaw. Current-stack survivors CHOP = only negative regime (N=7/43%WR/−$317; raw CHOP N=44/43%/−$1352). ⚠ DISCIPLINE-OVERRIDE: N=7 survivors < N≥30, loss 83% in 2 pairs (ALLO/PLAY) which neither clears blacklist individually. TIGHT REVERT: remove CHOPPY_FLAT if would-be-blocked CHOP FAN-shorts hit ≥50% WR on N≥10 fresh.
    # Jun 17 (B1) — anti-parabola: block flip-SHORT when EMA5 stretch% ≥ this (shorting a vertical blow-off
    # that keeps ripping; ESPORTS 10.47% stretch = −2.25% gapped stop in 0s). Pool stretch≥2 = N=2/0%WR
    # (ASTER+ESPORTS), 0 winners removed (1–2% band 67%WR preserved). Regime-agnostic catastrophe guard.
    flip_short_stretch_block_max: float = 2.0   # block flip-SHORT when entry EMA5 stretch% ≥ this (0 = off)
    # Jun 18 — BTC 30m-RSI-rising block (the cleanest cross-batch differentiator). FAN flip-SHORTS LOSE when
    # BTC 30m RSI is rising (macro bouncing → the faded pump squeezes) and PAY when falling. 2-batch consistent:
    # BTC-30m-rising −$1031 vs falling +$811; today −$965 of the −$998 FAN loss was BTC-30m-rising. Block SHORT
    # when (entry_btc_rsi − entry_btc_rsi_prev6) > this. 0.0 = block ANY 30m-RSI rise; 99 = OFF.
    flip_short_btc30_rise_block_min: float = 0.0
    # Jun 17 — high-ATR bear block (the regime-inverted hole in the bear exemption above). Block flip-SHORT
    # when pair ATR% ≥ min AND BTC regime ∈ bear set. High-ATR parabolic pump in a bear = counter-trend
    # squeeze (ESPORTS 4.0/HUSDT 3.0 = 0%WR/−$245). CUT=3.0 not 2.0 (ATR<2.5 bear shorts net-positive).
    flip_short_atr_block_min: float = 3.0   # block flip-SHORT when pair ATR% ≥ this (0 = off)
    flip_short_atr_block_regimes: str = "STRONG_BEAR,HEALTHY_BEAR,BEAR_EXHAUSTED"  # ...in these bear regimes; empty = OFF
    # Jun 19 — PAIR_RSI_OB per-source regime ALLOW-LIST (overbought-fade short fires ONLY here). Cross-batch
    # S.BULL 76-80% WR vs H.BULL 29-47% — scope to STRONG_BULL only. Empty = source OFF. Decoupled from the
    # FAN flip-short gates above (PAIR_RSI_OB returns early in _flip_filters, never inherits them).
    flip_pair_rsi_ob_short_regimes: str = "STRONG_BULL"  # PAIR_RSI_OB flip-SHORT fires ONLY in these regimes; empty = OFF
    # Jun 20 — PAIR_RSI_OB pair-ADX floor (N=8 DISCIPLINE-OVERRIDE, RAISED 33→40 same day). The 33+ cell
    # decomposed when split: 33-40 = N=5/20%WR/−$237 (a LOSER band) vs 40+ = N=8/88%WR/+$668 — the edge is
    # entirely ADX≥40. Raised the floor to 40 (operator). Still N=8 in-sample + 20× → TIGHT REVERT: set →0
    # (or de-lever lev→0.05) at live N≥15 new fires if the 40+ cell WR≤70% OR avg≤+0.05%. 0 = disabled.
    # Counter FLIP_PAIR_RSI_OB_ADX. (Prior 33-floor cell had already decayed 9/89%/+$698 → 13/62%/+$431.)
    # Jun 21 — RAISED 40→45: in the newly-unchoked BTC-ADX>40 regime the 40-45 band = 17/47%WR/−$605
    # (loser) while 45+ = 17/82%WR/+$347 (+0.20% avg, BE-compat 67%). When BTC trends this hard, only the
    # most extreme pair blow-offs (pADX≥45) mean-revert; 40-45 squeezes. N=17/one-batch DISCIPLINE-OVERRIDE.
    flip_pair_rsi_ob_adx_min: float = 45.0
    # U3-followup (Jun 20): the overbought-fade seed was choked above BTC ADX 40 — an ACCIDENTAL
    # inheritance of the long pipeline's BTC_ADX_GATE_HIGH veto (the fade is a SHORT; the long's
    # ceiling is irrelevant to it, and overbought pairs are richest when BTC trends hardest). This
    # decouples the seed from that veto. off = current (seed choked >40) · phantom = seed phantom-only
    # at >40 (observe, no live trade) · live = seed live at >40. Jun 21: the >40 cohort was PROMOTED to
    # full 20x (de-risk removed in _flip_filters) after its first batch held at the 45 floor. REVERT the
    # whole >40 experiment by setting this to off (stops the >40 seed); the [28,40] cohort is unaffected.
    flip_pair_rsi_ob_btc_adx_high_mode: str = "off"
    # Jun 22 — PAIR_RSI_OB pair EMA13-EMA50 gap ceiling (the parabola guard). The overbought-fade pays only
    # on a pair that's overbought but still NEAR its own 4h trend; a pair already steeply extended above EMA50
    # (gap≥1.0%) is a parabola that keeps ripping → the 20× short never arms (peak ~0) and gaps the SL to ~-1.2%.
    # Latest batch (N=22, in-sample, single STRONG_BULL window): gap≥1.0 = 19/32%WR/-$1080 vs gap<1.0 = 3/100%/+$97
    # → the block flips the cohort -$983 → +$97. Per-trade-proven the losers gap-down (peak<0.20) so an exit can't
    # save them; only this entry block does. DISCIPLINE-OVERRIDE (N=22<30, one window) but mirrors the cross-batch
    # FAN gap≥1.0 filter (flip_short_pair_gap_max, N=16 J17-21, same mechanism) → extends a proven gate to the
    # sister source that previously RETURNED EARLY and skipped it. SEPARATE field (not flip_short_pair_gap_max) so
    # its revert clock is independent of FAN. Counter FLIP_PAIR_RSI_OB_GAP. 0 = OFF (fail-open on missing gap).
    # TIGHT REVERT: set →0 if blocked (gap≥1.0) PAIR_RSI_OB fades show ≥50% WR on N≥10 fresh.
    flip_pair_rsi_ob_pair_gap_max: float = 1.0
    # Jun 19 — pair-RSI floor for flip-SHORTS. Fade quality scales with how overbought the blocked long was.
    # Cross-batch (Jun17/18/19, deduped): RSI<55 = N=21/57%WR/−0.094%/Σ−1.98 (the only consistently-negative
    # zone); RSI≥55 = N=78/65%WR/+0.056%/Σ+4.33 (carries ~all the edge); 60-65 = N=24/71%WR/+0.187%. Block
    # SHORT when pair RSI < this. Operator-directed, N below the locked filter gate → TIGHT REVERT.
    # 0 = OFF (fail-open on missing rsi too).
    # 2026-06-29: market-breadth FLOOR for flip-SHORTS — block a fade-short when the market isn't broadly
    # bearish (no downside tailwind → DOA grind → 20× SL gap). Block flip-SHORT when entry_bear_pct < this.
    # Fine bear-band split (COMBINED in-sample + 06-29 forward): the loss is concentrated ENTIRELY in
    # bear<20 (in-sample 1W/3L/−$219, forward 0W/1L/−$95 = 1W/4L/−$314, NO high-ATR confound — genuine
    # low-breadth DOA fades); bear 30-40 actually WINS (+$146) and 50-80 are the edge, so a <40 floor would
    # forfeit winners — <20 is the only clean cut. The 06-29 币安人生 (bear 17.5, −$95 DOA) is the lead OOS
    # confirm; bear 20 & 32 flip-shorts won. Counter FLIP_SHORT_BEAR_MIN. 0 = off. ⚠ N=5 < N≥30 gate =
    # DISCIPLINE-OVERRIDE (low-stakes, rare ~1-2/wk, kills ~0 winners). TIGHT REVERT: →0 if would-be-blocked
    # (bear<20) flip-shorts hit >40% WR or net-positive on N≥10 fresh. NOTE: addresses a small leak (~−$95/
    # batch); the dominant loss is high-ATR SL gap-through (de-lever roadmap), NOT this.
    flip_short_bear_min: float = 20.0
    flip_short_rsi_min: float = 0.0   # block flip-SHORT when entry pair RSI < this (0 = off)
    # Jul 6: gate revert FIRED on its locked terms (blocked slope>0 phantoms 18·78%WR ≥ 60% on N≥10)
    # → graduated response (operator-directed): instead of un-blocking outright, ADMIT slope>0
    # flip-shorts LIVE with the cell multiplier CAPPED at this value + tag B1H_SLOPEUP (own row in
    # Multiplier Cell Perf + Flip×Regime). 0 = legacy hard block. Caveats on record: phantom avg
    # +0.268 ≈ friction; 13/18 phantoms one bear session; phantoms not net-admissible (6 gates run
    # after this one). 🔒 RE-BLOCK (→0) if live SLOPEUP cohort ≤50% WR or net-negative on N≥10;
    # PROMOTE to full flip size at ≥65% WR & avg ≥+0.15% on N≥20.
    flip_short_btc_1h_slope_admit_mult: float = 0.0
    # Jul 8 — flip-SHORT BTC trend-gap DEPTH gate: block flip-SHORT when BTC (EMA13-50)/EMA50 gap
    # <= this value (BTC deep below its own trend = oversold bounce zone; the faded pump is a market
    # relief squeeze). The ONLY ship-grade survivor of the full 31-dim winner/loser sweep (Jul 8):
    # baseline monotone 5-bucket gradient (<=-0.30 = 25% WR ... -0.10..0 = 100% WR), fresh-window
    # direction-consistent; -0.22 = plateau cut in clean space (-0.20 knife-edge rejected). Blocked
    # 16·44%·-$417 over 10+ dates / kept baseline 27·85%·+$881. COMPLEMENT of the 1h slope gate
    # (overlap 2/65 — depth vs direction). Sentinel 0 = OFF (active when < 0). Ship -0.22 in json.
    flip_short_btc_trend_gap_min: float = 0.0
    # Jul 8 — TG_SHALLOW multiplier cell (the depth gate's twin, operator-directed 2× ship): when a
    # flip-SHORT fires with BTC gap in [shallow_min, 0) — the monotone gradient's top bucket, 10/10
    # combined (baseline 8·100%·+0.53·+$455) — apply this INVEST multiplier (lev stays 1×). 0/1 = off.
    # ⚠ Double override (N=10 << 30; skips 1.5× staging). REVERT: ✗ HARMFUL (net-neg N>=5) -> 1.0;
    # ⚠ DRAG -> 1.5. Tag [TG_SHALLOW] = own row in Multiplier Cell Performance — SHORTs.
    flip_short_tg_shallow_mult: float = 0.0
    flip_short_tg_shallow_min: float = -0.10
    flip_short_tg_shallow_max: float = 0.0   # zone upper bound (gap < max); 0 = the baseline bucket edge
    flip_short_tg_shallow_lev_mult: float = 1.0  # leverage multi for the cell (ship 1.0 = invest-only; BE-compat unmeasured)
    # Jul 10 SHIP (live JSON = 2.0/15.0/1.0): NEGDI15 "sellers-present" multiplier cell. Flip-SHORT
    # with pair −DI (downward directional movement) ≥ negdi_min takes negdi_mult INVEST. Mechanism:
    # a flip fades a fresh alt pump; −DI high = sellers ALREADY active = the fade has fuel; −DI low
    # = uncontested vertical pump = you're the first seller (squeeze risk). Baseline cell 17·100%WR·
    # +$971 (~+0.4%/tr), 13 dates / 15 pairs, era-consistent (12/12 pre-06-30, 5/5 post); ALL 6
    # sleeve losers sit below −DI 15. Deliberately NOT a <15 block (that flank = 57%-WR mixed —
    # locked rule: multiply winners, never block them; <15 block is WATCHLIST-gated only).
    # ⚠ DOUBLE OVERRIDE: N=17 < 30 W-gate AND skips 1.5× staging (operator-directed; TG_SHALLOW
    # precedent). Distinct from the Jul-1 REFUTED DI-SPREAD (+DI−−DI inverted OOS; raw −DI is
    # 2D-verified independent: −DI-hi wins at BOTH +DI levels, W/L spread medians ≈ equal).
    # 🔒 TIGHT REVERT (cell verdict machinery): ✗ HARMFUL (net-neg on N≥5 fresh) → 1.0× ·
    # ⚠ DRAG (Δ$ vs BL <−$1) → 1.5×. Tag [NEGDI15] in 💰 Multiplier Cell Performance — SHORTs.
    # 2026-10-06 (DECISION_LOG 220): live JSON NEGDI15 + TG_SHALLOW both back to 1.0 (revert gate fired / HARMFUL; yr5 no edge).
    flip_short_negdi_mult: float = 0.0      # invest multi for the cell (0/1 = off; ship 2.0)
    flip_short_negdi_min: float = 15.0      # −DI floor defining the cell (ship 15.0)
    flip_short_negdi_lev_mult: float = 1.0  # leverage multi (ship 1.0 = invest-only; BE-compat unmeasured)
    flip_short_btc_1h_slope_max: float = 99.0   # block flip-SHORT when BTC 1h EMA20 slope > this (99 = off; ship 0.0). Jul 3: THE regime gate — fading alt pumps loses when BTC's HOURLY trend is rising (pumps are real in a recovery and run over the short) and pays when falling (pumps are exhaustion). Two-period direction-CONSISTENT (the only flip separator of 8 tested that did not invert): baseline slope>0 = 17fl/65%WR/−$73 vs slope≤0 = 29/76%/+$774; fresh Jun30-Jul3 slope>0 = 9/33%/−$405 vs slope≤0 = 7/71%/+$51. Combined blocked N=26, Δ+$478. Mechanism = the momentum-short btc_1h_slope_max(+0.1) gate that flips BYPASSED (parity fix). ⚠ N=26 < N≥30 = near-gate ship. Counter FLIP_SHORT_BTC1H_SLOPE. TIGHT REVERT: →99 if would-be-blocked (slope>0) flips run ≥60% WR on N≥10 fresh phantoms.
    # Aug-23 (21): FAN_RATIO_GATE shorts need a BEARISH BTC — refuse when BTC's distance from its 5m EMA13 is ABOVE this
    # (i.e. BTC at/above its EMA13 = flat tape, no downtrend to lean on). Pooled 41 fan-gate shorts: losers sit at −0.04%
    # vs winners −0.12%; NEUTRAL-BTC fills 4/4 lost. Blocked cohort: current 6·33%·−$296 (3 dates), master 7·71%·−$39 —
    # never positive. Before/after: current 10·50%·−$131 → 4·75%·+$165; master 31·81%·+$589 → 24·83%·+$629.
    # Discipline-override (13 pooled, ~4 windows). Blank/None = off. DECISION_LOG 2026-08-23 (21).
    # 🔒 revert: kept fan-gate shorts < 60% WR on N≥10 fresh fills → off.
    flip_fan_btc_ema13_max: Optional[float] = -0.08
    # 🪃 Sep-25 FAN-FLIP WEAK-BOUNCE BLOCK (operator-directed ARMED override at N=8 < the N≥30 filter gate;
    # DECISION_LOG 113). Refuse a FAN_RATIO_GATE flip-SHORT when the pair is BELOW its own trend (EMA13−EMA50
    # gap% < gap_max) AND its EMA20 rises only gently (3-bar slope% < slope_max): an orderly turn off the lows,
    # not a pump — nothing stretched or violent to revert. Kept fan flips (today's stack): blocked 8·25%·−$906
    # (6 of 8 losers; post washed-out window 5·0%), kept 34·76%·+$683 → 26·92%·+$1,588; threshold-insensitive.
    # Rule = engine flip_fan_weak_bounce (pure, shared with the pool builder). Counter FLIP_FAN_WEAK_BOUNCE.
    # 🔒 TIGHT REVERT: re-price the first 8 flips blocked SOLELY by this gate (veto log + 1m klines, flip exit):
    # WR ≥60% OR Σ>0 → enabled=false.
    # 🧊 Sep-25 C1 MOMENTUM-SHORT REGIME BLOCK (operator-directed ARMED override; DECISION_LOG 114). Refuse a MOMENTUM
    # short whose C1 (capitulation) signature matched while BTC regime ∈ this comma list. C1 fires on a pair already far
    # below trend; in a strong mature BTC downtrend the dump is done and the bounce hits the −0.70 stop. C1 in
    # STRONG_BEAR = 2·0%·−$178 (DASH Sep-23, BCH Sep-25; the only two ever) vs other C1 shorts 8W/4L and non-C1
    # momentum shorts in STRONG_BEAR 10/12 W. Locked Sep-23 gate (N≥3 windows, WR≤40 ∨ Σ<0) sat at 2/3, third decided.
    # Ledger 253·83%·+$14,227 → 251·84%·+$14,405; B12 19·68%·+$488 → 17·76%·+$666. Rule = engine
    # mom_short_c1_regime_block (pure, shared with the pool builder + ledger). Counter MOM_SHORT_C1_REGIME. '' = off.
    # Scope: MOMENTUM shorts only — the bear-run sleeve (gate 60) is exempt by design: both evidence trades are
    # entry_strategy MOMENTUM, zero bear-run C1 fills exist, and that sleeve carries its own gate list (revisit if a
    # bear-run C1 short ever loses in STRONG_BEAR). Needs pattern_c_tracker_enabled (C flags None → fail-open).
    # 🔒 TIGHT REVERT: re-price the first 5 blocked fires (log + 1m klines, −0.70 fixed stop) → WR ≥60% ⇒ ''.
    momentum_short_c1_block_regimes: str = ""
    flip_fan_weak_bounce_enabled: bool = False
    flip_fan_weak_bounce_gap_max: float = 0.0      # block only when pair EMA13−EMA50 gap% < this (ship 0.0 = below trend)
    flip_fan_weak_bounce_slope_max: float = 0.15   # … AND pair EMA20 3-bar slope% < this (ship 0.15 = gentle rise)
    flip_short_quality_min: float = 2.0   # block flip-SHORT when entry quality score < this (so =2 blocks score ≤1). 0 = off. Jun 25: extends the global Entry-Quality-Score floor (already blocks ≤1 for NORMAL entries: validated N=95/34.7%WR/−$684) to the flip-short sleeve, which BYPASSES it. Cross-batch FAN flip-short (deduped, current stack): score is monotonic (1→4 = 56/64/76/80% WR, −0.17→+0.56% avg); score≤1 = N=18/56%WR/−2.98%/8 dates (the only negative band), loss DIFFUSE (16 pairs, top 21% — not pair-concentrated). Score 0 ≈ empty (N=2). Confirmed on 06-25 batch (score≤1 = 3/3 losers, −$249, incl. SAHARA −$145 gap-through; sleeve −$337→−$88). ⚠ N=18 < N≥30 gate = DISCIPLINE-OVERRIDE, but the score≤1 threshold itself is already globally validated — we only close the flip bypass. Counter FLIP_SHORT_QUALITY. TIGHT REVERT: →0 if would-be-blocked (score≤1) flip-shorts run ≥55% WR on N≥10 fresh.
    # Jun 21 — pair EMA13-EMA50 gap ceiling for flip-SHORTS. Refuse to fade a pair already steeply
    # extended above its OWN 4h trend (gap = (EMA13-EMA50)/EMA50 %): a parabola that keeps ripping →
    # the 20× short gaps the SL to ~-1.2%. Cross-batch FAN survivors (Jun17-21 deduped): gap≥1.0 =
    # N=16/44%WR/-0.359%avg/Σ-$461, net-negative every batch; the 0-1.0 band is the fade sweet spot
    # (19/87%WR/+0.45%). ONE-SIDED (positive tail only): a big NEGATIVE gap is with-trend momentum that
    # WINS (≤-1.5 = +0.79%), so it is NOT blocked. The flip-side of the live non-flip pair_trend_short
    # filter, tuned for flips (which want MILD extension to fade). N=16 / DISCIPLINE-OVERRIDE (< the
    # N≥30 gate). Counter FLIP_SHORT_PAIR_GAP. 0 = OFF (fail-open on missing gap too).
    # TIGHT REVERT: →0 if blocked gap≥1.0 flip-shorts hit ≥50% WR on N≥10 fresh.
    flip_short_pair_gap_max: float = 1.0   # block flip-SHORT when pair EMA13-EMA50 gap% ≥ this (0 = off)
    # Jun 17 — MIRROR of the short gate for flip-LONGS. A flip-LONG fades a blocked SHORT -> goes LONG;
    # in a STRONG_BEAR that's long-into-the-trend (AAVE/TAO this batch: 2/0%WR/-$220, straight to SL).
    # The observed long losers were ADXΔ-AGNOSTIC (ADXΔ +1.5, regime was the killer) → adxd_max default
    # 99 = REGIME-ONLY block; lower it later only if a long ADXΔ cell proves out cross-batch.
    flip_long_regime_block_adxd_max: float = 99.0   # block flip-LONG when entry ADXΔ < this (99 = regime-only, no ADXΔ cut)
    flip_long_regime_block_regimes: str = "STRONG_BEAR,HEALTHY_BEAR,CHOPPY_FLAT"  # CSV of BTC regimes to block flip-LONGS in; empty = filter OFF
    # Jun 27: HARD-DISABLE the flip-LONG side entirely (fade blocked LONGs→SHORT only; never fade a
    # blocked SHORT→LONG). Flip-LONG is a net-negative micro-sleeve: full-history N=8/5W-3L/62%WR but
    # net −$297 (1:8 R:R — wins +$8..27, the 3 losers VELVET/HYPE/DYDX gap to −0.7/−1.2 SL). The regime
    # block removes the H.BEAR/CHOP losers but the residual is H.BULL countertrend-longs (long an
    # oversold/bottom-of-range pair that keeps falling): fresh DYDX −$115 (06-24) + XPL −$164 (06-27,
    # RSI 32 / range 6%) = 0/2 H.BULL, −$279. ⚠ DISCIPLINE-OVERRIDE: N=2 fresh < the N≥10 gate, shipped
    # on a clean mechanism. Default True (code-safe); json sets False (operator opted in). Counter
    # FLIP_LONG_DISABLED. TIGHT REVERT: set True if blocked flip-LONGs would be ≥55% WR AND net-positive
    # on N≥8 fresh (phantom/passthrough still observes the blocked side). → DECISION_LOG/CURRENT_STATE 2026-06-27.
    flip_long_enabled: bool = True  # False = disable all flip-LONGs (short-fades only)
    # Jun 17 — fan-SPIKE block (ALL flip sources, not just FAN). Block the flip when the pair's
    # entry fan ratio (|EMA5-8 gap| / |EMA8-13 gap|) >= this — a violently-accelerating parabolic
    # fan that the fade gets run over by (never arms, straight to SL). Cross-batch N=3, 0% WR,
    # ~-1.0% (ASTER 5.7/VELVET 28.3 [12-20-07] + ALLO 13.2 [06-16 ref], 3 pairs) — clears the
    # >=3-sample direction-consistent bar; mirrors the already-live fan_ratio_block_long 5.0-99.
    # Threshold is specifically >=5 (the 2-5 band CONTRADICTS cross-batch). 0 = off.
    flip_fan_spike_max: float = 5.0           # block any flip when pair fan ratio >= this (0 = off). TIGHT REVERT: re-open if fan>=5 flips >=40% WR on N>=5 fresh
    # 🎯 (DECISION_LOG 563, operator "ship it" / "B, go with 0.5" — DECLARED OVERRIDE): FAN flips (FLIP:FAN_RATIO_GATE SHORT) exit at a FIXED net take
    # profit of this % (resting maker limit when resting_tp_flip_fan_enabled) instead of the strpk runner trail + the short HARD_TP ladder; today's
    # ATR-widened stop, the exchange backstop, NO_EXPANSION 180 min and MAX_HOLD stay. Stamped once per row at the open (Order.flip_fan_tp_pct,
    # restart-proof); 0 = off (rows keep the trail). Evidence (reports/FAN_FLIP_EXIT_STUDY_2026-11-16.md, 1m re-walk vs the same walker's trail):
    # ALL 56 trail 71 % · +0.07 → TP +0.5 79 % · +0.15 (DCR +0.05 → +0.11 %/day) · Aug → live 36: 67 % · −0.04 → 69 % · +0.01 · B25 + B26 + live 21:
    # 67 % · −0.04 → 76 % · +0.15; live INIT +0.50 vs −0.10 booked, PEPE +0.50 vs +0.23; live trail exits pay market-close slippage (INIT 0.37 %),
    # the resting TP none + the maker fee. Chosen over +0.7 for the higher WR in every recent window. Against: Aug–Oct reverses (−0.18 vs −0.05),
    # best of 16 variants, backtest +0.01…+0.03. 🔒 Tight revert: first 10 FAN flips on the TP re-walked under the old trail
    # (scripts/flip_exit_replica.py) with the measured live market-close slippage — trail Σ beats the TP's booked Σ → 0.
    flip_fan_fixed_tp_pct: float = 0.0
    flip_fan_runner_strpk: bool = True        # exit FAN flips via the SHORT runner stretch-trail (strpk, arm 0.45/K0.5) instead of trailing-like-a-long. Reuses runner_trail_short_* params
    flip_runner_strpk_shorts: bool = True     # Jun 16: extend the SHORT runner stretch-trail (strpk) to the NON-FAN flip short sleeves too (PAIR_RSI_OB, LONG_UNMATCHED_ONLY). A flip short runs strpk if FAN+flip_fan_runner_strpk OR non-FAN+this. = strpk for ALL flip shorts
    flip_fan_qs_cell: str = "3:70:60-90:1.0:1.0"  # qs_min : bear_min : range_lo-range_hi : size_mult : lev_mult — the FAN flip-SHORT "winner cell" (quality_score ≥ qs_min AND entry_bear_pct ≥ bear_min AND range_lo ≤ entry_range_position ≤ range_hi). Jun 26: REPLACED the old BTC-RSI×ADX mult cell (flip_fan_mult_rule, retired — it was never used at 1×). Code default 1.0:1.0 = INERT; json SHIPPED 2.0:1.0 on 2026-06-27 = 2× SIZE / 1× LEV (double margin at the SAME 20× — liquidation distance unchanged; lev was NOT touched, since 2× lev → 40× halves the gap-to-SL distance). Cell evidence: current-stack (pADX≥21) winner cell = N=6/6W-0L/100%WR/+0.69%/+$433 (the 2 "BE-compat-fail" gap-losers HUSDT/HMSTR are PRE-pADX-floor GHOSTS, blocked live → BE-compat objection RETRACTED, 0 losers to amplify). ⚠ DISCIPLINE-OVERRIDE: forward-N=1 (INJ +$36) << N≥30 gate, operator-directed; carries a TIGHT revert. SHORT flips only (a flip-LONG ignores it, sizes 1×). Empty = off. TIGHT REVERT: set size→1.0 if the cell runs WR<70% OR avg≤+0.05% OR Total$ negative on N≥5 fresh fires, OR any single 2× cell trade gaps the SL past ~−1.0%. ✅ REVERTED 2.0→1.0 on 2026-06-28: the INSTANT gate FIRED — WIF flip-short (winner-cell 2×) gapped the −0.70 SL to −1.16% close (−$321 at 2×, would've been −$160 at 1×) in the 7:30-11am chop-whipsaw. Forward record N=2 = INJ +$36 / WIF −$321 = −$285. Pre-committed gate, non-discretionary. Cell now INERT (1×), back to track-only. → DECISION_LOG/CURRENT_STATE 2026-06-28.
    # === Bull-Long Entry Sleeve (Jun 18) — the BUILD-side twin of the flip sleeve.
    # When a LONG PASSES the fan gate (low fan ratio) in a HEALTHY_BULL regime, open the
    # SAME direction (a real momentum-style long, NOT a fade) and let it run on the NORMAL
    # long exit stack (per-level trailing, ATR-widened SL) — it is NOT tagged _is_flip.
    # Multipliers default 1.0 (no amplification); leverage stays the normal STRONG_BUY level.
    # Tagged entry_strategy="BULL_LONG"; bypasses the long_unmatched_only + pattern-cell
    # entry blocks (it is explicitly a trend-build, not a pattern-matched late long). All
    # hard risk controls (max-open, existing-position, cooldown, liquidity caps) still apply.
    # TO REMOVE: grep "BULL_LONG" / "bull_long" + the main.py bull-long perf blocks + the UI.
    bull_long_enabled: bool = False                    # master toggle. Jun 25: DISABLED (operator) — the 20× re-lever tripped its instant-revert gate (4 of 5 hit the −0.70 SL, 1W/4L/−$299) and the deep cross-batch dig confirmed the sleeve is structurally "arm-or-die" (38% never arm → straight to SL) with NO entry separator that survives (BTC RSI/ADX/ADXΔ all refuted; range-position only a weak cross-batch tendency that didn't help this batch). Windowed cell is only +0.16%/trade at 1× — too thin/variance-heavy for leverage, and unfixable by entry filters. Long-side scaling belongs to the parked Donchian module, not this scalp sleeve. Per-regime fan window + flat SL config retained but inert. RE-ENABLE only with a genuinely new edge (e.g. an arm-predictor) — not another leverage attempt.
    # Jun 21 — converted to a 1× OBSERVATION ARM. The cross-batch dig (N=52) showed fan bucket & regime
    # are NOT the driver of bull-long outcomes — BTC momentum/extension at entry is: BTC 30m-RSI Δ≥+12 =
    # 26/73%WR/+0.149% (the winning band) and BTC EMA13-EMA50 gap≥+0.06 = 22/27%WR/−$430 (the whole loss).
    # So we OPEN the aperture (broaden regimes + widen fan) at 1× and TRACK those two cells × regime to
    # confirm the real gate before re-levering. Bear regimes EXCLUDED (build-side long-into-bear = the
    # opposite thesis; flip-LONG bear evidence = 2/0%/−$220). REVERT: any single bull-long gaps past
    # ~−1.0% OR the arm <40% WR at N≥20 → cut back to bull_long_regimes=HEALTHY_BULL, fan 1.65–3.0, lev 0.05.
    bull_long_regimes: str = "STRONG_BULL,HEALTHY_BULL"  # obs-arm regimes (Jun 22: dropped CHOPPY_FLAT,CHOPPY_WEAK — CHOP was the whole live drain [18/56%/-0.247%/-$482 de-mux; >½ sleeve volume]; bull regimes alone = 14/64%/+0.155%. No bear)
    bull_long_fan_max: float = 3.0                     # upper fan bound (Jun 24: 5.0→3.0 — match the union of the per-regime windows; the ≥3.0 tail is a confirmed loser. Inert while both bull regimes are mapped in bull_long_fan_by_regime [that per-regime window overrides this]; set to the union purely so the fallback is consistent, not contradictory.)
    bull_long_fan_min: float = 1.35                    # lower fan bound (Jun 24: 0.85→1.35 — match the union of the per-regime windows; the 0.85-1.35 band was ~the entire sleeve loss. 0 = disabled). NOTE: when bull_long_fan_by_regime has an entry for the gated regime, that per-regime [min,max] OVERRIDES these globals; these remain the fallback for any allowed regime NOT in the map.
    bull_long_fan_by_regime: str = "STRONG_BULL:1.35-2.0,HEALTHY_BULL:2.0-3.0"  # PER-REGIME fan window (CSV of REGIME:min-max). Jun 24: cross-batch (N=106 deduped, current sleeve) showed the winning fan band is regime-specific — STRONG_BULL × 1.35-2.0 = 11/73%/+5.1% (3 dates), HEALTHY_BULL × 2.0-3.0 = 24/67%/+3.9% (6 dates), while HEALTHY_BULL × 0.85-1.35 = 25/28%/−12.0% was ~the entire sleeve loss (the band the 06-23 widening imported). Indicators (BTC RSI/ADXΔ/PairTrend) showed NO separator within either regime (flat in HEALTHY, inverted in tails, sign-flipping/noise in STRONG N=16) — fan×regime is the only axis. Empty = OFF (fall back to global bull_long_fan_min/max). Engine: _maybe_open_bull_long resolves regime then applies this window. In-sample-haircut caveat: positive cells N=11/24, partly in-sample → still a 1×-obs sleeve. REVERT: drop a regime's entry if its windowed cell runs ≤45% WR on N≥10 fresh.
    bull_long_size_mult: float = 1.0                   # investment multiplier (1.0 = no amplification)
    bull_long_max_concurrent: int = 3                  # max concurrent OPEN bull-longs (0 = uncapped). Jun 23: reserve book slots for higher-conviction MOMENTUM/UNMATCHED longs — BULL_LONG is a 1×-obs sleeve and a bull cluster (e.g. the 06-23 batch opened 5-7 at once) must not monopolize the max-5 book and block proven longs. Counter BULL_LONG_MAX. Engine gate in _maybe_open_bull_long.
    bull_long_fixed_sl: float = -0.70                  # flat fixed SL% for bull-longs (negative = active, 0 = off → normal ATR-widened exit). Jun 23 revival test: re-sim showed flat -0.70 beats the live -1.20 ATR-widened SL for this cohort (caps the gap-through tail). Stamped onto the order in open_position's bull_long block → enforced by the existing PATTERN_FIXED_SL exit path (fires before -1.20 engages). Arm/trail unchanged.
    bull_long_lev_mult: float = 1.0                    # leverage multiplier (1.0 = 20×, 0.05 = 1× obs). Jun 24: 0.05→1.0 RE-LEVERED to 20× (operator-directed) ON TOP of the new per-regime fan window (bull_long_fan_by_regime = S.BULL 1.35-2.0 / H.BULL 2.0-3.0), which excludes the loser bands the prior 20× attempts traded. ⚠️ DISCIPLINE-OVERRIDE (acknowledged): below the locked re-lever gate (N≥30 cumulative + WR≥65-70%/avg≥+0.10% across ≥2 batches) — the windowed cells are N=11 (S.BULL 1.35-2.0, 73%) / N=24 (H.BULL 2.0-3.0, 67%), partly in-sample. The 06-22 20× re-lever tripped its instant gate the very next batch — but that was on the OLD wide fan (incl. the inverting 1.65-2.0 / sub-1.35 bands); this ships only the cleaned regime×fan cells. TIGHT REVERT (override-grade): INSTANT de-lever →0.05 if 3 of the first 6 new bull-longs hit SL OR any single gaps past ~−1.0%; de-lever at N≥10 fresh if windowed WR≤60% OR avg≤+0.05%. ─── history: Jun 22: 0.05→1.0 (N=8/88% fresh-reset). Jun 23: DE-LEVERED 1.0→0.05 — instant gate tripped (7 bull-longs/29%WR/−$335 all H.BULL, 4 of first 6 hit SL, two gapped past −1.0% [TNSR −1.19, ALLO −1.01]; fan 1.65-2.0 inverted 5/20%/−$264).
    # Bounce-Long sleeve (Jun 19, 2026) — oversold-WASHOUT dead-cat bounce LONG. Fades the
    # BTC_RSI_ADX_CROSS oversold short-block: in a bear, a SHORT blocked because BTC is washed out
    # (the validated BTC RSI × BTC ADX cells) → open a REAL LONG to catch the bounce. NORMAL long
    # exit (not _is_flip), own sleeve (never routes through _flip_filters → the flip-long bear veto
    # does NOT apply). Validated phantom BTC_RSI_ADX_CROSS LONG: N=21, 95% WR, 0% SL, ALL H.BEAR.
    # TIGHT cells only: 25-30:20-25 (89% WR) + 30-35:15-20 (100% WR). 1× observation (lev_mult 0.05).
    # TO REMOVE: grep "BOUNCE_LONG" / "bounce_long" + the main.py bounce-long perf blocks + the UI.
    bounce_long_enabled: bool = False                  # master toggle (Jun 23: DISABLED — cross-batch N=8 = 2W/6L/−0.443%, no-edge counter-trend long; both entry theses FAILED to separate W/L: dist-from-EMA13 (win −0.60 sits in the loser cluster, only the WU −1.80 outlier supports "extended=bad") AND BTC 30m-RSI Δ (winners at −16 deeply-negative, the mildest deltas −7/−8 were losers → exhaustion-gate inverted). Phantom seed stays decoupled → keeps tracking for a future re-enable if a cross-batch-stable separator emerges)
    bounce_long_regimes: str = "HEALTHY_BEAR"          # CSV of BTC regimes the sleeve fires in
    bounce_long_btc_cells: str = "25-30:20-25,30-35:15-20"  # TIGHT (BTC RSI lo-hi : BTC ADX lo-hi) washout cells; empty = OFF
    bounce_long_size_mult: float = 1.0                 # investment multiplier (1.0 = no amplification)
    bounce_long_lev_mult: float = 0.05                 # leverage multiplier (0.05 × 20× base = 1× live observation)
    # Pair ATR minimum filter (June 1, 2026). Block entries when pair ATR% < min
    # — the dead-tape, no-fuel fade zone (mirror of the high-ATR runner finding).
    # LONG <0.25%: 5-batch 12% WR / -$230 (cleanest loser sub-band), 0 overlap with
    # fan>5 / BTC-RSI-50-55. SHORT side disabled (0 = off) pending evidence.
    pair_atr_min_long: float = 0.0
    pair_atr_min_short: float = 0.0   # Jun 1: SHORT <0.25% validated (5-batch 20% WR / -$257). trading_config.json = 0.25
    pair_atr_filter_enabled: bool = True
    # Jun 10: pair ATR CEILING for LONGs — distribution guard. Historic max unmatched-long
    # winner = HOME at ATR 2.49; ESPORTS (ATR 4.68, p100 outlier meme) was a -$220 DOA.
    # Blocks only pairs outside everything ever validated. 0 = disabled. Live = 2.5.
    pair_atr_max_long: float = 0.0
    # Jun 13 — ATR×GAP LONG block (DISCIPLINE-OVERRIDE, N=16 full / N=5 recent < 30).
    # The "volatile-and-already-extended" quadrant: a high-ATR pair that has ALREADY
    # run far above its 4hr trend = buying the exhaustion top, which mean-reverts
    # (ENJ -$253 in 57s). Unmatched longs ATR>=1.0 & gap>=0.5: N=16 31%WR -$611 demux
    # (recent 12-batch: N=5 20%WR -$414); the SAME high-ATR with gap<0.5 = 64-75%WR
    # POSITIVE (the genuine runner — PRESERVED, do NOT widen the gap floor toward it).
    # gap = (EMA13-EMA50)/EMA50*100, matches entry_pair_ema20_ema50_gap_pct field.
    # Orthogonal to keep-only-unmatched (lives INSIDE the unmatched cohort; removing
    # the quadrant rehabilitates NO banned C/W pattern). 0 atr_min OR disabled = off.
    # REVERT GATE: drop if would-be-blocked longs >=50% WR on N>=8 fresh.
    # 🔓 Sep-29 RE-OPENED (operator-directed, normal sizing; DECISION_LOG 133): JSON → false. The gate's only evidence was the
    # 16 June fills under the old exit stack and its revert gate had never been read (blocked longs leave no trades). Refused
    # Aug–Sep signals priced with one simplified momentum exit: 426 · 66% · +0.06 vs the longs we took 56 · 61% · +0.04 (same
    # simulator; sign agreement with live 82%) — not worse than what we take. Zone fills are identified on the order stamps:
    # MOMENTUM LONG with entry_atr_pct >= 1.0 AND entry_pair_ema20_ema50_gap_pct >= 0.5 (thresholds below stay as the zone
    # definition; PAIR_ATR_MAX 2.5 stays on). 🔒 TRIPWIRE, after every closed zone fill among the first 5: >= 4 losers OR summed
    # live-sized pnl <= -$400 → gate back ON. 🔒 VERDICT at N >= 10 closed zone fills opened on >= 6 distinct UTC dates: stays
    # open only if >= 61% winners AND mean pnl_percentage > 0; else back ON. Full wording: CLAUDE_CURRENT_STATE.md / DECISION_LOG 133.
    # Size note (on record): zone fills carry the ATR-widened −1.2 stop; ≈ −$340 per stop at a 2× cell on the $2,900 book.
    atr_gap_block_long_enabled: bool = False
    atr_gap_block_atr_min_long: float = 1.0
    atr_gap_block_gap_min_long: float = 0.5
    # Jun 10: RSI-SPIKE GUARD (LONG) — block when the pair's RSI one candle ago was below
    # this floor, i.e. RSI teleported from neutral into the entry zone in a single candle =
    # first-candle pump chase (VVV 44.6->65, PIPPIN 45.5->58.3). Complements the fan-window
    # block (fan sees candles 2-5 of a spike; this sees candle 1). Cross-batch: blocks the
    # ESPORTS/PIPPIN/PEPE/VVV meme spikes, kills only $60 of winners. 0 = disabled. Live = 50.
    # GATE: drop if it blocks >=3 would-be winners with no loser saves on fresh data.
    rsi_prev_min_long: float = 0.0
    # Jun 10 (refinement): the spike guard fires only when BOTH (a) rsi_prev < rsi_prev_min_long
    # AND (b) the 1-candle jump (rsi - rsi_prev) >= this. Historic behavior identical (every
    # prev<50 entry jumped >=4 mechanically — entries need RSI ~54+), but formally excludes the
    # 49.8->51 non-spike case. Jump SIZE alone does NOT separate (winner avg +5.6 vs loser +5.8;
    # jump>=5 = NET -$318) — the signal is "momentum born from below the 50 neutral line".
    # 0 = jump condition off (pure floor).
    rsi_spike_min_jump_long: float = 0.0
    # BTC 1h × BTC 5m RSI Direction Cross-Filter (May 26, 2026 PM).
    # Block entry when both BTC RSI timeframes are in specified directions.
    # Rule format: 2-char codes "RR" "RF" "FR" "FF" where first=1h dir, second=5m dir.
    # R=Rising (curr > prev), F=Falling (curr <= prev).
    # Multiple rules comma-separated. Empty = filter inactive.
    # Default SHORT="RR" — blocks SHORT when both 1h and 5m BTC RSI are rising
    # (double-countertrend setup). N=5 combined evidence, 60% WR, -$182, 20% NP rate.
    # 11th locked-discipline override per CLAUDE.md May 26 PM watchlist.
    btc_1h_5m_rsi_dir_filter_long: str = ""
    btc_1h_5m_rsi_dir_filter_short: str = "RR"
    btc_1h_5m_rsi_dir_filter_enabled: bool = True
    # BTC EMA13-EMA50 Gap × BTC ADX 2D Cross-Filter (May 19, 2026).
    # Catches the "BTC mid-extension + low/climax trend conviction" LONG loser zone
    # that single-axis filters can't express. Inside Gap [+0.10, +0.20%]:
    #   - ADX <22 = mean-revert (-$1,022 / 31t / 39% WR, 5 of 6 dates losing)
    #   - ADX 22-25 = healthy continuation (+$177 / 10t / 90% WR — RESCUE, preserved)
    #   - ADX 25-28 = climax (-$415 / 9t / 22% WR — added with N=9 override)
    # Format per rule: "<gapLo>-<gapHi>:<adxLo>-<adxHi>" (block when both ranges match).
    # Half-open ranges [lo, hi). Multi-rule comma-separated.
    btc_gap_btc_adx_filter_long: str = ""
    btc_gap_btc_adx_filter_short: str = ""
    # Master toggle. Same A/B pattern as other cross-filters.
    btc_gap_btc_adx_filter_enabled: bool = True
    # BTC ATR × BTC ADX 2D Cross-Filter (May 22, 2026).
    # Cross-batch SHORT evidence at BTC ADX ≥ 30:
    #   - BTC ATR <0.10% × BTC ADX ≥30 = 3 trades / 33% WR / -$159 ✗ killer
    #   - BTC ATR 0.10-0.15% × BTC ADX ≥30 = 17 trades / 100% WR / +$230 ★
    #   - BTC ATR 0.20-0.30% × BTC ADX ≥30 = 8 trades / 100% / +$83 ★
    # Mechanism: SHORTs at strong BTC trend (ADX ≥30) need volatility. Dead-quiet
    # BTC at strong trend = exhausted move + accumulated squeeze ammo. LONG mirror
    # shows OPPOSITE (8t / 88% WR at same cell) — asymmetric, SHORT-only filter.
    # Format per rule: "<atrLo>-<atrHi>:<adxLo>-<adxHi>" (block when both match).
    # Half-open ranges [lo, hi). Multi-rule comma-separated.
    btc_atr_btc_adx_filter_long: str = ""
    btc_atr_btc_adx_filter_short: str = "0.0-0.10:30-999"
    btc_atr_btc_adx_filter_enabled: bool = True
    # Jun 28, 2026 — MOMENTUM-SHORT dead-tape block (DISCIPLINE-OVERRIDE, N=5). Block momentum
    # SHORT entries when BTC ATR% < this. The two existing ATR floors miss this band: flip_fan_btc_atr_min
    # (0.10) is FLIP-only; btc_atr_btc_adx_filter_short (<0.10) also needs BTC ADX≥30. Momentum-shorts at
    # ATR 0.10-0.12 with normal ADX slip past both and die: across ALL 26 dedup momentum-shorts, the
    # ATR<0.12 band = N=5 / 0% WR / 100% DOA / -$638 (AAVE -242, PUMP -115, ONDO -106, NEAR -98, HYPE -77),
    # spanning the 06-27 22:12→06-28 10:46 dead-BTC pockets. ZERO winners ever killed (every momentum-short
    # win had ATR≥0.132). Asymmetric safety: the band contains only DOA shorts (BTC too quiet to fall).
    # On the 5 curated current-filter batches it fires 0× (neutral — no momentum-short dipped <0.132), so it
    # can only act in genuinely dead tapes. MOMENTUM-only (flip-shorts WIN in 0.10-0.12, +$340 — do NOT extend
    # the flip floor). Counter MOMENTUM_SHORT_LOATR. 0 = off. TIGHT REVERT: →0 if ANY momentum-short in the
    # ATR<0.12 band closes ≥+0.30% (first time it would kill a winner), OR if blocked-zone WR ≥40% on N≥10 fresh.
    momentum_short_btc_atr_min: float = 0.12
    # Jun 28, 2026 — MOMENTUM-SHORT weak-capitulation block (DISCIPLINE-OVERRIDE, N=4). Block momentum
    # SHORT when ALL three hold: range_position < range_max (capitulation entry near the low) AND pair
    # ATR% < atr_max (low volatility) AND pair ADX < padx_max (weak trend). The triple-weak signature =
    # a short with no follow-through → DOA straight to SL. On the COMBINED dedup pool the cell = N=4 (or 5
    # incl. the low-pADX C1 XLM) / 0%WR / all peak<0.10 / −$263..−$502, ZERO winners (the SUI +2.08% runner
    # has pADX 31.7, safely above padx_max). Blocks BY BEHAVIOR not by tag: a C1 capitulation short with
    # pADX<28 (e.g. XLM, the inside-band-2× DOA hole) IS caught here, while trend-backed C1 (pADX≥28) still
    # fires to resolve its N≥5 verdict gate. Distinct from momentum_short_btc_atr_min (that's BTC dead-tape;
    # this is PAIR weak-trend). Counter MOMENTUM_SHORT_WEAKCAP. enabled=False → off. TIGHT REVERT: disable
    # if ANY blocked-band trade closes ≥+0.30%, OR blocked-zone WR ≥40% on N≥8 fresh.
    momentum_short_weakcap_enabled: bool = True
    momentum_short_weakcap_range_max: float = 15.0   # block when entry range position % < this
    momentum_short_weakcap_atr_max: float = 0.45     # AND pair ATR% < this
    momentum_short_weakcap_padx_max: float = 28.0    # AND pair ADX < this
    # Jun 30, 2026 — MOMENTUM-SHORT W1-regime block (DISCIPLINE-OVERRIDE, N=20). Block a momentum SHORT that
    # matches pattern W1 ("HighConv trend") when entry BTC regime is in this comma-separated list. W1 fired as
    # a SHORT drains specifically in HEALTHY_BEAR: 2 direction-consistent windows (SCREENED_BASELINE 06-16→28 +
    # 06-29/30 batch) = W1 mom-short HEALTHY_BEAR N=20 / 40%WR / -$650 / avg -0.265%, while the non-W1 mom-short
    # CONTROL in the same regime is breakeven+ (N=7 / +$24 / +0.014%) → discriminator is W1, not the regime
    # (confound passed). Loss diffuse (no pair ≥60%). STRONG_BEAR W1 WINS (N=4/75%/+$229) → NOT listed (exempt).
    # Momentum-shorts reach the entry path; flips bypass (gated by _flip_filters). Counter MOMENTUM_SHORT_W1_REGIME.
    # Empty = off (filter universal-off). TIGHT REVERT (override): clear the list (→'') if this block's phantom
    # (LONG fade) goes net-NEGATIVE on N≥10 fresh (= the blocked shorts would have won).
    momentum_short_w1_block_regimes: str = ''  # REVERTED 2026-06-30 (was 'HEALTHY_BEAR'). Failed the cross-period
    # robustness test: the SAME W1+HEALTHY_BEAR+short entries WON +$1175/65%WR ≤06-13 and LOST -$650/40%WR 06-16→30
    # — the regime LABEL did not capture what changed (follow-through: peak% halved +0.61→+0.34, 73%→45% reached
    # +0.30). A robust filter encodes a stable entry-measurable condition; "HEALTHY_BEAR" did not → overfit-to-window.
    # Replaced by momentum_short_pair_vol_max (the one separator that holds in BOTH periods). Empty = off.
    # Jun 30, 2026 — MOMENTUM-SHORT high-pair-volume block. Block a momentum SHORT when entry pair-volume ratio
    # (current vol vs its own recent avg) >= this (0 = off). Mechanism: shorting into HIGH pair volume = climactic/
    # exhaustive move → bounce → fails to follow through; LOW pair volume = orderly continuation → follows through.
    # This is the ONLY entry variable that separates mom-short winners/losers WITHOUT inverting across periods:
    # pair_vol<1.0 = 69%WR/+$392 (06-16→30) AND 64%WR/+$449 (≤06-13); pair_vol>=1.0 = 28%WR/-$732 recent AND
    # net-negative ≤06-13 → blocking >=1.0 is +EV in BOTH windows (unlike W1, which was +EV only recently).
    # Momentum-only (flips bypass — handled in _flip_filters). NOTE: this is a MAX (block at/above); distinct from
    # the legacy pair_volume_threshold_short=1.1 which is a MIN (require >=, the OPPOSITE) and stays OFF. Counter
    # MOMENTUM_SHORT_PAIRVOL. DISCIPLINE-OVERRIDE (N=34 mom-short universe). (Jun-30 revert text — SUPERSEDED Sep-18 below) TIGHT REVERT: set 0 if pair_vol>=1.0
    # mom-shorts come back >=50% WR AND net-positive on N>=15 fresh, OR if pair_vol<1.0 (the kept side) drops <55% WR.
    # 2026-09-18 — TIGHTENED 1.0 → 0.86 (operator-directed DISCIPLINE-OVERRIDE, N below the locked N≥30 gate; DECISION_LOG
    # 2026-09-18 (68)). Master+current kept full-size mom-shorts: PVR≥0.86 = 15·40%·−$389·−0.22 vs <0.86 = 26·88%·+$1,029·+0.37;
    # blocked side worse in 5/6 batches, 13 pairs (top-2 35%), plateau 0.84–0.91, 0.86 = clean-space cut (winner 0.854 / loser
    # 0.871), single-variable shuffle P=0.005. Year replay disagreed but reproduces 0/10 live mom-short losers (invalid here).
    # NO phantom tracking of the blocked side (operator decision) → REVERT reads the KEPT side: back to 1.0 if PVR<0.86
    # mom-shorts fall <70% WR on N≥15 fresh fills.
    momentum_short_pair_vol_max: float = 0.86
    # Premium Multiplier (May 4, 2026 — Phase 3 Position Multiplier Mechanism, per CLAUDE.md May 3 design).
    # Format per rule: "<RSI_min>-<RSI_max>:<ADX_min>-<ADX_max>:<multiplier>", comma-separated.
    # Example: "55-60:22-25:2.0,60-65:18-22:1.5" — boost LONG entries in those two cells by the listed factor.
    # Empty = no rules active (everything 1.0×). Cells not listed default to 1.0×.
    # Hard cap clamps any per-cell value to `rsi_adx_multiplier_hard_cap` regardless of UI input — safety guard.
    # Conflict resolution: when a single trade matches BOTH a pair-level rule AND a BTC-level rule,
    # the HIGHER multiplier applies (max, not multiply). Rationale: independent confirmation bonus
    # would compound past the hard cap; HIGHER is safer + intuitive.
    rsi_adx_multiplier_long: str = ""  # Pair-level RSI x ADX multiplier rules for LONG
    rsi_adx_multiplier_short: str = ""  # Pair-level RSI x ADX multiplier rules for SHORT
    btc_rsi_adx_multiplier_long: str = ""  # BTC-level BTC RSI x BTC ADX multiplier rules for LONG
    btc_rsi_adx_multiplier_short: str = ""  # BTC-level multiplier rules for SHORT
    # Apply mode (May 21 — extended): "investment" | "leverage" | "both".
    #   "investment": only the invest_mult column is applied; lev_mult column is stored but inert.
    #   "leverage":   only the lev_mult column is applied; invest_mult column is stored but inert.
    #   "both":       BOTH columns apply (compounding) — effective notional = investment × invest_mult × leverage × lev_mult.
    rsi_adx_multiplier_target: str = "investment"
    # Two independent hard caps (May 21). Each multiplier is clamped to its own cap regardless of UI input.
    # In "both" mode, max effective notional = invest_cap × lev_cap. Default cap_inv=2.0 reproduces pre-change behavior.
    rsi_adx_multiplier_hard_cap: float = 2.5  # Investment-side hard cap (was the single cap pre-May-21).
                                              # Jul 26: 2.0 -> 2.5 — the QUIET BOOST (2.5x at PVR<0.68) was
                                              # silently clamped to 2.0 by this cap (review Critical: the
                                              # ship was a no-op). 2.5 = exactly the highest earned rung;
                                              # the future 3x step must raise this AGAIN consciously.
    rsi_adx_multiplier_lev_hard_cap: float = 2.0  # Leverage-side hard cap (NEW May 21)
    # Pattern Cell Ship Rules (May 21, NEW dimension) — per-pattern multipliers + fixed exits.
    # JSON list of objects with fields:
    #   pattern: signature to match. Supports (Jun 8 generalization):
    #       single code   "C4" | "W2"                    — fires when that C/W matches
    #       UNMATCHED     "UNMATCHED"                     — fires when NO C and NO W match
    #       combo (AND)   "C1+C6" | "C7+W2"               — fires when ALL listed codes match;
    #                                                        a mixed C+W combo resolves to the C
    #                                                        side (C-blocks-W priority)
    #   direction: "LONG" | "SHORT"
    #   inv_mult: float (default 1.0)            — investment multiplier
    #   lev_mult: float (default 1.0)            — leverage multiplier
    #   fixed_tp_pct: Optional[float]            — pnl% above which trade exits via PATTERN_FIXED_TP
    #   fixed_sl_pct: Optional[float]            — pnl% below which trade exits via PATTERN_FIXED_SL (negative value)
    #   block: Optional[bool] (Jun 8)            — if true, BLOCK entry entirely (counter PATTERN_CELL_BLOCK).
    #                                              Use for confirmed loser signatures (gate: N≥30, WR≤40%,
    #                                              Avg≤−0.20%, NP≥60%). Caps (fixed_sl) preferred for cohorts
    #                                              that still carry winners/runners — block only true junk.
    # Conflict resolution at engine: a trade matching ANY C pattern blocks all W-side
    # multiplier rules ("C presence blocks W treatment" — Option C from CLAUDE.md May 21
    # design discussion). Forward Unmatched cells NOT in initial ship (will be added
    # as proper pattern signatures once cross-batch identifies their structural shape).
    pattern_cell_rules: List = []
    # Extension Multiplier Rules (May 24, 2026) — Pair Distance from EMA13 multiplier dimension.
    # Each rule: dict with keys
    #   name: short label e.g. "L1b" (appears in source label as "EXT_L1b")
    #   direction: "LONG" or "SHORT"
    #   ext_min, ext_max: required range on entry_dist_from_ema13_pct (% from EMA13)
    #   pair_vol_max: optional — pair volume ratio max (e.g. 0.95 to require quiet pair tape)
    #   adx_delta_max: optional — ADX delta max (e.g. 0.3 to require slow momentum)
    #   inv_mult: investment multiplier (default 1.0)
    #   lev_mult: leverage multiplier (default 1.0)
    # Source label format: "EXT_{name}" — joined with "+" if multiple rules match.
    # Conflict resolution at engine: HIGHER wins across matching rules (same as
    # RSI×ADX cells). Hard caps via existing rsi_adx_multiplier_hard_cap +
    # _lev_hard_cap apply to the combined effective multiplier.
    # Cross-batch evidence at ship (May 24, post 3 LONG filters, May 22+ active window):
    #   L1b Ext +0.40-0.60% LONG: N=12 / 83% WR / +$256 / 2 dates / no NP losers
    #   L2a L1b × PairVol<0.95:   N=8  / 75% WR / +$165 / 2 dates / no NP losers
    #   L2b L1b × ADXΔ<0.3:        N=3  / 100% / +$274 / 1 date / no losers
    # All cells below the locked N≥30 gate but BE-compatible under new filter regime.
    # Operator-directed ship accepting the discipline override.
    # 2026-06-04 DEMOTED 2x->1x (all 3 LONG ext rules): cross-batch FULL pool turned
    #   negative — Ext0.4-0.6_L N=5/-0.216%/-$235, +QuietVol N=5/-0.352%/-$252 (both
    #   ✗ HARMFUL per Total$<0 N>=5 verdict); +SlowADX N=3/+$21 noise. Triggered by
    #   RENDER -$172 (2x-amplified; ~-$86 at 1x). Tags KEPT for tracking, sizing killed.
    #   "Caps for losers" — long side has no gross edge, so amplifying it is backwards.
    #   REVERT GATE: restore 2x only if Ext0.4-0.6_L reaches N>=15 fresh AND Total$>0.
    extension_multiplier_rules: List = []
    # ATR Multiplier Rules dimension REMOVED Jun 10, 2026 (was atr_multiplier_rules,
    # Jun 5 ship). All-time survivors of the Jun-10 guard stack in the Runner zone
    # (ATR 1.1-1.5): N=14, 36% WR, -$328 demux; current-era survivors above ATR 0.8:
    # N=0 (the ATR cap + fan + spike guards fence the zone). The May promotion was
    # earned under the pre-guard entry regime that no longer exists.
    # ATR-LOW fixed TP (Jun 5, 2026) — LONG exit, NOT a multiplier. entry_atr_pct <
    # atr_max AND pnl_pct ≥ tp_pct → exit "ATR_FIXED_TP L1" (a profit-LOCK; does NOT cut
    # DOA losers — those ride to stop). Locks the pop on the no-runner cohort.
    atr_low_fixed_tp_long_enabled: bool = False
    atr_low_fixed_tp_atr_max: float = 1.1  # entry_atr_pct strictly less than this = "pop-and-fade" cohort
    atr_low_fixed_tp_pct: float = 0.25     # LONG exits at this pnl% (profit-lock; never cuts a losing trade)
    # HARD TP (Jul 20, 2026) — flat profit cap, BOTH directions, parallel to the full exit
    # stack (runner trail untouched). Peak-based CF: baseline +$519 / Jul-20 batch +$338
    # norm; plateau 0.8-1.3% positive BOTH eras (0.7% flips negative on baseline = floor;
    # 1.0% beats 0.9% in both). Mechanism: runner trail is condition-based and captures
    # only ~35-50% of peak on wick round-trips (DEXE +3.64→+0.43 anatomy); TP is the
    # resting-order harvest of that class. ATR-scaling refuted (all k worse, 0.5×ATR
    # direction-inconsistent); atr05-leash combo refuted (cannibalize, −$257 BL).
    # 🔒 Revert gate: N≥15 fires — revert if forfeited-runner tail (post-exit
    # continuation in the Regret table) exceeds cumulative saves.
    hard_tp_enabled: bool = True
    hard_tp_pct: float = 1.0               # exit the tick pnl% reaches this (0 = disabled)
    # Jul 22 (operator-directed mechanism swap): HARD_TP LADDER — per-side rising profit
    # floors replace the flat cap, NO upper cap (MIRA +19.1% anatomy: any cap forfeits the
    # tail; ladder floors only fire on the way DOWN). Rungs "trigger:offset,...": peak
    # crosses trigger -> floor locks at trigger-offset (monotone). Baseline CF (exact-ish,
    # stepped floors are near-path-independent): per-side L1 (L 1.25 / S 1.00) = +$474 vs
    # flat-cap +$519 — traded ~$45 of steady wick-capture for unbounded tail upside +
    # DEXE-class collapse insurance (3.64%->0.43% actual; ladder floor 2.40). Runner trail
    # runs in PARALLEL (upside engine); ladder is the collapse floor. Empty string = legacy
    # flat hard_tp_pct (the revert path). 🔒 Revert gate: back to flat 1.0 (empty ladders)
    # if N>=10 ladder-managed fires (peak >= first trigger, >=3 dates) underperform the
    # exact flat-1.0 CF by >=$100 norm.
    hard_tp_ladder_long: str = "1.25:0.25,1.5:0.30,2.0:0.40,3.0:0.60,4.0:0.80"
    hard_tp_ladder_short: str = "1.0:0.25,1.5:0.30,2.0:0.40,3.0:0.60,4.0:0.80"
    # Jun 9, 2026 — "keep only unmatched longs". 4-cohort analysis (10-pool, current stack):
    # the LONG pattern library uniformly selects for LOSERS (every C/W pattern net-negative:
    # W6 −$574, W2 −$480, C7 −$261 demux), while TRULY-UNMATCHED longs (no C, no W) are the
    # edge (N=39, 85% WR, +$471 demux). When True, block any LONG matching ANY C or W pattern
    # (counter LONG_UNMATCHED_ONLY) — keep only the unmatched runner cohort. Pair this with
    # atr_low_fixed_tp_long_enabled=False: the fix-TP caps the pop-and-fade (matched) cohort,
    # but unmatched longs RUN (54% peak ≥0.40) — capping them at +0.25 strangles the edge, so
    # disable it and let them trail. (Coupling: if you re-enable matched longs, re-enable fix-TP.)
    long_unmatched_only: bool = False
    # Jul 10 SHIP (live JSON = 0.90): UNMATCHED-LONG crowded-entry DE-MUX. When an UNMATCHED long
    # would take the 2× cell multiplier but entry pair_volume_ratio ≥ this value, size at 1×
    # instead (sizing only — entry NOT blocked). Evidence: pool ladder is near-monotone — PVR
    # <0.90 = 29W/3L while the ≥0.90 zone is 10 trades · 60% WR · net-NEGATIVE at both sizings
    # (✗ HARMFUL sub-cell per the locked multiplier-verdict gate; catches HYPE/ME/PYTH/LDO).
    # Mechanism: PVR ≥ 0.90 = the volume burst already happened = buying someone's exit.
    # 🔒 Revert → 0 (full 2×) if fresh zone trades run ≥70% WR and net-positive at N≥8. 0 = off.
    long_unmatched_mult_pvr_max: float = 0.0
    # Jul 26 (operator patron fix): the de-mux TARGET multipliers are configurable, not hardcoded
    # 1x/1x — same Invest/Lev patron as every other sizing cell. Defaults reproduce the Jul-10
    # behavior exactly (full de-mux to 1x/1x). Values <=0 are coerced to 1.0 (a zero here would
    # zero the position). Sub-1x targets are legitimate (e.g. the PVR>=0.93 escalation read may
    # earn a sub-1x cap) — that decision stays behind its own gate, this only makes it a UI edit.
    long_unmatched_demux_inv_mult: float = 1.0
    long_unmatched_demux_lev_mult: float = 1.0
    # Jul 26: QUIET BOOST (operator-directed DISCIPLINE-OVERRIDE at N=19 < 30 gate — acknowledged;
    # tighter-than-standard revert below). The OPPOSITE end of the same PVR dial: UNMATCHED longs
    # entered on a QUIET book (pair-vol ratio < pvr_max) size at quiet_mult INVEST (lev unchanged —
    # the BE-compat rule blocks any lev-stacking until the cell shows real losses to test against).
    # Evidence: C5 quiet cohort 19-0 · avg +0.529% · 14 dates · top pair 24%; full PVR curve
    # monotonic with the cliff at 0.93 (quiet 100% / 0.68-0.90 ~78-83% / >=0.93 42%·-0.392).
    # Take-the-max semantics: replaces (not stacks) the UNMATCHED 2x for qualifying trades.
    # 🔒 TIGHT REVERT (pre-committed): -> 0 (back to 2x) if N>=8 fresh fires at 2.5x run WR<=60%
    # or cumulative dollar-delta vs 2x < 0; TRIPWIRE: any TWO never-positive quiet losses ->
    # immediate revert without waiting for N=8. 3x step / leverage route / boundary move: only at
    # the C5+step-gate merged read (N>=30) with BE-compat on observed losses. 0 = off.
    long_unmatched_quiet_mult: float = 1.5      # 2026-08-25 operator: 2.5 'too aggressive' → 2.0 (parity with the base UNMATCHED cell). 2026-10-05 (DECISION_LOG 206): 2.0 → 1.5 with the cell — equal to the cell the take-the-max boost is a no-op (kept as a field for a later re-arm)
    long_unmatched_quiet_lev_mult: float = 1.0  # LEV multiplier — KEEP 1.0 until BE-compat passes
                                                # on observed quiet losses (locked rule; 19-0 = untestable)
    long_unmatched_quiet_pvr_max: float = 0.68
    # ⚖️ 2026-10-12 (DECISION_LOG 283, operator "Ship all as asked" — DE-RISKING, no revert gate): MOMENTUM-LONG LEVERAGE multiplier.
    # Multiplies the leverage of EVERY open whose entry_strategy is MOMENTUM and direction LONG — the UNMATCHED path, every LONG pattern
    # cell, the doors (NONEXP_CALM3D, CROSS_OB_OPEN, ADX_SURGE_OPEN, quiet / de-mux cells) and the probe paths that open as MOMENTUM —
    # ON TOP of the cell's own lev multiplier (after its 2.0 hard cap and its floors): leverage = max(1, round(20 × cell_lev × this)),
    # then the bracket / balance-schedule caps as before (trading_engine.momentum_long_lev_factor / compose_leverage). Never shorts,
    # FRENZY_* / SURGE_* / BULLRUN / BEARRUN / flips / fades / spikes / bull- or bounce-long / MANUAL. JSON 0.5 → momentum longs 20× → 10×
    # (a 1×-floor probe stays 1×). Evidence: yr5 year momentum long −0.063 %/fill (578 fills) — 10× halves the $ at risk of an edge the
    # year does not show. ≤ 0 / blank = 1.0 (off); clamped to [0.05, 1.0] — a de-lever-only knob (scale-up stays a per-cell Pattern W
    # promotion). Stamps: orders.leverage = the effective leverage; orders.cell_lev_multiplier keeps the CELL's own multiplier.
    # 🔒 No revert gate (de-risking). Re-size up only on evidence (Pattern W bar on fresh fills at 10×). Code default 1.0 = no change.
    # ⚖️ 2026-10-14 (DECISION_LOG 289, operator-approved): JSON 0.5 → 0.05 — momentum longs 10× → 1× (a 1×-cell long 20 × 0.05 = 1×; a 2.0-lev
    #   cell → 2×; probes stay 1×); position at a ~$700 slot ~$7,000 → ~$700. Evidence: since 2026-10-01 25 real fills ≈ 33 % WR ≈ −0.2 %/fill;
    #   two-year replay re-priced to today −0.19 / −0.09 / −0.02 %/fill (2025 / 26-H1 / 26-H2), loss uniform, no separator
    #   (reports/YR6_WL_MOMENTUM.md; sleeve-kill checklist ①–④ run). 1× keeps the forward evidence for the ML observe lines at ~1/10 the cost.
    #   🔒 GATE (pre-committed): after 30 momentum-long fills at 1×, if avg < 0 at day-bootstrap 90 % and no ML observe line (BTC24H_DOWN,
    #   ADX_RISING_IN_REGIME, TREND_ALIGNED / PAIR_1H_DOWNTREND, BTC-CHOP, BURST) has reached its candidate bar → switch momentum longs OFF;
    #   if a line passes its bar → arm it and restore 0.5 (10×).
    #   ⚠ Code default 1.0 (= 20×, "off") is LARGER than the live 0.05: a missing JSON key would size momentum longs at 20×. Kept as-is (the
    #   engine reads ≤ 0 / blank as 1.0 too; the JSON always carries the key) — reported in DL 289, change both together if wanted.
    # ⏬ 2026-11-16 MOMENTUM SHORT LEVERAGE (DECISION_LOG 560, operator "ship the lower momentum shorts to 15x … while we define if we apply any
    # filter"): multiplies the leverage of every MOMENTUM SHORT open (the base row and every SHORT pattern cell — never flips / fades / SURGE /
    # Bear-Run / manual) on top of the cell lev: leverage = round(20 × cell lev × this), before the pair bracket / balance ceilings. Live 0.75
    # = 15× (was 20×): live 3 · 33 % · −$638 (each stop ≈ 2.9 % of the account); master full-size 49 · 78 % · +0.20 but Sep–Nov (BTC daily
    # uptrend) 23 · 65 % · −0.00 → 95 % WR floor below breakeven (DL 547 size by edge). De-lever only: ≤ 0 / blank = 1 (off), clamped 0.05–1.
    # Restore 1.0 if the sleeve re-proves (Jun–Aug level) at a batch review. DL 562 (operator 11-16 "change Momentum Long and Short to 10x"): live 0.5 = 10×.
    momentum_short_lev_mult: float = 1.0
    momentum_long_lev_mult: float = 1.0
    # ⛔ 2026-11-18 MOMENTUM ENTRY SWITCHES (DECISION_LOG 578, operator: "turn off the other sleeves; run in paper with Flatbase and this new
    # sleeve"): False = no NEW core momentum entry in that direction — every open_position call that would book entry_strategy MOMENTUM (the
    # ladder's base row, every pattern cell, the probes and doors that open as MOMENTUM) is refused (MOMENTUM_LONG_OFF / MOMENTUM_SHORT_OFF).
    # Flips, fades, FRENZY, FLATBASE, EXHAUSTION, Bull/Bear-Run, manual trades and the exits of open trades are untouched. momentum_*_lev_mult ≤ 0
    # reads as 1.0 (full size), so the lev field is NOT an off switch — these are. Code default True (on).
    momentum_long_entries_enabled: bool = True
    momentum_short_entries_enabled: bool = True
    # ⚖️ 2026-10-15 (DECISION_LOG 298, operator-approved "go with 5x"): momentum_long_invest_mult — the MARGIN share of every MOMENTUM LONG
    # open (same scope as momentum_long_lev_mult). The NOTIONAL never changes: the open keeps the notional of the PAIRED leverage
    # (momentum_long_lev_mult × this) at the full margin and locks only notional / leverage (trading_engine.momentum_long_inv_factor /
    # momentum_long_margin). JSON 0.2 with momentum_long_lev_mult 0.05 → 0.25: 1× at the full margin → 5× at 0.2 margin — same notional,
    # 5× less margin locked (more free balance for the other sleeves); CROSS margin → the same liquidation risk, the same P&L % (notional-based).
    # A pair whose bracket max leverage is below 5× keeps the DL 289 notional by using the FULL margin when the brackets allow it (bracket keep);
    # a balance → leverage schedule cap below 5× keeps the full margin (never a smaller notional). Min-margin guards judge the margin scaled
    # back (a smaller margin is never refused where today's passes). ≤ 0 / blank / unreadable = 1.0 (off); clamped to [0.05, 1.0].
    # ⚠ PAIRED KNOBS: notional at the full margin = 20 × momentum_long_lev_mult × momentum_long_invest_mult (today 0.25 × 0.2 = 0.05 → 1×) —
    # change them TOGETHER; back to 10×: lev 0.5 AND invest 1.0. The invest mult alone (lev left at 0.05) changes nothing.
    # 🔒 The DL 289 gate is unchanged (30 momentum-long fills, avg < 0 at day-bootstrap 90 % → momentum longs OFF) — it reads P&L %.
    momentum_long_invest_mult: float = 1.0
    # ⚡ Aug-10 CROWD-SPRINT DE-MUX (operator ship; the 3-era unmatched "Rest" hunt): de-size to
    # 1×/1× when global-vol ratio > gvr_min ∧ BTC EMA20 slope > slope_min — the FOMO window where
    # the fan trigger is beta noise, not pair-specific flow. 3-era window: 19·58%·−$714 pooled
    # (BASE blocked slice +$267 = ACT alone → BLOCK refused per the cross-pool rule; de-size =
    # keep the claim, withdraw the conviction). Takes precedence over the quiet boost.
    # 🔒 READ (frozen): N≥10 fresh window fires — WR≤45 ∧ Σ<0 → escalate to BLOCK proposal;
    # WR≥60 ∨ Σ>0 → revert the de-mux. Counter row = [UNMATCHED_SPRINT_DEMUX] logs. 0 = off.
    long_unmatched_sprint_demux_gvr_min: float = 0.74
    long_unmatched_sprint_demux_b20slope_min: float = 0.07
    # 🔥 Sep-18 LONG HEAT BLOCK (operator-directed DISCIPLINE-OVERRIDE — N 8 vs the locked N≥30 block gate;
    # DECISION_LOG 2026-09-18 (70)). Refuse a momentum LONG (UNMATCHED + CALM3D doors) when BTC EMA20 slope ≥ slope_min
    # ∧ BTC RSI(prev bar) ≥ rsi_prev_min ∧ bull breadth ≥ bull_pct_min ∧ BTC is within |exempt| % of its 30-day high.
    # Theory: BTC sprinting + already overbought + everyone already long = a late, carried entry with no follow-through
    # (all 4 zone losers never went positive: PYTH/BONK/SHIB/OP). Washed-out BTC (>10% below its 30d high) is EXEMPT —
    # Jun-18→Jul-2 every sleeve won there (55·91%). Master+current kept longs, today's real sizing: zone 8·50%·−$220
    # (BASE 3·67%·+$110 · B1 2·50%·−$71 · B3 1·+$32 · B4 1·−$103 · CUR OP −$188); OP = $188 of it. The two BTC legs are
    # negative on 3 independent sources; threshold grid (500 combos) gap positive in 100%. The SIZING half of the idea
    # already exists (Aug-10 crowd-sprint de-mux, gate 42). Blocked signals are NOT tracked (operator) →
    # (SUPERSEDED Sep-25 by the re-scope's tight revert above — with the BTC legs off, 2-flag neighbours cannot occur.)
    # 🔒 REVERT: if the visible 2-flag neighbours (entry_long_heat_flags==2, not washed out) come back ≥70% WR on N≥10
    # fresh longs COUNTED IN WINDOWS (all legs are market-wide → same-moment fills = ONE observation; the 8 zone
    # trades are 7 windows: PUMP+AVAX fired 20 s apart) → switch the block off. Bull% leg is inclusive (STX sat at 80.0).
    # Scope note: W2/W6 matched longs carry no exempt flag and would be blocked too — moot while both re-enables = 99. Any leg threshold 0 = that leg off; exempt 0 = no exemption. Fail-open.
    # 🔥→🫧 Sep-25 RE-SCOPE (operator-directed declared override; DECISION_LOG 116): the two BTC legs OFF (0) and the breadth
    # leg 80 → 85 — the block is now "momentum LONG at bull breadth ≥85%, unless BTC is washed out (>10% below its 30d high)".
    # Why: the Sep-18 4-leg zone missed the crowd losers by a hair (SHIB/DASH/PENGU BTC RSI 63.3-63.8 vs 64; DASH/PEPE/SHIB
    # slope 0.058-0.066 vs 0.07 — fitted thresholds), and at bull ≥85 BTC RSI does not separate (≥55 → 8·50%, ≥60 → 7·57%,
    # ≥64 → only AAVE, a winner). Breadth measures the crowd directly; mirror of the fan-flip bear ≥80 exhaustion zone.
    # Evidence — the FULL cohort the rule covers (bull ≥85, not washed out; incl. the 3 BASE longs the Sep-18 block already
    # screened out: PYTH −$98, PUMP +$160, AVAX +$48): 11·45%·−0.30%·−$619, 8 windows, window-bootstrap P(mean<0) 0.966, 90% CI
    # [−0.61, −0.03]. Washed-out winner AAVE +$197 stays exempt. Newly blocked vs today 8·38%·−$729; re-admits the old zone's
    # bull 80-85 fills (BONK −$91, STX +$32). No 84.4–86.4 fill exists → the 85 cut is insensitive over that gap. Ledger
    # 252·84%·+$14,205 → 246·85%·+$14,875. Expectancy bar: WR ✓ (45 < 61) · P ✓ (≥0.95) · windows ✓ (8) · N ✗ (11 < 15)
    # → declared override on sample size only. entry_long_heat_flags now counts the breadth leg only (0/1, was 0-3) [superseded by 208: 0-3 again].
    # 🔒 TIGHT REVERT → restore 0.07 / 64 / 80: first 6 blocked fires re-priced ([LONG_HEAT_BLOCK] log px + 1m klines, live
    # momentum-long exit) WR ≥60%, OR the Jan–Jun engine replay fails the expectancy bar for bull ≥85 momentum longs.
    # 🔁 Oct-5 REVERT of the Sep-25 re-scope (operator, DECISION_LOG 208): its pre-committed gate FIRED (first 6 blocked fires 6/6 won,
    # +1.68 %) and the extension kept winning (10 re-priced · 9 won · Σ +2.38 %) → back to the Sep-18 3-leg rule 0.07 / 64 / 80. Master
    # (in-sample, the re-scope's own design data) −$567: 2026-10-05a +$9,278 → 10-05b. 🔒 REVERT-OF-THE-REVERT (scout HEAT_ADMIT): the first
    # 10 momentum longs the re-scope WOULD have blocked (bull ≥85, BTC legs not both hot, not washed out) — mean pnl % < 0 → re-scope back.
    long_heat_block_enabled: bool = True
    long_heat_btc_slope_min: float = 0.07
    long_heat_btc_rsi_prev_min: float = 64.0
    long_heat_bull_pct_min: float = 80.0
    long_heat_exempt_off30d_max: float = -10.0
    # 🏦 Sep-23 MEGA-CAP EXCLUSION (operator override at N=10 — below the N≥30 bar, acknowledged; DECISION_LOG 110).
    # Refuse a momentum LONG (UNMATCHED + NONEXP_CALM3D doors only; every other sleeve/probe/flip/spike and the
    # bull-run sleeve exempt) when the pair's RAW eligible-universe volume rank (entry_pair_rank, stamped before
    # blacklist removal) is ≤ this. Evidence, current stack (116 momentum longs, Jun-17→Sep-23): rank ≤10 =
    # 10·50%·−0.17%·−$131 over 9 windows (HYPE 5 · SOL 3 · ADA 1 · XRP 1; ex-ADA 9·44%·−$373; avg% negative in
    # every era but B2 = the single ADA winner) vs rank 11-15 = 15·93%·+$1,920 · rank 16-20 = 10·50%·+$180 (not a
    # monotone gradient: one bad top bucket). Thesis: a 5m EMA-stack signal on a BTC-beta mega-cap is BTC noise;
    # the unmatched-long thesis is idiosyncratic flow, which lives in rank 11-60. Bull-run sleeve keeps the top 10.
    # ⚠ FITTED to momentum-long fills → resets MOMENTUM_LONG's OOS anchor to the ship date (readiness tracker).
    # 🔒 TIGHT REVERT (blocked signals leave no phantom → priced from the [LONG_MEGACAP_BLOCK] log lines on 1m
    # klines at each batch review): re-admit (→ 0) if the blocked cohort runs ≥60% WR ∧ Σ>0 on N≥8 across ≥3
    # windows. Counter LONG_MEGACAP_BLOCK. 0 = off. Fail-open on a missing rank. Ledger parity: current_stack_ledger +
    # build_master_pool (frozen 10) + screen_pool. ⚠ probes are exempt by the shared guard: if majors_probe is ever re-enabled,
    # BTC/ETH (rank 1-2) would enter as MAJORS_PROBE despite this gate (off today). ⚠ EVIDENCE SIGN rests on ONE fill: the 9
    # pre-B12 fills were 5W/4L·+$89; B12's XRP −$220 turned the cohort negative (avg% was already negative in every era but B2).
    long_megacap_rank_max: int = 0
    # 🌀👥 Oct-4 MOMENTUM-LONG CHOP ∧ BURST BLOCK (operator ARMED override — the analysis recommended KEEP OBSERVING; DECISION_LOG 201;
    # evidence reports/ML_CHOP_BURST_DEEP_2026-10-04.md). Refuse a MOMENTUM long (UNMATCHED + CALM3D doors + CROSS_OB / ADX-surge
    # admits; every sleeve / probe / spike / flip / bull-run / MANUAL exempt — same guard as the heat / mega-cap blocks) when BTC's
    # 72 h trend efficiency (bull-run monitor eff, 3-dp truncated = entry_btc_eff72) ≤ long_chop_burst_eff72_max AND another bot
    # fill (non-MANUAL, non-*_PROBE, open or closed) opened ≤ long_chop_burst_window_s before this decision (= sub-line A, the
    # 2nd+ fill of a burst in a directionless tape). Evidence: yr4 engine replay (3 seeds, Jan-04→Oct-03) CHOP∧2nd+ 13.7/seed/yr
    # on 14 days · 12 episodes · 34% WR (ML breakeven 67%) · −0.41 %/trade; block Δ +0.008 %/trade on the sleeve [CI −0.000,
    # +0.016], shuffled-label null p 0.03; negative in both halves, every seed, every LOMO fold and every sensitivity cell
    # (eff 0.005–0.015 × 60–300 s). Master (in-sample): LIT Jul-10 BASE −$112, WLD Oct-1 B15 −$283 (2 fills, 0 W). Below the
    # expectancy bar (N 13.7 < 15/seed, CI touches 0, carries 36 % < 50 % of the chop tier's loss; yr4 shares the tape the 0.007
    # line came from) → DECLARED OVERRIDE. Mechanism: several alts pop together on a BTC jolt inside a flat 72 h tape and
    # mean-revert together (stop-loss exits 59 % vs 34 %). Haircut 30–50 % → ≈ +0.004–0.005 %/trade, ≈ 1 refused fill a month.
    # Fail-OPEN on a stale/unknown eff72 or an unreadable prior-fill gap. The gap is measured at the entry DECISION (the analysis
    # measured opened_at→opened_at; this fill's opened_at lands seconds later → marginally more blocking at the 120 s edge).
    # Counter LONG_CHOP_BURST (Top Pairs block reason + Filter Blocks). Stamp entry_chop_burst_prior_fill_s on every momentum
    # fill. Builder parity: build_master_pool.py CHOP_BURST (frozen 0.007 / 120). Code default OFF; trading_config.json ON.
    # 🔒 PRE-COMMITTED REVERT: the first 6 refused signals ([LONG_CHOP_BURST] log lines: pair, px, time) re-priced with the
    # live momentum-long exit replica → WR ≥ 50 % OR Σ > 0 ⇒ long_chop_burst_block_enabled = false.
    long_chop_burst_block_enabled: bool = False
    long_chop_burst_eff72_max: float = 0.007
    long_chop_burst_window_s: float = 120.0
    # 🚪 Sep-18 NARROWED OVERBOUGHT BAND (operator-directed override of the gate-49 three-phase protocol — 2 phases, both
    # rally starts; DECISION_LOG 2026-09-18 (71)). The `70-100:40` band of btc_rsi_adx_filter_long acts as "never long
    # while BTC RSI > 70" (btc_adx_max_long caps ADX at 40). It is now WAIVED when BTC's 72h return < r72_block_min
    # (breakout from a base) and KEPT when BTC is already extended. Evidence: blocked-signal replays Aug-17 8·6W/1L +
    # Sep-18 17·14W/3L (83% vs 74% random-entry control; ~6 distinct moments on 2 days); the only live fills in the zone
    # (old pool May-Jun, older exits) 22·59%·−0.11 vs pool −0.14 — all 22 had 72h < +5%; BTC history Dec→Sep, 601 RSI>70
    # crossings: −1% dip within 4h = 19% from a flat base vs 47% when 72h ≥ +5% (N=43). Band binds ~51 h / 3 months; the
    # narrowed rule opens ~92% of them. Admitted longs are UNPROVEN → sized invest_mult × lev_mult (ship 1×/1×; 0 = normal
    # cells) and tagged cell_src CROSS_OB_OPEN (own Multiplier Cell Performance row). Un-block → FAIL-CLOSED on a
    # missing/stale 72h reading. Heat block + every other long gate still apply. Bull-run sleeve untouched (own path).
    # 🔒 READ at N≥10 CROSS_OB_OPEN fills over ≥3 distinct days: WR≥60% ∧ Σ>0 → release to normal sizing (invest_mult 0);
    # WR≤50% ∨ Σ<0 → long_cross_ob_narrow_enabled=false (full band back).
    # ⛔ Sep-28 SWITCHED OFF (operator-directed override BEFORE its own N≥10 read — 0 live fills in 10 days; DECISION_LOG 121).
    # Full-year engine replay, CROSS_OB_OPEN longs, unique setups: yr2 Jan–Sep 201·53%·−0.11%/setup (−0.19%/fill), WR vs
    # breakeven 53/70, 95% day-bootstrap P(<0) 0.987, 119 days, worst day 5% of the loss, 8/9 months negative · yr3 Jul–Sep
    # 62·49%·−0.31%/setup, P(<0) 1.00, 34 days, worst day 11%. Rest of momentum longs yr2 −0.09 · yr3 −0.10 per setup. Master
    # pool impact 0 (no CROSS_OB fills ever). Default False so a missing key can never re-open the band.
    long_cross_ob_narrow_enabled: bool = False
    long_cross_ob_rsi_min: float = 70.0
    long_cross_ob_r72_block_min: float = 5.0
    long_cross_ob_invest_mult: float = 1.0
    long_cross_ob_lev_mult: float = 1.0
    # ⚡ Sep-28 BTC ADX-SURGE WAIVER (operator-directed ARMED override; DECISION_LOG 123). A momentum LONG refused ONLY by
    # a BTC-level ADX gate — the ADX floor (btc_adx_min_long) or a btc_rsi_adx_filter_long band whose RSI floor is below
    # band_rsi_max (the 50-55 / 55-60 bands; the ≥70 band is never lifted) — is admitted when BTC's 5m ADX rose ≥ min_delta
    # vs the previous bar AND BTC EMA20 slope > slope_min (a flat-base breakout: live Sep-28 16:00-16:23 UTC, BTC RSI 52→74
    # with ADX 17-20, refused at every scan). Every pair-level gate still applies. EVIDENCE IS SPLIT (year replay journals,
    # yr2 seed 1, per 5m bar, BTC +0.4% before −0.4% within 2 h, inside the blocked zones): ΔADX≥1.5 ∧ slope>0.05 Jan–Apr
    # 115 bars 34% up / 52% down (edge −18) vs May–Sep 142 bars 49% / 30% (edge +19) — sign flips between halves; weaker
    # variants ≈ 0. Shipped ARMED at 1×/1× (own cell row ADX_SURGE_OPEN; CALM3D doors keep their tag, all admits carry
    # orders.adx_surge_open). Un-block → FAIL-CLOSED on any missing reading. Default OFF; the JSON arms it.
    # 🔒 REVERT (pre-committed, tight — a loosening): first 10 admitted fills over ≥3 distinct days: WR ≤ 50% ∨ Σ$ < 0 →
    # long_btc_adx_surge_enabled=false.
    long_btc_adx_surge_enabled: bool = False
    long_btc_adx_surge_min_delta: float = 1.5
    long_btc_adx_surge_slope_min: float = 0.05
    long_btc_adx_surge_band_rsi_max: float = 60.0
    long_btc_adx_surge_invest_mult: float = 1.0
    long_btc_adx_surge_lev_mult: float = 1.0
    # 📓 Sep-18 DECISION JOURNAL (DECISION_LOG 2026-09-18 (74)) — records what the bot saw and decided (SCAN header, every
    # gate BLOCK with the pair's indicator snapshot, ADMIT, OPEN, EXPIRED) as JSONL files under /opt/scalpars-data/journal
    # (one per UTC day, gzipped on rollover, deleted after retention_days). File-only — never touches the DB, never raises
    # into the trading path, changes NOTHING about trading. Purpose: exact ground truth to calibrate the engine-replay
    # harness (which reproduced live winners 2-3× more often than live losers) and to answer 'why no trades' without a
    # log bundle. Retrieved through the EB log bundle (predeploy hook registers the folder). Replay sets SCALPARS_JOURNAL_OFF.
    decision_journal_enabled: bool = True
    decision_journal_retention_days: int = 45
    # Jul 6: W2 RE-ENABLE, 1h-rising conditioned (operator-directed; first matched-long cell back
    # since the Jun-9 block). Admit a W2-matched long (macro tailwind; NO C co-match) when BTC 1h
    # slope ≥ this value. Evidence: historical live W2 longs split hard on 1h — rising ≥+0.05 =
    # 29·72%WR vs pullback ≤−0.05 = 14·14%·−0.55 (refute-only history REFUTES unconditional
    # re-enable, does NOT refute the conditioned cell); current-stack phantoms W2 ≈10·90%·+0.39
    # (> friction); theory: W2 = continuation-with-macro — needs the hourly engine RUNNING
    # (mirror: W6 prefers the pullback — same variable, opposite sign, mechanism-coherent).
    # ⚠ phantom N ≈10 < the registered N≥20 gate = operator override. Trades at the W2 pattern
    # cell's 1× (no UNMATCHED 2×). 🔒 TIGHT REVERT: →99 (off) if live W2-rising longs ≤50% WR
    # or net-negative on N≥8. 99 = off; ship 0.05.
    long_w2_reenable_1h_min: float = 99.0
    # Jul 6: W6 RE-ENABLE, 2D-conditioned (operator-directed; second matched cell back). Admit a
    # W6-matched long (laggard catch-up; NO C co-match) when BTC 1h slope ≤ long_w6_reenable_1h_max
    # (the dip = the discount) AND EMA5 stretch ≥ long_w6_reenable_stretch_min (the laggard is
    # actually waking up). Head-to-head on identical rows (dedupe_pool_FULL, refute-only):
    # pullback∧thrust = 23·78%WR (eraA 8·100%·+0.43 / eraB 15·67%) — the ONLY W6 cell consistent
    # in both eras; pullback alone FAILED the era test (eraB 46%); thrust alone 65%. Mirror logic
    # vs W2: W2's signature includes pair momentum (thrust redundant); W6's excludes it (thrust
    # mandatory). ⚠ WEAKEST override yet: 2D cell search-derived, eraB $≈breakeven under OLD
    # exits, phantom N=2. Trades at the W6 cell 1×. 🔒 TIGHT REVERT: →99/off if live cohort
    # ≤50% WR or net-negative on N≥8. 1h_max 99 = off; ship −0.05 / stretch_min 0.31.
    long_w6_reenable_1h_max: float = 99.0
    long_w6_reenable_stretch_min: float = 0.31
    # BTC 1h Slope × BTC ADX Multiplier Rules (May 24 evening, 2026) — NEW dimension.
    # Sister to btc_rsi_adx_multiplier (existing) and extension_multiplier (today).
    # JSON-list format (not the string-CSV format used by btc_rsi_adx_multiplier_*)
    # because BTC 1h slope can be negative and the string-CSV format conflates `-`
    # as both negative-sign and range-separator. Each rule:
    #   {"name": str, "direction": "LONG"/"SHORT",
    #    "slope_min": float, "slope_max": float,
    #    "adx_min": float, "adx_max": float,
    #    "inv_mult": float, "lev_mult": float}
    # Both ranges half-open [min, max). HIGHER inv wins on overlap with other dims.
    # Source label: "BTC1H_{name}" (e.g., "BTC1H_M2_SHORT").
    # Cross-batch evidence at ship (May 24 full-pool structural analysis):
    #   M2 SHORT BTC 1h Slope 0 to +0.10 × BTC ADX 25-30:
    #     N=17 / 88% WR / +0.16% Avg / +$159 / 5 dates / 20% BE-rescue / NP 6%
    #   M3 LONG  BTC 1h Slope -0.20 to -0.10 × BTC ADX 18-25:
    #     N=17 / 76% WR / +0.17% Avg / +$156 / 4 dates / 23% BE-rescue / NP 6%
    # Both pass strict BE-floor + median-win + BE-rescue gates per CLAUDE.md
    # locked May 24 methodology.
    # Oct-5: both cells retired (DECISION_LOG 211) — dormant since Jun-9 (pattern cells override), live record 11 · 36 % · −0.42 %.
    # Field + engine lookup kept (empty list → 1.0×); the dashboard editor and perf table were removed.
    btc_1h_slope_btc_adx_multiplier_rules: List = []
    # Entry Quality Score multiplier (May 18 → REMOVED May 21): the Score-based 1D
    # multiplier dimension was retired after cross-batch evidence showed cells
    # decaying or showing no edge over baseline. See CLAUDE.md May 21 removal entry.
    # The Score block filter below (entry_quality_score_filter_enabled) is unaffected
    # — that's the entry-blocking mechanism, separate from the position-sizing one.
    # Entry Quality Score block filter (May 15 PM, opt-in). Toggle + threshold.
    # When enabled, blocks entries with entry_quality_score <= block_max.
    # Threshold semantics match the table: block_max=1 → blocks Score 0 AND
    # Score 1; block_max=2 → blocks Score 0,1,2; etc.
    # Cross-sample evidence (CLAUDE.md May 15 watchlist): Score ≤ 1 across 10
    # archived samples + today = N=95, 34.7% WR, −$684, direction-consistent.
    # Ship gated behind explicit operator opt-in; default disabled.
    entry_quality_score_filter_enabled: bool = False
    entry_quality_score_block_max: int = 1
    # Fast Exit (May 15 PM, opt-in). Quick-profit lock for trades that hit a
    # threshold within a small window after entry. Mirrors the Fast-Exit
    # Counterfactual table's mechanic but fires LIVE — the moment price ticks
    # at or above the threshold within the window, the trade closes at that
    # price. Distinction from the counterfactual: the table uses
    # peak_reached_at as proxy (conservative); live fires on first qualifying
    # tick. So live results may lock smaller profits than the counterfactual
    # implied on big peakers (closer to the threshold itself).
    # Close reason: "FAST_EXIT L1".
    fast_exit_enabled: bool = False
    fast_exit_threshold_pct: float = 0.20  # P&L % required to fire
    fast_exit_window_minutes: int = 2      # Time window since opened_at (inclusive)
    # Fast Exit L2 (May 19, 2026) — "slow climber" tier between L1 and trailing.
    # L1 catches fast bursts (peak ≥0.20% in 2min). Trailing arms at peak ≥0.50%.
    # L2 fills the gap: trades that build to 0.40% over 2-5min then would die
    # without ever hitting trailing's 0.50% arming threshold.
    # Logic: L1 wins on overlap (fires first if peak hits 0.20% within 2min).
    # L2 fires only when L1 didn't (peak crosses 0.40% in the 2-5min window).
    # Close reason: "FAST_EXIT L2". Auto-included in Post-Exit Regret table
    # (no whitelist) and post-exit running state preservation (startswith FAST_EXIT).
    fast_exit_l2_enabled: bool = True
    fast_exit_l2_threshold_pct: float = 0.40
    fast_exit_l2_window_minutes: int = 5
    # May 25, 2026 — ATR-normalized FE thresholds. Mirror of trailing_atr_multiplier
    # primitive. Formula: effective_threshold = max(fixed_threshold, entry_atr_pct × multiplier).
    # Prevents FE from firing on sub-noise moves on high-ATR pairs (e.g. on a 1.5%
    # ATR pair, 0.20% is sub-candle noise — at multiplier 0.50, FE waits for 0.75%
    # before firing). Cross-batch evidence (888-trade pool): post-FE give-up scales
    # monotonically with ATR (0.225pp at <0.3% ATR → 3.92pp at >1.5% ATR).
    # Counterfactual at 0.50: +$2,345 across 31 FE-skip trades. Set multiplier to
    # 0.0 to disable ATR floor entirely (preserves fixed threshold).
    fast_exit_l1_atr_multiplier: float = 0.50
    fast_exit_l2_atr_multiplier: float = 0.50
    # May 25, 2026 — ATR-floor caps. The ATR multiplier alone can drive the
    # effective FE threshold absurdly high on extreme-ATR pairs (e.g., XAN
    # at ATR 1.6% gave eff threshold 0.84% — peak never reached, FE never
    # fired, trade rode to SL). Cap bounds the floor: effective_threshold =
    # min(cap, max(fixed_threshold, entry_atr_pct × multiplier)).
    # Differentiated by tier to preserve FE1/FE2 semantics:
    #   - L1 cap 0.60 (fast-burst tier stays eager)
    #   - L2 cap 0.80 (slow-climber tier stays patient)
    # Cross-batch evidence: May 25 PM batch had 3 XANUSDT FE-saves (ATR 1.6%)
    # that would have ridden to SL without the cap. Set cap to 0 to disable.
    fast_exit_l1_atr_floor_cap_pct: float = 0.60
    fast_exit_l2_atr_floor_cap_pct: float = 0.80
    # Pattern C Tracker (May 19, 2026 — observation-only, no behavior change).
    # Captures 4 candidate Pattern C precursor signatures at entry for each
    # direction. Pattern C = trade peaks <+0.10% (never positive). Multiple
    # structural causes (capitulation chase, macro counter-trend, stretch
    # exhaustion, low-vol chop) tested simultaneously. Locked promotion gates
    # at N≥30 matches per pattern. See CLAUDE.md May 19 entry.
    pattern_c_tracker_enabled: bool = True
    # SHORT C1 — Capitulation chase
    pc_short_c1_rngpos_max: float = 15.0
    pc_short_c1_pair_gap_max: float = -0.50
    pc_short_c1_adxd_min: float = 1.0
    # Jun 28 — C1 SHORT multiplier breadth-SCOPE (de-mux outside the window). The C1 capitulation-chase
    # 2× only EARNS its multiplier in the 70–85 bear-breadth band: cross-pool (13-batch May26-Jun13 +
    # all-history) the 70–85 band = 73–76% WR / +avg% / +$, while BOTH tails (<70 and ≥85) are 50–60%
    # WR / −avg% and the 2× merely amplifies their fat-tail DOA losers. So when a C1 SHORT cell rule
    # would size >1×, KEEP the multiplier only if lo ≤ entry_bear_pct < hi, else DE-MUX to 1× (sizing
    # change only — entry is NOT blocked; a 50%-WR cohort must not be blocked, only de-amplified). 06-28:
    # AAVE (bear 87) −$242→−$121 and HYPE (bear 62) −$186→−$93 = +$214 batch. enabled=False → no de-mux.
    # 2026-06-29: C1 SHORT 2× REVERTED to 1× (see pattern_cell_rules C1 inv_mult 2.0→1.0) — pooled
    # in-sample+forward C1 SHORT is 1W/4L / −$661@2× (−$330@1×), losing at EVERY quality score (qs=2
    # holds the only winner; qs≥3 = 0W/2L), so the 2× was amplifying a now-losing cell on contaminated
    # evidence. With C1 flat at 1× the breadth de-mux is moot → DISABLED. Re-enable only if C1 re-earns
    # a multiplier (N≥30, WR≥70%, +avg%) cross-batch.
    c1_short_demux_breadth_enabled: bool = False
    c1_short_demux_breadth_lo: float = 70.0   # keep the C1 2× only when entry_bear_pct ≥ this …
    c1_short_demux_breadth_hi: float = 85.0   # … AND entry_bear_pct < this; outside → 1×
    # SHORT C2 — Macro counter-trend (BTC RSI rising + BTC ADX falling + BTC Gap > -0.05)
    pc_short_c2_btc_gap_min: float = -0.05
    # SHORT C3 — Stretch exhaustion
    pc_short_c3_stretch_min: float = 0.40
    pc_short_c3_pair_adx_min: float = 30.0
    pc_short_c3_rngpos_max: float = 15.0
    # SHORT C4 — Low-vol chop
    pc_short_c4_btc_atr_max: float = 0.15
    pc_short_c4_btc_adx_max: float = 22.0
    pc_short_c4_pair_adx_max: float = 25.0
    # LONG C1 — Climax chase (mirror)
    pc_long_c1_rngpos_min: float = 85.0
    pc_long_c1_pair_gap_min: float = 0.50
    pc_long_c1_adxd_min: float = 1.0
    # LONG C2 — Macro counter-trend (BTC RSI falling + BTC ADX falling + BTC Gap < +0.05)
    pc_long_c2_btc_gap_max: float = 0.05
    # LONG C3 — Stretch exhaustion
    pc_long_c3_stretch_min: float = 0.40
    pc_long_c3_pair_adx_min: float = 30.0
    pc_long_c3_rngpos_min: float = 85.0
    # LONG C4 — Low-vol chop (same as SHORT)
    pc_long_c4_btc_atr_max: float = 0.15
    pc_long_c4_btc_adx_max: float = 22.0
    pc_long_c4_pair_adx_max: float = 25.0
    # C5 — Slow Climber Death (weak-trend slow bleed; common LONG failure)
    # SHORT mirror: weak-trend slow bleed up (slope ≥ -0.05% = flat or weakly bearish)
    pc_short_c5_pair_adx_max: float = 22.0
    pc_short_c5_adxd_max: float = 0.3
    pc_short_c5_ema20_slope_min: float = -0.05  # slope ≥ this = flat/weak (SHORT slow death zone)
    pc_long_c5_pair_adx_max: float = 22.0
    pc_long_c5_adxd_max: float = 0.3
    pc_long_c5_ema20_slope_max: float = 0.05  # slope ≤ this = flat/weak (LONG slow death zone)
    # C6 — Macro over-extended same direction (BTC about to climax, drags pair)
    # LONG: BTC RSI high + ADX strong + above 4hr trend = late BTC top
    # SHORT: BTC RSI low + ADX strong + below 4hr trend = late BTC bottom
    pc_short_c6_btc_rsi_max: float = 35.0
    pc_short_c6_btc_adx_min: float = 28.0
    pc_short_c6_btc_gap_max: float = -0.15  # BTC clearly BELOW 4hr trend
    pc_long_c6_btc_rsi_min: float = 65.0
    pc_long_c6_btc_adx_min: float = 28.0
    pc_long_c6_btc_gap_min: float = 0.15  # BTC clearly ABOVE 4hr trend
    # C7 — Pair Countertrend Bounce (NEW May 20 — dead-cat / failed-breakdown pattern)
    # LONG: pair deeply BELOW 4hr trend + declining slope + mid-range = dead-cat bounce LONG
    # SHORT: pair deeply ABOVE 4hr trend + rising slope + mid-range = failed-breakdown SHORT
    pc_long_c7_pair_gap_max: float = -0.50  # pair_ema20_ema50_gap ≤ this = deep countertrend
    pc_long_c7_ema50_slope_max: float = -0.05  # ema50_slope ≤ this = 4hr trend declining
    pc_long_c7_rngpos_min: float = 40.0  # RngPos ≥ this = bot longing mid-range bounce (not capitulation low)
    pc_short_c7_pair_gap_min: float = 0.50  # pair_gap ≥ this = pair stretched above 4hr trend
    pc_short_c7_ema50_slope_min: float = 0.05  # ema50_slope ≥ this = 4hr trend rising
    pc_short_c7_rngpos_max: float = 60.0  # RngPos ≤ this = bot shorting mid-range pullback (not blow-off top)
    # C8 — Oversold/Overbought Chop (NEW May 20 — hypothesis from C4 sub-pattern analysis)
    # Mechanism: pair entered at range extreme with sharp ADX accel during low-BTC-vol regime
    # where pair itself has NO clear direction (|gap|≤0.20). Bot reads RSI extreme + EMA cross,
    # signal fires, but chop dictates the trade gets squeezed (SHORT) or fades (LONG) instead
    # of riding continuation.
    # Cross-batch backtest (May 20): N=46 / 61% WR cross-batch (winner cohort).
    # Today's batch (May 20): N=3 SHORT / 0% WR / -$174 (loser cohort).
    # Observation-only — let live data resolve whether it's a real loser pattern or regime noise.
    pc_long_c8_rngpos_min: float = 75.0  # RngPos ≥ this = LONG at top of range
    pc_long_c8_adx_delta_min: float = 1.0  # ADXΔ ≥ this = sharp ADX acceleration
    pc_long_c8_pair_gap_abs_max: float = 0.20  # |pair_gap| ≤ this = pair NOT in clear trend
    pc_long_c8_btc_atr_max: float = 0.15  # BTC ATR ≤ this = low-vol regime (chop)
    pc_short_c8_rngpos_max: float = 25.0  # RngPos ≤ this = SHORT at bottom of range
    pc_short_c8_adx_delta_min: float = 1.0  # ADXΔ ≥ this = sharp ADX acceleration
    pc_short_c8_pair_gap_abs_max: float = 0.20  # |pair_gap| ≤ this = pair NOT in clear trend
    pc_short_c8_btc_atr_max: float = 0.15  # BTC ATR ≤ this = low-vol regime (chop)
    # C9 — Low-vol Countertrend Chop (NEW May 20-late, the "tight C4-LOSS" sub-pattern)
    # C9 = C4 base + MILD countertrend pair_gap. Catches losses where the bot
    # enters into a pair that's slightly against its own 4hr trend WHILE BTC is
    # in low-vol regime. Different from C7 (deep countertrend ≤ -0.50%) — C9 is
    # the milder variant where pair is BARELY going the wrong way but chop kills
    # follow-through.
    # Origin: today's C4 LONG deep-dive — EDEN losers had PairTGap -0.88 to -1.13%
    # (clearly negative) while FIDA/DASH had PairTGap +0.66/-0.085 (neutral-to-positive).
    # C7 misses these because EDEN slopes weren't ≤ -0.05%.
    # Observation-only. Per CLAUDE.md May 19 promotion gate (N≥30, WR≤40%, Avg≤-0.20%).
    pc_long_c9_btc_atr_max: float = 0.15  # BTC ATR ≤ this = low-vol regime
    pc_long_c9_btc_adx_max: float = 22.0  # BTC ADX ≤ this = no BTC trend conviction
    pc_long_c9_pair_adx_max: float = 25.0  # Pair ADX ≤ this = no pair trend conviction
    pc_long_c9_pair_gap_max: float = -0.10  # PairTGap ≤ this = pair countertrending vs LONG (mild)
    pc_short_c9_btc_atr_max: float = 0.15  # BTC ATR ≤ this = low-vol regime
    pc_short_c9_btc_adx_max: float = 22.0  # BTC ADX ≤ this = no BTC trend conviction
    pc_short_c9_pair_adx_max: float = 25.0  # Pair ADX ≤ this = no pair trend conviction
    pc_short_c9_pair_gap_min: float = 0.10  # PairTGap ≥ this = pair countertrending vs SHORT (mild)
    global_volume_filter_enabled: bool = False  # Gate trades when top-N aggregate volume is below average
    global_volume_threshold_long: float = 1.05  # MIN global volume ratio to allow LONGs (block if vol < this)
    global_volume_threshold_short: float = 1.05  # MIN global volume ratio to allow SHORTs (block if vol < this)
    # SHORT-only MAX-side cap with BTC CAPITULATION OVERRIDE (May 11, 2026 — multi-axis filter).
    # Block SHORTs when GlobalVol > max UNLESS BTC is in capitulation state.
    # Multi-batch evidence (47 SHORTs at GlobalVol >1.05, 5 batches):
    #   - Capitulation cell (BTC RSI < 30 AND BTC slope < 0): N=19, 63% WR, +$157 ★ (preserve — ride cascade)
    #   - Non-capitulation cell: N=28, 29% WR, -$243 ✗ (block — whip/squeeze risk)
    # The high-vol SHORT loser pattern is conditional on BTC NOT being in capitulation.
    # When BTC is dumping (RSI low + slope falling), high vol = selling climax = SHORT-friendly.
    # When BTC is bouncing/chopping, high vol = two-sided fight = squeeze risk for SHORTs.
    # See CLAUDE.md May 11 SHORT capitulation finding for full analysis.
    global_volume_max_short: float = 0.0  # MAX GlobalVol cap for SHORTs (0 = disabled)
    global_volume_max_short_capitulation_rsi: float = 30.0  # Override threshold: skip block if BTC RSI < this (signals deep oversold)
    global_volume_max_short_capitulation_slope: float = 0.0  # Override threshold: skip block if BTC slope < this (signals falling; negative = down)
    # Capitulation override GV CAP (May 27, 2026 — see CLAUDE.md).
    # Even when BTC is in capitulation (RSI<30 AND slope<0), CAP the override at this GV value.
    # Today's TON SHORT at GV 5.24 + capitulation conditions hit -$232 — extreme GV signals
    # blow-off-the-top volume that overpowers capitulation continuation. 0 = disabled (legacy behavior).
    # Default 2.0 = override fires only when GlobalVol ≤ 2.0; SHORT blocked when GV > 2 regardless.
    global_volume_max_short_capitulation_gv_cap: float = 0.0
    # Jun 5, 2026 — master toggle to REMOVE the SHORT capitulation override entirely.
    # When False, the override never fires: a SHORT at GlobalVol > global_volume_max_short
    # is ALWAYS blocked, regardless of BTC capitulation (RSI/slope). Rationale: the override
    # let through violent-spike SHORTs (the May-27 TON/FET/UNI/AVAX cohort) that bounced.
    # NOTE: this is a no-op unless global_volume_max_short > 0 (the cap must be active for
    # there to be an override to remove). Default True = legacy behavior (override active).
    global_volume_max_short_capitulation_override_enabled: bool = True
    pair_volume_filter_enabled: bool = False  # Gate trades when per-pair volume is below its own average
    pair_volume_threshold_long: float = 1.10  # Min pair volume ratio to allow LONGs
    pair_volume_threshold_short: float = 1.10  # Min pair volume ratio to allow SHORTs
    # May 10 evening: intersection-style rescue clause for global volume filter.
    # When global vol filter would block, the pair is rescued from blocking if
    # its absolute 24h USD volume is ≥ this threshold. 0 = disabled.
    # Independent per direction. Effective mechanism: filter A (Global<0.95)
    # AND (Pair Vol $ < rescue_threshold) — large-cap pairs in quiet markets pass.
    pair_volume_usd_rescue_long: float = 0.0
    pair_volume_usd_rescue_short: float = 0.0
    # May 25: rescue MAX ceiling. Rescue clause only fires when GlobalVol < this
    # value. Above the ceiling but below global_volume_threshold_* = block (no
    # rescue). 0 = no ceiling (rescue fires across full <threshold zone).
    # Cross-batch evidence (CLAUDE.md May 25): GVol 0.60-0.70 LONG rescue zone
    # = N=36, 47% WR, -$717 (loser). GVol <0.60 LONG rescue zone = N=46, 67%
    # WR, +$62 (winner). Default 0.60 LONG isolates the loser sub-zone while
    # preserving the winner zone. AGT (today) confirmed: 37th data point in
    # 0.60-0.70, lost -$98 as predicted.
    global_volume_rescue_max_long: float = 0.0
    global_volume_rescue_max_short: float = 0.0
    global_volume_lookback_bars: int = 48  # Rolling window for global volume average (5m bars)
    pair_volume_lookback_bars: int = 20  # Rolling window for per-pair volume average (5m bars)
    market_breadth_filter_enabled: bool = True  # Gate entries based on % of pairs in Bull/Bear regime
    market_breadth_bull_threshold_long: float = 50.0  # Min Bull% of scanned pairs to allow LONGs
    market_breadth_bear_threshold_short: float = 65.0  # Min Bear% of scanned pairs to allow SHORTs
    market_breadth_flat_threshold: float = 0.03  # EMA20 slope % threshold for breadth regime classification (independent of macro_trend_flat_threshold)

    # Spike Guard: block entries during abnormal candles (crashes/pumps)
    spike_guard_enabled: bool = True
    spike_guard_volume_multiplier: float = 3.0  # Block if candle volume >= X × 20-bar avg AND price moved >= spike_guard_price_move_pct
    spike_guard_price_move_pct: float = 1.5  # Min candle price move % to trigger volume spike block


class InvestmentConfig(BaseModel):
    """Investment configuration"""
    mode: str = "percentage"  # "fixed", "percentage", or "equal_split"
    fixed_amount: float = 100.0  # USD
    percentage: float = 5.0  # % of available balance
    
    # Safe reserve
    # Jul 2, 2026: added "working_capital" mode — the capital-scaling PRIMARY de-risk knob
    # (CLAUDE_CURRENT_STATE capital-scaling strategy, operator-ratified v3 schedule). In this mode
    # tradeable = min(available, working_capital_target) and the reserve auto-grows with balance,
    # clamping the max correlated-cluster loss to a fixed $ regardless of account size. Withdrawals
    # pull from the reserve pool. target=0 or mode != working_capital = inert (current behavior).
    reserve_mode: str = "percentage"  # "fixed" | "percentage" | "working_capital" | "schedule"
    reserve_fixed: float = 500.0  # USD
    reserve_percentage: float = 20.0  # % of total balance
    working_capital_target: float = 0.0  # USD tradeable cap for working_capital mode (0 = off)
    # Jul 2, 2026 (operator-directed): FULLY AUTOMATIC version of working_capital — mode="schedule"
    # walks this balance→tradeable table by itself (no manual milestone flips). Format mirrors
    # leverage_balance_schedule: "balance:tradeable_target, ..." ascending; target = a straight line between
    # the tiers (DL 424), flat above the last, on TOTAL EQUITY (free+margin — Jul-2 engine change; NOT free balance); below the first tier → no reserve. First line 9750 = 97.5 % of 10,000 meets the 2.5 % fee reserve: no dip at the line (recheck if the fee % changes). The v3
    # operating table (CURRENT_STATE capital-scaling) expressed as tiers. Empty = off.
    reserve_schedule: str = ""  # e.g. "10000:9750, 25000:24250, ..., 2000000:800000" (the live table, DECISION_LOG 404 · 424 · 433: a straight line between tiers, the larger of this or the fee reserve; 433 = reserve 3 / 5 / 10 % at $25k / $50k / $100k, operator "too conservative until 100K"; 434 = 12 % at $150k)
    # 2026-10-28 (operator, DECISION_LOG 404 — "think big, design this for scaling"): trading_config.json moves to
    # "10000:9500, 25000:23000, 50000:40000, 100000:75000, 150000:105000, 250000:162500, 500000:300000, 1000000:500000"
    # (tradeable share AT EACH TIER THRESHOLD 95 / 92 / 80 / 75 / 70 / 65 / 60 / 50 % — between tiers the reserve absorbs the
    # growth, e.g. 38 % at $24,999; was 80 → 20 %, which throttled growth exactly where the $1M
    # goal needs it). Evidence: B25's worst stretch −45 % of traded capital in ~3 days → at the new shares ≤ −43 % of the
    # account at $10k, ≤ −34 % at $100k+ (at the thresholds); illustrative: $10k → $1M at 2 %/day on traded capital took
    # 849 days on the old table and ~440 on the new one.
    # Leverage schedule unchanged ("0:20, 25000:15", Aug-20 drawdown-derived). Follow-up (not built): step back one tier
    # after a 30 % drop from the peak above $25k; a market-capacity ceiling on tradeable $ before $50k.
    # Aug 21, 2026 (operator) — FEE RESERVE FLOOR: USDT that sizing never deploys, on top of whatever
    # the reserve mode says (schedule with an active tier: the larger of the two, DL 424). Root cause on record: the reserve_schedule has no tier below
    # $10k, so a sub-$10k book goes 100% into margin and the runway-triggered BNB auto-swap starves
    # ("[BNB_SWAP] Cannot swap: insufficient USDT (available=-0.00)" at 17:36:49 Aug-21, the second
    # the 4th position opened). $75 ≈ 1.5 days of burn at $2.17/h, covers the $50-minimum swap.
    # Paper: cosmetic (sim charges fees in USDT at 0 BNB). Live: without it, fees lose the BNB
    # discount once BNB hits 0 and the bot cannot refuel while the book is full. 0 = disabled.
    fee_reserve_usd: float = 15.0          # Aug-25 (operator): absolute MIN floor only (micro-balance edge: must cover Binance's $10 BNB top-up min); the real reserve comes from pct/hours below
    fee_reserve_hours: float = 12.0        # Aug-25: burn leg — hours x live BNB burn/hr; 0 = off. Sep-11: RUNWAY-AWARE — leg = max(0, hours x burn − BNB held): the USDT leg only funds the NEXT swap, so BNB already bought (24h runway) is netted out (was double-provisioning ~25% of a $3k book)
    fee_reserve_pct: float = 2.5           # Aug-25 (operator 'percentage of total holding'): pct leg. Aug-28 (operator): base = ACTIVE schedule tier's tradeable target when one applies (fees scale with traded notional, not parked capital), else total equity. reserve = max(usd_min, pct leg, burn leg). 0 = off
    
    # Cooldown after trade close (prevents immediate re-entry on same pair, win or loss)
    # CLAUDE.md May 26: cross-batch evidence on 919-trade pool shows 84 same-pair re-entries
    # within 5min after a WINNING trade had 61.9% WR but -$731 net (2.71:1 R:R loss asymmetry).
    # Fast-exit/trailing/BE wins lock tiny profit on fading momentum → re-entry catches the fade.
    # Applies to ANY close (was previously loss-only).
    cooldown_after_loss_minutes: int = 5  # Minutes to wait before re-entering same pair (any close of a BOT trade; manual trades never start it, DECISION_LOG 828; ENCORE skips it after an HT sale at its target, 843)
    
    # Position limits
    max_open_positions: int = 100  # Max simultaneous open positions
    # Aug-20 2026 (operator-directed; gate 55, DECISION_LOG 2026-08-20 (2)): JSON 5 → 4.
    # Concurrency replay over all 209 kept trades / 63 days: max observed concurrency = 3;
    # ZERO trades would have been blocked at 4 (85-87% of in-market time at ONE position).
    # Equal-split slot = working/max_open → 4 gives every trade 1.25× sizing for free
    # (CF: master +$1,902 · current +$128). Per-trade concentration +25% (quiet-SL blow
    # = −10% of working vs −8%); max gross UNCHANGED (4×1.25 = 5 slots-worth). ⚠ KNOWN
    # BLIND SPOT: a max-open block is neither counted nor logged — an unexplained no-trade
    # stretch in a hot tape → check open-count FIRST. Revert to 5 if any bind observed
    # or suspected during the gate-51 flow ramp (concurrency profile recomputed each review).
    min_investment_size: float = 100.0  # Min investment per trade (USD)
    max_investment_size: float = 50000.0  # Max investment per trade (USD)
    max_holding_time_minutes: int = 180  # Max time to hold a trade (minutes), 0 = disabled
    no_expansion_minutes: int = 15  # Close if no expansion after N minutes (peak < BE trigger & current < BE offset), 0 = disabled

    # ── Liquidity-aware sizing (Jun 2, 2026 — see CLAUDE.md) ──────────────────
    # ① Per-pair liquidity cap: cap a single order's NOTIONAL to a small slice of
    #    the pair's 24h volume so the order is absorbable (slippage protection).
    #    max_notional = min(pct_of_pair_volume × pair_24h_vol, hard_ceiling).
    #    0 = disabled. Notional, not margin — what actually hits the book.
    max_notional_pct_of_pair_volume: float = 0.0  # e.g. 0.10 = 0.10% of 24h vol; 0 = off
    max_notional_hard_ceiling: float = 0.0  # flat $ notional backstop even on BTC-tier; 0 = off
    # 🔒 SPIKE LOW-VOL CAP RAISE (Aug-3, operator-directed acknowledged OVERRIDE of the
    # pre-committed gate's fresh-N term — evidence: scoped raise direction-consistent
    # both batches (B1 <$10M fades Δ+$46 · B2 Δ+$492, +$21 ex-Sunday), loser side now
    # lock-capped; $10M = frozen concentration-slice boundary (every large-$ spike loser
    # on record is >=$10M). ALL spike species (chase: 0/6 historic <$10M, router-dark,
    # accepted). Cap reason stamps LIQ2. 🔒 REVERT to 0 (=inherit 0.1%) if over the next
    # 15 full-size <$10M spike fires: cohort Σ pnl% < 0 OR any stop/lock fill slips
    # >15bps OR DOA (peak<+0.10) > 20%.
    # ✗ GATE FIRED 2026-08-05 (window complete 16/15, ALL THREE legs failed: Σ −1.09% <0 ·
    # DOA 5/16=31% >20% · EVAA slip-through −3.07% vs −0.70 stop ≫15bps) → mechanical revert to
    # 0.1% executed. ⚠ OPERATOR OVERRIDE same day: back to 0.2%, informed of the three-leg failure.
    # 📋 WATCHLIST (operator directive Aug-5 PM: NO automatic gate — review item only): quant
    # FLAGS for operator decision on any doubled fire ≤ −1.5% or rolling-15 doubled-fire Σ pnl% < 0;
    # DOA% reported each batch as diagnostic (not a trigger). Measured LIQ2 marginal at review:
    # −$62 over 17 fires (boost gave +$130 across winners, −$127 on EVAA alone).
    # Aug-17 2026: 0.2 → 0.3 (operator ship). Evidence: 46/48 kept fades are liq-capped at
    # median 31% of desired size; capped cohort 83% WR +$1,475 across all eras — linear paper
    # CF at 0.3 = +$340 (avg size 1.35×). ⚠ ON RECORD: the increment's P&L is UNVERIFIABLE
    # UNTIL LIVE — the cap exists for market impact, which paper fills don't model (a 0.3%
    # order on a $2-4M/day pair is minutes of the pair's volume in one taker order during a
    # spike reversal; fade edge ~+0.3%/trade vs realistic thin-book slippage 0.2-0.5%).
    # 0.4 DECLINED. 🔒 LIVE-CUTOVER REVIEW (mandatory, in the live punch list): revert to 0.2
    # at live start; walk back up only with measured per-fill slippage data (exit_slippage_pct
    # column) proving each step. Paper review: fade cohort at each batch review — sizing-up a
    # loser streak reverts to 0.2 per the standard cohort tally.
    # Aug-18 2026: threshold $10M → $1T (operator: "apply the 0.3% for all spike trades") —
    # config-only mechanism: every spike pair now falls below the threshold, so ALL spike
    # species get the raised cap (LIQ2 stamp everywhere → they all enter the Liquidity Sizing
    # table = gate-50's revert instrument). Increment measured on the $10-36M fade band the
    # old boundary excluded: master 5 fades 80% WR net extra +$144 (+$72-101 haircut) · current
    # batch 1 fade +$38 — at 0.3% all affected trades reach 100% of desired size. Bounces
    # unaffected (all <$10M already). Momentum/flips untouched (global 0.1% keeps the book rail;
    # binds ~never: 3 trims ever at ≥92% of desired). Revert = restore 10_000_000.0.
    # Sep-19 2026 — REVERT EXECUTED (gate 50b, operator early-call on the armed next-read trigger):
    # JSON threshold restored $1T → $10M, so fades on pairs ≥ $10M fall back to the global 0.1% cap.
    # Evidence: capped fades 51·86%·+$1,778 vs full-size 4·75%·−$89; SAND 09-19 −$361 on a $24.1k
    # ticket ($12.4M pair) vs QTUM same night capped $10.4k → +$72; 41h loser zone turns +$120 with
    # this alone. Entry engine untouched (91% WR outside zone). DECISION_LOG 2026-09-19 (80).
    # 🔒 revert-of-revert: ≥$10M fades throttled by the 0.1% cap go net-negative vs their full-size
    # counterfactual on N≥10 fresh fills → raise threshold again.
    # 🐳 Sep-27 THIN-PAIR CAP 0.3 → 0.5 (operator-directed override, DECISION_LOG 119): fades on pairs < $10M were
    # cap-limited on 87% of fills (median ticket $9.5k ≈ 4.3 min of the pair's average volume vs ~$26k desired).
    # Live master+B13 thin-pair fades 62·77%: re-priced at 0.5% +$3,243 → +$4,398 (winners +$3,843→+$5,261, losers
    # −$600→−$864; every batch up except B10 −$214→−$356; B13 +$201→+$311); ticket ≈ 7 min of average volume (a
    # spike candle trades several × average). ⚠ B2 = 72% of the Δ; paper fills carry no market impact; the year
    # replay's opposite read had fade stops biased deep (missing ticks — re-run pending). 🔒 REVERT → 0.3: cohort =
    # SPIKE_FADE opened after the deploy with liquidity_capped ∧ entry_liquidity_cap_notional/entry_pair_volume_24h_usd
    # ≈ 0.5% (orders CSV); first 10 of them net Σ$ < 0 ⇒ 0.3. Slippage leg (median |entry_slippage_pct| > 0.15%)
    # counts on LIVE fills only (paper simulates ≈0 slippage).
    # 🐳 Oct-1 2026 — 0.5 % FOR ALL SPIKE FADES (operator-directed override, DECISION_LOG 165): JSON threshold $10M → $1T again,
    # so fades on pairs ≥ $10M leave the global 0.1 % cap (the $10M cliff cut DYDX 10-01 from $22.2k to $10.2k: +$76 vs
    # +$167). Current-stack master + 10-01: fades on ≥ $10M pairs 6·100%·+$532, the 4 capped at 0.1 % left $229 on the table
    # (+$297 → +$526). ⚠ N = 6 (< every gate) and this re-opens the Sep-19 revert: as originally traded the band was
    # 18·56%·−$660 — 13 of them (all 8 losers/flat −$1,364, 5 winners +$249) are blocked today by FADE_MAXVOL / FADE_LAGGARD /
    # FADE_FRESHBREAK / FADE_BD13; the cap level only mattered for SAND (−$361 vs ≈ −$185). FADE_MAXVOL refuses ≥ $20M, so
    # this touches the $10–20M band, where 0.5 % exceeds the desired ticket (full size; a full stop ≈ −$330…−$425). 🔒 TIGHT REVERT → $10M: SPIKE_FADE on a pair ≥ $10M opened after the deploy, Δ$ = actual −
    # re-priced at the 0.1 % cap (only fills where it differs count); Σ Δ$ < 0 at N ≥ 5, OR a single such fill losing > $300
    # (= the first full stop) ⇒ restore 10_000_000.0.
    spike_lowvol_liq_cap_pct: float = 0.5         # spikes on thin pairs: % of 24h vol (0 = off → global pct)
    spike_lowvol_threshold_usd: float = 10_000_000.0  # "thin" = 24h vol below this (JSON carries $1T = all spikes: Aug-18→Sep-19, and again since Oct-1)
    # ② Gross-notional cap: Σ(open notional) ≤ balance × max_gross_leverage.
    #    Portfolio liquidation/correlation guard (a -X% correlated dump costs
    #    X% × gross_leverage of the account). 0 = disabled.
    max_gross_leverage: float = 0.0  # e.g. 25.0; 0 = off
    # ③ Redeploy leftover: when ① throttles a slot below its equal-split slice,
    #    allow opening MORE positions (overrule max_open_positions up to the hard
    #    ceiling) to deploy the freed capital — gated by ② + tradeable margin.
    redeploy_leftover_enabled: bool = False
    # ⑤ 🪜 Oct-1 EXCHANGE LEVERAGE BRACKETS (DECISION_LOG 170; operator-caught: MOVR max 25× and $5k at 25× on Binance while the
    # paper manual panel took 50× / $450k). Every order is sized to what the pair's brackets accept (same margin budget, lower
    # leverage when that carries more; never more margin); a manual order over the limit is refused. Needs the exchange API
    # keys to read the table — without it nothing is capped (the dashboard shows whether it is loaded).
    leverage_bracket_cap_enabled: bool = True
    # ⑥ 🪜📈 Nov-12 KEEP THE PLANNED POSITION ON A CAPPED COIN (DECISION_LOG 535, operator "build it"): when ⑤ lowers a position (same
    # margin, lower leverage → smaller position), the listed sleeves keep the PLANNED position at the highest leverage whose tier allows
    # it, with more margin — ≤ max_margin_mult × the planned margin, ≤ max_investment_size, ≤ 98 % of the tradeable balance. B25 study (reports/BRACKET_MARGIN_OPTION_B25_
    # 2026-11-12.txt): 48 of 111 fills capped; one-size DCR +11.18 → +14.01 %/day (no-limit +14.04); compounding path +9.90 → +12.24.
    # Momentum Long left out (little gain, $7.3k margin on a capped coin, the only free-balance squeeze). Code default OFF; the JSON arms it.
    bracket_keep_position_enabled: bool = False
    bracket_keep_position_max_margin_mult: float = 1.6
    bracket_keep_position_sleeves: str = "FRENZY_LITE,FRENZY_LITE_RETRY,FRENZY_WILLY,FRENZY_WILLY_HT,FLATBASE_SHORT"
    # ⑦ 📖 Nov-15 ENTRY DEPTH GUARD (DECISION_LOG 551, operator "build it" after the first live trade): SHELL FRENZY_LITE $16,575 filled
    # 0.32 % above the best ask on a thin book (11 earlier small live LITE fills: fill-vs-book never above 0.11 %). On the taker path that
    # already reads the book (FRENZY / SURGE / FLATBASE) the entry keeps to what fills within max_sweep_pct of the best price: fits → full ·
    # ≥ min_frac fits → shrink to it · less → skip (DEPTH_GUARD_SKIP, recorded for the blocked-trade pricer). Only shrinks / skips; an
    # unreadable book = unchanged (fail-open). Paper runs the same rule (paper = live). Stamps entry_depth_fillable_usd / entry_depth_shrunk_from (the other sizing stamps keep the pre-guard sizing).
    # Revert gate: after 15 guarded (shrunk / skipped) live entries, the full-size counterfactual vs the guarded result — guard off if it cost more.
    # Code default OFF; the JSON arms it.
    entry_depth_guard_enabled: bool = False
    entry_depth_guard_max_sweep_pct: float = 0.15
    # 📖💵 Nov-18 $ FLOOR MODE (DECISION_LOG 588, operator-approved): > 0 → a guarded entry trades min(plan, what fills — impact / sweep read,
    # thinner side binds) and is SKIPPED only when that is below the floor = min(this many $, plan × entry_depth_guard_min_frac) (588 review 15:
    # a plan smaller than $200 ÷ min_frac keeps the fraction rule) or below the symbol's exchange minimum notional after the quantity step; the
    # min_investment_size margin floor on a shrunk entry is not used in this mode. Evidence reports/JOINT_SIM_2026-11-18.md: a coin's book
    # fills ≈ $7k per trade inside the 0.15 % average walk → under the fraction rule every guarded trade is skipped once the plan passes ≈ $28k
    # (equity ≈ $57k) and the account stops compounding; shrinking to the book keeps it compounding ($10k → $340k on the history). 0 = the
    # fraction rule (code default, today's behaviour); trading_config.json 200. 🔒 watch (scripts/scout_depth_band_583.py, DL 588 line): the
    # first 20 fills with entry_cap_frac < 0.25 → mean booked net < 0 or mean live |entry slip| > 0.15 % → flag (alert only).
    entry_depth_guard_min_usd: float = 0.0
    entry_depth_guard_min_frac: float = 0.5   # 📖 DL 583 (2026-11-18, operator): trading_config.json runs 0.25 — a thin book SHRINKS the entry down to a quarter of the plan
    #   before it is skipped (was a half). ZILUSDT 15:30 / ZKPUSDT 07:30 EXHAUSTION signals passed every rule and were SKIPPED at 44 % / 47 % of the
    #   $6.1–6.2k plan (exit side $2.8k). The shrunk size is still exactly what fills within max_sweep_pct on the thinner side; deep books unchanged.
    # ⑦b 📖🧢 Nov-15 CAPPED ENTRY (DECISION_LOG 553, operator "build it, deep reviews, commit and push"): INIT LITE filled 0.32 % above the
    # book the guard had read ~1 s earlier (set_leverage + a ticker read sat between the read and the market order). Live, with the guard
    # on: leverage is set before the book read and the entry is a LIMIT at the guard's ceiling (best ± max_sweep_pct) — fills at once up to
    # it, the rest rests up to wait_s (fills only if the price comes back), then is cancelled; nothing filled = no trade (DEPTH_CAP_NOFILL).
    # Paper keeps its full fill at the live price (no book replay). Stamps entry_cap_price / entry_cap_fill_frac / entry_cap_immediate_frac.
    # Code default OFF; the JSON arms it. Judged with the guard's 15-entry revert gate (cap-reduced size counts as guarded).
    entry_depth_cap_enabled: bool = False
    entry_depth_cap_wait_s: float = 15.0
    # ⑦c 📖↔ Nov-16 DEPTH GUARD ON EVERY ENTRY + THE EXIT SIDE (DECISION_LOG 565, operator "we are losing tons of money, I consider this a
    # BUG"): ⑦ guarded only FRENZY / SURGE / FLATBASE — momentum and flips ($18–48k tickets) never met a book check (INIT FAN flip 11-16:
    # $18.3k, exit buy into a thin ask side → 0.37 % / $68 slippage). all_enabled: every other bot entry through open_position reads 50
    # book levels before its order (momentum long / short, every flip source, Bull-Run, Bear-Run, spikes, bull / bounce longs; manual
    # never) · exit_side_enabled: the exit side of the same book (a LONG exits into the bids, a SHORT into the asks) is measured too and
    # the notional is kept to the THINNER side. Same max_sweep_pct / min_frac rules; unreadable side = not binding (fail-open). Stamps
    # entry_depth_fillable_usd (entry side) · entry_depth_exit_fillable_usd · entry_depth_shrunk_from. Code default OFF; the JSON arms it.
    # Revert gate: the DL 551 one (15 guarded live entries: full-size counterfactual vs guarded → off if it cost more), read per side.
    entry_depth_guard_all_enabled: bool = False
    entry_depth_guard_exit_side_enabled: bool = False
    # ⑦d 📖📐 Nov-18 IMPACT-CAPPED DEPTH SIZING (DECISION_LOG 584, operator "build it now"): reports/CAPACITY_2026-11-18.md — on 123 live
    # fills the real slippage ≈ −0.023 + 0.89 × walk (walk = the VWAP of the book levels the order consumes vs the best price); a fixed
    # ±max_sweep_pct band ignores the depth just beyond it that still fills at an acceptable AVERAGE. mode "impact": fillable = the largest $
    # whose average walk ≤ max_avg_impact_pct (0.15, = the sweep band → impact ⊇ sweep) and no level beyond 3 × it, on the entry side and (exit_side_enabled) the exit side, the thinner binds, then the SAME
    # full / shrink ≥ min_frac / skip rule + the min-margin floor. Live capped LIMIT (553) = the deepest level that walk touches + 1 tick;
    # PAPER taker fills that went through the guard book at the walked VWAP (paper = live entry impact; paper exits unchanged — known gap;
    # ⚠ PAPER ERA BREAK: paper entry % from this deploy include spread + walk + drift → split batch comparisons at the deploy).
    # Stamps entry_depth_walk_pct / entry_depth_mode. "sweep" = the 551 / 565 band rule exactly. Code default "sweep"; the JSON arms "impact".
    # Revert gate (alert-only, scripts/scout_depth_impact_584.py): first 20 live impact fills — mean realised − modelled walk > +0.05 % or mean
    # realised entry slippage > max_avg_impact + 0.05 → flag "revert to sweep".
    entry_depth_guard_mode: str = "sweep"
    entry_depth_guard_max_avg_impact_pct: float = 0.15   # (584 deep review I5) = max_sweep_pct: the average of every level within 0.15 % is
    #   ≤ 0.15 %, so impact ⊇ sweep (never smaller on a measured book); a hard MARGINAL bound of 3 × this keeps any one level ≤ 0.45 % away.

    @field_validator("entry_depth_guard_mode", mode="before")
    @classmethod
    def _dg_mode_ok(cls, v):   # 📖📐 (584) an unknown mode is the safe band rule, never a crash at load
        m = str(v or "sweep").strip().lower()
        return m if m in ("sweep", "impact") else "sweep"

    @field_validator("entry_depth_guard_max_avg_impact_pct", mode="before")
    @classmethod
    def _dg_impact_ok(cls, v):   # 📖📐 (584) 0 < x ≤ 1 (%), else the default 0.15
        try:
            x = float(v)
        except (TypeError, ValueError):
            return 0.15
        return x if (x == x and 0 < x <= 1) else 0.15

    @field_validator("entry_depth_guard_min_usd", mode="before")
    @classmethod
    def _dg_min_usd_ok(cls, v):   # 📖💵 (588) a finite $ ≥ 0, else 0 (the fraction rule — today's behaviour)
        try:
            x = float(v)
        except (TypeError, ValueError):
            return 0.0
        return x if (x == x and 0 <= x < 1e9) else 0.0
    max_open_positions_hard: int = 10  # absolute ceiling when redeploying
    # 🖐 Sep-29 MANUAL sleeve: its own slot lane — manual positions never consume a bot slot and are capped here (balance still binds)
    manual_max_open_positions: int = 8
    # ④ Balance→leverage schedule (Jun 26): a balance-aware leverage CEILING — de-lever as the
    #    account grows so a fat-tail/correlated event can't end the (now larger) account. Format:
    #    "bal0:lev0, bal1:lev1, ..." ascending balance tiers; the cap = highest tier ≤ current equity.
    #    e.g. "0:20, 10000:15, 25000:10, 100000:5" → ≥$0 cap 20×, ≥$10k 15×, ≥$25k 10×, ≥$100k 5×.
    #    Empty = OFF (no cap, current behavior). Clamps the FINAL leverage (after the cell lev-mult),
    #    sits alongside the gross cap as the second systemic risk knob. Genuinely inert until balance
    #    crosses the first non-base tier. Tier VALUES should come from the tail-stressed blended-pool
    #    Kelly (growth-optimal ≈ fractional-Kelly < 20×), not round guesses → see GO-LIVE TODO.
    # Aug-20 2026 (operator-directed, drawdown-derived — DECISION_LOG 2026-08-20): JSON simplified
    # "0:20,25000:15,75000:10,250000:5" → "0:20,25000:15" (75k/250k tiers DELETED). Derivation from
    # 54-day measured tail (worst day −4.13 slot-units · stress w/ gate-53 widths −5.12 · design
    # −7.69 = 1.5× safety): above $25k the tradeable schedule ALONE keeps effective exposure
    # (trade% × lev) inside a 15%-worst-day bound — 10.5×@25k → 8.2×@50k → 6.0×@100k → 4.2×@250k
    # → 3.0×@500k, monotonic. The deleted tiers double-braked $75k+ to 1.4-4× effective. ON RECORD:
    # sub-$25k 20× runs ABOVE the 15% bound (design-tail day ≈ −31%; lived −16% Jul-10) — accepted
    # legacy aggression at small balances. 🔴 RE-DERIVE ON LIVE FILLS AT CUTOVER (punch list).
    # Nov-10 2026 (operator: "remove the 25k step", DECISION_LOG 517): JSON "0:20, 25000:15" → "0:20" — the step only ever cut the
    # 20× legs (Momentum Short incl. C1, Spike Fade, Bull-Run Long, Spike Chase probe) to 15× (a CEILING: 5–10× sleeves never touched);
    # one stop at 20× at $25k (slot $6,062): C1 −0.70 ≈ 3.4 %, other MS / Bull-Run at the −1.2 widened stop ≈ 5.8 % (over the DL 502
    # 5 % cap; real MS worst −0.79 ≈ 3.8 %). Bull-Run's 20× size is a separate open review (DL 517). "0:20" (not empty) keeps a 20× ceiling on any stacked
    # cell lev-mult. Inert below $25k (paper ≈ $6.5k). The Aug-20 worst-day bound assumed 15× above $25k — re-derive at live cutover.
    leverage_balance_schedule: str = ""  # "0:20, 10000:15, 25000:10, 100000:5"; empty = off


class TradingConfig(BaseModel):
    """Main trading configuration"""
    # Trading fee per side (legacy field, kept for backward compatibility)
    trading_fee: float = 0.00045  # 0.045% per side (taker default)
    
    # Independent fee rates
    maker_fee: float = 0.00018  # 0.018% per side (limit order fills)
    taker_fee: float = 0.00045  # 0.045% per side (market order fills)
    # Sep-3 (operator): AUTO-SYNC the two rates from Binance -- commissionRate (base tier rate)
    # x 0.9 when the futures BNB discount (feeBurn) is ON and BNB fuel exists. Catches the silent
    # +11% fee jump when BNB runs dry and any VIP-tier change. Manual cells stay as fail-open
    # fallback (sync failure keeps current values). Refresh: on start + every 24h (1h retry on error).
    fee_auto_fetch: bool = True
    
    # Maker entry settings
    maker_entry_enabled: bool = False
    maker_timeout_seconds: int = 15
    maker_offset_ticks: int = 2
    # Signal re-validation before taker fallback (Apr 18 Phase 1c Amendment #7).
    # When ON: after maker timeout exhausts, re-evaluate the original signal's
    # filters; if signal is no longer valid, abort entry and persist as
    # SIGNAL_EXPIRED row (no taker fallback fires).  When OFF: taker fallback
    # fires immediately at timeout (pre-Apr-18 behaviour).  Toggle added May 4,
    # 2026 because (a) maker timeout reverted to 20s (Amendment #6 revert)
    # which materially reduces signal-staleness exposure, and (b) some users
    # want the option to disable re-validation entirely as it can systematically
    # block trades that would have entered cleanly under the looser pre-Apr-18 path.
    revalidate_on_taker_fallback: bool = False  # default OFF (May 4 user-directed; pre-Apr-18 behaviour as base)
    
    # Maker exit settings
    maker_exit_enabled: bool = False
    maker_exit_timeout_seconds: int = 10
    maker_exit_offset_ticks: int = 2
    
    # Paper trading
    paper_trading: bool = True
    paper_balance: float = 2000.0  # Starting balance for paper trading
    
    # BNB fee management
    bnb_swap_enabled: bool = True
    bnb_check_interval_hours: int = 12
    bnb_runway_hours: int = 24
    # Jul 14 (operator, $50): HARD dollar floor on the BNB fee reserve. The runway system is
    # trailing-burn-based and collapses to a few dollars during idle stretches (observed burn
    # swing 0.32→3.16 $/hr = 10x; balance sat at $11 with "36h runway"), so a trading burst
    # could drain it between 6h checks. Floors: top-up target = max(burn×runway, THIS);
    # emergency threshold = max(burn12×12, THIS×0.5); auto-sell never drains below THIS.
    bnb_min_balance_usd: float = 50.0
    # ⛽ Sep-29 HARD CEILING on the BNB fee reserve, % of account equity (0 = no cap). The top-up target and the emergency
    # threshold are burn-rate extrapolations (fees/hour × 24 h / × 12 h): on a 2-hour-old batch with a few large fills they
    # read $3,019 / $1,509 on a $2,300 account, and the emergency swap — clipped only to "available − min investment" — would
    # have converted the whole free USDT balance into BNB. With 10 %: target ≤ 10 % of equity, threshold ≤ 5 %, one swap ≤ 10 %
    # (never below bnb_min_balance_usd). Same ship: MANUAL fills leave the burn forecast, the immature-window branch checks
    # the real floor, and the paper reserve is clamped at 0 (fees beyond it are paid from USDT, as on the exchange).
    bnb_max_reserve_pct_of_equity: float = 10.0
    paper_bnb_initial_usd: float = 100.0  # Aug 10: 200->100 (operator; USDT seed 2800->2900, total $3000 unchanged)
    # BNB AUTO-SELL (Jun 22) — symmetric rebalance. The buy path tops BNB UP to a 24h
    # runway, but never claws back: when activity slows the 24h burn rate decays, runway
    # inflates, and the over-funded reserve locks USDT out of trading (tradable balance =
    # ... − bnb_swaps). Auto-sell drains the excess back to tradable USDT when the reserve
    # is genuinely over-funded. HYSTERESIS (anti-churn, matters LIVE where each swap costs
    # ~0.15-0.2% round-trip — invisible in paper): sell ceiling 48h is 2× the 24h buy floor,
    # and we sell DOWN TO 36h (not the floor) so a small burn uptick won't immediately re-buy.
    # The trigger uses max(24h, 12h) burn so a RECENT pickup keeps more BNB (don't sell into
    # rising fees). Runs on the same 6h scheduled check (≤1 action/6h) and is mathematically
    # unable to fire in the 6h right after a buy (runway can't double that fast).
    # NOTE: code default is False (a fresh deploy without trading_config.json stays safe/off),
    # but trading_config.json sets it true — the operator opted in. The json value wins at runtime.
    bnb_auto_sell_enabled: bool = False
    bnb_sell_runway_hours: float = 48.0   # sell when BNB runway > this (ceiling). 0 = off.
    bnb_sell_target_hours: float = 36.0   # sell DOWN TO this runway (buffer above the 24h buy floor).
    bnb_min_sell_usd: float = 50.0        # min auto-sell size (avoid tiny churn swaps).
    
    # Trading pairs limit (how many top pairs by volume to trade)
    trading_pairs_limit: int = 20  # 5, 10, 20, or 50
    # 💰 Sep-28 MARKET CAP (DECISION_LOG 124): Top Pairs "Mcap" column + per-order stamps entry_mcap_usd / entry_cmc_rank.
    # Source = the undocumented endpoint behind Binance's "Info" panel (CoinMarketCap data), fetched by services/mcap_service.py
    # as a background task every mcap_refresh_minutes; the engine only reads the in-memory cache (never waits on the network);
    # any failure → '–' / NULL stamps. Display + analytics only — no trading rule reads it. False = no fetching at all.
    mcap_fetch_enabled: bool = True
    mcap_refresh_minutes: float = 30.0
    # 🧭 Sep-29 ZONE STAMPS (DECISION_LOG 127): stamp entry_btc_ema50_100_gap_pct / entry_eth_5m_ret1_pct / entry_btc_1d_ret_pct
    # (3 small fetches per scan) and entry_pair_1h_ema20_200_gap_pct (one 1h fetch per fill) — observe-only readings for the C/D
    # momentum-long watch items (yr3: 28 % of fills in those zones carry the sleeve's whole loss; master 25·72%·+$482). Off = NULL stamps.
    entry_zone_stamps_enabled: bool = True
    # 🧾 (DECISION_LOG 329, operator 2026-10-20) AUTO-RECORD BINANCE-APP TRADES: a background job (live only, every 5 min; first run
    # backfills from the first live order) reads Binance's income history + the account's fills and books every completed trade the
    # operator made directly in the Binance app as a CLOSED MANUAL row (import_source BINANCE_APP_HISTORY) with Binance's REAL numbers.
    # Evidence: the operator's app trades (BTW, IOST ×6+, COMP on Oct-20) sat in the balance but in no table / calendar / win rate.
    # Record-keeping only — no trading rule reads these rows (every systematic table excludes MANUAL). False = the job does nothing.
    app_trade_record_enabled: bool = True
    # 🌡 (DECISION_LOG 489, operator 2026-11-06 "V2 only, build it") MARKET-HOT TRACKER (top-100 coins up over 4 h) — services/mkt_up4h.py: once per hour the
    # share of the day's rolling top-100 USDT perps above their close 4 h earlier is stamped on every fill (entry_mkt_up4h_pct / _n).
    # Evidence: the ML_MKT_HOT split holds on V2 (master blocked 71 · +0.01 vs kept 87 · +0.22; B25 15 · −0.19 vs 24 · +0.44 — reports/
    # ML_MKT_HOT_ROLLING_2026-11-06.md). Read by one trading rule, ML_MKT_HOT (momentum longs; DL 527); ≈ 100 weight / hour, never while banned / IP weight above the ceiling (services/mkt_up4h.WEIGHT_CEILING); reads paced ≤ 2 / s (DL 491).
    # KILL SWITCH: False = the loop reads nothing and every stamp is NULL.
    mkt_up4h_enabled: bool = True
    # 🗄 (DECISION_LOG 436, operator 2026-11-02 "build 1, 2 and 3") TRACK RECORD — services/track_record.py, daily after 00:10 UTC:
    # backup_enabled → a consistent SQLite snapshot (gzip) to s3://backup_s3_bucket/scalpars/… (SSE, the instance role; empty bucket =
    # snapshot kept on the server only, LOCAL_ONLY) · exchange_record_enabled → Binance's balance + every raw income row + the daily
    # bot-vs-Binance check (live account; needs the API keys). Observe / record only — no trading rule reads them.
    backup_enabled: bool = True
    backup_s3_bucket: str = ""
    exchange_record_enabled: bool = True
    pair_blacklist: str = ""  # Comma-separated pairs to exclude ENTIRELY (removed from the top-pair/volume universe). JSON 2026-09-15: 龙虾USDT added — 2 stops in 30h (fade −$381 Sep-14, momentum long −$359 Sep-15) vs one +$33 win; 1m bars with +7.6%/−8.8% wicks minutes after the stop; non-ASCII symbol breaks the aggTrades archive fetch (per-pair concentration rule, DECISION_LOG 61)
    # Jun 3: comma-separated pairs to TRACK but NOT TRADE — they stay in the top-pair/volume
    # list (subscribed, scanned, displayed) but entries are blocked. Use for a pair you want
    # visible (e.g. BTCUSDT for reference) without opening positions. Distinct from pair_blacklist
    # (which removes the pair from the universe completely). Counter: PAIR_NO_TRADE.
    no_trade_pairs: str = ""
    # Skip pairs whose Binance futures onboardDate is within the last N days.
    # Binance flags early-stage pairs ("Seed Tag" / "Monitoring Tag") as
    # higher-risk: low liquidity, wider spreads, manipulation-prone — poor fit
    # for the 5m EMA-based strategy.  Filtered BEFORE the top-N-by-volume cut,
    # so "top 50" always means "top 50 of eligible pairs."  0 = disabled.
    new_listing_filter_days: int = 0
    # Alpha-subtype filter (May 5, 2026): skip pairs Binance flags as
    # `underlyingSubType: ["Alpha"]` — their launchpad / Innovation Zone tier.
    # These pairs carry Binance's "high volatility" UI warning, have elevated
    # triggerProtect (0.15 vs 0.05 for liquid pairs), and historically show the
    # "never-positive + emergency-SL" failure pattern (LABUSDT, RAVEUSDT in
    # the May 5 batch).  Independent of listing age — catches launchpad pairs
    # regardless of when they listed.  6 pairs in current top-50 are Alpha.
    # Default ON. 🅰️ Since DECISION_LOG 464 it drives ONLY the market-volume reads (SURGE gvol, FRENZY gvol) — the trading universes use
    # the per-group switches below.
    alpha_subtype_filter_enabled: bool = True
    # 🅰️ Nov-4 (DECISION_LOG 464, operator "go Alpha"): the Alpha block PER SLEEVE GROUP. Binance re-tagged ~62 coins "Alpha" on Oct-30/31
    # (excluded 69 → 131 of 513) and Frenzy's flags fell ~8 → 2-3 per pass; the May-5 evidence was Momentum-only and predates today's stack.
    # B25 fills on now-Alpha coins before the re-tag: LITE+RETRY 10 · +$1,144 · WILLY 5 · −$1,018 · Flatbase 5 · −$575 · Momentum 2 · +$6.
    # PAPER test (operator 11-04 "we add alpha just to frenzy"): FRENZY OFF (sees Alpha coins), Momentum + Spike ON (blocked, as before);
    # each FRENZY sleeve's first 15 Alpha fills (👁 ALPHA_SLEEVES, frozen) decide whether the block returns; re-decided before LIVE. alpha_subtype_filter_enabled above now drives ONLY the SURGE market-volume read (its trigger stays as measured).
    alpha_filter_momentum: bool = True    # the main scan universe (momentum, flips, Bear-Run, Bull-Run, SURGE — it picks from the scan list)
    alpha_filter_frenzy: bool = False     # the FRENZY loop universe (LITE / RETRY / LONG / WIDE / WILLY / HT + FLATBASE_SHORT)
    alpha_filter_spike: bool = True       # SPIKE fade / bounce / chase: the spike scanner universe + spike hits on appended Alpha coins in the main scan
    # Crypto-only universe (Jul 14, 2026): allowlist `underlyingType == "COIN"` —
    # excludes Binance's 132+ EQUITY/TradFi perps (tokenized stocks: MU/INTC/SPY/NVDA...,
    # commodities: NATGAS/COPPER/XPT, indexes, leveraged ETFs) in ONE condition.
    # Motivation: MU short 07-14 (−$77) was our FIRST-EVER equity-perp trade (zero in the
    # 409-trade pool) — admitted by the 90-day step-down; signals are calibrated to crypto
    # microstructure and equity perps trade synthetically while the underlying is CLOSED.
    # Subsumes the hand-built XAU/XAG/ALL blacklist entries + the XAUT question... (XAUT
    # itself is COIN-type Tether Gold — stays blacklist territory if wanted). Future-proof:
    # new stock listings carry the tag on day one. Fail-open on missing metadata.
    coin_underlying_only: bool = True

    # Broker-side protective stops feature REMOVED Apr 17 after 4 failed
    # hotfix attempts.  Binance rejected STOP_MARKET/TAKE_PROFIT_MARKET on
    # /fapi/v1/order with -4120 for this account/CCXT combo, and the Portfolio
    # Margin routing path returned -2015 because the account is not PM-enrolled.
    # See CLAUDE.md "Broker-side Protective Stops removal" for forensic detail.
    # The bot relies exclusively on internal in-process exits for risk mgmt.
    
    # Investment settings
    investment: InvestmentConfig = InvestmentConfig()
    
    # Signal thresholds
    thresholds: SignalThresholds = SignalThresholds()
    
    # Post-exit regret tracking
    post_exit_tracking_enabled: bool = True
    post_exit_tracking_minutes: int = 45

    # Confidence levels configuration
    confidence_levels: Dict[str, ConfidenceConfig] = {
        "LOW": ConfidenceConfig(
            enabled=True,
            trade_mode="both",
            leverage=3.0,
            investment_multiplier=1.0,
            stop_loss=-0.4,
            tp_min=0.6,
            pullback_trigger=0.3,
            gap_min=0.08,
            gap_max=0.40,
            gap_enabled=True,
        ),
        "MEDIUM": ConfidenceConfig(
            enabled=True,
            trade_mode="both",
            leverage=5.0,
            investment_multiplier=1.5,
            stop_loss=-0.6,
            tp_min=0.9,
            pullback_trigger=0.4,
            gap_min=0.08,
            gap_max=0.40,
            gap_enabled=True,
        ),
        "HIGH": ConfidenceConfig(
            enabled=True,
            trade_mode="both",
            leverage=10.0,
            investment_multiplier=2.0,
            stop_loss=-0.8,
            tp_min=1.2,
            pullback_trigger=0.5,
            gap_min=0.08,
            gap_max=0.40,
            gap_enabled=False,
        ),
        "EXTREME": ConfidenceConfig(
            enabled=True,
            trade_mode="both",
            leverage=15.0,
            investment_multiplier=2.5,
            stop_loss=-1.0,
            tp_min=1.5,
            pullback_trigger=0.6,
            gap_min=0.08,
            gap_max=0.40,
            gap_enabled=False,
        ),
        "VERY_STRONG": ConfidenceConfig(
            enabled=True,
            trade_mode="both",
            leverage=10.0,
            investment_multiplier=1.0,
            stop_loss=-0.25,
            tp_min=0.25,
            pullback_trigger=0.05,
            gap_min=0.12,
            gap_max=0.30,
            gap_enabled=True,
        ),
        "STRONG_BUY": ConfidenceConfig(
            enabled=True,
            trade_mode="both",
            leverage=10.0,
            investment_multiplier=1.0,
            stop_loss=-0.25,
            tp_min=0.25,
            pullback_trigger=0.05,
            gap_min=0.12,
            gap_max=0.30,
            gap_enabled=True,
        )
    }


# Pick the right default DB path for the environment:
#
# On Elastic Beanstalk, /opt/scalpars-data/ is created by the predeploy hook
# and survives deploys because it lives OUTSIDE /var/app/current/ (which is
# replaced on every code push). Connecting directly to the absolute path
# means the DB survives deploys even if staging symlinks break.
#
# Locally, use a relative path next to the repo. This auto-detects based on
# whether /opt/scalpars-data/ exists at import time, so no env-var juggling
# is needed for dev vs prod.
#
# URL format reminder: sqlite+aiosqlite:///relative.db  = 3 slashes = relative
#                      sqlite+aiosqlite:////absolute.db = 4 slashes = absolute
if os.path.isdir("/opt/scalpars-data"):
    _DEFAULT_DB_URL = "sqlite+aiosqlite:////opt/scalpars-data/scalpars.db"
else:
    _DEFAULT_DB_URL = "sqlite+aiosqlite:///./scalpars.db"


class Settings(BaseSettings):
    """Application settings from environment"""
    binance_api_key: str = ""
    binance_api_secret: str = ""
    app_env: str = "development"
    debug: bool = False
    database_url: str = _DEFAULT_DB_URL

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()

# Config file path
CONFIG_FILE = "trading_config.json"


def load_trading_config() -> TradingConfig:
    """Load trading configuration from file or return defaults"""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:  # Sep-15: non-ASCII pair symbols (龙虾USDT) in the blacklist
                data = json.load(f)
                return _guard_bot_stops(TradingConfig(**data))
        except Exception as e:
            print(f"Error loading config: {e}")
    return _guard_bot_stops(TradingConfig())


def _guard_bot_stops(cfg: TradingConfig) -> TradingConfig:
    """🛡 (DECISION_LOG 292 ⑤) never run a FRENZY sleeve without a bot stop: a loaded frenzy_stop_pct / frenzy_willy_stop_pct ≤ 0 (or blank /
    unreadable) falls back to 3.0 / 4.0 and logs CRITICAL. The config save (PUT /api/config) refuses such values, so this only fires on a
    hand-edited trading_config.json."""
    try:
        from services.golive_guards import sanitize_bot_stops
        for field, bad, used in sanitize_bot_stops(cfg.thresholds):
            logging.getLogger(__name__).critical(f"[STOP0_GUARD] trading_config.json {field}={bad!r} is not a stop — running {used} instead "
                                                 f"(never run without a bot stop; fix the config)")
    except Exception as e:
        logging.getLogger(__name__).critical(f"[STOP0_GUARD] check failed: {e}")
    return cfg


def save_trading_config(config: TradingConfig) -> bool:
    """Save trading configuration to file"""
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config.model_dump(), f, indent=2)
        return True
    except Exception as e:
        print(f"Error saving config: {e}")
        return False


# Global trading config instance
trading_config = load_trading_config()
