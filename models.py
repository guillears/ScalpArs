"""
SCALPARS Trading Platform - Database Models
"""
from sqlalchemy import Column, Integer, BigInteger, String, Float, Boolean, DateTime, Enum as SQLEnum, Text, UniqueConstraint, Index, LargeBinary
from sqlalchemy.sql import func
from database import Base
from datetime import datetime
from enum import Enum


def _code_version():
    """🗄 (DECISION_LOG 436) lazy: services.track_record imports nothing from models at module level."""
    from services.track_record import code_version
    return code_version()


class OrderDirection(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class OrderStatus(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"


class CloseReason(str, Enum):
    STOP_LOSS = "STOP_LOSS"
    TRAILING_STOP = "TRAILING_STOP"
    MANUAL = "MANUAL"
    SIGNAL_CHANGE = "SIGNAL_CHANGE"


class Order(Base):
    """Trading orders table"""
    __tablename__ = "orders"
    # 🔒 Oct-8 (251, round-3 review): the WILLY global hold reads (status, entry_strategy, is_paper) on EVERY automated open — indexed
    # (a fresh DB gets it from create_all; an EXISTING orders table gets it from database.py's migration — CREATE INDEX IF NOT EXISTS;
    # verified Oct-8: PRAGMA index_list(orders) lists ix_orders_status_strategy after init_db on a migrated scratch DB)
    __table_args__ = (Index("ix_orders_status_strategy", "status", "entry_strategy", "is_paper"),
                      Index("ix_orders_app_trade_key", "app_trade_key", unique=True))   # 🧾 (DECISION_LOG 329) idempotency (NULLs never collide)
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    binance_order_id = Column(String(50), nullable=True)  # Null for paper trades
    backstop_algo_id = Column(String(30), nullable=True)  # Aug-11 🛡: resting exchange-side STOP_MARKET algoId (live dead-man's brake); rides the CSV via introspection
    backstop_pct = Column(Float, nullable=True)            # 🛡 (DECISION_LOG 292) the resting backstop's distance actually placed (price %, positive) — live: what Binance holds; paper: what live would hold. Re-placed (live) / re-recorded (paper) when the configured order_backstop_pct moves
    backstop_trigger_price = Column(Float, nullable=True)  # 🛡 (DECISION_LOG 292) that backstop's trigger price (entry ∓ backstop_pct) — rides the CSV via introspection
    # 📏 (DECISION_LOG 295) execution-quality shadow, OBSERVE ONLY (services/exec_shadow.py) — FRENZY / SURGE entries: where the entry cost
    # comes from (signed, + = cost to us): the book's far side at the order vs the decision price · the book spread · our fill vs the
    # book · seconds from the decision clock to the book read. Fixed-TP FRENZY closes: a resting post-only limit at the take profit
    # (same NET target, maker exit fee) — its price, whether the trade's extreme went ≥ 1 tick THROUGH it, and the net % it would book.
    entry_book_drift_pct = Column(Float, nullable=True)
    entry_book_spread_pct = Column(Float, nullable=True)
    entry_fill_vs_book_pct = Column(Float, nullable=True)
    entry_order_lag_s = Column(Float, nullable=True)
    # 📖 (DECISION_LOG 551) entry depth guard (FRENZY / SURGE / FLATBASE taker entries): $ the book held within the max push of the best
    # price at the order (NULL = guard off / book unreadable) · the planned notional when the guard shrank the entry (NULL = not shrunk)
    entry_depth_fillable_usd = Column(Float, nullable=True)
    entry_depth_shrunk_from = Column(Float, nullable=True)
    entry_depth_exit_fillable_usd = Column(Float, nullable=True)   # 📖↔ (DECISION_LOG 565) the exit side of the book at entry
    # 📖🧢 (DECISION_LOG 553) capped entry (live FRENZY / SURGE / FLATBASE): the limit price sent (the guard's ceiling) · filled ÷ requested
    # quantity · share of the filled quantity that filled at once (the rest filled while resting). NULL = market-order path.
    entry_cap_price = Column(Float, nullable=True)
    entry_cap_fill_frac = Column(Float, nullable=True)
    entry_cap_immediate_frac = Column(Float, nullable=True)
    # 📖📐 (DECISION_LOG 584) the modelled average walk (%, VWAP vs best) of the final notional on the book the depth guard read · the guard
    # mode that ran ("sweep" | "impact"). NULL = guard off / book unread.
    entry_depth_walk_pct = Column(Float, nullable=True)
    entry_depth_mode = Column(String(8), nullable=True)
    # 📖📊 (DECISION_LOG 584, operator "record clearly in the trade the new capacity") every guarded bot fill: the pre-guard planned notional ·
    # each side's fillable $ under the mode's rule (impact: the impact-capped $; sweep: the ±max_sweep $) · the side that bound (ENTRY / EXIT /
    # NONE) · the notional after the guard · final ÷ planned · the book depth bands of the same read (cumulative $ within 0.2 / 0.5 / 1 % of
    # the best price, entry side and exit side; a floor when the read ends inside the band). NULL = guard off / book unread.
    entry_cap_planned_usd = Column(Float, nullable=True)
    entry_cap_entry_side_usd = Column(Float, nullable=True)
    entry_cap_exit_side_usd = Column(Float, nullable=True)
    entry_cap_binding_side = Column(String(5), nullable=True)
    entry_cap_final_usd = Column(Float, nullable=True)
    entry_cap_frac = Column(Float, nullable=True)
    entry_book_usd_02 = Column(Float, nullable=True)
    entry_book_usd_05 = Column(Float, nullable=True)
    entry_book_usd_1 = Column(Float, nullable=True)
    entry_book_exit_usd_02 = Column(Float, nullable=True)
    entry_book_exit_usd_05 = Column(Float, nullable=True)
    entry_book_exit_usd_1 = Column(Float, nullable=True)
    entry_book_bands_levels = Column(Integer, nullable=True)   # 📖📊 (584 review) the book read the bands came from: 50 or 500 levels
    shadow_rtp_price = Column(Float, nullable=True)
    shadow_rtp_filled = Column(Boolean, nullable=True)
    shadow_rtp_pnl_pct = Column(Float, nullable=True)
    
    # Trade info
    pair = Column(String(20), nullable=False)  # e.g., "BTCUSDT"
    direction = Column(String(10), nullable=False)  # LONG or SHORT
    status = Column(String(15), nullable=False, default="OPEN")
    
    # Position details
    entry_price = Column(Float, nullable=False)
    exit_price = Column(Float, nullable=True)
    current_price = Column(Float, nullable=True)
    
    # Size and leverage
    investment = Column(Float, nullable=False)  # Margin/investment amount
    leverage = Column(Float, nullable=False)
    notional_value = Column(Float, nullable=False)  # investment * leverage
    quantity = Column(Float, nullable=False)  # Amount of asset
    
    # Confidence
    confidence = Column(String(15), nullable=False)  # LOW, MEDIUM, HIGH, EXTREME, STRONG_BUY, VERY_STRONG
    
    # Entry gap: abs((ema5 - ema20) / price * 100) at time of entry
    entry_gap = Column(Float, nullable=True)
    # Entry EMA5-EMA8 gap: abs((ema5 - ema8) / ema8 * 100) at time of entry
    entry_ema_gap_5_8 = Column(Float, nullable=True)
    # Entry EMA8-EMA13 gap: abs((ema8 - ema13) / ema13 * 100) at time of entry (May 27).
    # Complement to EMA5-EMA8 — measures the gap between two smoothed momentum lines vs
    # the bot's trend reference (EMA13 is what EMA13_CROSS_EXIT fires against). Less
    # noisy than EMA5-EMA13 because EMA8 is already smoothed. Tracked alongside
    # entry_dist_from_ema13_pct (price vs EMA13, different signal).
    entry_ema_gap_8_13 = Column(Float, nullable=True)
    # RSI(12) value at time of entry
    entry_rsi = Column(Float, nullable=True)
    # RSI(12) value 2 candles prior (~10min ago, matches RSI Momentum Filter comparison
    # which uses rsi_prev2). Used by Pair RSI Direction analytics. May 15.
    entry_rsi_prev = Column(Float, nullable=True)
    # ADX(14) value at time of entry
    entry_adx = Column(Float, nullable=True)
    # ADX(14) value one candle prior (for ADX direction analysis)
    entry_adx_prev = Column(Float, nullable=True)
    # EMA5 stretch: abs(price - ema5) / price * 100 at time of entry
    entry_ema5_stretch = Column(Float, nullable=True)
    # Signed price vs EMA5 at entry: (price - ema5) / ema5 * 100 (positive = above, negative = below)
    entry_price_vs_ema5_pct = Column(Float, nullable=True)
    # Macro trend regime at time of entry (BULLISH, BEARISH, NEUTRAL)
    entry_macro_trend = Column(String(10), nullable=True)
    # EMA20 slope % of the pair at entry: ((ema20 - ema20_prev3) / ema20_prev3) * 100
    entry_ema20_slope = Column(Float, nullable=True)
    # EMA20 slope % of BTC at entry
    entry_btc_ema20_slope = Column(Float, nullable=True)
    # BTC ADX(14) value at entry
    entry_btc_adx = Column(Float, nullable=True)
    # BTC ADX(14) value one candle prior (for BTC ADX direction analysis)
    entry_btc_adx_prev = Column(Float, nullable=True)
    # BTC RSI(14) value at entry
    entry_btc_rsi = Column(Float, nullable=True)
    # BTC RSI(14) one candle prior (for BTC RSI direction analysis)
    entry_btc_rsi_prev = Column(Float, nullable=True)
    # BTC RSI 6 candles prior (~30min) — sustained-momentum dimension. May 15.
    entry_btc_rsi_prev6 = Column(Float, nullable=True)
    # May 15 PM — BTC Volatility Regime + BTC 1h RSI Direction (observation-only).
    # See CLAUDE.md May 15 entry for hypothesis and promotion gates.
    # BTC ATR(14) / BTC price × 100 at entry. Measures swing magnitude regardless of direction.
    # Distinct from BTC ADX (which measures trend strength). High ATR + low ADX = violent chop.
    entry_btc_atr_pct = Column(Float, nullable=True)
    # BTC 1h RSI(14) at entry — multi-hour momentum slice (vs 5m and 30m already captured).
    entry_btc_rsi_1h = Column(Float, nullable=True)
    # BTC 1h RSI(14) 1 candle prior (= 1h ago). With entry_btc_rsi_1h enables 1h direction.
    entry_btc_rsi_1h_prev = Column(Float, nullable=True)
    # May 19, 2026 — Pattern C Tracker (observation-only).
    # 4 candidate Pattern C precursor signatures captured at entry. Locked
    # promotion gates at N≥30 per pattern. See CLAUDE.md May 19 entry.
    # C1=capitulation chase, C2=macro counter-trend, C3=stretch exhaustion, C4=low-vol chop.
    entry_pattern_c1_match = Column(Boolean, nullable=True)
    entry_pattern_c2_match = Column(Boolean, nullable=True)
    entry_pattern_c3_match = Column(Boolean, nullable=True)
    entry_pattern_c4_match = Column(Boolean, nullable=True)
    # May 19 — extension: C5=slow climber death (weak-trend slow bleed), C6=macro over-extended same direction.
    entry_pattern_c5_match = Column(Boolean, nullable=True)
    entry_pattern_c6_match = Column(Boolean, nullable=True)
    # May 20 — C7=Pair Countertrend Bounce (dead-cat LONG / failed-breakdown SHORT)
    entry_pattern_c7_match = Column(Boolean, nullable=True)
    # May 20 (later) — C8=Oversold/Overbought Chop (range extreme + sharp ADXΔ + no pair trend + low BTC vol)
    entry_pattern_c8_match = Column(Boolean, nullable=True)
    # May 20 (latest) — C9=Low-vol Countertrend Chop (C4 base + mild countertrend pair_gap)
    entry_pattern_c9_match = Column(Boolean, nullable=True)
    entry_pattern_c_any_match = Column(Boolean, nullable=True)  # OR of c1-c9 (post-May-20-latest; c1-c8 May-20-late; c1-c7 May-20; c1-c6 May-19-late; c1-c4 pre-May-19)
    # May 21 — Pattern W computed at entry (lifted from main.py post-hoc helper to support live multiplier ship).
    # W1=HighConv trend, W2=Macro tailwind, W3=Energetic vol breakout, W4=Pullback aligned, W5=Confluence.
    entry_pattern_w1_match = Column(Boolean, nullable=True)
    entry_pattern_w2_match = Column(Boolean, nullable=True)
    entry_pattern_w3_match = Column(Boolean, nullable=True)
    entry_pattern_w4_match = Column(Boolean, nullable=True)
    entry_pattern_w5_match = Column(Boolean, nullable=True)
    # May 21 (late) — W6 added: "Healthy BTC Tailwind" LONG / "Mature BTC Bear" SHORT
    # Cross-batch validated 100% WR on N=14 LONG / N=25 SHORT (post-May-15 pool).
    # Catches unmatched-winner cohort missed by W1-W5.
    entry_pattern_w6_match = Column(Boolean, nullable=True)
    entry_pattern_w_any_match = Column(Boolean, nullable=True)  # OR of w1-w6 (post-May-21-late; w1-w5 May-21 morning)
    # May 21 — Pattern Cell Ship rules: per-trade attribution of which pattern rule fired.
    # pattern_cell_source = comma-separated source labels (e.g., "C4", "W1+W2", "C4+C8")
    # pattern_fixed_tp_pct = override TP from C-side rule (fires via PATTERN_FIXED_TP close_reason)
    # pattern_fixed_sl_pct = override SL from C-side rule (fires via PATTERN_FIXED_SL close_reason)
    pattern_cell_source = Column(String(60), nullable=True)
    pattern_fixed_tp_pct = Column(Float, nullable=True)
    pattern_fixed_sl_pct = Column(Float, nullable=True)
    # Volume ratios at entry (for volume filter analytics)
    entry_global_volume_ratio = Column(Float, nullable=True)
    entry_pair_volume_ratio = Column(Float, nullable=True)
    # Market breadth at entry (% of scanned pairs in Bull/Bear regime)
    entry_bull_pct = Column(Float, nullable=True)
    entry_bear_pct = Column(Float, nullable=True)
    # Price range position at entry: (price - low_20) / (high_20 - low_20) * 100 (0=bottom, 100=top of 20-candle range)
    entry_range_position = Column(Float, nullable=True)
    # ADX delta at entry: adx - adx_prev (positive = rising, negative = falling, magnitude = strength)
    entry_adx_delta = Column(Float, nullable=True)
    # Signal quality score at entry: 0-6 (higher = more favorable conditions aligned)
    entry_quality_score = Column(Float, nullable=True)
    # BTC regime classification at entry (frozen) and exit (current)
    entry_btc_regime = Column(String(20), nullable=True)
    exit_btc_regime = Column(String(20), nullable=True)
    # When the current BTC regime began (frozen at entry). Used at report time
    # to compute btc_regime_age_seconds = opened_at - entry_btc_regime_started_at.
    # Diagnostic for "did this trade enter on a fresh / volatile regime that flips
    # quickly, or an aged / stable one?". See CLAUDE.md May 5 regime stability entry.
    entry_btc_regime_started_at = Column(DateTime, nullable=True)
    # BTC EMA20 vs EMA50 gap at entry (% of EMA50). Captured at entry to support
    # post-hoc analysis of "did this trade pass the BTC Trend Filter? by how much?"
    # at the next-batch rollback validation checkpoint. See CLAUDE.md May 5 entry
    # on filter-rollback candidates and BTC Trend Filter.
    entry_btc_trend_gap_pct = Column(Float, nullable=True)

    # Exploration Analytics (Phase 1c+, observation-only) — added Apr 28
    # Captured at signal time, NOT used in any entry filter logic. Purpose:
    # bucket-analysis at next 100-trade checkpoint to identify which dimensions
    # discriminate winners from losers. Promote to filter only after cross-sample
    # confirmation per anti-overfit discipline.
    entry_pos_di = Column(Float, nullable=True)              # +DI (positive directional indicator) — directional component of ADX
    entry_neg_di = Column(Float, nullable=True)              # -DI (negative directional indicator) — directional component of ADX
    entry_atr_pct = Column(Float, nullable=True)             # ATR(14) as % of entry price; volatility regime per pair
    entry_ema50_slope = Column(Float, nullable=True)         # 5m EMA50 slope vs prev12 candles (~4h higher-TF context proxy)
    entry_funding_rate = Column(Float, nullable=True)        # Binance Futures funding rate at entry (positioning context)
    # Pair EMA20 vs EMA50 gap at entry (% of EMA50). Positive = pair uptrend, negative = pair downtrend.
    # Observation-only (May 5) — same methodology as Apr 28 Exploration Analytics.
    # Captures multi-hour pair trend context (EMA50 spans ~4 hours on 5m chart).
    entry_pair_ema20_ema50_gap_pct = Column(Float, nullable=True)

    # May 13 PM: Entry Extension / Late Entry Risk dimension.
    # Signed distance from EMA13 at entry: (entry_price - ema13) / ema13 × 100.
    # LONG positive = price ABOVE EMA13 = potentially chasing/late.
    # SHORT negative = price BELOW EMA13 = potentially shorting after capitulation.
    # Tests whether bad trades are late entries (timing) vs wrong signals (quality).
    # Pre-deploy trades stay NULL — no retroactive backfill.
    entry_dist_from_ema13_pct = Column(Float, nullable=True)
    # May 14: BTC Market Extension / BTC Late Regime Risk dimension.
    # Signed distance of BTC price from BTC EMA13 at the trade's entry instant:
    # (btc_price - btc_ema13) / btc_ema13 × 100. Macro counterpart of pair extension.
    # Positive = BTC above its EMA13 (LONGs are entering a stretched market);
    # negative = BTC below its EMA13 (SHORTs are entering after market capitulation).
    # Combined with pair extension (double-stretch detection), tests whether
    # losses cluster when BOTH levels are extended.
    entry_btc_dist_from_ema13_pct = Column(Float, nullable=True)
    # Sep 16 (operator): BTC position in its 24h range at entry, on EVERY fill (all sleeves): % below the 24h high
    # (≤0; the bull-run pullback variable) and % above the 24h low (≥0; the bear-run bounce variable). Stamped from the
    # monitors' shared 5m fetch (≤2 min old). Rides the orders CSV.
    entry_btc_off24h_pct = Column(Float, nullable=True)
    entry_btc_off24lo_pct = Column(Float, nullable=True)
    # Sep 18 (long heat block): heat legs true at entry (0-3: BTC EMA20 slope / BTC RSI prev / bull breadth vs the
    # long_heat_* thresholds) and BTC % below its 30-day high (≤0) — stamped on EVERY fill so the blocked zone's
    # 2-flag neighbours and the washed-out state stay readable in every report. Rides the orders CSV.
    # ⚠ Sep-25: the BTC legs were switched off (breadth ≥85 only) → fills from then on stamp 0/1; never compare across it.
    entry_long_heat_flags = Column(Integer, nullable=True)
    entry_btc_off30d_high_pct = Column(Float, nullable=True)
    entry_mkt_crash = Column(Float, nullable=True)                 # 🌋 (DECISION_LOG 693) MARKET_CRASH state at the fill: 1 on · 0 off · NULL unread / stale
    entry_mkt_crash_btc_off24_pct = Column(Float, nullable=True)   # 🌋 BTC % vs its 24 h high (① speed)
    entry_mkt_crash_eth_off24_pct = Column(Float, nullable=True)   # 🌋 ETH % vs its 24 h high (⑤ broad)
    entry_mkt_crash_vol_ratio = Column(Float, nullable=True)       # 🌋 BTC 24 h realised vol ÷ its 30-day median (④ panic)
    # Sep 18 (narrowed overbought band): BTC 72h return at entry (the bull-run monitor's r72, ≤30 min old) on EVERY fill —
    # the variable that splits 'breakout from a base' (<+5%) from 'extended run' (≥+5%). Rides the orders CSV.
    entry_btc_r72_pct = Column(Float, nullable=True)
    # Sep 18: the bull-run monitor's other two legs at entry, on EVERY fill (the sleeve's own fills already carried them as
    # entry_br_eff / entry_br_above): 72h trend efficiency (truncated to 3 dp, exactly what the gate's display shows) and
    # % of 5m bars above EMA20 over 72h. Lets any batch be split by how trendy BTC was — the 0.085-0.10 efficiency question.
    entry_btc_eff72 = Column(Float, nullable=True)
    entry_btc_above72_pct = Column(Float, nullable=True)
    # 🌀👥 Oct-4 CHOP ∧ BURST (DECISION_LOG 201): seconds from the most recent OTHER bot fill (non-MANUAL, non-*_PROBE, this mode,
    # open or closed) to this MOMENTUM fill's entry decision; NULL if none in the last 10 min or not a momentum fill. With
    # entry_btc_eff72 it makes the LONG_CHOP_BURST gate's zone (eff72 ≤ 0.007 ∧ gap ≤ 120 s) and its neighbours readable from the CSV.
    entry_chop_burst_prior_fill_s = Column(Float, nullable=True)
    # May 14 — BTC 1h EMA20 slope at trade entry.
    # Captures multi-hour BTC trend direction (12× longer than 5m slope).
    # Slope = (ema20_1h - ema20_1h_prev3) / ema20_1h_prev3 × 100.
    # Tests whether the "5m bearish blip during 1h uptrend" failure mode is the
    # SHORT loss driver. Discriminator candidate after May 4 found that every
    # existing 5m-timeframe dimension showed identical winner/loser signatures.
    entry_btc_1h_slope = Column(Float, nullable=True)
    # May 14 — Phantom BE @ 0.20/0.05 (observation-only counterfactual tracker).
    # Mirrors existing phantom_be_l1/l2 mechanism but at aggressive trigger/floor.
    # Triggered: peak first crossed +0.20%. Would-exit: P&L retraced to ≤+0.05%.
    phantom_be_aggr_triggered_at = Column(DateTime, nullable=True)
    phantom_be_aggr_would_exit_pnl = Column(Float, nullable=True)

    # May 10: absolute pair 24h volume in USD at entry time. For size-bucket
    # analysis — find structural threshold below which pairs underperform,
    # rather than blacklisting one-by-one. NULL on pre-deploy trades.
    entry_pair_volume_24h_usd = Column(Float, nullable=True)

    # Jun 12: pair's volume rank (1 = highest 24h vol) in the eligible top-N list
    # at entry, captured BEFORE blacklist removal. Read gate for the 50->75
    # universe expansion: rank>50 cohort vs rank<=50 at N>=20. NULL pre-deploy.
    entry_pair_rank = Column(Integer, nullable=True)
    # Jul 13: listing age (days since Binance onboardDate) at entry — read gate for
    # the new-listing filter 180->90-day step-down (edge-by-age; NULL pre-deploy or
    # missing metadata). Rides the orders CSV via column introspection.
    entry_pair_age_days = Column(Float, nullable=True)
    # 🅰️ Nov-4 (DECISION_LOG 464): Binance tagged the coin "Alpha" (underlyingSubType) at entry — tags move (62 coins re-tagged Oct-30/31),
    # so the per-sleeve Alpha watch lines read this stamp, never today's tag. Every fill (post-fill backfill). Rides the orders CSV.
    entry_pair_alpha = Column(Boolean, nullable=True)

    # 🌊 Aug 21 gate 57 — Bull-Run Monitor readings at entry (BULLRUN_LONG fills only, NULL
    # otherwise). The episode-review optimization surface: fills bucketed by regime intensity
    # (r72 / above-EMA20% / efficiency at fire time). Ride the orders CSV via introspection.
    entry_br_r72 = Column(Float, nullable=True)
    entry_br_above = Column(Float, nullable=True)
    entry_br_eff = Column(Float, nullable=True)
    entry_br_off24h = Column(Float, nullable=True)   # Aug 21 (11): BTC % below its 24h high at entry — the pullback-phase variable
    entry_br_door = Column(String(8), nullable=True)  # Aug 23 (20): 'GREEN' composite or 'REARM' re-arm door
    # 📏 Sep 21 (105, operator-raised): breadth measured over the TRADEABLE universe (br_rank ≤
    # bullrun_universe_size) instead of the full scan. The live gate still reads the scan-wide
    # entry_bull_pct/_bear_pct (trading_pairs_limit=50) while this sleeve only trades the top 10 —
    # these two columns exist to MEASURE that mismatch. OBSERVE-ONLY: they gate nothing.
    entry_br_bull_pct_top10 = Column(Float, nullable=True)
    entry_br_bear_pct_top10 = Column(Float, nullable=True)
    entry_br_top10_n = Column(Integer, nullable=True)   # denominator: _collected only holds pairs that survived the OHLCV fetch, so this slice can be 2-3 rows and still read 100.0
    # ⚠ the name pins N=10 as of ship; changing `bullrun_universe_size` invalidates historical rows.
    entry_br_door_age_min = Column(Float, nullable=True)  # Sep 21 (57l): minutes the door had been open at entry — the sleeve's own clock, previously invisible to every analysis (it took AWS log archaeology to recover)
    adx_surge_open = Column(Boolean, default=False, nullable=True)  # ⚡ Sep-28 (DECISION_LOG 123): LONG admitted through the BTC ADX-surge waiver (ADX floor / RSI 50-60 bands lifted on an ADX jump + positive slope) — the cohort's identity (CALM3D doors keep their cell tag)
    entry_vol_mcap_ratio = Column(Float, nullable=True)   # 🔄 Oct-8 (251): 24 h quote volume / market cap at entry (every sleeve; NULL when either is unknown) — the FRENZY_WILLY turnover filter's R
    code_version = Column(String(16), nullable=True, default=lambda: _code_version())   # 🗄 (DECISION_LOG 436) the running code's fingerprint at insert (every path: bot, manual, import) — scripts/code_version.py maps it to a git commit
    entry_mcap_usd = Column(Float, nullable=True)   # 💰 Sep-28 (DECISION_LOG 124): pair market cap (USD, circulating; CMC via Binance Info) at entry — cache ≤3× refresh old, NULL if unknown
    entry_cmc_rank = Column(Integer, nullable=True)  # 💰 Sep-28: CoinMarketCap rank at entry (NULL if unknown)
    # ⚡ Sep-30 SURGE sleeves (DECISION_LOG 146–148): the trigger that opened the fill — BTC's 30-min move on the trigger bar, the
    # pair's own 30-min move on that bar (the leader test), and the trigger bar's close time (naive UTC; = the window id).
    entry_surge_btc_move_pct = Column(Float, nullable=True)
    entry_surge_gvol = Column(Float, nullable=True)   # 🌊 Oct-4: market volume ratio on the SURGE trigger bar (surge_long_gvol_min gate)
    entry_surge_pair_move_pct = Column(Float, nullable=True)
    entry_surge_trigger_at = Column(DateTime, nullable=True)
    # 🔥 Oct-2 FRENZY sleeve (DECISION_LOG 176): the spike episode behind a FRENZY_LONG fill, read on the entry bar
    # 🔁💰 (DECISION_LOG 677) ENCORE_LONG stamps (services/encore.py)
    entry_enc_kind = Column(String(8), nullable=True)              # REAL (HT sold at +6) · REFUSED (HT's filters refused it, the price did the same)
    entry_enc_ht_price = Column(Float, nullable=True)              # the HT entry price the +10 % is measured from
    entry_enc_touch_min = Column(Float, nullable=True)             # minutes from the +6 touch to the +10 % candle's close
    entry_enc_up_pct = Column(Float, nullable=True)                # decision price above HT's entry, %
    entry_enc_vol24_usd = Column(Float, nullable=True)             # 24 h quote volume (5m bars) at the decision
    entry_enc_taker24 = Column(Float, nullable=True)               # market-buy share of it
    entry_enc_vol24_7d = Column(Float, nullable=True)              # it ÷ the 7-day daily mean
    entry_enc_atr1h = Column(Float, nullable=True)                 # ATR(1h, 14 closed hours) at the decision, price units
    entry_enc_decision_price = Column(Float, nullable=True)        # the +10 % candle's close
    encore_atr1h = Column(Float, nullable=True)                    # the LIVE ATR the trail uses (refreshed hourly; restart-proof)
    encore_oi_shadow_at = Column(DateTime, nullable=True)          # 👁 when the switched-off open-interest exit would have sold (first time)
    encore_oi_shadow_pnl = Column(Float, nullable=True)            # … and the net % there
    entry_frenzy_spike_at = Column(DateTime, nullable=True)        # close time of the spike bar (naive UTC) = the episode id
    entry_frenzy_hours = Column(Float, nullable=True)              # hours since the spike
    entry_frenzy_vwap = Column(Float, nullable=True)               # the spike-anchored VWAP
    entry_frenzy_vs_vwap_pct = Column(Float, nullable=True)        # entry bar close vs that VWAP (%)
    entry_frenzy_vol_mult = Column(Float, nullable=True)           # last-hour volume ÷ the pair's normal hour
    entry_frenzy_run_pct = Column(Float, nullable=True)            # the run's peak vs the price before the spike (%)
    entry_frenzy_stop_atr = Column(Float, nullable=True)           # the stop as a multiple of the 5m ATR (stop % ÷ ATR %)
    entry_frenzy_bar_ret_pct = Column(Float, nullable=True)        # Oct-2 (180): the signal bar's own return, close vs open (%) — ≤ 0 = red / flat
    entry_frenzy_above_streak = Column(Integer, nullable=True)     # 🟢 Oct-6 (231): 5m closes in a row at / above the spike VWAP at the signal bar (WIDE hold-green rule)
    entry_frenzy_above_share = Column(Float, nullable=True)        # 🌀 Oct-5 (215): % of the episode's 5m closes at / above the spike VWAP
    entry_frenzy_catchup_bars = Column(Integer, nullable=True)     # ⏪ Oct-6 (235): 5m bars from the ON bar's close to the catch-up decision (NULL = not a catch-up)
    entry_frenzy_catchup_move_pct = Column(Float, nullable=True)   # ⏪ Oct-6 (235): live price vs the ON bar's close at the decision, signed % (NULL = not a catch-up)
    entry_frenzy_catchup = Column(Boolean, nullable=True)          # ⏪ Oct-6: True = a CATCH-UP fill (its fresh ON bar fell while the pass was not judging — pause / restart); False = a normal FRENZY fill; NULL = not FRENZY
    entry_frenzy_willy_trigger = Column(String(2), nullable=True)   # 🎲 Oct-8 (251): FRENZY_WILLY entry — 'A' = new flag · 'B' = fresh ON bar FRENZY / WIDE / LITE did not take (NULL = not WILLY)
    entry_frenzy_willy_wait_bars = Column(Integer, nullable=True)   # 🎲 Oct-8 (251): closed 5m bars from the trigger bar to the first RED bar it opened on (0 = the trigger bar was red)
    entry_frenzy_willy_nomiss = Column(Boolean, nullable=True)      # 🧭 (350): True = R_NOMISS entry A (read after the late window, no red 5m bar missed since the spike) · False = other WILLY fill · NULL = not WILLY
    entry_frenzy_retry_wait_min = Column(Float, nullable=True)     # 🔁 (316) FRENZY_LITE_RETRY: minutes from the green bar's close to the entry bar's close (NULL = not a retry)
    entry_frenzy_retry_green_ret = Column(Float, nullable=True)    # 🔁 (316) FRENZY_LITE_RETRY: the refused green signal bar's return, % (NULL = not a retry)
    entry_frenzy_stop_pct = Column(Float, nullable=True)           # 🛑 (317) the loss stop (+%) this FRENZY fill ran at entry (LONG 4 since 317, else 3; WILLY its own; NULL = not FRENZY / pre-317)
    # 🛑👁 (DECISION_LOG 317, OBSERVE ONLY) FRENZY-family touch snapshots at the FIRST −2 % / −3 % net touch (services/touch_snapshot.py):
    # at · min (entry → touch) · peak_before · vs_ema50_pct · rsi · adx · vs_vwap_pct (spike VWAP) · vol_ratio (last 5m vol / entry bar vol) ·
    # atr_pct · btc_since_entry_pct · btc_1h_slope — and at the close recovered_tp / min_after. NULL = not touched / not in memory.
    entry_btc_price = Column(Float, nullable=True)   # 🛑 (317) BTC price at a FRENZY entry (scan-refreshed) — the touch snapshots' BTC-since-entry base
    touch2_at = Column(DateTime, nullable=True)
    touch2_min = Column(Float, nullable=True)
    touch2_peak_before = Column(Float, nullable=True)
    touch2_vs_ema50_pct = Column(Float, nullable=True)
    touch2_rsi = Column(Float, nullable=True)
    touch2_adx = Column(Float, nullable=True)
    touch2_vs_vwap_pct = Column(Float, nullable=True)
    touch2_vol_ratio = Column(Float, nullable=True)
    touch2_atr_pct = Column(Float, nullable=True)
    touch2_btc_since_entry_pct = Column(Float, nullable=True)
    touch2_btc_1h_slope = Column(Float, nullable=True)
    touch2_recovered_tp = Column(Boolean, nullable=True)
    touch2_min_after = Column(Float, nullable=True)
    touch3_at = Column(DateTime, nullable=True)
    touch3_min = Column(Float, nullable=True)
    touch3_peak_before = Column(Float, nullable=True)
    touch3_vs_ema50_pct = Column(Float, nullable=True)
    touch3_rsi = Column(Float, nullable=True)
    touch3_adx = Column(Float, nullable=True)
    touch3_vs_vwap_pct = Column(Float, nullable=True)
    touch3_vol_ratio = Column(Float, nullable=True)
    touch3_atr_pct = Column(Float, nullable=True)
    touch3_btc_since_entry_pct = Column(Float, nullable=True)
    touch3_btc_1h_slope = Column(Float, nullable=True)
    touch3_recovered_tp = Column(Boolean, nullable=True)
    touch3_min_after = Column(Float, nullable=True)
    # 🩳 (DECISION_LOG 348) FLATBASE_SHORT entry stamps — the rest ride existing columns: entry_frenzy_spike_at (the episode id), entry_frenzy_hours,
    # entry_frenzy_vwap / entry_frenzy_vs_vwap_pct (the distance below the spike VWAP), entry_frenzy_run_pct, entry_pair_volume_24h_usd (the kline
    # 24 h volume the rule judged), entry_mcap_usd, entry_vol_mcap_ratio (= the turnover the route used), entry_funding_rate (premiumIndex)
    entry_flatbase_flat14_pct = Column(Float, nullable=True)       # the 14-day close range at the base bar, % (max/min − 1; FLAT ≤ flatbase_flat_max)
    entry_flatbase_flat_cov_pct = Column(Float, nullable=True)     # share of the 14-day bars present when that range was read, %
    entry_flatbase_off_peak_pct = Column(Float, nullable=True)     # the entry bar's close vs the episode peak (highest high since the spike bar), %
    entry_flatbase_peak_age_h = Column(Float, nullable=True)       # 🩳⏱ (DECISION_LOG 401) hours from the peak bar's close to the entry bar's close
    entry_flatbase_base_vol_pct = Column(Float, nullable=True)     # 🤫 (DECISION_LOG 654) the base's daily volatility over the same 14 days, % (observe stamp)
    # 🪫 (DECISION_LOG 578) EXHAUSTION_SHORT entry stamps (services/exhaustion.py) — the episode rides entry_frenzy_spike_at / entry_frenzy_hours,
    # the 24 h volume entry_pair_volume_24h_usd, the funding entry_funding_rate, the fill vs the decision entry_slippage_pct
    entry_exh_rsi_prev = Column(Float, nullable=True)              # Wilder RSI(14) of the 15m bar BEFORE the signal bar (> 70)
    entry_exh_rsi = Column(Float, nullable=True)                   # … of the signal bar (≤ 70)
    entry_exh_vol_decay = Column(Float, nullable=True)             # last hour's quote volume ÷ the episode's peak hourly quote volume (≥ 0.6366)
    entry_exh_spot_share_chg = Column(Float, nullable=True)        # spot share of volume, last hour − the 24 h before (< −0.0066)
    entry_exh_atr_pct = Column(Float, nullable=True)               # Wilder ATR(14) on 15m at the signal bar, % of the decision price
    entry_exh_tp_pct = Column(Float, nullable=True)                # the TP price distance this row runs = min(tp_atr × ATR %, tp_cap) — study 3 × / 5 %, DL 579 config 20 × / 10 % — the exit reads it
    entry_exh_sl_pct = Column(Float, nullable=True)                # the SL price distance this row runs = min(1.5 × ATR %, sl_cap) — study 5 %, DL 579 config 6 % — the exit reads it
    entry_exh_decision_price = Column(Float, nullable=True)        # the signal 15m close (the study's entry ≈ the next 5m open)
    entry_exh_model_slip_pct = Column(Float, nullable=True)        # the study's modelled taker slippage at this notional (the revert gate prices with it)
    entry_exh_q5_usd = Column(Float, nullable=True)                # median 5m quote volume of the 12 bars ending at the signal bar (the slippage model's Q5)
    entry_exh_oi_usd = Column(Float, nullable=True)                # 🧯 (DECISION_LOG 582) open interest $ at the decision (openInterestHist sumOpenInterestValue, the row with T − 30 min ≤ timestamp ≤ T − 5 min)
    entry_exh_oi_vol = Column(Float, nullable=True)                # 🧯 (582) entry_exh_oi_usd ÷ the rule's 24 h quote volume — EXH_SSC_OIVOL blocks > 0.128 when spot_share_chg > −0.0366
    entry_exh_spot_symbol = Column(String(30), nullable=True)     # 🔤 (DECISION_LOG 589) the spot symbol the spot share was read on (1000PEPEUSDT → PEPEUSDT; = pair when spot lists it as is)
    entry_exh_ret_1h_pct = Column(Float, nullable=True)            # 📉 (DECISION_LOG 596, observe) the signal close vs the 5m close 1 h earlier, % — EXH_AFTER_DROP zone −10 … −5
    entry_exh_btc_funding = Column(Float, nullable=True)           # 🫂 (DECISION_LOG 694) BTC's last SETTLED funding (decimal) at the EXH decision
    entry_exh_runup3h_pct = Column(Float, nullable=True)           # 🕯 (DECISION_LOG 747) EXH_E2 input: the coin's 3 h run-up before the signal, % (5m klines)
    entry_exh_high_age_h = Column(Float, nullable=True)            # 🕯 (747) EXH_E2 input: hours since the 24 h high (5m bar open) at the signal
    entry_exh_btc_rally = Column(Float, nullable=True)             # 🐂 (DECISION_LOG 865) EXH_RALLY: 1 = BTC in a rally at the signal · 0 = not · NULL = unread / off / WIDE
    entry_exh_acct_chg30 = Column(Float, nullable=True)            # 🐂 (865) the 30-min change of the coin's top-trader ACCOUNT ratio (read only in a rally)
    entry_exh_bear_chg60 = Column(Float, nullable=True)            # 🔄 (DECISION_LOG 868) EXH_REVERSAL: the bearish share at the signal − 60 min earlier, points (same scan, same coins)
    entry_exh_btc_ret4h = Column(Float, nullable=True)             # 🔄 (868) BTC's change over its last 4 closed 1h bars, %
    entry_exh_btc_atr1h = Column(Float, nullable=True)             # 🔄 (868) BTC's 1h ATR(14), % of price
    entry_nospot_gla = Column(Float, nullable=True)                # 🚫🔭 (DECISION_LOG 727) NOSPOT_SHORT: the global long/short ACCOUNT ratio at the decision (last 5m row ≤ T)
    entry_nospot_gla_chg1h = Column(Float, nullable=True)          # 🚫🔭 (727) its % change over 1 h (services.nospot.gla_read — the NOSPOT_CROWD gate input)
    entry_nospot_gla_ts_lag_s = Column(Float, nullable=True)       # 🚫🔭 (727 review) T − the crowd row used, s (0 = the study's T row; the 60-min window ends at that row)
    # 🔁🩳 (DECISION_LOG 870) ENCORE_SHORT — the setup and the rule's readings (its exit levels ride entry_exh_tp_pct / entry_exh_sl_pct)
    entry_ens_base = Column(String(2), nullable=True)               # which flat base matched: A (10 to 4 days before) · B (3 days before the pump) · AB
    entry_ens_exh_price = Column(Float, nullable=True)   # EXHAUSTION's entry price the −10 % is measured from
    entry_ens_down_pct = Column(Float, nullable=True)   # decision price below it, %
    entry_ens_touch_min = Column(Float, nullable=True)   # minutes from EXHAUSTION's take profit to the candle's close
    entry_ens_a_range_pct = Column(Float, nullable=True)   # 5m-close range of the window 10 to 4 days before, %
    entry_ens_a_above_pct = Column(Float, nullable=True)   # decision price above that window's median, %
    entry_ens_b_range_pct = Column(Float, nullable=True)   # the same over the 3 days before the pump, %
    entry_ens_b_above_pct = Column(Float, nullable=True)   # decision price above its median, %
    entry_ens_pump_h = Column(Float, nullable=True)   # hours since the pump started
    entry_ens_btc4h_pct = Column(Float, nullable=True)   # BTC over the last 4 closed hours, %
    entry_ens_vol24_usd = Column(Float, nullable=True)   # 24 h quote volume
    entry_exh_universe = Column(String(8), nullable=True)          # 🌐 (DECISION_LOG 585) the episode's universe: FRENZY (the FRENZY flag, 20× / $20M) · WIDE (15× / $5M)
    # 📉 (DECISION_LOG 586) DISTRIBUTION_SHORT entry stamps (services/distribution.py) — the episode rides entry_frenzy_spike_at / entry_frenzy_hours,
    # the 24 h volume entry_pair_volume_24h_usd, the funding entry_funding_rate
    entry_dist_bar_ret_pct = Column(Float, nullable=True)          # the red 15m signal candle's close vs open, % (< 0)
    entry_dist_vsw_mult = Column(Float, nullable=True)             # its quote volume ÷ the mean of the 20 candles before it (≥ distribution_vsw_vol_mult)
    entry_dist_pos_ratio = Column(Float, nullable=True)            # top-trader POSITION long/short ratio at the decision (row ≤ T − 5 min)
    entry_dist_pos_chg_4h = Column(Float, nullable=True)           # … minus the ratio 4 h earlier (≤ distribution_pos_chg_4h_max)
    entry_dist_atr_pct = Column(Float, nullable=True)              # Wilder ATR(14) on 15m at the signal candle, % of the decision price
    entry_dist_tp_pct = Column(Float, nullable=True)               # the TP price distance this row runs = min(20 × ATR %, 10 %, the room down to the 24 h floor line (829)) — the exit reads it
    entry_dist_sl_pct = Column(Float, nullable=True)               # the SL price distance this row runs = min(1.5 × ATR %, 6 %) — the exit reads it
    entry_dist_decision_price = Column(Float, nullable=True)       # the signal 15m close
    entry_dist_q5_usd = Column(Float, nullable=True)               # median 5m-equivalent quote volume (15m candle ÷ 3, last 4 candles) — the slip model's Q5
    entry_dist_model_slip_pct = Column(Float, nullable=True)       # EXHAUSTION's fitted taker slippage at this notional (the revert gate prices with it)
    entry_dist_rsi1h = Column(Float, nullable=True)                # OBSERVE-ONLY (DIST_WL line RSI1h ≥ 74.07): Wilder RSI(14) of the last CLOSED 1h bar at the signal
    entry_dist_di_diff1h = Column(Float, nullable=True)            # OBSERVE-ONLY: +DI − −DI (Wilder 14) on the same 1h bars
    entry_dist_pos_lag_min = Column(Float, nullable=True)          # (586 review M2) minutes from the position row km (create_time) to T (≥ 5, ≤ 30)
    entry_dist_pos_span_min = Column(Float, nullable=True)         # (M2) minutes between rows km and k4 (≥ 240, ≤ 255)
    entry_dist_gap15 = Column(Float, nullable=True)                # OBSERVE-ONLY: (EMA13 − EMA50) ÷ close × 100 on the 15m closes at the signal candle
    entry_dist_floor24 = Column(Float, nullable=True)              # 🧱 (DECISION_LOG 829) the lowest price of the 24 h ending with the signal candle (the target stops 5 % above it)
    entry_dist_btc_adx1h = Column(Float, nullable=True)            # 🫥 (DECISION_LOG 849) BTC Wilder ADX(14) of the last closed 1h candle at the signal (DIST_FLAT_BTC reads it)
    entry_dist_eth_ret24h = Column(Float, nullable=True)           # 🫥 (849) ETH's last closed 1h close vs 24 h earlier, %
    # 📖 Oct-3 (DECISION_LOG 192): the ORDER BOOK at a MANUAL click (services/orderbook_stats.orderbook_metrics) — OBSERVE-ONLY research stamps
    manual_ob_spread_pct = Column(Float, nullable=True)
    manual_ob_top_bid_usd = Column(Float, nullable=True)
    manual_ob_top_ask_usd = Column(Float, nullable=True)
    manual_ob_bid_usd_025 = Column(Float, nullable=True)
    manual_ob_ask_usd_025 = Column(Float, nullable=True)
    manual_ob_imb_025 = Column(Float, nullable=True)
    manual_ob_bid_usd_05 = Column(Float, nullable=True)
    manual_ob_ask_usd_05 = Column(Float, nullable=True)
    manual_ob_imb_05 = Column(Float, nullable=True)
    manual_ob_bid_usd_1 = Column(Float, nullable=True)
    manual_ob_ask_usd_1 = Column(Float, nullable=True)
    manual_ob_imb_1 = Column(Float, nullable=True)
    manual_ob_bid_usd_2 = Column(Float, nullable=True)
    manual_ob_ask_usd_2 = Column(Float, nullable=True)
    manual_ob_imb_2 = Column(Float, nullable=True)
    manual_ob_wall_bid_dist_pct = Column(Float, nullable=True)
    manual_ob_wall_bid_usd = Column(Float, nullable=True)
    manual_ob_wall_bid_share = Column(Float, nullable=True)
    manual_ob_wall_ask_dist_pct = Column(Float, nullable=True)
    manual_ob_wall_ask_usd = Column(Float, nullable=True)
    manual_ob_wall_ask_share = Column(Float, nullable=True)
    manual_ob_depth_levels = Column(Float, nullable=True)
    manual_ob_reach_bid_pct = Column(Float, nullable=True)
    manual_ob_reach_ask_pct = Column(Float, nullable=True)
    entry_frenzy_di_spread = Column(Float, nullable=True)          # Oct-2 (187): +DI − −DI (ADX 14) on the last CLOSED 5m bar (the backtest's value) — OBSERVE-ONLY, 40-fill review. NOT entry_pos_di − entry_neg_di (those read the forming bar)
    entry_frenzy_adx_delta = Column(Float, nullable=True)          # Oct-3 (193): ADX(14) last closed 5m bar − 3 bars earlier (the backtest's d_adx, 'ADX rising') — OBSERVE-ONLY
    entry_frenzy_gvol = Column(Float, nullable=True)               # Oct-3 (194): market volume on the CLOSED signal bar (top-50 Σ vol ÷ Σ 48-bar mean) — the frenzy_gvol_max gate's reading
    entry_frenzy_vol_trend = Column(Float, nullable=True)          # Oct-3 (193): quote volume last 12 closed 5m bars ÷ the 12 before (> 1 = rising) — OBSERVE-ONLY
    # 🧭 Sep-29 ZONE STAMPS (DECISION_LOG 127) — observe-only readings for the C/D momentum-long watch items; no rule reads them
    entry_btc_ema50_100_gap_pct = Column(Float, nullable=True)      # BTC 5m EMA50 vs EMA100 (%), closed bars   [C]
    entry_eth_5m_ret1_pct = Column(Float, nullable=True)            # ETH last closed 5m bar return (%)          [C]
    entry_btc_1d_ret_pct = Column(Float, nullable=True)             # BTC last closed daily bar return (%)       [D]
    entry_pair_1h_ema20_200_gap_pct = Column(Float, nullable=True)  # pair 1h EMA20 vs EMA200 (%), closed bars   [D]
    # 🪤 Sep-29 FADE LAGGARD gate readings (DECISION_LOG 128) — SPIKE_FADE fills only, NULL otherwise
    entry_pair_1d_ndi = Column(Float, nullable=True)                # pair Wilder −DI(14), closed daily bars
    entry_btc_4h_ema50_200_gap_pct = Column(Float, nullable=True)   # BTC 4h EMA50 vs EMA200 (%), closed bars
    # 📐 Sep-29 SIGNED EMA gaps at entry (momentum-scan fills and manual fills; NULL on the flip / bull-run / bounce / spike
    # paths, which build their own stamps). entry_gap / entry_ema_gap_5_8 are ABSOLUTE, so a fill
    # with EMA5 under EMA20 (an early turn) was indistinguishable from a stacked one; these keep the sign and one bar of history.
    entry_gap_5_20_signed_pct = Column(Float, nullable=True)        # (EMA5 − EMA20) / price %, + = EMA5 above
    entry_gap_5_20_prev_signed_pct = Column(Float, nullable=True)   # same, one 5m bar earlier (EMA5/EMA20 prev1, current price)
    entry_gap_5_8_signed_pct = Column(Float, nullable=True)         # (EMA5 − EMA8) / EMA8 %, + = EMA5 above
    # 🖐 Sep-29 MANUAL sleeve (operator-opened positions; entry_strategy='MANUAL'; excluded from every systematic read)
    manual_exit_mode = Column(String(12), nullable=True)            # FIXED | MOMENTUM | FLOOR | FRENZY | BULLRUN | BULLRUN_SL | NOSTOP (343) | HT | WILLY | ENCORE | EXH | DIST (817)
    # 🖐 / 📥 (DECISION_LOG 343) NOSTOP rows: the EMERGENCY stop distance (price %, positive — the backstop unit: trigger = entry × (1 ∓ pct/100))
    # the row's only stop rests at on Binance (backstop_algo_id). NULL = none (a true no stop, or any other mode). Rides the orders CSV (D12).
    manual_emergency_stop_pct = Column(Float, nullable=True)
    # ⛔ (DECISION_LOG 343) "block bot trades while this is open": while ANY open row carries True, open_position refuses every bot sleeve
    # open (counter MANUAL_BLOCK; manual / import / ➕ never blocked). Lifts when the row closes (only OPEN rows are read) or by the
    # dashboard's "Lift block" (POST /api/manual/lift_block). The flag stays on the closed row as the record. Rides the orders CSV (D12).
    manual_block_bot = Column(Boolean, default=False, nullable=True)
    # ✎ Oct-2 (DECISION_LOG 182): the operator replaced this position's exit with his own stop / target P&L (set from the Close
    # popup). For a BOT trade: from that moment ONLY pattern_fixed_sl_pct / pattern_fixed_tp_pct (+ max hold) close it, and the
    # close reads OVERRIDE_SL / OVERRIDE_TP. For a MANUAL trade the mode simply becomes FIXED. NULL = never overridden.
    exit_override_at = Column(DateTime, nullable=True)
    exit_override_prev = Column(String(40), nullable=True)          # what the exit was before (e.g. "BOT", "MANUAL:MOMENTUM", "FIXED sl=-3 tp=None")
    # ➕ (DECISION_LOG 324) the operator ADDED size to this open position (Open Orders ➕): the row's quantity / entry_price (qty-weighted
    # average) / investment / notional_value / entry_fee already include every add; each add also writes an ADD_{dir} Transaction row.
    # NULL = never added. A BOT row with manual_added_at set counts as "touched by you" (services/origin_view.bot_touched).
    manual_add_count = Column(Integer, nullable=True)               # number of adds
    manual_add_investment = Column(Float, nullable=True)            # Σ margin added (USD, the actual fills / leverage)
    manual_added_at = Column(DateTime, nullable=True)               # last add (UTC)
    # 📥 (DECISION_LOG 328) a position the operator opened in the BINANCE APP and imported from the dashboard (📥 Import): the row is a 🖐
    # MANUAL trade (entry_strategy MANUAL) from the import on. opened_at = imported_at = the import time (Binance's real open time is not
    # read — tracking starts here); entry_price / quantity = Binance's position; entry_fee = an ESTIMATE (taker × entry notional).
    # NULL = not imported. Both ride the orders CSV (D12).
    imported_at = Column(DateTime, nullable=True)                   # when the row was created from the Binance position (UTC)
    import_source = Column(String(20), nullable=True)               # 'BINANCE_APP' (services.position_import.IMPORT_SOURCE_BINANCE_APP) · 'BINANCE_APP_HISTORY' (DL 329)
    # 🧾 (DECISION_LOG 329) a trade the operator made directly in the BINANCE APP, auto-recorded from Binance's own fills (services/app_trades.py):
    # always CLOSED (never OPEN — no exit / reconcile / backstop logic can touch it), entry_strategy MANUAL, import_source BINANCE_APP_HISTORY.
    # app_trade_key = "{symbol}:{first fill's trade id}" (unique — re-runs insert nothing) · app_fee_estimated = a BNB-paid commission was
    # converted at the CURRENT BNB price (the fill minute's kline was unavailable) · app_fills = Binance fills in the episode. NULL on every
    # other row. All three ride the orders CSV (D12).
    app_trade_key = Column(String(64), nullable=True)
    app_fee_estimated = Column(Boolean, nullable=True)
    app_fills = Column(Integer, nullable=True)
    manual_note = Column(String(200), nullable=True)                # the operator's hypothesis for the trade
    manual_block_reason = Column(String(60), nullable=True)         # Sep-29: gate shown on the Top Pairs row at the click ('NONE' = enterable, NULL = no scan data)
    manual_setup_rating = Column(String(15), nullable=True)         # the pair's rating at the click (STRONG_BUY / VERY_STRONG / NO_TRADE)
    manual_setup_side = Column(String(10), nullable=True)           # side of the pair's setup at the click (EMA5 vs EMA8): LONG / SHORT
    # pair readings at the click — same formulas as the bot's entry_* stamps, own columns so manual fills never enter its tables
    manual_pair_rsi = Column(Float, nullable=True)
    manual_pair_adx = Column(Float, nullable=True)
    manual_gap_5_20 = Column(Float, nullable=True)      # |EMA5−EMA20| / price %
    manual_gap_5_8 = Column(Float, nullable=True)       # |EMA5−EMA8| / EMA8 %
    manual_gap_8_13 = Column(Float, nullable=True)      # |EMA8−EMA13| / EMA13 %
    manual_px_vs_ema5 = Column(Float, nullable=True)    # (fill price − EMA5) / EMA5 %, signed
    # 🐻 Sep 15 gate 60 — Bear-Run Monitor readings at entry (BEARRUN_SHORT fills only, NULL otherwise):
    # r24 / bars-below-EMA20% / 24h efficiency / BTC % above its 24h low at fire time + the BTC gates bypassed.
    entry_bear_r24 = Column(Float, nullable=True)
    entry_bear_below24 = Column(Float, nullable=True)
    entry_bear_eff24 = Column(Float, nullable=True)
    entry_bear_off24lo = Column(Float, nullable=True)
    entry_bear_bypass = Column(String(160), nullable=True)   # comma list of the BTC macro gates this fill passed through
    funding_fee_usd = Column(Float, nullable=True)  # Aug 24 M6: Σ funding paid/received while open (negative = paid). Paper too since DL 539.
    funding_in_pnl = Column(Boolean, nullable=True)  # 💸 (DL 539) True = pnl / pnl_percentage already include funding_fee_usd (older rows: NULL = NOT in pnl)
    funding_accrued_ms = Column(BigInteger, nullable=True)  # 💸 (DL 539) newest funding settlement (ms) already counted in funding_fee_usd while open

    # Jul 27 🚀 SPIKE full ship — option-D L2 state (SPIKE_CHASE longs).
    # spike_rsi_max = running maximum of 5m RSI(12) since entry (the RSI-cool exit
    # anchor: exit at rsi <= max − drop). spike_armed = RSI crossed the arm threshold
    # (>=75): switches L3 floors tight→wide envelope + exempts NO_EXPANSION. Both ride
    # the orders CSV via column introspection (read instruments for the N>=30 verdicts).
    spike_rsi_max = Column(Float, nullable=True)
    spike_armed = Column(Boolean, default=False)

    # Jul 28 BE-LOCK SHADOW (observation-only, momentum book) — raw material for the
    # time-boxed breakeven-lock counterfactual (arm BE only if peak >= X% by minute Y).
    # Per arm threshold X in {0.15, 0.20, 0.30}: belock_tXX_min = minutes from open to
    # FIRST touch of +X% (realtime 1s stream; NULL = never touched / restart-tainted);
    # belock_trXX = minimum P&L% AFTER that first touch (the post-arm trough that decides
    # whether a lock at level L would have fired). Stamped at close from the realtime
    # cache; trades whose cache reseeded after a restart with peak already >= 0.15 are
    # tainted (all six NULL) so the CF never sees wrong sequencing. Ride the CSV free.
    belock_t15_min = Column(Float, nullable=True)
    belock_tr15 = Column(Float, nullable=True)
    belock_t20_min = Column(Float, nullable=True)
    belock_tr20 = Column(Float, nullable=True)
    belock_t30_min = Column(Float, nullable=True)
    belock_tr30 = Column(Float, nullable=True)

    # ⏱ Sep-24 FADE LATE-ARM (DECISION_LOG 111). fade_late_armed_at = when a SPIKE_FADE still unarmed X min after
    # entry armed on its post-X peak; fade_late_arm_peak = the RUNNING post-X peak (persisted in +0.01 steps once
    # armed, final value at close) — a restart resumes the same floor. fade_late_base_* = the BASE-STACK SHADOW of every
    # RUNNER_TRAIL_LATE exit: what today's fade stack (stop, 0.40 arm, trail, HARD_TP ladder) would have done —
    # STOP/TRAIL/LADDER/TIMEOUT (+_RESUMED after a restart), its P&L% and minutes after the late exit. The revert
    # gate reads rescued (base < late) vs cut (base > late) straight from these columns. Ride the CSV free.
    fade_late_armed_at = Column(DateTime, nullable=True)
    fade_late_arm_peak = Column(Float, nullable=True)
    fade_late_base_pnl = Column(Float, nullable=True)
    fade_late_base_reason = Column(String(24), nullable=True)
    fade_late_base_min = Column(Float, nullable=True)

    # 🔂 Nov-11 MOMENTUM LONG SECOND CHANCE (DECISION_LOG 532, services/ml_second_chance.py). On a MOMENTUM LONG with ADX falling at
    # entry, today's RUNNER_TRAIL / HARD_TP_LADDER close is replaced by phase 2 (floor L − 0.30 · fresh 1×ATR trail from the
    # post-trigger high · 180-min clock). sc_armed_at = when today's exit fired; sc_base_pnl = the net P&L % today's exit would have
    # booked there (L — the SHADOW of today's exit); sc_base_reason = which exit it was; sc_high_pct = the highest P&L % after the
    # trigger (persisted in +0.02 steps, final at close). Revert gate reads pnl_percentage vs sc_base_pnl. Ride the CSV free.
    sc_armed_at = Column(DateTime, nullable=True)
    sc_base_pnl = Column(Float, nullable=True)
    sc_base_reason = Column(String(24), nullable=True)
    sc_high_pct = Column(Float, nullable=True)
    # 📈 Nov-11 ML RISK CAP (DECISION_LOG 533): Σ open momentum-long risk at entry (% of the account, each open trade at its CURRENT exit line)
    # — momentum longs only (NULL elsewhere by design); the cap's shrink / skip is judged on it + this trade's worst stop.
    entry_ml_risk_open_pct = Column(Float, nullable=True)
    entry_ml_risk_shrunk_from = Column(Float, nullable=True)   # the notional before the cap shrank it (NULL = not shrunk)

    # Liquidity-aware sizing observability (Jun 2, 2026 — see CLAUDE.md).
    # entry_desired_notional       = notional the order WOULD have opened at pre-cap (investment×leverage).
    # entry_liquidity_cap_notional = the ① per-pair liquidity cap value (_liq_cap); NULL if ① not configured.
    # liquidity_capped             = True when ①/② throttled this order's notional below desired.
    # Final notional is the existing notional_value column; throttle% = 1 − notional_value/entry_desired_notional.
    entry_desired_notional = Column(Float, nullable=True)
    entry_liquidity_cap_notional = Column(Float, nullable=True)
    liquidity_capped = Column(Boolean, default=False)
    # 🪜 Oct-1 exchange leverage brackets (DECISION_LOG 170): the pair's maximum leverage, the largest position the exchange
    # allows at the leverage the bot asked for (0 = that leverage is above the pair's maximum), and whether the bracket resized
    # the order (lower leverage and / or smaller position). NULL = no bracket table at the time (no cap applied).
    entry_bracket_max_leverage = Column(Float, nullable=True)
    entry_bracket_cap_notional = Column(Float, nullable=True)
    bracket_capped = Column(Boolean, default=False)
    # 🪜📈 (DECISION_LOG 535) keep the planned position on a capped coin: the margin / position the plain bracket resize would have opened
    # (NULL = the rule did not act — not capped, not a listed sleeve, switched off, or no room). The booked row carries the kept position.
    bracket_keep_margin_from = Column(Float, nullable=True)
    bracket_keep_notional_from = Column(Float, nullable=True)
    # 🩹 Oct-2 RECOVERY HOLD (DECISION_LOG 172): BTC RSI(14) on CLOSED 5m bars at entry (the hold's ruler — entry_btc_rsi is the
    # live in-progress RSI(12)), and the flag record: when the stop was converted into a hold, the P&L % and closed-bar RSI at
    # that moment, the stop level that was hit and the hard stop the hold runs to. rh_triggered_at is never cleared (a released
    # trade stays marked; its close reason is RH_-prefixed).
    entry_btc_rsi_closed = Column(Float, nullable=True)
    rh_triggered_at = Column(DateTime, nullable=True)
    rh_trigger_pnl = Column(Float, nullable=True)
    rh_btc_rsi = Column(Float, nullable=True)
    rh_stop_level_pct = Column(Float, nullable=True)
    rh_hard_stop_pct = Column(Float, nullable=True)

    # Pair / BTC EMA20 vs EMA50 gap at EXIT (May 6). Captures multi-hour trend context
    # at close time — diagnostic for REGIME_CHANGE / FL_REGIME_CHANGE: did BTC's actual
    # 4h trend flip, or just the 5m regime classifier? Historical trades have NULL.
    exit_pair_ema20_ema50_gap_pct = Column(Float, nullable=True)
    exit_btc_trend_gap_pct = Column(Float, nullable=True)

    # Phase 1 shadow tracking (May 6) — counterfactual exit at first price-vs-EMA cross
    # against trade direction. Observation-only: captures the moment + counterfactual
    # close P&L if we had exited at that point. Two confirmation modes per EMA:
    #   Naive: first tick where price > EMA13 (SHORT) or price < EMA13 (LONG)
    #   Confirmed: first such cross where the FOLLOWING candle's CLOSE also stays
    #              on the wrong side (filters single-candle wicks)
    # Counterfactual P&L is computed at the moment of cross using current price
    # and accounts for fees (taker exit). Once recorded, never overwritten.
    first_cross_ema13_at = Column(DateTime, nullable=True)
    first_cross_ema13_pnl_pct = Column(Float, nullable=True)
    confirmed_cross_ema13_at = Column(DateTime, nullable=True)
    confirmed_cross_ema13_pnl_pct = Column(Float, nullable=True)
    first_cross_ema20_at = Column(DateTime, nullable=True)
    first_cross_ema20_pnl_pct = Column(Float, nullable=True)
    confirmed_cross_ema20_at = Column(DateTime, nullable=True)
    confirmed_cross_ema20_pnl_pct = Column(Float, nullable=True)

    # Fees
    entry_fee = Column(Float, nullable=False, default=0.0)
    exit_fee = Column(Float, nullable=True, default=0.0)
    total_fee = Column(Float, nullable=True, default=0.0)
    
    # P&L tracking
    pnl = Column(Float, nullable=True, default=0.0)  # Realized P&L
    pnl_percentage = Column(Float, nullable=True, default=0.0)
    peak_pnl = Column(Float, nullable=False, default=0.0)  # For trailing stop
    trough_pnl = Column(Float, nullable=False, default=0.0)  # Lowest P&L reached during trade
    high_price_since_entry = Column(Float, nullable=True)  # For LONG
    # ⚠ high_ = the LONG's FAVOURABLE extreme, low_ = the SHORT's. NEITHER is an adverse extreme.
    # A LONG opens with low_ = None and the realtime loop only updates low_ in its SHORT branch —
    # but the CSV shows ENTRY PRICE, not NULL, because the order cache seeds `low_price` to the
    # fill price for BOTH directions and the close-time cache→DB sync copies it in via its
    # `is None` arm. So a LONG's low_ is a SEED, never a measurement. That is BY DESIGN, not
    # corruption — a 2026-09-21 note claiming otherwise was retracted the same day (DECISION_LOG
    # 105), and the retraction's FIRST mechanism was wrong too (it explained NULL, not entry).
    # Every COMPUTED read is direction-guarded; two raw pass-throughs are not, and are harmless
    # because only the SHORT branch consumes them. Adverse excursion in P&L terms is `trough_pnl`,
    # which IS tracked live (~1Hz) and is the field analysis must use.
    low_price_since_entry = Column(Float, nullable=True)  # For SHORT
    peak_ema5_gap = Column(Float, nullable=True, default=0.0)  # Peak price-to-EMA5 distance for momentum exit
    peak_ema5_dist_pct = Column(Float, nullable=True)  # Price-to-EMA5 distance at moment of peak P&L
    peak_ema5_slope_pct = Column(Float, nullable=True)  # EMA5 slope at moment of peak P&L
    peak_reached_at = Column(DateTime, nullable=True)
    trough_reached_at = Column(DateTime, nullable=True)
    trough_ema5_dist_pct = Column(Float, nullable=True)
    ema5_went_negative = Column(String(20), nullable=True)  # NEVER, RECOVERED, ENDED_NEG
    
    # Dynamic TP tracking
    current_tp_level = Column(Integer, nullable=False, default=1)  # Which TP level (1, 2, 3, ...)
    dynamic_tp_target = Column(Float, nullable=True)  # Current TP target (% of notional)
    
    # NO_EXPANSION timer reset: last time signal was re-verified (None = use opened_at)
    no_expansion_last_check = Column(DateTime, nullable=True)

    # Whether the entry signal was still active when the order was closed
    signal_active_at_close = Column(Boolean, nullable=True)

    # Slippage tracking: difference between decision price (WebSocket) and actual Binance fill
    exit_slippage_pct = Column(Float, nullable=True)  # positive = filled worse than expected
    # Entry-fill slippage (Jun 2): signed % the entry filled WORSE than the decision price.
    # positive = paid more (LONG) / sold cheaper (SHORT). ~0 in paper (sim fills at signal price);
    # only meaningful live. Used to give ① the per-pair liquidity cap a real slippage verdict
    # (slice by liquidity_capped: do capped fills come in tighter?).
    entry_slippage_pct = Column(Float, nullable=True)

    # Reconciler race guard (Apr 16 — SUIUSDT incident).
    # The bot sets closing_in_progress=True and close_initiated_at=NOW() BEFORE
    # sending the close order to Binance. The monitor reconciler
    # (main._reconcile_open_orders) must skip rows with a fresh flag so it can
    # tell a bot-initiated close in flight apart from a truly external close.
    # A stale flag (older than CLOSE_INTENT_STALE_SECONDS in main.py) is ignored
    # so crashed close paths can still be reconciled.
    closing_in_progress = Column(Boolean, nullable=False, default=False)
    close_initiated_at = Column(DateTime, nullable=True)

    # Broker-side protective stops feature REMOVED Apr 17 after 4 failed
    # hotfix attempts (Binance -4120 / -2015 errors on this account).  These
    # two columns are kept (not dropped) because removing columns requires a
    # schema migration; leaving them NULL is harmless.  All existing rows
    # have NULL values for these since no protective stop order ever placed
    # successfully.  If the feature is ever re-attempted, these columns can
    # be reused without schema change.  See CLAUDE.md "Broker-side Protective
    # Stops removal" for the forensic trail.
    protective_sl_order_id = Column(String(50), nullable=True)
    protective_tp_order_id = Column(String(50), nullable=True)
    # 🎯 (DECISION_LOG 296) RESTING TAKE-PROFIT — protective_tp_order_id (above, reused) = the live resting reduce-only post-only LIMIT's
    # orderId while it rests (cleared once it is cancelled / settled). resting_tp_price = its limit (live: what Binance holds; paper: what live
    # would hold). resting_tp_filled_qty = the quantity it filled (0 at placement; = quantity when the whole TP booked at the limit; a value
    # in between = a partial fill booked BLENDED with the market remainder). Ride the orders CSV as model columns.
    resting_tp_price = Column(Float, nullable=True)
    resting_tp_filled_qty = Column(Float, nullable=True)
    # ⚖️ (DECISION_LOG 298) a momentum LONG opened with momentum_long_invest_mult < 1: the PAIRED leverage at the full margin (its notional =
    # margin × leverage = full margin × this). NULL on every other fill and before 298. The master / screen size rule reads it as traded leverage.
    momentum_long_ref_leverage = Column(Float, nullable=True)
    # 🎯 (DECISION_LOG 301) LITE C — FRENZY_LITE fills only, decided ONCE at entry from the stamped entry_frenzy_vol_mult / entry_btc_1h_slope:
    # frenzy_lite_tp_used = the take profit this order runs (+3 in the zone vol ≥ 20× ∧ BTC 1h slope > 0, else +2); NULL = LITE C off at entry
    # or a pre-301 order → the config frenzy_lite_tp_pct (a live position is never re-decided). lite_c_zone = in the zone (True) / outside
    # (False, missing stamps included); NULL on every non-LITE fill and before 301. Ride the orders CSV as model columns.
    frenzy_lite_tp_used = Column(Float, nullable=True)
    lite_c_zone = Column(Boolean, nullable=True)
    # 🎲² (DECISION_LOG 356) WILLY EXIT V2 — FRENZY_WILLY / FRENZY_WILLY_HT fills only, decided ONCE at entry (restart-proof; NULL = a pre-V2
    # row → the config exit, exactly as before): entry_frenzy_willy_spike_high = H, the episode's highest 5m high from the spike bar through the red
    # signal bar · frenzy_willy_tp_target_pct = T_used, the NET take profit this order runs (max(WILLY TP, min(cap, net at H × (1 − k %)))) ·
    # willy_floor_armed_at = HISTORICAL ONLY: the first time the V2 profit floor armed (DL 356). The floor was REMOVED by DECISION_LOG 358 —
    # the engine no longer writes or reads it (kept in the schema, no drops; set only on V2-era rows, 2026-10-23). The stop stays entry_frenzy_stop_pct.
    entry_frenzy_willy_spike_high = Column(Float, nullable=True)
    # 🧱 (DECISION_LOG 594) WILLY / WILLY_HT fills: (H − the DECISION price) ÷ H × 100 — the dip below the spike high the WILLY_HT_NEAR_HIGH
    # filter judged (blocks HT when < frenzy_willy_ht_min_dip_pct). The fill-price dip = (H − entry_price) ÷ H × 100 (the scout's measure).
    entry_frenzy_pre_vol15_vs60 = Column(Float, nullable=True)     # 📊 (DECISION_LOG 596, observe) mean 1m base volume of the 15 bars before the fill minute ÷ the 60 before those (post-fill backfill, FRENZY_*)
    entry_frenzy_willy_dip_pct = Column(Float, nullable=True)
    # 💥 (DECISION_LOG 619) FRENZY_WILLY_HT fills: the WILLY_HT_BURST_REJECTION inputs judged AT THE DECISION (1m bars closed before the decision
    # minute) — pre_vol15_vs60 (the post-fill entry_frenzy_pre_vol15_vs60 is the same measure on the fill minute) · cloc15 · the read's latency (ms;
    # ≈ 0 = from the rolling buffer). NULL = the switch off / not HT / unreadable (fail-open).
    entry_frenzy_pre_vol15_dec = Column(Float, nullable=True)
    entry_frenzy_cloc15 = Column(Float, nullable=True)
    entry_frenzy_burst_read_ms = Column(Integer, nullable=True)
    # 🫧 (DECISION_LOG 804) FRENZY_WILLY_HT fills / refusals: the WILLY_HT_PREMIUM_GAP read judged AT THE DECISION — the futures premium index (%,
    # premiumIndexKlines close × 100, 4 dp) of the last 5m bar CLOSED before the decision minute · the read's latency (ms). NULL = the switch off /
    # not HT / not reached (already refused) / unreadable (fail-open).
    entry_ht_premium_pct = Column(Float, nullable=True)
    entry_ht_premium_read_ms = Column(Integer, nullable=True)
    # 🌫 (DECISION_LOG 850) FRENZY_WILLY_HT fills / refusals: the WILLY_HT_FLAT_QUIET inputs judged AT THE DECISION — BTC's 1h ADX(14) and the coin's
    # range over its last 24 closed 1h candles (%), last closed hour. NULL = the switch off / not HT / not reached / unreadable (fail-open).
    entry_ht_btc_adx1h = Column(Float, nullable=True)
    entry_ht_rng24h_pct = Column(Float, nullable=True)
    frenzy_willy_tp_target_pct = Column(Float, nullable=True)
    willy_floor_armed_at = Column(DateTime, nullable=True)
    # 🏃 (DECISION_LOG 541) WILLY RUNNER: k (× entry_atr_pct below the peak) when this FRENZY_WILLY fill runs the trailing runner after its target
    # (coin 1h EMA20 < EMA200 at the fill, switch on) — decided ONCE at the open; NULL = today's exit (and a resting TP as before).
    frenzy_willy_runner_k = Column(Float, nullable=True)
    # 🪢 (DECISION_LOG 792) DIST TRAIL: k (× entry_atr_pct below the best) when this DISTRIBUTION_SHORT fill runs the trail instead of Exit B's TP —
    # decided ONCE at the open (switch on, ATR readable); NULL = Exit B (and its resting TP) as before.
    distribution_trail_k = Column(Float, nullable=True)
    # 🎯 (DECISION_LOG 563) FAN flip (FLIP:FAN_RATIO_GATE SHORT) only: the NET fixed take profit this order runs (flip_fan_fixed_tp_pct at the open,
    # resting maker limit when resting_tp_flip_fan_enabled) — the strpk runner trail + short HARD_TP ladder are off for the row. NULL = the trail (a pre-563 row / switch 0).
    flip_fan_tp_pct = Column(Float, nullable=True)
    # 📐 (DECISION_LOG 572) a size change made in the Binance app on this TRACKED position, adopted by the reconciler: when (UTC), the row's
    # quantity before, and the resting-TP limit price kept for the new size (NULL = the TP follows its own target rule)
    size_adopted_at = Column(DateTime, nullable=True)
    size_adopted_from_qty = Column(Float, nullable=True)
    resting_tp_pinned_price = Column(Float, nullable=True)
    # 💥 (DECISION_LOG 574) the realised part of size REDUCTIONS made outside the bot (Binance liquidation / ADL, or the operator's partial close
    # in the app), priced from Binance's own fills (userTrades realizedPnl − commission) and classified via forceOrders. Accumulated while OPEN;
    # the FINAL close folds partial_realized_pnl_usd − partial_fee_usd into pnl and computes pnl_percentage on the ORIGINAL notional
    # (entry × (quantity + partial_closed_qty)). partial_unpriced_qty = reduced quantity not priced yet (fills unreadable → retried);
    # partial_priced_until_ms = the newest fill time already priced (the next pricing reads strictly after it).
    partial_realized_pnl_usd = Column(Float, nullable=True)
    partial_fee_usd = Column(Float, nullable=True)
    partial_closed_qty = Column(Float, nullable=True)
    liquidated_qty = Column(Float, nullable=True)
    partial_unpriced_qty = Column(Float, nullable=True)
    partial_priced_until_ms = Column(BigInteger, nullable=True)
    partial_close_note = Column(String(200), nullable=True)
    # 📈 (DECISION_LOG 365) FRENZY_WILLY_HT only: the size fraction of WILLY's margin this HT order opened at (frenzy_willy_ht_frac at entry) —
    # the HT re-size ladder counts each rung on the fills actually opened at it. NULL on every other fill and on HT fills before 365 (all 0.25).
    entry_willy_ht_size_frac = Column(Float, nullable=True)
    # 📈 (DECISION_LOG 383) ALT-CORRELATION REGIME STAMP — OBSERVE-ONLY, every fill (all sleeves + MANUAL), paper = live (services/alt_corr.py):
    # entry_alt_corr24 = OBS-R1, the mean pairwise Pearson correlation of 5m log returns over the trailing 288 CLOSED bars among the top-20 of the
    # previous UTC day's top-50 quote-volume list (ex BTC / stables; frozen line > 0.3164, ML_REGIME_WL_2026-10-26 §8) · entry_alt_beta24 = R1b,
    # the median alt beta to BTC over the same bars (> 1.372). Computed once per 5m close; NULL on any error / missing data / a value > 2 bars old.
    entry_alt_corr24 = Column(Float, nullable=True)
    entry_alt_beta24 = Column(Float, nullable=True)
    # 🌡 (DECISION_LOG 489) MARKET-HOT, % of the ROLLING top-100 up over 4 h (V2) — OBSERVE-ONLY, every fill (all sleeves + MANUAL), paper = live
    # (services/mkt_up4h.py): entry_mkt_up4h_pct = the share of the day's top-100 USDT perpetuals (previous UTC day's quote volume; BTC /
    # ETH / stables out) whose last CLOSED 1h close is above the close 4 h earlier (ML_MKT_HOT: hot = > 0.50) · entry_mkt_up4h_n = members
    # with both closes (NULL share with an n = < 30 members). Replaced the frozen 108-coin list 2026-11-06. NULL on fills before the deploy.
    entry_mkt_up4h_pct = Column(Float, nullable=True)
    entry_mkt_up4h_n = Column(Integer, nullable=True)

    # Premium Multiplier (May 4, 2026 — Phase 3 Position Multiplier per CLAUDE.md May 3 design).
    # cell_multiplier = the INVESTMENT multiplier ACTUALLY applied to this trade after hard-cap clamping.
    # cell_lev_multiplier = the LEVERAGE multiplier ACTUALLY applied (May 21 — added when "both" mode shipped).
    #   In "investment" mode: only cell_multiplier affects sizing (cell_lev_multiplier stored as 1.0).
    #   In "leverage" mode:   only cell_lev_multiplier affects sizing (cell_multiplier stored as 1.0).
    #   In "both" mode:       BOTH apply; effective notional = investment × cell_multiplier × leverage × cell_lev_multiplier.
    # cell_multiplier_source = which rule fired, format "PAIR_<RSI>_<ADX>" or "BTC_<RSI>_<ADX>",
    #   or NULL if no rule matched (default 1.0×).  When both pair- and BTC-level rules match,
    #   the HIGHER multiplier wins (per design); source identifies which rule was the winner.
    # cell_multiplier_capped = True if available balance forced sub-target investment
    #   (multiplier wanted X but only Y available; trade still proceeds at Y).
    cell_multiplier = Column(Float, nullable=False, default=1.0)
    cell_lev_multiplier = Column(Float, nullable=False, default=1.0)
    cell_multiplier_source = Column(String(40), nullable=True)
    cell_demux_reason = Column(String(32), nullable=True)   # 🏷 Oct-6 (DECISION_LOG 224): C1_DEMUX_BREADTH / UNMATCHED_SPRINT_DEMUX / UNMATCHED_DEMUX_PVR when a de-mux sized the pattern cell down (the source tag alone hides it)
    cell_multiplier_capped = Column(Boolean, nullable=False, default=False)

    # May 8: tracks EMA13 cross strict-mode (ema13_cross_requires_stack_flip).
    # Captures pnl_pct at the FIRST moment strict mode held an EMA13 cross
    # exit (price wick filtered because EMA5/EMA8 stack hadn't flipped).
    # NULL = strict mode never held this trade. Used by EMA13 Strict-Mode
    # Performance report to compute counterfactual delta vs final close.
    ema13_strict_held_pnl_pct = Column(Float, nullable=True)

    # May 9: Trailing pullback confirmation tracking. Captures the
    # would-have-fired-immediately P&L at the first moment the trailing
    # threshold was crossed. After confirmation period elapses, exit fires
    # and we can compare actual close vs counterfactual to see if the
    # confirmation timer helped (positive Δ = save) or hurt (negative Δ).
    trailing_first_pullback_pnl_pct = Column(Float, nullable=True)
    trailing_pullback_resets = Column(Integer, nullable=True, default=0)
    trailing_confirmed_at = Column(DateTime, nullable=True)

    # Exit quality: Price vs EMA5 at exit
    exit_price_vs_ema5_pct = Column(Float, nullable=True)
    exit_ema5_slope_pct = Column(Float, nullable=True)
    exit_ema5_crossed = Column(Boolean, nullable=True)

    # Post-exit regret tracking: hypothetical P&L if the trade had stayed open for N minutes after close
    # May 8: running state persisted continuously during tracking so a bot restart
    # mid-window doesn't reset the peak/trough captured so far. Recovery reads
    # these and resumes tracking from saved state instead of starting from current
    # price + now timestamps.
    # Jul 22: HARD_TP mechanism shadow (observation-only) — tick-honest CF for the
    # operator-proposed BE-ladder alternative, tracked on the post-exit stream of
    # HARD_TP-closed trades (the cap closes the trade, so continuation IS the
    # counterfactual in-trade path). A = single leash (arm 1.0, PB 0.25, floor 0.75);
    # B = proportional ladder (1.0/0.25 · 1.5/0.30 · 2.0/0.40 · 3.0/0.60 · 4.0/0.80,
    # monotone floors). *_fired=False means the leash never triggered inside the
    # tracking horizon and the value is the final observed pnl (censored — read as
    # a LOWER bound on the variant's exit).
    hard_tp_shadow_leash_pnl = Column(Float, nullable=True)
    hard_tp_shadow_leash_fired = Column(Boolean, nullable=True)
    hard_tp_shadow_ladder_pnl = Column(Float, nullable=True)
    hard_tp_shadow_ladder_fired = Column(Boolean, nullable=True)
    post_exit_running_high = Column(Float, nullable=True)
    post_exit_running_low = Column(Float, nullable=True)
    post_exit_running_peak_at = Column(DateTime, nullable=True)
    post_exit_running_trough_at = Column(DateTime, nullable=True)
    post_exit_peak_pnl = Column(Float, nullable=True)
    post_exit_trough_pnl = Column(Float, nullable=True)
    post_exit_peak_minutes = Column(Float, nullable=True)
    post_exit_trough_minutes = Column(Float, nullable=True)
    post_exit_signal_lost_minutes = Column(Float, nullable=True)
    post_exit_pnl_at_signal_lost = Column(Float, nullable=True)
    post_exit_final_pnl = Column(Float, nullable=True)
    post_exit_peak_before_signal_lost = Column(Float, nullable=True)
    post_exit_rsi_exit_minutes = Column(Float, nullable=True)
    post_exit_rsi_exit_pnl = Column(Float, nullable=True)
    post_exit_rsi3_exit_minutes = Column(Float, nullable=True)
    post_exit_rsi3_exit_pnl = Column(Float, nullable=True)
    # May 17: post-arm minimum P&L tracking for BE-floor counterfactual analysis.
    # Tracks the minimum P&L observed from the moment peak_pnl first crosses the
    # BE trigger (be_level1_trigger, typically 0.20%) onward, through trade close.
    # Captures BOTH pre-global-peak dips (after BE armed) AND post-peak retraces —
    # which is the right window for "would BE at floor X have fired" analysis.
    # NULL if peak never reached BE trigger (trade never armed BE).
    post_arm_min_pnl_pct = Column(Float, nullable=True)
    post_arm_min_pnl_at = Column(DateTime, nullable=True)
    # May 16: EMA13 cross counterfactual during post-exit window.
    # Records the first moment EMA13 cross-against-direction condition would
    # have fired (strict-mode: requires EMA5/EMA8 stack flip too) after we exited.
    # Used to validate "extended hold" exit experiments (tp_min raise, wider
    # pullback) — answers "would EMA13 cross have caught this before our
    # hypothetical new exit fired?"
    post_exit_ema13_cross_minutes = Column(Float, nullable=True)
    post_exit_ema13_cross_pnl = Column(Float, nullable=True)
    # Jun 7: phantom EMA13 cross — when EMA13 cross exit is DISABLED for this
    # direction, record the pnl% at the FIRST would-have-fired cross (without
    # closing). CF: phantom (would-have-exited) vs actual (held to real exit).
    phantom_ema13_cross_pnl = Column(Float, nullable=True)
    phantom_ema13_cross_at = Column(DateTime, nullable=True)
    # Jun 8: trailing min-profit gate — when the gate suppresses a trailing fire,
    # record the would-have-cut pnl% (CF: this vs the actual exit the trade rode to).
    phantom_trail_suppress_pnl = Column(Float, nullable=True)
    phantom_trail_suppress_at = Column(DateTime, nullable=True)
    # Jun 8: gap-expanding relaxation A/B. True = this entry was admitted by
    # ema_gap_expanding_mode='prev2_only' but would have failed the strict prev1 check
    # (the MARGINAL cohort). False = clean expander. NULL = pre-feature / undefined.
    entry_gap_expand_marginal = Column(Boolean, nullable=True)
    # Jun 14: Flip Entry sleeve. Which entry strategy opened this position:
    # NULL/"MOMENTUM" = the normal momentum bot; "FLIP:<SOURCE>" = a fade-the-block
    # mean-reversion entry (e.g. "FLIP:FAN_RATIO_GATE" — opened OPPOSITE a blocked
    # entry, with its own SL/arm/trail exit emitting FLIP_SL/TRAIL/HORIZON). Used to
    # segregate flip P&L from core momentum stats everywhere in the reports.
    entry_strategy = Column(String(40), nullable=True)
    # May 23: post-exit regime-flip tracker. After trade closes, post-exit
    # watcher continues to read live BTC regime classification each tick.
    # When BTC regime first transitions to OPPOSITE-of-trade-direction
    # (or to NEUTRAL — counts as "no longer supporting our direction"),
    # capture the timestamp and current post-exit running P&L. Answers:
    # "if we had held past the actual exit until regime flipped, what
    # would the P&L have been?" Compare to actual close to decide
    # whether EMA13 cross / SL exit fired too early vs the regime signal.
    # NULL = regime never flipped in the post-exit tracking window
    # (= EMA13 cross / SL was the structural exit; regime would have
    # held into deeper drawdown).
    post_exit_regime_flip_at = Column(DateTime, nullable=True)
    post_exit_regime_flip_pnl_pct = Column(Float, nullable=True)
    post_exit_signal_regained_minutes = Column(Float, nullable=True)
    post_exit_pnl_at_signal_regained = Column(Float, nullable=True)
    post_exit_floor_before_signal_regain = Column(Float, nullable=True)
    # May 12 (LATE PM): Direct time-bucketed P&L snapshots after exit.
    # Answers "what would close % be if we held N min more?" Captured by
    # post-exit monitor when (now - closed_at) first crosses each threshold.
    # NULL = signal/tracking ended before the snapshot threshold was reached
    # (interpret as "this counterfactual is invalid — trade was no longer holdable").
    post_exit_pnl_at_1min = Column(Float, nullable=True)
    post_exit_pnl_at_2min = Column(Float, nullable=True)
    post_exit_pnl_at_5min = Column(Float, nullable=True)
    post_exit_pnl_at_15min = Column(Float, nullable=True)
    post_exit_pnl_at_30min = Column(Float, nullable=True)

    # Phantom BE shadow tracking: what would have happened if BE L1/L2 were active
    phantom_be_l1_triggered_at = Column(DateTime, nullable=True)
    phantom_be_l1_would_exit_pnl = Column(Float, nullable=True)
    phantom_be_l2_triggered_at = Column(DateTime, nullable=True)
    phantom_be_l2_would_exit_pnl = Column(Float, nullable=True)

    # Phantom Regime Change Exit shadow tracking (added May 11 UTC-3):
    # Locked at the FIRST monitor cycle where BTC regime flipped to opposite of trade direction
    # during the hold. NULL = regime never flipped (SAME_REGIME trade).
    # Allows counterfactual evaluation of regime_change_exit_enabled before flipping it on.
    phantom_regime_change_exit_triggered_at = Column(DateTime, nullable=True)
    phantom_regime_change_exit_pnl = Column(Float, nullable=True)

    # Phantom Tick Momentum shadow tracking: alternative exit configs
    # A = same windows (15,30,45), higher delta (0.15%)
    # B = wider windows (30,45,60), same delta (0.12%)
    # C = wider windows (30,45,60), higher delta (0.15%)
    # D = wide windows (30,60,90), same delta (0.12%)
    # E = wide windows (30,60,90), higher delta (0.15%)
    # F = wide windows (30,60,90), variable delta (0.08%,0.12%,0.18%)
    phantom_tick_a_triggered_at = Column(DateTime, nullable=True)
    phantom_tick_a_pnl = Column(Float, nullable=True)
    phantom_tick_b_triggered_at = Column(DateTime, nullable=True)
    phantom_tick_b_pnl = Column(Float, nullable=True)
    phantom_tick_c_triggered_at = Column(DateTime, nullable=True)
    phantom_tick_c_pnl = Column(Float, nullable=True)
    phantom_tick_d_triggered_at = Column(DateTime, nullable=True)
    phantom_tick_d_pnl = Column(Float, nullable=True)
    phantom_tick_e_triggered_at = Column(DateTime, nullable=True)
    phantom_tick_e_pnl = Column(Float, nullable=True)
    phantom_tick_f_triggered_at = Column(DateTime, nullable=True)
    phantom_tick_f_pnl = Column(Float, nullable=True)
    phantom_tick_g_triggered_at = Column(DateTime, nullable=True)
    phantom_tick_g_pnl = Column(Float, nullable=True)

    # ===== LEASH SHADOW START (May 30) — remove this fenced block to delete the feature =====
    # Leash Shadow Tracker (May 30): observation-only virtual trailing leashes run
    # alongside the real exit to measure the true net of a runner-tuned exit on the
    # high-stretch LONG profile (separates XLM-clean-capture from NEAR-trap-mirage,
    # which the coarse post-exit snapshots cannot). Each virtual leash respects the
    # SAME live exits (hard SL, EMA13 cross, signal-lost) and only swaps the trailing
    # width. NULL = leash never armed (peak < activation). Reason: trailing/hard_sl/
    # ema13/signal_lost/window. See CLAUDE.md May 30 entry. NEVER affects live trading.
    #   tight = flat 0.25% pullback (SANITY — should land ~= actual close)
    #   wide  = flat 0.6% pullback whole trade
    #   tierA = tight 0.25 -> wide 0.8, switch @ running-peak >= 1.0%
    #   tierB = tight 0.30 -> wide 1.0, switch @ running-peak >= 1.0%
    # May 31: *_min = minutes from open to the leash fire (vs trade duration = pre/post-close).
    shadow_tight_pnl = Column(Float, nullable=True)
    shadow_tight_reason = Column(String(15), nullable=True)
    shadow_tight_min = Column(Float, nullable=True)
    shadow_wide_pnl = Column(Float, nullable=True)
    shadow_wide_reason = Column(String(15), nullable=True)
    shadow_wide_min = Column(Float, nullable=True)
    shadow_tierA_pnl = Column(Float, nullable=True)
    shadow_tierA_reason = Column(String(15), nullable=True)
    shadow_tierA_min = Column(Float, nullable=True)
    shadow_tierB_pnl = Column(Float, nullable=True)
    shadow_tierB_reason = Column(String(15), nullable=True)
    shadow_tierB_min = Column(Float, nullable=True)
    # Stretch-exit variants (May 30 ext): exit on extension-fade not price pullback.
    #   strpk = exit when live stretch <= 0.5x peak stretch · stren = exit when stretch <= entry stretch
    #   peak_stretch = max favorable %-distance from EMA5 during the trade (moment-evolution signal)
    shadow_strpk_pnl = Column(Float, nullable=True)
    shadow_strpk_reason = Column(String(15), nullable=True)
    shadow_strpk_min = Column(Float, nullable=True)
    # May 31: strpk K-bracket — 0.4 (strpk04) / 0.3 (strpk03) looser stretch-trail variants
    shadow_strpk04_pnl = Column(Float, nullable=True)
    shadow_strpk04_reason = Column(String(15), nullable=True)
    shadow_strpk04_min = Column(Float, nullable=True)
    shadow_strpk03_pnl = Column(Float, nullable=True)
    shadow_strpk03_reason = Column(String(15), nullable=True)
    shadow_strpk03_min = Column(Float, nullable=True)
    shadow_stren_pnl = Column(Float, nullable=True)
    shadow_stren_reason = Column(String(15), nullable=True)
    shadow_stren_min = Column(Float, nullable=True)
    shadow_strpk_signed_pnl = Column(Float, nullable=True)     # Jun 1: hold-until-EMA5-cross variant
    shadow_strpk_signed_reason = Column(String(15), nullable=True)
    shadow_strpk_signed_min = Column(Float, nullable=True)
    shadow_peak_stretch = Column(Float, nullable=True)
    # Jun 16 — sampling-vs-post-exit diagnostic: the shadow's peak stretch SNAPSHOTTED at the
    # instant the LIVE trade closed (vs shadow_peak_stretch which keeps growing post-exit).
    # Compare against runner_peak_stretch (live peak at exit): if ≈ equal, the live strpk was
    # NOT under-sampling (the whole shadow gap is post-exit continuation → Fix B, not Fix A).
    shadow_peak_stretch_at_close = Column(Float, nullable=True)
    # Jun 16 — ATR-floored give-back trail shadows (chandelier), N = 0.5/1.0/1.5 × entry_atr_pct.
    # Tunes the live runner_trail_short_atr_mult: compare these vs actual + post_exit_peak to pick N.
    shadow_atr05_pnl = Column(Float, nullable=True)
    shadow_atr05_min = Column(Float, nullable=True)
    shadow_atr10_pnl = Column(Float, nullable=True)
    shadow_atr10_min = Column(Float, nullable=True)
    shadow_atr15_pnl = Column(Float, nullable=True)
    shadow_atr15_min = Column(Float, nullable=True)
    # Jun 17 PM — give-back-cap shadows (ATR-floor at live N + lock, give-back capped at frac×peak).
    # frac 0.25/0.35/0.50 → tune runner_trail_short_giveback_frac from data (which captures most w/o noise-stop).
    shadow_cap025_pnl = Column(Float, nullable=True)
    shadow_cap025_min = Column(Float, nullable=True)
    shadow_cap035_pnl = Column(Float, nullable=True)
    shadow_cap035_min = Column(Float, nullable=True)
    shadow_cap050_pnl = Column(Float, nullable=True)
    shadow_cap050_min = Column(Float, nullable=True)
    # Jul 6 — ARM-LEVEL shadows: arm the 0.25-trail at peak≥0.35/0.40 instead of the live 0.45.
    # Tracked on EVERY trade from tick 1 (not just the armed cohort) so both sides of the
    # arm-lowering trade-off are measured: rescues on 0.35-0.45 peakers that died AND early-chop
    # on runners. Decision offline at N≥30 from the orders CSV. Unfired → actual close pnl.
    shadow_arm035_pnl = Column(Float, nullable=True)
    shadow_arm035_min = Column(Float, nullable=True)
    shadow_arm040_pnl = Column(Float, nullable=True)
    shadow_arm040_min = Column(Float, nullable=True)
    # ===== LEASH SHADOW END =====

    # Jun 1, 2026 — RUNNER STRETCH-TRAIL: live peak |price−EMA5| stretch since
    # entry, tracked in the monitor loop while the runner trail is armed. Used to
    # fire RUNNER_TRAIL when live stretch ≤ runner_trail_k × this. Persisted so it
    # survives bot restart (re-arms cleanly otherwise). See CLAUDE.md Jun 1.
    runner_peak_stretch = Column(Float, nullable=True)
    # Jun 17 — which mechanism bound the runner-trail exit: 'lock' (BE-ratchet), 'atr'
    # (ATR-floor give-back), or 'stretch' (K×peak-stretch fallback). Lets the report tell a
    # ratchet-save apart from a normal ATR exit (both close as FLIP_RUNNER_TRAIL).
    runner_trail_bound = Column(String(15), nullable=True)

    # Signal Lost Flag: trade was in signal-lost zone but kept open
    signal_lost_flagged = Column(Boolean, nullable=True, default=False)
    signal_lost_flag_pnl = Column(Float, nullable=True)
    signal_lost_flagged_at = Column(DateTime, nullable=True)
    # FL1 origin: "SIGNAL_LOST" (classic) or "WIDE_SL" (flagged from STOP_LOSS_WIDE instead of closing)
    fl1_origin = Column(String(20), nullable=True)
    # FL2 double-flag: promoted from FL1 security gap, monitored against fl2_recovery_target / fl2_deep_stop
    fl2_flagged = Column(Boolean, nullable=True, default=False)
    fl2_flagged_at = Column(DateTime, nullable=True)
    fl2_flag_pnl = Column(Float, nullable=True)  # P&L at moment FL2 was triggered

    # Regime Neutral tracking: what happened when BTC regime went NEUTRAL during trade
    regime_neutral_hit_at = Column(DateTime, nullable=True)
    regime_neutral_pnl = Column(Float, nullable=True)
    regime_comeback_at = Column(DateTime, nullable=True)
    regime_comeback_pnl = Column(Float, nullable=True)
    regime_opposite_at = Column(DateTime, nullable=True)
    regime_opposite_pnl = Column(Float, nullable=True)

    # In-trade RSI pattern tracking (first occurrence, no P&L threshold)
    first_rsi2_pnl = Column(Float, nullable=True)
    first_rsi2_minutes = Column(Float, nullable=True)
    first_rsi3_pnl = Column(Float, nullable=True)
    first_rsi3_minutes = Column(Float, nullable=True)
    
    # Timestamps
    opened_at = Column(DateTime, nullable=False, default=func.now())
    closed_at = Column(DateTime, nullable=True)
    
    # Close reason (FL_ prefix for signal-lost-flagged trades)
    close_reason = Column(String(40), nullable=True)
    
    # Entry order type: MAKER, TAKER, or TAKER_FALLBACK
    entry_order_type = Column(String(15), nullable=True, default="TAKER")
    # Exit order type: MAKER, TAKER, or TAKER_FALLBACK
    exit_order_type = Column(String(15), nullable=True, default="TAKER")
    
    # Paper trading flag
    is_paper = Column(Boolean, nullable=False, default=True)
    
    # Additional info
    notes = Column(Text, nullable=True)


# Canonical phantom source allowlist (Jul 5 — SINGLE SOURCE OF TRUTH). Both the engine's
# seeding keep-set (_PHANTOM_KEEP_SOURCES) and database.py's startup purge are generated
# from THIS tuple. History: the purge had its own hardcoded copy; adding PASS:/SPIKE_REV
# to the engine but not the purge caused every app restart to DELETE the new sources' rows
# (Jul-5 incident: 4 PASS phantoms purged by the spike-phantom deploy's restart).
PHANTOM_KEEP_SOURCES = (
    # Jul 16 — "LONG_UNMATCHED_ONLY" (the fade arm) REMOVED from collection (operator:
    # question answered). 66 phantoms · 55% · +0.054% avg, marginal for weeks; every
    # sub-cell whipsaw or below the flip carve-out gates (best H.BULL 34·59%·+0.155%).
    # "Fade blocked matched longs" = settled no-ship. Rows preserved; hidden via
    # PHANTOM_HIDDEN_SOURCES. The PASS side (re-enable hunt control arm) keeps seeding.
    "MOMENTUM_SHORT_W1_REGIME",
    # Jul 26 — "PASS:LONG_UNMATCHED_ONLY" REMOVED from collection (operator: stop the
    # machine, not the display). 280 phantoms · 45% · −0.020 — the Jun-9 block monitor
    # never wavered once; a monitor that can't move is a habit, not an instrument.
    # Verdict on record: block vindicated. Rows preserved (hidden via
    # PHANTOM_HIDDEN_SOURCES since Jul-14); re-arm = re-add this line (e.g. pre-live).
    # Jul 14 — "SPIKE_REV_BTC" REMOVED from collection (operator: hide solved phantoms).
    # 100% BTCUSDT (a no-trade pair) = verdict structurally unreachable. Rows preserved
    # (NOT in PHANTOM_RETIRED_SOURCES); hidden from display via PHANTOM_HIDDEN_SOURCES.
    # Jul 5 — same-direction PASS phantoms of the two decision-gated flip-SHORT blockers:
    # BTC1H_SLOPE feeds the Jul-3 gate's locked revert (≥60% WR on N≥10 blocked → gate off;
    # the gate shipped WITHOUT this surface — the revert could never trigger, bug fix).
    # REGIME (bear≥80, #1 flip blocker at 290) measures what the bear-era filter forfeits in a bull.
    # Jul 16 — "PASS:FLIP_SHORT_BTC1H_SLOPE" REMOVED from collection (operator: hide +
    # stop shadowing). 160 pooled phantoms over ~2.5 weeks: raw 52%·−0.026% (gate keeps
    # blocking no-edge trades); NET-ADMISSIBLE only 9/160 (68 die at FLIP_SHORT_QUALITY,
    # 41 at RSI_MIN) at 67%·+0.27% — every regime carve-out ❌ (best CHOP 3/10; ~month+
    # to resolve at this flow). Same closure state as PASS:FLIP_SHORT_REGIME (0/130).
    # SLOPEUP precedent: one revert already attempted (v8) and re-blocked (v11) <1 day.
    # Rows preserved; hidden via PHANTOM_HIDDEN_SOURCES. One-way door: pool stops growing.
    # Jul 14 — "PASS:FLIP_SHORT_REGIME" REMOVED from collection (operator: hide solved
    # phantoms). Question CLOSED Jul 14: pooled 130 phantoms · 54% WR · net-admissible
    # 0/130 — relaxation refuted; new phantoms only re-ask a settled question. Rows
    # preserved (NOT in PHANTOM_RETIRED_SOURCES) so the pooled-refutation evidence stays
    # reproducible; hidden from display via PHANTOM_HIDDEN_SOURCES. One-way door noted:
    # the REGIME pool stops growing, the CLOSED verdict is effectively permanent.
    # Jul 5 PM — revert surface of the LONG_BTC1H_DEADBAND ship (flat-1h DOA block,
    # N=9 discipline-override): re-open the band at >=60% WR on N>=10 blocked phantoms.
    "PASS:LONG_BTC1H_DEADBAND",
    # Jul 6 — revert surface of the MOMENTUM_SHORT_DEEPGAP ship (pair gap <= -1.0 block,
    # N=3 operator-directed): re-open at >=55% WR on N>=8 blocked phantoms.
    "PASS:MOMENTUM_SHORT_DEEPGAP",
    # Jul 8 — revert surface of the FLIP_SHORT_BTC_TRENDGAP ship (BTC EMA13-50 gap <= -0.22
    # depth block, N=16 operator-directed): re-open at net-admissible >=60% WR on N>=10.
    "PASS:FLIP_SHORT_BTC_TRENDGAP",
)

# Jul 5 (operator invariant: "phantoms are killed ONLY on reset, never on redeploy").
# The startup purge deletes ONLY the sources explicitly listed here (fail-SAFE: an
# unknown/new source always survives a deploy, even if someone forgets every registry).
# These are the pre-Jul-1 research sources whose rows were already purged once; the
# list exists only to keep legacy DBs clean. NEVER add a live source here.
# Jul 14 — RESOLVED sources hidden from the Phantom Flip Tracker table (UI + both text
# exports) but NEVER deleted: rows stay in phantom_flips and ride the full CSV export,
# so locked verdicts remain reproducible and future pooled re-analysis is possible.
# Distinct from PHANTOM_RETIRED_SOURCES (explicit DELETE list) — do not confuse them.
# PASS:LONG_UNMATCHED_ONLY seeding STOPPED Jul-26 (block monitor retired at 280·45%·−0.020;
# the fade-short watch it controlled for was itself closed Jul-16).
PHANTOM_HIDDEN_SOURCES = (
    "PASS:FLIP_SHORT_REGIME",       # CLOSED: pooled 130 · 54% · net-admissible 0/130
    "SPIKE_REV_BTC",                # 100% BTCUSDT (no-trade pair) — verdict unreachable
    "PASS:LONG_UNMATCHED_ONLY",     # stable ✗ whipsaws; still seeded as the fade's control arm
    "PASS:FLIP_SHORT_BTC1H_SLOPE",  # Jul 16 CLOSED: 160 pooled · net-adm 9/160 · no carve-out near gate
    "LONG_UNMATCHED_ONLY",          # Jul 16 CLOSED: fade marginal at N=66 · all sub-cells whipsaw/below gates
)

# Jul 26 — RESOLVED verdicts for sources still DISPLAYED in the Phantom Flip Tracker
# (operator: two of the three visible rows were closed questions shown as live). The
# verdict string replaces the computed one and the row renders dimmed; rides both text
# exports automatically (they print the verdict column). DEEPGAP stays live (13/15).
PHANTOM_RESOLVED_STATUS = {
    "PASS:LONG_BTC1H_DEADBAND": "✓ GRADUATED → DEADBAND/DBDOWN probes (gate fired Jul-20; N frozen)",
    "PASS:FLIP_SHORT_BTC_TRENDGAP": "✗ RESOLVED MOOT Jul-20 — Sole=0 (reopen only if Sole grows)",
}

PHANTOM_RETIRED_SOURCES = (
    "FAN_RATIO_GATE", "ATR_GAP_LONG", "PAIR_TREND_FILTER", "PAIR_ADX_MAX",
    "BTC_ADX_BLOCK_SHORT", "PAIR_RSI_ADX_CROSS", "BTC_RSI_ADX_CROSS", "PAIR_RSI_OB",
    "PASS:BTC_ADX_GATE_LOW", "PASS:BTC_RSI_ADX_CROSS", "PASS:FAN_RATIO_GATE",
)


class PhantomFlip(Base):
    """Phantom Flip Tracker (Jun 13, observation-only). When an entry is BLOCKED by
    fan-ratio / ATR×gap / pair-trend, a virtual OPPOSITE-direction ("fade") position
    is simulated on live websocket prices with a real entry/SL/trailing exit. Records
    realized P&L to answer: does the reversion the block implies actually pay, or just
    whipsaw? NEVER affects live trading. TO REMOVE: drop this model + the
    _PHANTOM_FLIP_STATE block in trading_engine.py + the perf block in main.py + UI."""
    __tablename__ = "phantom_flips"

    id = Column(Integer, primary_key=True, autoincrement=True)
    pair = Column(String(20), nullable=False)
    source_filter = Column(String(30), nullable=False)   # FAN_RATIO_GATE / ATR_GAP_LONG / PAIR_TREND_FILTER
    blocked_direction = Column(String(6), nullable=False)  # the signal that WAS blocked
    flip_direction = Column(String(6), nullable=False)     # the simulated opposite
    entry_price = Column(Float, nullable=False)
    pnl_pct = Column(Float, nullable=True)        # realized raw price-move % of the flip
    peak_pct = Column(Float, nullable=True)       # max favorable excursion
    trough_pct = Column(Float, nullable=True)     # max adverse excursion
    exit_reason = Column(String(16), nullable=True)  # sl / trail / horizon
    is_paper = Column(Boolean, default=True)
    entry_at = Column(DateTime, nullable=True)
    exit_at = Column(DateTime, nullable=True)
    # Jun 14: for LONG_UNMATCHED_ONLY (matched-long fade) only — which pattern family the
    # blocked long matched, so the fade can be sub-divided. "C+W" / "C" / "W" (None for
    # other sources, where C/W is not computed at the seed site). Forward-only.
    entry_cohort = Column(String(32), nullable=True)  # Jun 29: 8->32 — now holds joined pattern codes ("C6+W6"); SQLite ignores length, PG-safe
    # Jun 15: full entry-indicator capture (parity with the flip Order / normal trade) so the
    # phantom POOL is analyzable by RSI / ATR / fan-ratio / regime cross-batch. Forward-only
    # (existing rows stay NULL). Populated from _flip_entry_fields() at seed time.
    entry_gap = Column(Float, nullable=True)
    entry_rsi = Column(Float, nullable=True)
    entry_rsi_prev = Column(Float, nullable=True)
    entry_adx = Column(Float, nullable=True)
    entry_adx_prev = Column(Float, nullable=True)
    entry_adx_delta = Column(Float, nullable=True)
    entry_pos_di = Column(Float, nullable=True)
    entry_neg_di = Column(Float, nullable=True)
    entry_ema_gap_5_8 = Column(Float, nullable=True)
    entry_ema_gap_8_13 = Column(Float, nullable=True)
    entry_ema5_stretch = Column(Float, nullable=True)
    entry_price_vs_ema5_pct = Column(Float, nullable=True)
    entry_atr_pct = Column(Float, nullable=True)
    entry_pair_ema20_ema50_gap_pct = Column(Float, nullable=True)
    entry_dist_from_ema13_pct = Column(Float, nullable=True)
    entry_range_position = Column(Float, nullable=True)
    entry_btc_adx = Column(Float, nullable=True)
    entry_btc_rsi = Column(Float, nullable=True)
    entry_btc_ema20_slope = Column(Float, nullable=True)
    entry_btc_1h_slope = Column(Float, nullable=True)
    entry_btc_dist_from_ema13_pct = Column(Float, nullable=True)
    entry_btc_trend_gap_pct = Column(Float, nullable=True)  # Jul 8 — BTC EMA13-50 gap (flip depth gate surface); forward-only
    entry_macro_trend = Column(String(20), nullable=True)
    entry_btc_regime = Column(String(20), nullable=True)
    # Jun 15 (full parity round 2): pair slopes, market context, quality score.
    entry_ema20_slope = Column(Float, nullable=True)
    entry_ema50_slope = Column(Float, nullable=True)
    entry_global_volume_ratio = Column(Float, nullable=True)
    entry_pair_volume_ratio = Column(Float, nullable=True)
    entry_bull_pct = Column(Float, nullable=True)
    entry_bear_pct = Column(Float, nullable=True)
    entry_pair_volume_24h_usd = Column(Float, nullable=True)
    entry_pair_rank = Column(Integer, nullable=True)
    entry_quality_score = Column(Float, nullable=True)  # Float to match Order.entry_quality_score
    # Jun 15 (full parity round 3): BTC prev/higher-TF companions — the "vs prev candle /
    # vs 6-ago / 1h" values the "Performance by BTC ... Direction / Volatility / 1h RSI"
    # tables compare against. Without these on the Order, flips were invisible to those
    # tables; mirrored onto the phantom row too so the phantom analyses see the same slice.
    entry_btc_adx_prev = Column(Float, nullable=True)
    entry_btc_rsi_prev = Column(Float, nullable=True)
    entry_btc_rsi_prev6 = Column(Float, nullable=True)
    entry_btc_atr_pct = Column(Float, nullable=True)
    entry_btc_rsi_1h = Column(Float, nullable=True)
    entry_btc_rsi_1h_prev = Column(Float, nullable=True)


class Transaction(Base):
    """Transaction history log"""
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    order_id = Column(Integer, nullable=False)
    binance_order_id = Column(String(50), nullable=True)
    
    # Transaction details
    pair = Column(String(20), nullable=False)
    action = Column(String(20), nullable=False)  # OPEN_LONG, CLOSE_LONG, OPEN_SHORT, CLOSE_SHORT
    
    # Price and amount
    price = Column(Float, nullable=False)
    quantity = Column(Float, nullable=False)
    investment = Column(Float, nullable=False)
    leverage = Column(Float, nullable=False)
    notional_value = Column(Float, nullable=False)
    fee = Column(Float, nullable=False, default=0.0)
    
    # Order type: MAKER or TAKER
    order_type = Column(String(15), nullable=True, default="TAKER")
    
    # Timestamp
    timestamp = Column(DateTime, nullable=False, default=func.now())
    
    # Paper trading flag
    is_paper = Column(Boolean, nullable=False, default=True)


class BotState(Base):
    """Bot state tracking"""
    __tablename__ = "bot_state"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    
    # Status
    is_running = Column(Boolean, nullable=False, default=False)
    is_paper_mode = Column(Boolean, nullable=False, default=True)
    
    # Timer
    started_at = Column(DateTime, nullable=True)
    total_runtime_seconds = Column(Integer, nullable=False, default=0)
    last_pause_at = Column(DateTime, nullable=True)
    
    # Paper trading balance
    paper_balance = Column(Float, nullable=False, default=10000.0)

    # Paper BNB balance (USDT equivalent)
    paper_bnb_balance_usd = Column(Float, nullable=False, default=500.0)

    # Immutable starting capital baseline (set ONCE at cold start, never changed
    # by config edits). Used as the denominator for Return Multiple / Daily
    # Compound Return so the metric stays comparable across runs even if the
    # operator edits paper_balance or paper_bnb_initial_usd in config mid-run.
    # In paper mode: paper_balance + paper_bnb_initial_usd at first init.
    # See CLAUDE.md May 5 entry on Return Multiple bug fix.
    runtime_initial_total_usd = Column(Float, nullable=True)

    # 🏦 Oct-1 — the LIVE account's fixed starting balance (USDT + BNB at that moment) and when it was taken. Snapshotted ONCE
    # (first valid live balance read; back-derived to the first live order when live trades already exist), cleared only by a
    # LIVE full reset. The dashboard card's P&L = equity − this − net deposits since live_baseline_at, so funding, BNB
    # revaluation and fee drift land in P&L and the Initial Balance never moves. Paper never touches it.
    live_initial_total_usd = Column(Float, nullable=True)
    live_baseline_at = Column(DateTime, nullable=True)
    # 🏦 Oct-1 — deposits / withdrawals since the baseline, kept HERE: Binance only serves ~3 months of transfer history, so a
    # sum re-read from the exchange would silently lose an old deposit (it would reappear as profit). Settled transfers
    # (older than the settle lag) are added once and the cursor moves past them; only the newest rows are still read live.
    live_net_flows_usd = Column(Float, nullable=True)
    live_flows_cursor_ms = Column(Integer, nullable=True)

    # 💰 Sep-21 — capital ever issued as FOUNDING shares (NAV 1.0, dividing pre-existing money).
    # MONOTONIC: it only ever increases. The first implementation derived the remaining room from
    # SUM(Investor.total_deposited), which deleting an investor or editing their deposit total
    # silently reduced — reopening room against capital that had already LEFT the fund. Deep
    # review traced the exploit: 3 founders -> room $0; delete one (cash-out, equity leaves) ->
    # room $1,000 again -> a 4th founder mints 1,000 shares for ZERO cash, dropping NAV from
    # 1.1129 to 0.7420 and taking $371 from each remaining holder. A counter that never decreases
    # cannot be gamed by removing or editing rows.
    founding_allocated_usd = Column(Float, nullable=False, default=0.0, server_default="0")

    # 📈 (DECISION_LOG 337) NAV history "fund start" epoch — a DISPLAY boundary, never a delete. nav_snapshots survive resets and
    # investor deletions on purpose (Sep-7); the epoch only scopes what the NAV/share chart, the HWM and both text exports READ.
    # Set automatically when total shares go from > 0 to 0 (every share mutator runs through _investor_serialized), by the manual
    # "↺ Start new NAV history" button (POST /api/nav/epoch), and once at startup for a share-less fund that still shows old history.
    # Rule (nav_snapshot_in_epoch): a snapshot counts iff date > nav_epoch_start, or date == nav_epoch_start AND it was written at /
    # after nav_epoch_started_at (UTC naive) — so the epoch day's pre-epoch row never leaks in. NULL = no epoch (whole table).
    nav_epoch_start = Column(String(10), nullable=True)      # YYYY-MM-DD, UTC-3 calendar day (matches NavSnapshot.date)
    nav_epoch_started_at = Column(DateTime, nullable=True)   # exact moment (UTC naive, same clock as NavSnapshot.updated_at)
    # ⚪ (DECISION_LOG 813) NAV / share when this epoch began = its first snapshot (day rows are overwritten hourly, so it is kept here).
    # Read only by the Total Portfolio Value colour (white until the peak is 5 % above it). NULL = not recorded yet.
    nav_epoch_start_nav = Column(Float, nullable=True)

    # BTC regime tracking — persisted across restarts so regime age survives
    # downtime. Updated each scan cycle when BTC regime classification changes.
    # See CLAUDE.md May 5 entry on regime stability instrumentation.
    current_btc_regime = Column(String(20), nullable=True)
    btc_regime_started_at = Column(DateTime, nullable=True)

    # Filter block counters — persisted as JSON so the panel survives redeployments.
    # Format: '{"BTC_TREND_FILTER|SHORT": 12, "BTC_ADX_GATE|LONG": 3, ...}'
    # Restored into _filter_block_counts on initialize(); flushed by save_state().
    filter_block_counts_json = Column(Text, nullable=True)

    # Funnel v2 counters (Jul 14) — Sole/AllF/Episode dicts persisted as one JSON blob
    # so the honest-ranking columns share the same lifetime as the legacy Total columns
    # (they used to reset on every deploy, putting the two column groups on different
    # clocks). Format: '{"all": {"F|LONG": n}, "sole": {...}, "episode": {...}}'.
    # _filter_blocked_state (scan-transient edge detector) is intentionally NOT persisted.
    filter_funnel_v2_json = Column(Text, nullable=True)

    # ⏪ Oct-6 FRENZY catch-up: open ms of the last CLOSED 5m bar a completed FRENZY pass judged. Survives pauses and restarts, so the
    # next pass knows which bars nobody judged (a fresh ON bar inside that window is judged once, late — frenzy_catchup_max_bars).
    # NULL (cold start / fresh DB) = no catch-up ever on that first pass.
    frenzy_last_judged_bar_ms = Column(BigInteger, nullable=True)
    # ⏪ {pair: last bar THAT pair was judged on} for pairs a completed pass could NOT read (all retries failed) — their catch-up horizon
    frenzy_unjudged_json = Column(Text, nullable=True)

    # Last BNB scheduled-check timestamp — persisted across restarts so the
    # check interval is respected across redeployments. Without this, every
    # restart triggered a fresh check ~60s after startup, causing repeated
    # tiny rebalance swaps when the operator deployed multiple times in a
    # short window. See CLAUDE.md May 7 entry on BNB swap-on-deploy fix.
    last_bnb_check_at = Column(DateTime, nullable=True)

    # Binance IP ban expiry (epoch seconds) -- persisted so it survives restarts
    ban_until = Column(Float, nullable=True, default=0.0)

    # 🧾 (DECISION_LOG 329) Binance-app trade recorder: the end (ms) of the last COMPLETED pass (NULL = never ran → backfill from the first
    # live order) and its JSON state (per-UTC-day income sums for the reconcile check, ambiguous / deferred episodes, open-position partials).
    app_trades_cursor_ms = Column(BigInteger, nullable=True)
    app_trades_state_json = Column(Text, nullable=True)
    
    # Last updated
    updated_at = Column(DateTime, nullable=False, default=func.now(), onupdate=func.now())


class ConfigChangeLog(Base):
    """Log of configuration changes"""
    __tablename__ = "config_change_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    field = Column(String(100), nullable=False)
    old_value = Column(String(200), nullable=True)
    new_value = Column(String(200), nullable=True)
    changed_at = Column(DateTime, nullable=False, default=func.now())


class BnbSwapLog(Base):
    """Log of automatic USDT→BNB swaps for fee coverage"""
    __tablename__ = "bnb_swap_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=func.now())
    swap_type = Column(String(20), nullable=False)  # "scheduled" or "emergency"
    amount_usdt = Column(Float, nullable=False)
    bnb_price = Column(Float, nullable=False)
    amount_bnb = Column(Float, nullable=False)
    pre_bnb_usd = Column(Float, nullable=False)
    post_bnb_usd = Column(Float, nullable=False)
    pre_usdt = Column(Float, nullable=False)
    post_usdt = Column(Float, nullable=False)
    burn_rate = Column(Float, nullable=True)
    is_paper = Column(Boolean, nullable=False, default=True)


class PairData(Base):
    """Cached pair data with indicators"""
    __tablename__ = "pair_data"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    pair = Column(String(20), nullable=False, unique=True)
    
    # Price data
    price = Column(Float, nullable=False)
    volume_24h = Column(Float, nullable=False)
    avg_volume = Column(Float, nullable=True)
    
    # EMAs
    ema5 = Column(Float, nullable=True)
    ema5_prev3 = Column(Float, nullable=True)
    ema8 = Column(Float, nullable=True)
    ema13 = Column(Float, nullable=True)
    ema20 = Column(Float, nullable=True)
    ema20_prev3 = Column(Float, nullable=True)
    ema50 = Column(Float, nullable=True)  # May 7: persisted for exit_pair_ema20_ema50_gap_pct capture in _get_exit_trend_gaps
    
    # Indicators
    rsi = Column(Float, nullable=True)
    rsi_prev1 = Column(Float, nullable=True)
    rsi_prev2 = Column(Float, nullable=True)
    adx = Column(Float, nullable=True)
    atr_pct = Column(Float, nullable=True)   # ⚡ Sep-30: 5m ATR(14) % on CLOSED bars (Wilder) — exactly what the SURGE ATR floor judges
    
    # Signal
    signal = Column(String(10), nullable=True)  # LONG, SHORT, NOTHING
    confidence = Column(String(10), nullable=True)
    
    # Macro trend regime (EMA50-based)
    macro_regime = Column(String(10), nullable=True)  # BULLISH, BEARISH, NEUTRAL
    
    # Volume ratio (current / 20-bar avg)
    volume_ratio = Column(Float, nullable=True)
    
    # Timestamp
    updated_at = Column(DateTime, nullable=False, default=func.now(), onupdate=func.now())


class MonitorPeriod(Base):
    """🌊 Aug 21 gate 57 — Bull-Run Monitor PERIODS ledger (one row per contiguous state
    stretch: GREEN / AMBER / DARK). Persisted so the episode record survives deploys (the
    in-memory state re-arms on every restart and faked 4 'DARK→GREEN' flips on ship day).
    The engine ADOPTS the open row on restart when the recomputed state matches, so a
    restart never creates a period. Fills are joined per period at read time (opened_at
    within [started_at, ended_at)) — the unit the locked gate-57 episode rules speak in."""
    __tablename__ = "monitor_periods"
    id = Column(Integer, primary_key=True, index=True)
    state = Column(String(10), nullable=False, index=True)      # GREEN / AMBER / DARK
    started_at = Column(DateTime, nullable=False, index=True)
    ended_at = Column(DateTime, nullable=True)                   # NULL = open period
    last_update = Column(DateTime, nullable=True)                # last running refresh (boot-seed age bound; downtime detection)
    ended_by = Column(String(30), nullable=True)                 # latch / stay-band / →GREEN / →AMBER / →DARK / restart→X
    r72_start = Column(Float, nullable=True)
    above_start = Column(Float, nullable=True)
    eff_start = Column(Float, nullable=True)
    r6_start = Column(Float, nullable=True)
    r72_end = Column(Float, nullable=True)                       # running while open; final at close
    above_end = Column(Float, nullable=True)
    eff_end = Column(Float, nullable=True)
    r72_peak = Column(Float, nullable=True)
    eff_peak = Column(Float, nullable=True)
    r6_min = Column(Float, nullable=True)                        # closest approach to the crash-latch
    btc_start = Column(Float, nullable=True)
    btc_end = Column(Float, nullable=True)                       # running while open
    bull_pct_start = Column(Float, nullable=True)                # market breadth at period start
    bear_pct_start = Column(Float, nullable=True)
    amber_lead_min = Column(Integer, nullable=True)              # GREEN rows: minutes the preceding AMBER period lasted
    blocked_spacing = Column(Integer, default=0)                 # sleeve candidates refused in this period, by rule
    blocked_slots = Column(Integer, default=0)
    blocked_ema50 = Column(Integer, default=0)
    blocked_off24h = Column(Integer, default=0)                  # Aug 21 (11): refused by the BTC off-24h-high gate
    blocked_ema13 = Column(Integer, default=0)                   # Aug 22 (15): refused by the BTC-leader (EMA13) gate
    blocked_pvr = Column(Integer, default=0)                    # Aug-25: PVR-ceiling refusals this episode (BULLRUN_PVR_MAX ship)
    blocked_1h = Column(Integer, default=0)                      # Aug 23 (18): refused by the BTC 1h-slope gate
    blocked_breadth = Column(Integer, default=0)                 # Sep 19 (57c): refused by the market-breadth minimum
    blocked_age = Column(Integer, default=0)                     # Sep 21 (57l): refused by the REARM entry-age cap


class FrenzyFlag(Base):
    """🔥 Oct-2 — the pairs FRENZY is following right now (rewritten after every 5-minute pass). Only a RESTART SEED: a deploy
    reads it once so a flagged pair whose 24 h change has cooled is still re-checked; the flag itself is always rebuilt from klines."""
    __tablename__ = "frenzy_flags"

    pair = Column(String(30), primary_key=True)
    spike_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow)


class FlatbaseEpisode(Base):
    """🩳 2026-10-22 (DECISION_LOG 348) — the FLATBASE_SHORT EPISODE LEDGER: one row per (FRENZY episode, mode) the sleeve followed. It makes the
    sleeve restart-safe (first-seen bar, the FLAT label computed ONCE, the one decision per episode) and it IS the observe-only shadow record:
    status SHADOW = an S4 setup the turnover rule (24 h volume / mcap ≤ flatbase_turnover_min) kept out — no order — with its entry price,
    turnover and features, priced later by scripts/scout_flatbase_short.py from klines with the sleeve's exit. Rides the decisions export
    as e=FLATBASE rows (fb_* columns). Written by TradingEngine._flatbase_* only.
    status: TRACKING · OPENED (order_id) · SHADOW · MISSED (the first qualifying 4-h close passed unjudged — outage / restart) · EXPIRED
    (no qualifying bar within the window) · NOT_FLAT · UNREADABLE (14-day history unreadable / < 90 % present — fail-closed) · REFUSED
    (the open path refused the S4 bar: pair held, manual block, balance, lateness … — reason says which). ✅ (DECISION_LOG 428) FB_CONFIRM:
    TRACKING with reason CONFIRM_WAIT = the S4 signal waits for a 4-h close below its close (entry_* = the S4 bar) · SKIPPED = no such close in
    the wait · OPENED / REFUSED / MISSED decided at the confirm bar carry the CONFIRM bar and close in entry_bar_at / entry_price."""
    __tablename__ = "flatbase_episodes"
    __table_args__ = (UniqueConstraint("pair", "spike_at", "is_paper", name="uq_flatbase_episode"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    spike_at = Column(DateTime, nullable=False, index=True)        # close time of the spike bar (naive UTC) = orders.entry_frenzy_spike_at
    is_paper = Column(Boolean, nullable=False, default=True)
    first_seen_at = Column(DateTime, nullable=False)               # OPEN time of the first closed bar the engine saw this episode flagged on
    status = Column(String(12), nullable=False, default="TRACKING", index=True)
    reason = Column(String(200), nullable=True)
    flat14_pct = Column(Float, nullable=True)                      # the 14-day close range at the base bar, % (NULL until read / unreadable)
    flat_cov_pct = Column(Float, nullable=True)                    # share of the 14-day bars present, %
    base_vol_pct = Column(Float, nullable=True)                    # 🤫 (DECISION_LOG 654) daily volatility of the same 14 days, % (observe stamp)
    flat_attempts = Column(Integer, nullable=False, default=0)     # history reads tried (≤ services.flatbase.FLAT_MAX_ATTEMPTS)
    decided_at = Column(DateTime, nullable=True)                   # when the status left TRACKING
    entry_bar_at = Column(DateTime, nullable=True)                 # OPEN time of the S4 bar (its close = entry decision)
    entry_price = Column(Float, nullable=True)                     # the S4 bar's close (SHADOW: the shadow entry; OPENED: the decision price — the confirm close since DL 428)
    vwap = Column(Float, nullable=True)
    vs_vwap_pct = Column(Float, nullable=True)
    peak = Column(Float, nullable=True)
    off_peak_pct = Column(Float, nullable=True)
    peak_age_h = Column(Float, nullable=True)                      # 🩳⏱ (DECISION_LOG 401) hours from the peak bar's close to the S4 bar's close
    hours = Column(Float, nullable=True)                           # hours from the spike bar's open to the S4 bar's open
    vol24_usd = Column(Float, nullable=True)                       # kline 24 h quote volume at the S4 bar
    mcap_usd = Column(Float, nullable=True)
    turnover = Column(Float, nullable=True)                        # vol24_usd / mcap_usd (NULL = market cap unknown → traded)
    funding_rate = Column(Float, nullable=True)                    # premiumIndex lastFundingRate at the decision (observe)
    order_id = Column(Integer, nullable=True)                      # OPENED: the order row
    # 📖📊 (DECISION_LOG 584) the depth guard's capacity read for this decision (NULL = the guard did not run: refused earlier / guard off)
    cap_action = Column(String(8), nullable=True)                  # FULL · SHRINK · SKIP
    cap_mode = Column(String(8), nullable=True)                    # sweep · impact
    cap_planned_usd = Column(Float, nullable=True)
    cap_entry_side_usd = Column(Float, nullable=True)
    cap_exit_side_usd = Column(Float, nullable=True)
    cap_binding_side = Column(String(5), nullable=True)            # ENTRY · EXIT · NONE
    cap_final_usd = Column(Float, nullable=True)
    cap_frac = Column(Float, nullable=True)
    cap_walk_pct = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=True)


class ExhaustionEpisode(Base):
    """🪫 2026-11-18 (DECISION_LOG 578) — the EXHAUSTION_SHORT tracking ledger: one row per (FRENZY episode, mode) the sleeve follows for its
    72 h signal window. It keeps the episode in view after the FRENZY flag drops (an episode can end — 24 h without a state bar — before its
    72 h are over) and across a restart. status TRACKING → ENDED (window over). Written by TradingEngine._exh_* only."""
    __tablename__ = "exhaustion_episodes"
    __table_args__ = (UniqueConstraint("pair", "spike_at", "is_paper", name="uq_exhaustion_episode"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    spike_at = Column(DateTime, nullable=False, index=True)        # close time of the spike bar (naive UTC) = orders.entry_frenzy_spike_at
    is_paper = Column(Boolean, nullable=False, default=True)
    first_seen_at = Column(DateTime, nullable=False)               # OPEN time of the first closed bar the engine saw the episode flagged on
    status = Column(String(12), nullable=False, default="TRACKING", index=True)
    universe = Column(String(8), nullable=True)                    # 🌐 (DECISION_LOG 585) FRENZY (NULL = pre-585 = FRENZY) · WIDE (15× / $5M detector)
    ended_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=True)


class ExhaustionSignal(Base):
    """🪫 2026-11-18 (DECISION_LOG 578) — the EXHAUSTION_SHORT DECISION JOURNAL: one row per evaluated signal (a tracked FRENZY coin whose 15m
    RSI(14) crossed down through 70 on a closed bar), whatever happened: OPENED (order_id) · BLOCKED (a rule refused it: block = EXH_VOL_DECAY /
    EXH_SPOT_SHARE / EXH_NO_SPOT / EXH_VOL24_LOW / EXH_NO_DATA / EXH_NO_SIGNAL / EXH_PAIR_HELD / 🧯 EXH_SSC_OIVOL, DL 582) · REFUSED (the open path refused: book full,
    depth, funding, lateness, manual block … — reason says which). Every feature is kept so the scout prices the skipped ones. Rides the
    decisions export as e=EXHAUSTION rows (exh_* columns)."""
    __tablename__ = "exhaustion_signals"
    __table_args__ = (UniqueConstraint("pair", "signal_at", "is_paper", name="uq_exhaustion_signal"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    signal_at = Column(DateTime, nullable=False, index=True)       # CLOSE time of the 15m signal bar (naive UTC) = the decision moment
    is_paper = Column(Boolean, nullable=False, default=True)
    spike_at = Column(DateTime, nullable=True)                     # the episode (spike bar close)
    hours_after_spike = Column(Float, nullable=True)
    status = Column(String(10), nullable=False)                    # OPENED · BLOCKED · REFUSED
    block = Column(String(40), nullable=True)                      # the counter that refused it (EXH_* / the open path's name)
    reason = Column(String(240), nullable=True)
    decision_price = Column(Float, nullable=True)                  # the signal 15m close
    rsi_prev = Column(Float, nullable=True)
    rsi = Column(Float, nullable=True)
    vol_decay = Column(Float, nullable=True)
    spot_share_chg = Column(Float, nullable=True)
    has_spot = Column(Boolean, nullable=True)
    atr_pct = Column(Float, nullable=True)
    tp_pct = Column(Float, nullable=True)
    sl_pct = Column(Float, nullable=True)
    vol24_usd = Column(Float, nullable=True)
    q5_usd = Column(Float, nullable=True)
    funding_rate = Column(Float, nullable=True)
    order_id = Column(Integer, nullable=True)
    oi_usd = Column(Float, nullable=True)                          # 🧯 (DECISION_LOG 582) open interest $ at the decision (signals the rule passed)
    oi_vol = Column(Float, nullable=True)                          # 🧯 (582) oi_usd ÷ vol24_usd (EXH_SSC_OIVOL's input)
    model_slip_pct = Column(Float, nullable=True)                  # 🧯 (582) EXH_SSC_OIVOL blocks: the modelled taker slip at shadow_notional_usd (the shadow scout prices with it)
    shadow_notional_usd = Column(Float, nullable=True)             # 🧯 (582) EXH_SSC_OIVOL blocks: the notional the sleeve's sizing gave at the decision (estimate)
    universe = Column(String(8), nullable=True)                    # 🌐 (DECISION_LOG 585) the episode's universe (FRENZY · WIDE)
    ret_1h_pct = Column(Float, nullable=True)                      # 📉 (DECISION_LOG 596, observe) the signal close vs the 5m close 1 h earlier, % (signals the features read)
    runup3h_pct = Column(Float, nullable=True)                     # 🕯 (DECISION_LOG 747) EXH_E2 input: the 3 h run-up before the signal, % (signals the rule passed)
    high_age_h = Column(Float, nullable=True)                      # 🕯 (747) EXH_E2 input: hours since the 24 h high at the signal
    # 📖📊 (DECISION_LOG 584) the depth guard's capacity read for this decision (NULL = the guard did not run: refused earlier / guard off)
    cap_action = Column(String(8), nullable=True)                  # FULL · SHRINK · SKIP
    cap_mode = Column(String(8), nullable=True)                    # sweep · impact
    cap_planned_usd = Column(Float, nullable=True)
    cap_entry_side_usd = Column(Float, nullable=True)
    cap_exit_side_usd = Column(Float, nullable=True)
    cap_binding_side = Column(String(5), nullable=True)            # ENTRY · EXIT · NONE
    cap_final_usd = Column(Float, nullable=True)
    cap_frac = Column(Float, nullable=True)
    cap_walk_pct = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=True)


class NospotSignal(Base):
    """🚫🔭 2026-12-11 (DECISION_LOG 727) — the NOSPOT_SHORT DECISION JOURNAL: one row per EXHAUSTION signal EXH refused with EXH_NO_SPOT that
    NOSPOT judged (nospot_short_enabled on), whatever happened: OPENED (order_id) · BLOCKED (block = NOSPOT_NO_DATA / NOSPOT_NO_SIGNAL /
    NOSPOT_VOL24_LOW / NOSPOT_VOL_DECAY / NOSPOT_VOL_PEAK / NOSPOT_CROWD / NOSPOT_PAIR_HELD) · REFUSED (the open path refused). Its OWN table: the
    EXH journal keeps its EXH_NO_SPOT row for the same (pair, signal) — unique per (pair, signal_at, is_paper) there — and every EXHAUSTION
    reader (scout_exh_nospot_630 …) stays untouched. Rides the decisions export as e=NOSPOT rows (nsp_* columns)."""
    __tablename__ = "nospot_signals"
    __table_args__ = (UniqueConstraint("pair", "signal_at", "is_paper", name="uq_nospot_signal"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    signal_at = Column(DateTime, nullable=False, index=True)       # CLOSE time of the 15m signal bar (naive UTC) = the decision moment
    is_paper = Column(Boolean, nullable=False, default=True)
    sleeve = Column(String(16), nullable=False, default="NOSPOT_SHORT")
    spike_at = Column(DateTime, nullable=True)
    hours_after_spike = Column(Float, nullable=True)
    universe = Column(String(8), nullable=True)                    # FRENZY · WIDE (the EXH episode's)
    status = Column(String(10), nullable=False)                    # OPENED · BLOCKED · REFUSED · FAILED (the judgement raised — best-effort row)
    block = Column(String(40), nullable=True)
    reason = Column(String(240), nullable=True)
    decision_price = Column(Float, nullable=True)
    rsi_prev = Column(Float, nullable=True)
    rsi = Column(Float, nullable=True)
    vol_decay = Column(Float, nullable=True)
    atr_pct = Column(Float, nullable=True)
    tp_pct = Column(Float, nullable=True)
    sl_pct = Column(Float, nullable=True)
    vol24_usd = Column(Float, nullable=True)
    q5_usd = Column(Float, nullable=True)
    ret_1h_pct = Column(Float, nullable=True)
    gla = Column(Float, nullable=True)                             # the global long/short account ratio (last 5m row ≤ T)
    gla_chg1h = Column(Float, nullable=True)                       # its % change over 1 h (NOSPOT_CROWD's input)
    gla_ts_lag_s = Column(Float, nullable=True)                    # T − the crowd row used, s (0 = the T snapshot, as the study)
    funding_rate = Column(Float, nullable=True)
    oi_usd = Column(Float, nullable=True)                          # stamp only (no OI gate on this sleeve)
    oi_vol = Column(Float, nullable=True)                          # oi_usd ÷ vol24_usd (stamp)
    model_slip_pct = Column(Float, nullable=True)                  # the modelled taker slip at shadow_notional_usd (rows past the kline gates — priceable blocks)
    shadow_notional_usd = Column(Float, nullable=True)             # the notional NOSPOT's sizing gave at the decision (estimate)
    order_id = Column(Integer, nullable=True)
    cap_action = Column(String(8), nullable=True)                  # 📖📊 (584) the depth guard's capacity read (NULL = it did not run)
    cap_mode = Column(String(8), nullable=True)
    cap_planned_usd = Column(Float, nullable=True)
    cap_entry_side_usd = Column(Float, nullable=True)
    cap_exit_side_usd = Column(Float, nullable=True)
    cap_binding_side = Column(String(5), nullable=True)
    cap_final_usd = Column(Float, nullable=True)
    cap_frac = Column(Float, nullable=True)
    cap_walk_pct = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=True)


class DistributionSignal(Base):
    """📉 2026-11-18 (DECISION_LOG 586) — the DISTRIBUTION_SHORT DECISION JOURNAL: one row per evaluated signal (a FRENZY-universe coin tracked
    by EXHAUSTION whose closed 15m candle is a red volume candle — VSW15 — inside the episode's 72 h window), whatever happened: OPENED
    (order_id) · BLOCKED (block = DIST_POS_CHG / DIST_VOL24_LOW / DIST_NO_DATA / DIST_POS_UNREAD / DIST_PAIR_HELD / DIST_NOT_VSW …) · REFUSED
    (the open path refused: book full, depth, funding, lateness … — reason says which). Rides the decisions export as e=DISTRIBUTION rows."""
    __tablename__ = "distribution_signals"
    __table_args__ = (UniqueConstraint("pair", "signal_at", "is_paper", name="uq_distribution_signal"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    signal_at = Column(DateTime, nullable=False, index=True)       # CLOSE time of the 15m signal candle (naive UTC) = the decision moment
    is_paper = Column(Boolean, nullable=False, default=True)
    spike_at = Column(DateTime, nullable=True)                     # the episode (spike bar close)
    hours_after_spike = Column(Float, nullable=True)
    status = Column(String(10), nullable=False)                    # OPENED · BLOCKED · REFUSED
    block = Column(String(40), nullable=True)
    reason = Column(String(240), nullable=True)
    decision_price = Column(Float, nullable=True)                  # the signal 15m close
    bar_ret_pct = Column(Float, nullable=True)
    vsw_mult = Column(Float, nullable=True)
    vol24_usd = Column(Float, nullable=True)
    rsi1h = Column(Float, nullable=True)                           # observe-only stamps (as the fill's entry_dist_rsi1h / di_diff1h / gap15)
    di_diff1h = Column(Float, nullable=True)
    gap15 = Column(Float, nullable=True)
    pos_ratio = Column(Float, nullable=True)
    pos_chg_4h = Column(Float, nullable=True)
    pos_lag_min = Column(Float, nullable=True)                     # (586 review M2) T − ts(km), minutes
    pos_span_min = Column(Float, nullable=True)                    # (M2) ts(km) − ts(k4), minutes
    atr_pct = Column(Float, nullable=True)
    tp_pct = Column(Float, nullable=True)
    sl_pct = Column(Float, nullable=True)
    q5_usd = Column(Float, nullable=True)
    funding_rate = Column(Float, nullable=True)
    order_id = Column(Integer, nullable=True)
    # 📖📊 (DECISION_LOG 584) the depth guard's capacity read for this decision (NULL = the guard did not run)
    cap_action = Column(String(8), nullable=True)
    cap_mode = Column(String(8), nullable=True)
    cap_planned_usd = Column(Float, nullable=True)
    cap_entry_side_usd = Column(Float, nullable=True)
    cap_exit_side_usd = Column(Float, nullable=True)
    cap_binding_side = Column(String(5), nullable=True)
    cap_final_usd = Column(Float, nullable=True)
    cap_frac = Column(Float, nullable=True)
    cap_walk_pct = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=True)


class OrderbookSnap(Base):
    """📖 Oct-3 (DECISION_LOG 192) — ORDER-BOOK SNAPSHOTS (research, no trade): once a minute for every FRENZY-flagged pair and every pair with an
    open MANUAL position — the control set for the order-book stamps on the operator's clicks (Binance keeps no historical books). Written by
    main.orderbook_loop; kept 14 days; exported as BOOK rows inside the Decisions CSV."""
    __tablename__ = "orderbook_snaps"
    __table_args__ = (UniqueConstraint("pair", "at", name="uq_orderbook_snap"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False)                      # (pair, at) is the unique index
    at = Column(DateTime, nullable=False, index=True)              # the minute of the read (naive UTC, seconds = 0; read at ~:20–:35)
    reason = Column(String(12), nullable=True)                     # FRENZY | MANUAL (why this pair was snapshotted)
    mid = Column(Float, nullable=True)
    spread_pct = Column(Float, nullable=True)
    top_bid_usd = Column(Float, nullable=True)
    top_ask_usd = Column(Float, nullable=True)
    bid_usd_025 = Column(Float, nullable=True)
    ask_usd_025 = Column(Float, nullable=True)
    imb_025 = Column(Float, nullable=True)
    bid_usd_05 = Column(Float, nullable=True)
    ask_usd_05 = Column(Float, nullable=True)
    imb_05 = Column(Float, nullable=True)
    bid_usd_1 = Column(Float, nullable=True)
    ask_usd_1 = Column(Float, nullable=True)
    imb_1 = Column(Float, nullable=True)
    bid_usd_2 = Column(Float, nullable=True)
    ask_usd_2 = Column(Float, nullable=True)
    imb_2 = Column(Float, nullable=True)
    wall_bid_dist_pct = Column(Float, nullable=True)
    wall_bid_usd = Column(Float, nullable=True)
    wall_bid_share = Column(Float, nullable=True)
    wall_ask_dist_pct = Column(Float, nullable=True)
    wall_ask_usd = Column(Float, nullable=True)
    wall_ask_share = Column(Float, nullable=True)
    depth_levels = Column(Float, nullable=True)
    reach_bid_pct = Column(Float, nullable=True)
    reach_ask_pct = Column(Float, nullable=True)


class FrenzyBreak(Base):
    """🔥 Oct-2 — FRENZY SHORT OBSERVATIONS (no trade): one row per 5m close below the EMA50 / EMA200 of a FLAGGED pair, with the
    previous 12 closes at/above the line. The year tests found no short rule; these rows collect live cases with what the bot
    saw at the break (the outcome is rebuilt from klines at review time). Written by TradingEngine._update_frenzy."""
    __tablename__ = "frenzy_breaks"
    __table_args__ = (UniqueConstraint("pair", "line", "bar_close_at", name="uq_frenzy_break"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    line = Column(Integer, nullable=False)                        # 50 or 200
    bar_close_at = Column(DateTime, nullable=False, index=True)   # close of the breaking bar (naive UTC)
    price = Column(Float, nullable=True)                          # that bar's close
    spike_at = Column(DateTime, nullable=True)
    hours = Column(Float, nullable=True)                          # since the spike
    run_pct = Column(Float, nullable=True)                        # peak vs pre-spike price
    off_peak_pct = Column(Float, nullable=True)                   # price vs the run's peak
    vs_vwap_pct = Column(Float, nullable=True)
    vol_mult = Column(Float, nullable=True)
    atr_pct = Column(Float, nullable=True)
    volume_24h = Column(Float, nullable=True)
    btc_rsi = Column(Float, nullable=True)
    bull_pct = Column(Float, nullable=True)                       # scan breadth at the break
    bear_pct = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class WillyHoldBlock(Base):
    """🎲 Oct-8 (DECISION_LOG 251) — the FRENZY_WILLY GLOBAL HOLD's refusals: while a FRENZY_WILLY position is open no other automated trade
    opens. One row per (the open WILLY order, pair, direction, sleeve) — repeat refusals of the same setup during the same hold only bump
    `repeats` / `last_at`. The scout prices each row under its sleeve's exit (the "cost of the hold"). Rides the decisions export as
    e=WILLY_HOLD rows (wh_* columns). Written by TradingEngine._willy_hold_record."""
    __tablename__ = "willy_hold_blocks"
    __table_args__ = (UniqueConstraint("willy_order_id", "pair", "direction", "sleeve", "is_paper", name="uq_willy_hold_block"),)

    id = Column(Integer, primary_key=True, index=True)
    willy_order_id = Column(Integer, nullable=True, index=True)   # the open FRENZY_WILLY order that held the book (NULL = the read failed: reason UNREAD)
    reason = Column(String(10), nullable=True)                    # OPEN (a WILLY was open) · UNREAD (the open-WILLY check failed → fail-closed refusal)
    willy_pair = Column(String(30), nullable=True)
    pair = Column(String(30), nullable=False, index=True)         # the refused trade
    direction = Column(String(5), nullable=False)
    sleeve = Column(String(40), nullable=False)                   # its would-be entry_strategy (MOMENTUM / FLIP:… / FRENZY_LONG / …)
    signal_at = Column(DateTime, nullable=True)                   # the signal (FRENZY: the signal bar's close; others: the first refusal)
    first_at = Column(DateTime, nullable=False, index=True)       # first refusal (naive UTC)
    last_at = Column(DateTime, nullable=True)                     # last repeat
    price = Column(Float, nullable=True)                          # decision price at the first refusal
    invest_mult = Column(Float, nullable=True)                    # the size it would have opened with (cell / sleeve multipliers)
    lev_mult = Column(Float, nullable=True)
    repeats = Column(Integer, nullable=False, default=1)
    is_paper = Column(Boolean, nullable=False, default=True)


class MatchedLongRefusal(Base):
    """🧷 (DECISION_LOG 383) MATCHED MOMENTUM-LONG REFUSAL RECORDER — OBSERVE-ONLY. One row per LONG_UNMATCHED_ONLY refusal (a momentum LONG that
    matched a Pattern C / W signature and was refused), at most one per (pair, 5m bar): the FIRST refusal of the bar is kept (its price / labels /
    snapshot). Written fire-and-forget by TradingEngine._ml_refusal_record (never blocks or changes the decision); rides the Decisions CSV export
    as e=ML_MATCHED rows (mr_* columns) because the EB log bundle (the journal's only reader) is broken; priced by
    scripts/scout_ml_matched_refusals.py with the validated ML exit replica. Kept 90 days (main.alt_corr_loop prunes)."""
    __tablename__ = "ml_matched_refusals"
    __table_args__ = (UniqueConstraint("pair", "bar_at", "is_paper", name="uq_ml_matched_refusal"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    at = Column(DateTime, nullable=False, index=True)              # the refusal (naive UTC, ms precision)
    bar_at = Column(DateTime, nullable=False)                      # OPEN time of the 5m bar it fell in (the dedupe key)
    price = Column(Float, nullable=True)                           # the decision price open_position held
    confidence = Column(String(20), nullable=True)
    labels = Column(String(60), nullable=True)                     # the EXACT matched patterns, e.g. "C6+W2" (the engine's _um_pats)
    family = Column(String(4), nullable=True)                      # C / W / C+W
    c_any = Column(Boolean, nullable=True)
    w_any = Column(Boolean, nullable=True)
    btc_regime = Column(String(20), nullable=True)                 # classify_btc_regime at the refusal (STRONG_BULL … — the frozen cell ②)
    open_count = Column(Integer, nullable=True)                    # bot slot rows open at the refusal (open_position's own count)
    max_positions = Column(Integer, nullable=True)                 # the effective slot cap it compared against
    room = Column(Boolean, nullable=True)                          # a free slot existed (always true at this site: the cap check runs first)
    post_gate = Column(String(40), nullable=True)                  # the later gate that would ALSO have refused it (LONG_HEAT_BLOCK / LONG_MEGACAP_BLOCK), "" = none
    btc_off30d_pct = Column(Float, nullable=True)                  # the heat gate's 30-day reading (≤ 30 min old, else NULL)
    alt_corr24 = Column(Float, nullable=True)                      # 📈 the DL 383 regime stamp at the refusal
    alt_beta24 = Column(Float, nullable=True)
    entry_fields_json = Column(Text, nullable=True)                # the entry_* indicator snapshot open_position held (JSON object)
    is_paper = Column(Boolean, nullable=False, default=True)


class BlockedSignal(Base):
    """🧱 (DECISION_LOG 527) BLOCKED-SIGNAL RECORDER for the ARMED watch-line filters (services/watch_filters.py). One row per refused entry, at most
    one per (pair, sleeve, 5m bar, is_paper): the FIRST refusal of the bar is kept (its price / lines / snapshot). Written fire-and-forget by
    TradingEngine._blocked_record (never blocks or changes the decision); rides the Decisions CSV export as e=BLOCKED rows (bl_* columns — the
    pattern of ml_matched_refusals, DECISION_LOG 383); priced by scripts/scout_blocked_filters.py on TODAY's exit of the sleeve (the revert gates
    read those prices). Kept 180 days (main.alt_corr_loop prunes)."""
    __tablename__ = "blocked_signals"
    __table_args__ = (UniqueConstraint("pair", "sleeve", "bar_at", "is_paper", name="uq_blocked_signal"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    sleeve = Column(String(30), nullable=False, index=True)        # the entry_strategy it would have opened as (FRENZY_WILLY, MOMENTUM_LONG, SPIKE_FADE …)
    direction = Column(String(5), nullable=False)
    at = Column(DateTime, nullable=False, index=True)              # the refusal (naive UTC)
    bar_at = Column(DateTime, nullable=False)                      # the signal bar (FRENZY: the ON / signal bar's open ms · others: the 5m bucket)
    price = Column(Float, nullable=True)                           # the decision price the open would have used
    lines = Column(String(80), nullable=True)                      # every refusing line, "+"-joined, e.g. "WILLY_GAP+WILLY_FAILED_SPIKE"
    sole = Column(Boolean, nullable=True)                          # exactly one line refused it (removing that line alone frees the trade)
    entry_fields_json = Column(Text, nullable=True)                # the entry_* snapshot the fill would have been stamped with (JSON object)
    is_paper = Column(Boolean, nullable=False, default=True)


class EncoreSetup(Base):
    """🔁💰 2026-12-01 (DECISION_LOG 677) ENCORE_LONG — one row per WILLY_HT setup (an HT order = REAL, a setup HT's own filters refused = REFUSED): the restart-proof
    tracker AND the decision journal. status WAIT_TOUCH → WAIT_UP → OPENED · BLOCKED (block ENC_VOL24_LOW / ENC_CHURN / ENC_PAIR_HELD / ENC_NO_DATA) · REFUSED (late or
    the open path) · ENDED (HT_NOT_TP / NO_TOUCH_STOP / NO_TOUCH_TIME / NO_UP10). Rides the decisions export as e=ENCORE rows."""
    __tablename__ = "encore_setups"
    __table_args__ = (UniqueConstraint("pair", "kind", "setup_at", "is_paper", name="uq_encore_setup"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    kind = Column(String(8), nullable=False)                       # REAL · REFUSED
    setup_at = Column(DateTime, nullable=False, index=True)        # the HT order's open / the refusal (naive UTC)
    is_paper = Column(Boolean, nullable=False, default=True)
    entry_price = Column(Float, nullable=False)                    # HT's fill / the refused decision price + 0.10 %
    ht_order_id = Column(Integer, nullable=True)
    ht_lines = Column(String(80), nullable=True)                   # the HT filters that refused it
    status = Column(String(12), nullable=False, index=True)
    block = Column(String(24), nullable=True)
    reason = Column(String(240), nullable=True)
    touch_at = Column(DateTime, nullable=True)
    up_at = Column(DateTime, nullable=True)                        # close of the first +10 % 5m candle
    decision_price = Column(Float, nullable=True)
    vol24 = Column(Float, nullable=True)
    taker24 = Column(Float, nullable=True)
    vol24_7d = Column(Float, nullable=True)
    atr1h = Column(Float, nullable=True)
    order_id = Column(Integer, nullable=True)
    cap_action = Column(String(8), nullable=True)                  # 📖📊 (584) the depth guard's capacity read (NULL = it did not run)
    cap_mode = Column(String(8), nullable=True)
    cap_planned_usd = Column(Float, nullable=True)
    cap_entry_side_usd = Column(Float, nullable=True)
    cap_exit_side_usd = Column(Float, nullable=True)
    cap_binding_side = Column(String(5), nullable=True)
    cap_final_usd = Column(Float, nullable=True)
    cap_frac = Column(Float, nullable=True)
    cap_walk_pct = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, nullable=True)


class EncoreShortSetup(Base):
    """🔁🩳 2026-12-29 (DECISION_LOG 870) ENCORE_SHORT — one row per EXHAUSTION_SHORT order the bot closed at its take profit: the restart-proof tracker AND the
    decision journal. status WAIT_DOWN → OPENED · BLOCKED (block ENS_*) · REFUSED (late or the open path) · ENDED (NO_DOWN10 / EXPIRED). Rides the decisions
    export as e=ENCORE_SHORT rows (ens_* columns)."""
    __tablename__ = "encore_short_setups"
    __table_args__ = (UniqueConstraint("pair", "setup_at", "is_paper", name="uq_encore_short_setup"),)

    id = Column(Integer, primary_key=True, index=True)
    pair = Column(String(30), nullable=False, index=True)
    setup_at = Column(DateTime, nullable=False, index=True)        # EXHAUSTION's close at its take profit (naive UTC, whole second)
    is_paper = Column(Boolean, nullable=False, default=True)
    entry_price = Column(Float, nullable=False)                    # EXHAUSTION's fill
    exh_order_id = Column(Integer, nullable=True)
    status = Column(String(12), nullable=False, index=True)
    block = Column(String(24), nullable=True)
    reason = Column(String(240), nullable=True)
    down_at = Column(DateTime, nullable=True)                      # close of the first −10 % 5m candle
    decision_price = Column(Float, nullable=True)
    base = Column(String(2), nullable=True)
    a_range = Column(Float, nullable=True)
    a_above = Column(Float, nullable=True)
    b_range = Column(Float, nullable=True)
    b_above = Column(Float, nullable=True)
    pump_h = Column(Float, nullable=True)
    btc4h = Column(Float, nullable=True)
    vol24 = Column(Float, nullable=True)
    order_id = Column(Integer, nullable=True)
    cap_action = Column(String(8), nullable=True)                  # 📖📊 (584) the depth guard's capacity read (NULL = it did not run)
    cap_mode = Column(String(8), nullable=True)
    cap_planned_usd = Column(Float, nullable=True)
    cap_entry_side_usd = Column(Float, nullable=True)
    cap_exit_side_usd = Column(Float, nullable=True)
    cap_binding_side = Column(String(5), nullable=True)
    cap_final_usd = Column(Float, nullable=True)
    cap_frac = Column(Float, nullable=True)
    cap_walk_pct = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, nullable=True)


class StampGapAck(Base):
    """🚨✅ (DECISION_LOG 446) the operator's "known gap, accepted" marks for the stamp-gap banner (DECISION_LOG 405): a fill whose missing
    columns are ALL accepted leaves the banner; the server log keeps listing it as accepted. Keyed (order_id, opened_at) — ids reset on a paper
    reset. A column that goes missing later and was not accepted brings the fill back."""
    __tablename__ = "stamp_gap_acks"
    __table_args__ = (UniqueConstraint("order_id", "opened_at", name="uq_stamp_gap_ack"),)

    id = Column(Integer, primary_key=True, index=True)
    order_id = Column(Integer, nullable=False)
    opened_at = Column(DateTime, nullable=False)
    columns_json = Column(Text, nullable=False)                    # JSON list of the accepted short names, e.g. ["alt_beta24"]
    accepted_at = Column(DateTime, nullable=False, default=func.now())


class AltCorrUniverse(Base):
    """📈🔒 (DECISION_LOG 445) the alt-correlation stamp's top-20 list, FROZEN per universe day: the first build of a day is stored and every later
    build that day — after a restart too, and the 🩹 stamp repair — reads it back instead of rebuilding (11-03: a mid-day restart swapped POWRUSDT
    for TRXUSDT, so fills of one day carried stamps from two lists). day_ms = the UTC day whose quote volume ranked it (universe_day_ms).
    listed_json = the 20 pairs' onboard ms (the 7-day history check). Kept 30 days (main.alt_corr_loop prunes)."""
    __tablename__ = "alt_corr_universes"

    day_ms = Column(BigInteger, primary_key=True, autoincrement=False)
    pairs_json = Column(Text, nullable=False)                      # JSON list, rank order
    listed_json = Column(Text, nullable=False, default="{}")       # JSON {pair: onboard ms}
    built_at = Column(DateTime, nullable=False, default=func.now())


class MktUp4hUniverse(Base):
    """🌡 (DECISION_LOG 489) the Market-hot (top-100 up over 4 h) list (rolling top-100, V2), FROZEN per UTC day: the first build of a day is stored and
    every later read that day — a restart, the 🩹 stamp repair — uses it. day_ms = the UTC day the list applies to (ranked on the day before).
    Kept 30 days (main.mkt_up4h_loop prunes)."""
    __tablename__ = "mkt_up4h_universes"

    day_ms = Column(BigInteger, primary_key=True, autoincrement=False)
    members_json = Column(Text, nullable=False)                    # JSON list, rank order
    how = Column(String(20), nullable=True)                        # ticker-24h / 1d-exact
    built_at = Column(DateTime, nullable=False, default=func.now())


class SurgeTrigger(Base):
    """⚡ Sep 30 — SURGE TRIGGER LEDGER: one row per BTC trigger per side (the WINDOW unit every SURGE rule speaks in).
    Persisted so triggers with NO fills (all pairs refused, window missed, found late) stay on record, the 4 h spacing survives a
    restart, and the header chip can show the last trigger after a deploy. Fills are joined at read time on
    orders.entry_surge_trigger_at == bar_close_at (same side). Written by TradingEngine._update_surge_triggers / _maybe_open_surge.
    status: OPEN (window pending/running) · FILLED · NO_PICK (pairs judged, none opened) · MISSED (window closed, nothing judged)
    · FOUND_LATE (trigger seen after its window closed — never consumes the spacing)."""
    __tablename__ = "surge_triggers"
    __table_args__ = (UniqueConstraint("side", "bar_close_at", name="uq_surge_trigger_side_bar"),)   # one row per trigger (review)
    id = Column(Integer, primary_key=True, index=True)
    side = Column(String(5), nullable=False, index=True)          # LONG / SHORT
    bar_close_at = Column(DateTime, nullable=False, index=True)   # trigger bar close (naive UTC) = orders.entry_surge_trigger_at
    btc_move_pct = Column(Float, nullable=True)                   # BTC 30-min return on the trigger bar
    btc_vol_mult = Column(Float, nullable=True)                   # trigger-bar quote volume ÷ prior-288 median
    gvol = Column(Float, nullable=True)                           # 🌊 Oct-4: market volume ratio on the trigger bar (LONG gate)
    window_opens_at = Column(DateTime, nullable=True)
    window_closes_at = Column(DateTime, nullable=True)
    found_late_min = Column(Float, nullable=True)                 # minutes after the bar close the engine first saw it (catch-up)
    status = Column(String(12), nullable=False, default="OPEN")
    checked = Column(Integer, default=0)                          # universe pairs judged in the window
    picked = Column(String(400), nullable=True)                   # pairs OPENED (comma list)
    refused_atr = Column(Integer, default=0)                      # SURGE_ATR_LOW
    refused_leader = Column(Integer, default=0)                   # SURGE_NOT_LEADER
    refused_data = Column(Integer, default=0)                     # SURGE_NO_DATA
    refused_slots = Column(Integer, default=0)                    # SURGE_MAX_SLOTS
    refused_open = Column(Integer, default=0)                     # selected but open_position refused (held / cooldown / balance / disloc)
    refused_ema_gap = Column(Integer, default=0)                  # 📐 Oct-13 SURGE_LONG_EMA_GAP (EMA13 − EMA50 gap below surge_long_min_ema13_50_gap_pct; DECISION_LOG 287)
    restarted = Column(Boolean, default=False)                    # the window spanned a restart (picks/counts kept; a refused pair may be re-counted)
    created_at = Column(DateTime, nullable=True)


class BearMonitorPeriod(Base):
    """🐻 Sep 15 gate 60 — Bear-Run Monitor PERIODS ledger: one row per contiguous ON stretch of the
    24h bear composite (BTC r24 / bars-below-EMA20 / efficiency, Schmitt band + squeeze latch).
    Own table (the bull-run ledger's open-row adoption selects on ended_at IS NULL and must never
    see a bear row). Restart-proof: the engine adopts the open row when its state matches and it
    is <60 min stale; closes it as restart/downtime otherwise. Fills are joined per period at read
    time (opened_at within [started_at, ended_at)) — the WINDOW unit every gate-60 rule speaks in."""
    __tablename__ = "bear_monitor_periods"
    id = Column(Integer, primary_key=True, index=True)
    started_at = Column(DateTime, nullable=False, index=True)
    ended_at = Column(DateTime, nullable=True)                   # NULL = open period
    last_update = Column(DateTime, nullable=True)
    ended_by = Column(String(30), nullable=True)                 # latch / stay-band / restart→OFF / downtime→OFF
    r24_start = Column(Float, nullable=True)
    below_start = Column(Float, nullable=True)
    eff_start = Column(Float, nullable=True)
    r6_start = Column(Float, nullable=True)
    r24_end = Column(Float, nullable=True)                       # running while open; final at close
    below_end = Column(Float, nullable=True)
    eff_end = Column(Float, nullable=True)
    r24_min = Column(Float, nullable=True)                       # deepest 24h return in the period
    eff_peak = Column(Float, nullable=True)
    r6_max = Column(Float, nullable=True)                        # closest approach to the squeeze latch
    off24lo_max = Column(Float, nullable=True)                   # furthest BTC bounced above its 24h low in the period
    btc_start = Column(Float, nullable=True)
    btc_end = Column(Float, nullable=True)
    bear_pct_start = Column(Float, nullable=True)                # market breadth (bear %) at period start
    bypasses = Column(Integer, default=0)                        # BTC-gate bypasses granted in this period
    blocked_off24lo = Column(Integer, default=0)                 # sleeve refusals in this period, by rule
    blocked_breadth = Column(Integer, default=0)                 # Sep 19: refused by the bear-breadth floor (57c mirror)
    blocked_blacklist = Column(Integer, default=0)
    blocked_spacing = Column(Integer, default=0)


class Investor(Base):
    """Portfolio investor with share-based ownership tracking.

    Jul 3, 2026: sqlite_autoincrement — without AUTOINCREMENT, SQLite reuses a deleted
    investor's row-id, so a re-added (or brand-new) investor silently inherited the old
    id's ledger history. IDs are now never reused (migration rebuilds the table and seeds
    sqlite_sequence past every id ever seen in investor_ledger)."""
    __tablename__ = "investors"
    __table_args__ = {'sqlite_autoincrement': True}

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False, unique=True)
    shares = Column(Float, nullable=False, default=0.0)
    total_deposited = Column(Float, nullable=False, default=0.0)
    total_withdrawn = Column(Float, nullable=False, default=0.0)
    created_at = Column(DateTime, nullable=False, default=func.now())
    eth_wallet = Column(String(42), nullable=True)  # Aug-22: optional 0x… payout address (EVM, 42 chars)


class InvestorLedger(Base):
    """Dated cash-flow ledger per investor (Jun 1, 2026). Audit trail — one row
    per deposit / withdrawal / cash-out. The Investor.shares/NAV math stays the
    source of truth for ownership; this is the dated history alongside it."""
    __tablename__ = "investor_ledger"

    id = Column(Integer, primary_key=True, autoincrement=True)
    investor_id = Column(Integer, nullable=False, index=True)
    # String(16): "TRANSFER_OUT" is exactly 12 — zero headroom on the old width. SQLite ignores
    # VARCHAR length so no migration is needed, but a future Postgres move would truncate.
    type = Column(String(16), nullable=False)        # DEPOSIT | WITHDRAW | CASHOUT | OPENING | ADJUST | FOUNDING | TRANSFER_IN | TRANSFER_OUT
    # EXPENSE (DECISION_LOG 486) = the investor's pro-rata slice of a fund operating expense: amount = the slice, shares_delta = 0 (no share
    # is cancelled — NAV drops, so every holder pays by ownership); never a deposit or a withdrawal (statement: its own "Fund expenses" line)
    # ADJUST (Sep-21) = a deposit-total EDIT: a CORRECTION of the recorded figure, NOT a cash
    # movement. It moves shares + total_deposited and must NEVER touch total_withdrawn.
    amount = Column(Float, nullable=False)            # USD moved (always positive)
    nav_at_time = Column(Float, nullable=True)        # NAV/share at the moment
    shares_delta = Column(Float, nullable=True)       # + on deposit, − on withdraw
    note = Column(String(200), nullable=True)
    created_at = Column(DateTime, nullable=False, default=func.now())


class FundExpense(Base):
    """(DECISION_LOG 486) a fund operating expense (servers, data, exchange fees …) paid from the fund — the cost is shared pro rata by
    ownership: no share is cancelled, the portfolio value drops, so NAV per share drops. One row per expense; each investor's slice is an
    InvestorLedger EXPENSE row. PAPER: the paper account is reduced by the sum of its paper rows (trading_engine._recalculate_paper_balance);
    LIVE: the operator sends the money out on the exchange, this row books it (the unbooked-money check counts it as an outflow)."""
    __tablename__ = "fund_expense"

    id = Column(Integer, primary_key=True, autoincrement=True)
    amount = Column(Float, nullable=False)            # USD, > 0
    category = Column(String(32), nullable=False)     # servers | data | exchange | other
    note = Column(String(200), nullable=True)
    is_paper = Column(Boolean, nullable=False, default=True)
    nav_before = Column(Float, nullable=True)         # NAV / share just before the expense
    created_at = Column(DateTime, nullable=False, default=func.now())


class NavSnapshot(Base):
    """Daily NAV/share snapshot (Jul 2, 2026). One row per UTC-3 calendar day,
    upserted hourly so today's row tracks live equity. NAV history is the
    deposit/withdrawal-proof performance record (the equity curve distorts on
    cash flows; NAV/share does not) and the basis for any future HWM fee math."""
    __tablename__ = "nav_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(String(10), nullable=False, unique=True, index=True)  # YYYY-MM-DD (UTC-3, matches dashboard days)
    portfolio_value = Column(Float, nullable=False)   # total equity: free + margin + unrealized + BNB
    total_shares = Column(Float, nullable=False)
    nav_per_share = Column(Float, nullable=False)
    updated_at = Column(DateTime, nullable=False, default=func.now(), onupdate=func.now())


class BackupRun(Base):
    """🗄 (DECISION_LOG 436) one row per daily backup ATTEMPT (services/track_record.py): status OK (uploaded to S3) / LOCAL_ONLY (no bucket
    set — snapshot kept on the server) / ERROR (retried after 60 min)."""
    __tablename__ = "backup_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    day = Column(String(10), nullable=False, index=True)              # UTC day YYYY-MM-DD
    started_at = Column(DateTime, nullable=False)
    ok = Column(Boolean, nullable=False, default=False)
    status = Column(String(12), nullable=True)
    bytes = Column(BigInteger, nullable=True)                           # compressed snapshot size
    s3_key = Column(String(200), nullable=True)
    seconds = Column(Float, nullable=True)
    error = Column(String(300), nullable=True)
    code_version = Column(String(16), nullable=True, default=lambda: _code_version())


class ExchangeDay(Base):
    """🏦 (DECISION_LOG 436) Binance's own numbers for one UTC day of the LIVE account vs the bot's booked live rows (services/track_record.py):
    the balance snapshot (taken after the day ended, the day just closed only), Σ income per type (USDT; BNB fees at the 1m close), the bot
    side (realized gross = pnl + booked fees of rows closed that day; fees by fill day; funding of rows closed that day), the differences and
    the WALLET CHECK (USDT wallet move between two snapshots − Σ USDT income between them). status OK / CHECK / NO_SNAPSHOT / NO_ACTIVITY."""
    __tablename__ = "exchange_days"

    id = Column(Integer, primary_key=True, autoincrement=True)
    day = Column(String(10), nullable=False, unique=True, index=True)
    recorded_at = Column(DateTime, nullable=False)
    snap_at_ms = Column(BigInteger, nullable=True)
    wallet_usdt = Column(Float, nullable=True)
    margin_balance_usdt = Column(Float, nullable=True)
    unrealized_usdt = Column(Float, nullable=True)
    bnb_total = Column(Float, nullable=True)
    inc_realized = Column(Float, nullable=True)
    inc_commission = Column(Float, nullable=True)                       # negative = paid
    inc_funding = Column(Float, nullable=True)
    inc_transfer = Column(Float, nullable=True)
    inc_other = Column(Float, nullable=True)
    inc_rows = Column(Integer, nullable=True)
    inc_est_rows = Column(Integer, nullable=True)                       # converted at an estimated price
    bot_gross = Column(Float, nullable=True)
    bot_fees = Column(Float, nullable=True)
    bot_funding = Column(Float, nullable=True)
    bot_closed = Column(Integer, nullable=True)
    bot_opened = Column(Integer, nullable=True)
    diff_realized = Column(Float, nullable=True)
    diff_fees = Column(Float, nullable=True)
    wallet_check_diff = Column(Float, nullable=True)
    tolerance = Column(Float, nullable=True)
    status = Column(String(12), nullable=True)
    note = Column(String(300), nullable=True)
    code_version = Column(String(16), nullable=True, default=lambda: _code_version())


class ExchangeIncome(Base):
    """🏦 (DECISION_LOG 436) every raw /fapi/v1/income row of the live account, kept for good (Binance serves ~3 months) — key =
    (incomeType, tranId, symbol, asset)."""
    __tablename__ = "exchange_income"

    id = Column(Integer, primary_key=True, autoincrement=True)
    key = Column(String(120), nullable=False, unique=True, index=True)
    time_ms = Column(BigInteger, nullable=False, index=True)
    income_type = Column(String(32), nullable=False)
    asset = Column(String(12), nullable=True)
    income = Column(Float, nullable=False)
    symbol = Column(String(30), nullable=True)
    tran_id = Column(String(40), nullable=True)
    trade_id = Column(String(40), nullable=True)
    info = Column(String(120), nullable=True)


class AccountingStatement(Base):
    """📒 (DECISION_LOG 457) one row per Argentina-time month (UTC-3): the accountant Excel built from Binance's own records on day 2 of the
    next month (services/accounting_export.statement_pass) and kept for good (Binance serves ~3 months). status READY (activity) / EMPTY
    (no futures trade, transfer or spot trade — the file is still kept) / ERROR (retried every hour, error text kept)."""
    __tablename__ = "accounting_statements"

    id = Column(Integer, primary_key=True, autoincrement=True)
    month = Column(String(7), nullable=False, unique=True, index=True)   # YYYY-MM, Argentina time
    status = Column(String(8), nullable=False)
    built_at = Column(DateTime, nullable=True)                           # UTC
    attempts = Column(Integer, nullable=False, default=0)
    trades = Column(Integer, nullable=True)
    net_pnl = Column(Float, nullable=True)
    xlsx = Column(LargeBinary, nullable=True)
    size = Column(Integer, nullable=True)
    error = Column(String(300), nullable=True)
