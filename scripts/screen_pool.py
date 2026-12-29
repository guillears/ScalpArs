#!/usr/bin/env python3
"""
screen_pool.py — build the CANONICAL screened baseline from the raw COMBINED pool,
using the REAL engine filter functions (no hand-approximation).

WHY THIS EXISTS: every flip/short cross-batch analysis was repeatedly done on the RAW
(unscreened) pool, producing false signals (the "QS floor->3" mirage, the stale
46/74%/+$1187 reference, etc.). This script applies the LIVE filter stack ONCE and
freezes the survivors to reports/SCREENED_BASELINE.csv. Analyse THAT file — never the
raw 269-flip pool.

RE-RUN WHEN: a new batch is appended to the raw pool, OR any filter/config changes.
Then re-freeze and re-pin the checksum in CLAUDE_CURRENT_STATE.md.

VALIDATION ANCHORS (asserted in main(), v24 2026-11-11; v23 2026-10-14 ML 37/$131 before the DL 506 mega-cap OFF): ML 41/$127 · MS 14/$672 · FLIP 31/$346 — $ = pnl_current (today's sizing, master STACK 2026-10-14a rule: FAN flips at 10×, momentum longs at 1× — momentum_long_lev_mult 0.05, DECISION_LOG 289).
Flip-short uses the real services.trading_engine._flip_filters with a field-audited `ind`.
"""
import csv, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from services.trading_engine import _flip_filters, long_heat_eval, long_megacap_block, mom_short_c1_regime_block
from scripts.build_master_pool import today_size_rule_row   # 📏 10-06c: the master's sizing rule, shared (never re-derived here) · ⚖️ DL 298 · 🪜 10-21b bracket cap

RAW = "reports/COMBINED_momentum_flip_2026-06-16to28_DEDUP.csv"  # Jul 8: now spans 06-16..07-08 (batches appended; filename kept — all tooling points here)
OUT = "reports/SCREENED_BASELINE.csv"
th = config.trading_config.thresholds
BL = set("ALLOUSDT,EIGENUSDT,ESPORTSUSDT,FILUSDT,MUSDT,PAXGUSDT,RAVEUSDT,SYNUSDT,TRUMPUSDT,USDCUSDT,VELVETUSDT,VVVUSDT,XAGUSDT,XAUTUSDT,XAUUSDT".split(","))  # Sep-11: ZEC+ENA released (preemptive no-data entries, now liquid majors); BNB released observe-first (May-era N=16/38% old-mechanism evidence; PAIR_ATR_MIN now guards the low-ATR-major mechanism; re-blacklist gate N≥10 WR≤40% or net<0); PAXG+XAUT added (tokenized gold = same commodity class as XAU/XAG)

def nf(x):
    try: return float(x)
    except: return None
def isflip(r): return 'FLIP' in (r.get('cell_multiplier_source') or r.get('entry_strategy') or '').upper()

def pnl_current(r):
    """Realized $ under TODAY's sizing (the `pnl_current_sizing` column) = as-traded `pnl` × the master builder's today_size_scale —
    ONE rule for both files since master STACK 2026-10-06c (DECISION_LOG 233): FLIP / CALM3D / momentum SHORT → 1×; UNMATCHED long
    crowd-sprint or pair-vol ≥ 0.90 → 1×, else min(cell, 1.5×); leverage multiplier → 1×. Thresholds are FROZEN with the builder's STACK_VERSION (not the live
    JSON; tests/test_today_size_scale.py pins the two). History: C1 short de-mux Jun-29 (MS −$332 → −$122), v19 2026-10-06."""
    # ⚖️ DL 298: a post-298 momentum long's leverage is margin-scaled · 🪜 10-21b: + the exchange bracket cap (master STACK 2026-10-21b) —
    # the builder's own today_size_rule_row, so the two files can never price the same fill differently
    return (nf(r.get('pnl')) or 0.0) * today_size_rule_row(r)[0]

def flip_ind(r):  # field-audited against engine _ff_in (trading_engine.py:3414)
    a, b = nf(r.get('entry_ema_gap_5_8')), nf(r.get('entry_ema_gap_8_13'))
    return {'flip_dir':'SHORT','btc_regime':r.get('entry_btc_regime'),'adx':nf(r.get('entry_adx')),
        'pair_gap':nf(r.get('entry_pair_ema20_ema50_gap_pct')),'fan_ratio':(abs(a/b) if (a is not None and b) else None),
        'ema5_stretch':nf(r.get('entry_ema5_stretch')),'adx_delta':nf(r.get('entry_adx_delta')),
        'btc_rsi':nf(r.get('entry_btc_rsi')),'btc_rsi_prev6':nf(r.get('entry_btc_rsi_prev6')),
        'btc_adx':nf(r.get('entry_btc_adx')),'btc_atr_pct':nf(r.get('entry_btc_atr_pct')),
        'atr_pct':nf(r.get('entry_atr_pct')),'pair_rsi':nf(r.get('entry_rsi')),
        'quality_score':nf(r.get('entry_quality_score')),'bear_pct':nf(r.get('entry_bear_pct')),
        'range_position':nf(r.get('entry_range_position')),
        # Jul 3 — required by flip_short_btc_1h_slope_max (the BTC-1h regime gate); missing = fail-open
        'btc_1h_slope':nf(r.get('entry_btc_1h_slope')),
        # Jul 8 — required by flip_short_btc_trend_gap_min (the BTC depth gate); missing = fail-open
        'btc_trend_gap':nf(r.get('entry_btc_trend_gap_pct'))}
        # Sep 25 — deliberately NO ema20_slope key → FLIP_FAN_WEAK_BOUNCE fails OPEN here (like FLIP_FAN_BTC_EMA13, which
        # this screen never carried). BASE rows in MASTER_POOL_stacked come FROM this file, so screening a new flip gate
        # here would DELETE its BASE cohort from the pool instead of stamping it blocked (deep review I1). The builder
        # applies the gate. FLIP anchor stays 31/$692 (v18).

_OFF30 = {}
if os.path.exists("reports/btc_off30d_hourly.csv"):
    with open("reports/btc_off30d_hourly.csv") as _f:
        _OFF30 = {x['hour_utc']: float(x['btc_off30d_high_pct']) for x in csv.DictReader(_f)}

def sleeve(r):
    """Return 'MOM_LONG' / 'MOM_SHORT' / 'FLIP_SHORT' if the row SURVIVES the current stack, else None."""
    if r.get('status') != 'CLOSED' or r['pair'] in BL: return None
    if (r.get('entry_strategy') or '').upper().startswith('SURGE_'): return None   # ⚡ Sep-30: own sleeve, never MOM/FLIP
    if (r.get('entry_strategy') or '').upper() == 'FRENZY_WILLY_HT': return None   # 🎲¼ (DECISION_LOG 341): quarter-size WILLY — own reduced-size line, never MOM/FLIP
    if (r.get('entry_strategy') or '').upper() == 'EXHAUSTION_SHORT': return None   # 🪫 (DECISION_LOG 578): its own SHORT sleeve — never MOM_SHORT / FLIP
    if (r.get('entry_strategy') or '').upper() == 'DISTRIBUTION_SHORT': return None   # 📉 (DECISION_LOG 586): its own SHORT sleeve — never MOM_SHORT / FLIP
    if (r.get('entry_strategy') or '').upper() == 'NOSPOT_SHORT': return None   # 🚫🔭 (DECISION_LOG 727): its own SHORT sleeve — never MOM_SHORT / FLIP
    if (r.get('entry_strategy') or '').upper() == 'ENCORE_LONG': return None   # 🔁💰 (DECISION_LOG 677): its own LONG sleeve — never MOM_LONG
    if (r.get('entry_strategy') or '').upper() == 'ENCORE_SHORT': return None   # 🔁🩳 (DECISION_LOG 870): its own SHORT sleeve — never MOM_SHORT / FLIP
    if (r.get('entry_strategy') or '').upper() == 'FLATBASE_SHORT': return None   # 🩳 (DECISION_LOG 348): its own SHORT sleeve (FRENZY flat-base episode) — never MOM_SHORT / FLIP
    d = r['direction']
    # --- MOM-long: keep only unmatched longs (long_unmatched_only) ---
    if d == 'LONG' and not isflip(r):
        if r.get('pattern_cell_source') != 'UNMATCHED': return None
        # Jul 5 — LONG_BTC1H_DEADBAND parity: block when |BTC 1h slope| < long_btc_1h_deadband
        # (flat hourly = no carry / DOA). Missing slope = fail-open, mirrors the engine gate.
        _db = float(getattr(th, 'long_btc_1h_deadband', 0.0) or 0.0)
        _s1h = nf(r.get('entry_btc_1h_slope'))
        if _db > 0 and _s1h is not None and abs(_s1h) < _db: return None  # LONG_BTC1H_DEADBAND
        # Jul 10 — LONG stretch ceiling parity (ema5_stretch_max_long, indicators.py signal gate):
        # chase-entry block. Zero-cost cut: every pool winner entered <= 0.34; only-ever occupants
        # above 0.35 are losers (LDO 0.53, TAC 0.37). Missing stretch = fail-open like the engine.
        _smax = float(getattr(th, 'ema5_stretch_max_long', 0.0) or 0.0)
        _str = nf(r.get('entry_ema5_stretch'))
        if _smax > 0 and _str is not None and _str > _smax: return None  # EMA5_STRETCH_MAX_LONG
        # Sep 18 — 🔥 LONG HEAT BLOCK parity: the engine's own pure rule on the LIVE config thresholds. 30d reading =
        # stamped column when present, else reports/btc_off30d_hourly.csv (scripts/build_btc_off30d.py); missing = fail-open.
        _o30 = nf(r.get('entry_btc_off30d_high_pct'))
        if _o30 is None:
            _o30 = _OFF30.get(str(r.get('opened_at'))[:13].replace('T', ' ') + ':00')
        if long_heat_eval(th, nf(r.get('entry_btc_ema20_slope')), nf(r.get('entry_btc_rsi_prev')), nf(r.get('entry_bull_pct')), _o30)[1]:
            return None  # LONG_HEAT_BLOCK
        # Sep 23 — 🏦 MEGA-CAP EXCLUSION parity: the engine's own pure rule on the LIVE threshold; raw eligible-universe
        # rank (entry_pair_rank); an unstamped rank fails open like the engine.
        if long_megacap_block(th, nf(r.get('entry_pair_rank'))):
            return None  # LONG_MEGACAP_BLOCK
        return 'MOM_LONG'
    # --- FLIP-short: the REAL engine flip filter ---
    if d == 'SHORT' and isflip(r):
        blocked, *_ = _flip_filters('FAN_RATIO_GATE', flip_ind(r))
        return None if blocked else 'FLIP_SHORT'
    # --- MOM-short: current momentum-short filters (Jun-28 BTC-ATR floor + RSI band + pair-ADX rising) ---
    if d == 'SHORT' and not isflip(r):
        batr = nf(r.get('entry_btc_atr_pct')); rsi = nf(r.get('entry_rsi'))
        adx, adxp = nf(r.get('entry_adx')), nf(r.get('entry_adx_prev'))
        if batr is not None and batr < float(getattr(th, 'momentum_short_btc_atr_min', 0.0) or 0.0): return None  # MOMENTUM_SHORT_LOATR
        if rsi is not None and not (float(getattr(th,'momentum_short_rsi_min',0)) <= rsi <= float(getattr(th,'momentum_short_rsi_max',100))): return None
        if adx is not None and adxp is not None and adx <= adxp: return None  # Pair ADX Dir S: rising
        # Jun 30: W1-regime block — current-stack parity with engine open_position
        # (momentum_short_w1_block_regimes). W1 mom-short drains in HEALTHY_BEAR (N=20/40%/-$650),
        # non-W1 control breakeven+ → block W1 in the listed regimes (STRONG_BEAR W1 exempt = wins).
        _w1blk = {s.strip() for s in (getattr(th, 'momentum_short_w1_block_regimes', '') or '').split(',') if s.strip()}
        if (r.get('entry_pattern_w1_match') or '').strip().lower() == 'true' and (r.get('entry_btc_regime') in _w1blk): return None  # MOMENTUM_SHORT_W1_REGIME (reverted → empty = off)
        # Jul 6: deep-gap floor (momentum_short_pair_gap_min) — block SHORT when pair 13-50 gap
        # <= threshold (already crashed below the 4h trend → bounce). GIGGLE post-mortem ship.
        _dg = float(getattr(th, 'momentum_short_pair_gap_min', 0.0) or 0.0)
        _pg = nf(r.get('entry_pair_ema20_ema50_gap_pct'))
        if _dg < 0 and _pg is not None and _pg <= _dg: return None  # MOMENTUM_SHORT_DEEPGAP
        # Sep 25: C1 momentum-short regime block — engine parity (checked before pair-vol, like the engine). No COMBINED
        # row matches today (the only two C1-in-STRONG_BEAR shorts are B12), so the v18 anchors do not move.
        if mom_short_c1_regime_block(th, r.get('entry_pattern_c1_match'), r.get('entry_btc_regime')): return None  # MOM_SHORT_C1_REGIME
        # Jun 30: high-pair-volume block (momentum_short_pair_vol_max) — current-stack parity. Shorting into high
        # pair vol = climactic/exhaustion → bounce; the one separator robust across both periods.
        _pvmax = float(getattr(th, 'momentum_short_pair_vol_max', 0.0) or 0.0)
        _pv = nf(r.get('entry_pair_volume_ratio'))
        if _pvmax > 0 and _pv is not None and _pv >= _pvmax: return None  # MOMENTUM_SHORT_PAIRVOL
        # Jul 1: weak-capitulation block (momentum_short_weakcap_*, engine-live since Jun 28 but MISSING here
        # until now — parity gap caught by the Jul-1 deep dive: TAO 06-24 survived the screen yet the live
        # engine would block it). Block when range<15 AND pairATR<0.45 AND pairADX<28 = shorting a dead tape
        # at the bottom of its range with no trend strength.
        if getattr(th, 'momentum_short_weakcap_enabled', False):
            _wc_r = nf(r.get('entry_range_position')); _wc_a = nf(r.get('entry_atr_pct')); _wc_x = nf(r.get('entry_adx'))
            if (_wc_r is not None and _wc_a is not None and _wc_x is not None
                    and _wc_r < float(getattr(th, 'momentum_short_weakcap_range_max', 0.0) or 0.0)
                    and _wc_a < float(getattr(th, 'momentum_short_weakcap_atr_max', 0.0) or 0.0)
                    and _wc_x < float(getattr(th, 'momentum_short_weakcap_padx_max', 0.0) or 0.0)):
                return None  # MOMENTUM_SHORT_WEAKCAP
        return 'MOM_SHORT'
    return None

def main():
    rows = [r for r in csv.DictReader(open(RAW)) if (r.get('entry_strategy') or '').upper() != 'MANUAL']   # 🖐 Sep-29: operator-opened fills are never screened as momentum
    kept = []
    agg = {}
    for r in rows:
        # Jul 13: GAPFLAT/GAPMIN probes are deliberately-suspect 1x observation sleeves —
        # NEVER part of the screened baseline / anchors. They have their own A/B
        # table (Gap-Expand Probe) and their own gates.
        if (r.get('cell_multiplier_source') or '') in ('GAPFLAT_PROBE', 'GAPMIN_PROBE', 'SLOPEGATE_PROBE', 'RSIADX_PROBE', 'DEADBAND_PROBE', 'RSICEIL_PROBE', 'GMINFLAT_PROBE', 'ADXMAX_PROBE', 'DBDOWN_PROBE', 'ADXMAX2_PROBE'):
            continue
        s = sleeve(r)
        if not s: continue
        r['screen_sleeve'] = s
        kept.append(r)
        agg.setdefault(s, []).append(r)
    # report + validate
    print(f"Raw rows: {len(rows)}  ->  screened survivors: {len(kept)}\n")
    print(f"{'sleeve':12}{'N':>4}{'WR%':>6}{'net$':>9}")
    order = ['MOM_LONG','MOM_SHORT','FLIP_SHORT']
    tot_n=tot_w=tot_d=0
    for s in order:
        rs = agg.get(s, [])
        if not rs: print(f"{s:12} N=0"); continue
        pls=[nf(x.get('pnl_percentage')) for x in rs]; d=[pnl_current(x) for x in rs]  # today's sizing
        w=sum(1 for p in pls if p>0)
        print(f"{s:12}{len(rs):>4}{w/len(rs)*100:>5.0f}%{sum(d):>+9.0f}")
        tot_n+=len(rs); tot_w+=w; tot_d+=sum(d)
    print(f"{'TOTAL':12}{tot_n:>4}{tot_w/tot_n*100:>5.0f}%{tot_d:>+9.0f}   (net$ = today's sizing — pnl_current)")
    # Jul 10 (operator-requested dual pricing): the FLIP anchor is 1× BY POLICY (measuring stick);
    # ALSO print the live-sizing counterfactual (TG_SHALLOW + NEGDI15 cells at their live mults,
    # max not stacked) so both numbers are on record at every freeze — anchor ≠ money view.
    # Oct-6: both cells are 1× live since DECISION_LOG 220 (JSON mults 1.0) → this line now equals the anchor; kept for a re-arm.
    _fs_rows = agg.get('FLIP_SHORT', [])
    _tgm_ = float(getattr(th, 'flip_short_tg_shallow_mult', 0.0) or 0.0)
    _tglo_ = float(getattr(th, 'flip_short_tg_shallow_min', -0.10) or -0.10)
    _tghi_ = float(getattr(th, 'flip_short_tg_shallow_max', 0.0) or 0.0)
    _ndm_ = float(getattr(th, 'flip_short_negdi_mult', 0.0) or 0.0)
    _ndmin_ = float(getattr(th, 'flip_short_negdi_min', 15.0) or 15.0)
    _fs_live = 0.0
    for r in _fs_rows:
        _p = pnl_current(r)
        _tg = nf(r.get('entry_btc_trend_gap_pct')); _nd = nf(r.get('entry_neg_di'))
        _m = 1.0
        if _tgm_ > 1.0 and _tg is not None and _tglo_ <= _tg < _tghi_: _m = max(_m, _tgm_)
        if _ndm_ > 1.0 and _nd is not None and _nd >= _ndmin_: _m = max(_m, _ndm_)
        _fs_live += _p * _m
    _tot_live = tot_d - sum(pnl_current(r) for r in _fs_rows) + _fs_live
    print(f"{'':12}{'':>4}{'':>5} {'':>8}  AT LIVE SIZING: FLIP ${_fs_live:+.0f} · TOTAL ${_tot_live:+.0f} (flip cells applied; ML/MS already live-sized)")
    # hard validation anchors (both must hold — these are the verified current-stack truth)
    ml = agg.get('MOM_LONG', []);  ms = agg.get('MOM_SHORT', [])
    ml_net = sum(pnl_current(x) for x in ml);  ms_net = sum(pnl_current(x) for x in ms)
    # Anchors updated 2026-07-06 (v10): momentum_short_pair_gap_min=-1.0 shipped (deep-gap floor,
    # GIGGLE post-mortem, N=3 operator override) — screens out the 3 deep-hole shorts
    # (BEL W +0.41 / MANTA / GIGGLE, -$224): MS 18->15/$526->$750. ML/FLIP unchanged.
    # v9 (2026-07-06): 07-06 batch appended (5 trades). ML +AAVE long W (+$263)
    # 28->29/$3435. MS +GIGGLE W4 L (-$135) 17->18/$526 — ⚠ ADA C1 W (+$91) traded LIVE but is
    # WEAKCAP-screened on stamped fields (rng 10.3/ATR 0.33/pADX 26.1 all under thresholds;
    # boundary sampling diff signal-time vs fill-time — screen is the stricter consistent ruler).
    # FLIP +2 core losers at 1x (pnl_current auto-demuxed the 2x fills: KAITO -$123, AAVE -$73):
    # core 37->39/$833->$637; SLOPEUP unchanged 26/-$478; blended 65/$159.
    # v8 (2026-07-06): flip 1h gate revert FIRED (phantoms 18·78% ≥ locked 60%/N≥10)
    # → slope>0 flip-shorts ADMITTED live at 1× cap (flip_short_btc_1h_slope_admit_mult=1.0, tag
    # B1H_SLOPEUP). The 26 historical slope>0 flips re-enter the screen: FLIP 37/$833 -> 63/$356.
    # SPLIT PIN (evaluate separately): core slope<=0 = 37·76%·+$833 · SLOPEUP probation = 26·~50%·−$477.
    # The SLOPEUP re-block gate compares LIVE forward vs this historical prior.
    # v7 (2026-07-05): 07-04/05 batch appended (3 trades: PUMP W +$208,
    # RPL/ETHFI L — both flat-1h zone, screened OUT by the deadband as the live gate now would):
    # ML 27->28/$2964->$3172. MS/FLIP unchanged.
    # v6 (2026-07-05): CHOPPY_FLAT removed from both flip regime fields
    # (block evidence dissolved — 28/30 CHOP flips are BTC30_RISE/BTC1H_SLOPE blocked anyway;
    # label was a proxy for BTC-turning-up): re-admits 1 winner (STG 06-18) -> FLIP 36->37/$825->$833.
    # v5 (2026-07-05): long_btc_1h_deadband=0.05 shipped (flat-1h DOA block) —
    # screens out 7 flat-zone MLs (4L/3W, -$256): ML 34->27/$2708->$2964. MS/FLIP unchanged.
    # v4 (2026-07-03): ① Jun30-Jul3 batch (27 trades) appended; ② flip_short_btc_1h_slope_max=0
    # shipped — screens out 26 slope>0 flips. ML 25->34/$2496->$2708, MS 15->17/$443->$661,
    # FLIP 46->36/$825 (1x — incl. de-mux of the Jun-17/18 legacy 2x flips, review I2).
    # v3 (2026-07-01): weakcap parity closed (MOM-short 16/$392 -> 15/$443).
    # Prior anchors archived in DECISION_LOG: 23/$2146+28/-$122 (pre-batch), 25/$2496+14/$310 (W1-block v1),
    # 25/$2496+16/$392 (v2), 25/$2496+15/$443 (v3).
    _pvmax = float(getattr(th, 'momentum_short_pair_vol_max', 0.0) or 0.0)
    _pv_surv = sum(1 for r in ms if _pvmax > 0 and nf(r.get('entry_pair_volume_ratio')) is not None and nf(r.get('entry_pair_volume_ratio')) >= _pvmax)
    assert _pv_surv == 0, f"FAIL: {_pv_surv} pair_vol>={_pvmax} mom-shorts survived — vol block not applied, NOT freezing"
    # v16 (2026-09-18): 🔥 LONG_HEAT_BLOCK screens 3 BASE longs (PYTH −$98 / PUMP +$160 / AVAX +$48): ML 41/$3550 -> 38/$3440.
    # v17 (2026-09-19): B9 archived (BASELINE9, batch 0918-0919) — 3 momentum longs appended to the
    # COMBINED pool and all survive the screen (LIT +$339 W · PEPE −$98 L · HYPE −$77 L = +$164):
    # ML 38/$3440 -> 41/$3604. MS/FLIP unchanged (B9 had no mom-shorts, no flips; fades live in the
    # spike tables; BULLRUN_LONG is never screened here).
    # v18 (2026-09-23): 🏦 LONG_MEGACAP_BLOCK screens 4 rank≤10 momentum longs (HYPE r4 −$31 · HYPE r6 +$52 · SOL r3 +$25 ·
    # HYPE r8 −$77 = −$31): ML 41/$3604 -> 37/$3635. MS/FLIP unchanged (the gate is momentum-LONG only).
    # v19 (2026-10-06): pnl_current = today's sizing (since 10-06c the master's own today_size_scale) — UNMATCHED 2× → 1.5× (206) + crowd-sprint de-mux
    # → 1× (Aug-10, was missing here; 8 longs). Same 37 rows, price only: ML $3635 -> $2612. FLIP unchanged (no CALM3D rows
    # screen here; the 2 ×2 flips were already 1×); MS see below.
    # v22 (2026-10-12, master 10-12d, DECISION_LOG 283): momentum_long_lev_mult 0.5 — every momentum LONG 20× → 10× (today_size_rule +ML_LEV);
    # same 37 rows, every one traded at 20× → $ halves: ML $2612 -> $1306. MS / FLIP unchanged.
    # v23 (2026-10-14, master 10-14a, DECISION_LOG 289): momentum_long_lev_mult 0.5 → 0.05 — every momentum LONG 20× → 1× (no 2.0-lev
    # cell among the 37); same 37 rows, $ ÷ 20 vs as-traded (÷ 10 vs v22): ML $1306 -> $131. MS / FLIP unchanged.
    # v24 2026-11-11 (DECISION_LOG 527 re-freeze): the mega-cap long block went OFF on 11-09 (DL 506, long_megacap_rank_max 10 → 0) → 4 top-10
    # momentum longs re-admitted: 37 / $131 → 41 / $127 (the screen was not re-frozen at DL 506; MS / FLIP anchors unchanged)
    assert len(ml) == 41 and round(ml_net) == 127, f"FAIL: MOM-long {len(ml)}/${ml_net:.0f} != 41/$127 (v24: mega-cap block off, DL 506 · 1.5× UNMATCHED + sprint de-mux + 1× momentum longs) — screen wrong, NOT freezing"
    # v15 (2026-09-18): momentum_short_pair_vol_max 1.0 -> 0.86 screens 5 more mom-shorts (MS 19/$794 -> 14/$756).
    # v19 (2026-10-06): the 3 W1+W2+W1 shorts still priced at 2× re-price to 1× (cell de-muxed 2026-07-30; SOL −$47→−$24 ·
    # JUP +$186→+$93 · JTO +$46→+$23): MS $756 -> $664.
    # v20 (2026-10-06, master 10-06c): the shared rule also strips the cell LEVERAGE multiplier — SOL 06-18 W2+W1 short traded 2× at 30×
    # (cell lev 1.5) → today 1× at 20×: −$23.63 → −$15.75. MS $664 -> $672.
    assert len(ms) == 14 and round(ms_net) == 672, f"FAIL: MOM-short {len(ms)}/${ms_net:.0f} != 14/$672 (v20; W2+W1 short at 1× inv and lev) — NOT freezing"
    fl = agg.get('FLIP_SHORT', [])
    fl_net = sum(pnl_current(x) for x in fl)
    # v11 (2026-07-07 era, operator: "we block with fundaments"): SLOPEUP admit REVERTED to hard
    # block (admit_mult=0) <1 day after ship — the un-block rested on ONE flawed pillar (13/18
    # phantoms from a single bear Monday, not net-admissible) vs the block's three. FLIP returns
    # to the core-only cohort. Rewritten revert gate lives in CURRENT_STATE.
    # v12 (Jul 8): BTC trend-gap depth gate (flip_short_btc_trend_gap_min=-0.22) screens 12 more flips (42%WR/-$244)
    # v21 (2026-10-08, master 10-08b, DECISION_LOG 252): FAN flips priced at registry lev 0.5 = 10× (today_size_rule FLIP_FAN_LEV) —
    # same 31 rows, every one traded at 20× → $ halves: FLIP $692 -> $346. ML/MS unchanged.
    assert len(fl) == 31 and round(fl_net) == 346, f"FAIL: FLIP-short {len(fl)}/${fl_net:.0f} != 31/$346 (v21: FAN at 10×) — trend-gap gate off? de-mux? NOT freezing"
    print(f"\n✅ VALIDATION PASSED (v24: ML 41/$127 + MS 14/$672 + FLIP 31/$346 + 0 pair-vol survivors). Freezing.")
    # freeze — add a today's-sizing P&L column so downstream analysis uses current-sizing $ directly
    cols = list(rows[0].keys()) + ['screen_sleeve', 'pnl_current_sizing']
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in kept:
            r['pnl_current_sizing'] = round(pnl_current(r), 4)
            w.writerow(r)
    print(f"Wrote {len(kept)} screened rows -> {OUT}")

if __name__ == '__main__':
    main()
