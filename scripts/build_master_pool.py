#!/usr/bin/env python3
"""
build_master_pool.py — the MASTER cross-era pool with the current stack applied (Aug-10 2026).

Merges the three canonical era pools into ONE file with stack columns, so every
cross-era analysis starts from the same screened source instead of re-deriving
the gate logic inline (the error class behind the d6 double-count incident).

  era          BASE (screened Jun-17→Jul-10) / B1 (Jul-11→31 anchor) / B2 (Jul-31→Aug-10) /
               B3 (Aug-11→24) / B4 (Aug-24→26 first live) / B5 (Aug-26→27) / B<n> auto-discovered
               from reports/BASELINE<n>_*.csv for n ≥ 6 (archive each batch there at its pre-reset export)
  is_probe     *_PROBE cell fires (headline tables exclude these — full-size-only rule) · ⚠ FRENZY_WILLY_HT = True in every era but B28 / B29 (full size there, DL 811 / 873): read HT by entry_strategy
               ⚠ B28 FLATBASE / NOSPOT rows are kept but switched off today: size_note has SLEEVE_OFF — leave them out of today's totals
  is_door      NONEXP_CALM3D fires
  size_note    10-08b: 'traded_Nx→Mx' = a sleeve fill priced at today's leverage it did NOT trade at (B18 BEARRUN 1× probes → 5×) — show on a separate line in full-size tables
  stack_keep   would TODAY'S entry stack admit this trade?
  stack_block_reason  first gate that catches it (overlap audits: group by this)
  stack_pnl    CF-adjusted P&L for kept trades (arm re-exit, sprint de-mux) — APPROXIMATION
  stack_pct    P&L % under today's rules for kept trades (NaN when not kept): path CFs + FRENZY +TP move it, size
               re-prices never do — read pct from here, never from a stack_pnl / pnl ratio
  stack_version  regenerate after EVERY filter ship: ./venv/bin/python scripts/build_master_pool.py

Raw pools stay untouched (ground truth). stack_keep is exact (entry gates);
stack_pnl layers mechanism counterfactuals — analyses must say which they used.
"""
import warnings; warnings.filterwarnings('ignore')
import json
import os
import re
import pandas as pd, numpy as np
from datetime import datetime

# 🛑 10-19 (DECISION_LOG 317, dual review) — NOT re-priced, STACK_VERSION unchanged (the build output did not change): FRENZY_LONG fills opened
# before the DL 317 deploy traded the −3 stop and later ones the −4 stop (frenzy_long_stop_pct) — stack_pct is AS TRADED for both, so LONG
# master stats MUST be read split by entry_frenzy_stop_pct (NULL / 3 = −3 era · 4 = −4 era); the −4 counterfactual on −3-era fills lives in
# scripts/scout_long_stop4.py, never in this stack.
STACK_VERSION = "2026-12-31a"  # 12-31a (DECISION_LOG 873): + B29 (LIVE 2026-12-22 → 12-31, 39 bot fills + 20 MANUAL exempt), B28 re-priced on every rule shipped up to 12-31 (DL 829 / 832 / 835 / 838 / 848 / 849 / 850 / 853 / 868), older HT fills on today's HT exit (+6 / −4 / 24 h) + DL 850. Previous: "2026-12-22a"  # 12-22a (DECISION_LOG 811): + B28 (PAPER 2026-11-18 → 12-22, 205 bot fills) on today's filters, exits and sizes from reports/B28_TODAY_STACK_CF.csv; older eras keep their 11-17a prices (HT there still on the V2b exit). Previous: "2026-11-17a"  # 11-17a (DECISION_LOG 576): B27 archived (BASELINE27_batch1114-1117_LIVE — the first real-money batch, 29 bot fills · −$3,091; 11 MANUAL exempt) + the watch-line filters read their LIVE switch from trading_config.json (LITE_BTC_RSI_HOT off since DL 570 → its rows return). Previous: "2026-11-16a"  # 11-16a (DECISION_LOG 568, operator "re price the master batch please"): 🎯 FAN flips (FLIP:FAN_RATIO_GATE) priced at TODAY's FAN exit (DL 563: resting maker TP net +0.5 %, stop −max(0.70, min(1.5 × ATR, 1.20)), 180-min close, no trail) from their own 1m path (scripts/build_fan_flip_tp_cf.py → reports/FAN_FLIP_TP05_CF.csv, FAN_EXIT_FROZEN; live stops keep their real fill, a walk stop the trail never reached books its line − 0.05; path CF tag CF_FAN_TP05) + the ARMED filters shipped since 11-14a applied on each fill's stamps: DL 554 LITE_BTC_RSI_HOT · 555 ML_WEAK_RESCUE · 556 LITE_WEAK_HOLD · 559 ML_WEAK_MARKET + ML_FADING_QUIET · 561 MS_REGIME_ENDS (BTC 1 d EMA50 / EMA200 on closed daily bars). Size unchanged (frozen sleeve sizes as 11-14a). Previous: "2026-11-14a"  # 11-14a (DECISION_LOG 549): B26 archived (BASELINE26_batch1111-1114, the last PAPER batch before go-live) + 🔺 FLATBASE_HIGHER_HIGH (DL 540) applied to pre-filter Flatbase fills from reports/FLATBASE_HH_CF.csv (ARK 10-24 · LIGHT 10-24 · BARD 11-13 refused). Size: frozen sleeve sizes NOT re-based to the DL 533 / 545 steps (% columns are size-free; $ columns keep the 11-11a sizes). Previous: "2026-11-11a"  # 11-11a (DECISION_LOG 527): B25 archived (BASELINE25_batch1023-1111) + FLATBASE on FB_CONFIRM + +5 / −10 (reports/FLATBASE_CONFIRM_CF.csv) + FRENZY_LONG −4 fills on −3 + 🧱 the ARMED WATCH-LINE FILTERS (services/watch_filters.py: WILLY GAP + FAILED_SPIKE · HT FAILED_SPIKE · RETRY_BTC1H · LITE_BTC_EMA20_DOWN · LONG_WEAK_FRENZY · fade OBS-F1 · ML_MKT_HOT + ML_BULL90) on each fill's stamps; FRENZY_LONG on −3 (DL 524). Previous: "2026-11-10b"  # 11-10b (DECISION_LOG 521, replay diagnosis): 🌊 a REARM Bull-Run fill is kept only if a GREEN episode on TODAY's door bar (r72 10/8 · above 56/53 · eff 0.10/0.095, rebuilt from the BTC 5m cache) ended ≤ 48 h before it — the 09-20/21 REARM fills followed a GREEN that ran on the old 5/4 bar → BULLRUN_REARM_NO_GREEN; Bull-Run kept 24 → 10 (90 % · +$2,426, all GREEN, Aug 21–22). Prior 2026-11-10a — 11-10a (DECISION_LOG 518, operator): 🌊 BULLRUN_LONG screened by today's FULL Bull-Run gate chain (bullrun_stack_block: GREEN door r72 / eff, off-24h, BTC EMA13, BTC 1h slope, breadth, REARM entry age from the log-derived door episodes, PVR, dislocation; v1 pre-gate fills out) — was the pair blacklist only: kept 102 → 24 (92 % · +$3,378, DL 104's count); + SPIKE_BOUNCE / SPIKE_CHASE switched off (8 + 1 rows, the same audit); entry-gate only, stack_pct of kept rows unchanged. Prior 2026-11-06a — 11-06a (DECISION_LOG 487, operator): WILLY at HALF size — frenzy_willy_invest_mult 1.0 → 0.5 at the same 5× (size-only: stack_pnl halves on WILLY rows, stack_pct unchanged; HT pool rows stay at traded size). Prior 2026-10-31a — 10-31a (DECISION_LOG 425, operator): WILLY at 5× (frenzy_willy_lev_mult 0.5 → 0.25; live HT follows it, HT pool rows stay at traded size, none in the pool yet), size-only: stack_pnl moves, stack_pct unchanged. Prior 10-30a — 10-30a (DECISION_LOG 420, operator): LITE C reverted, every LITE / RETRY fill on +3 / −3; fills really closed at +2 re-priced by reports/LITE_C_REVERT_CF.csv. Prior 10-27a — 10-27a (DECISION_LOG 396, operator "go with 0.4"): ⚡📏 SURGE_LONG at 8× — SLEEVE_SIZE_FROZEN surge_long_lev_mult 1.0 → 0.4 (size-only: stack_pnl moves, stack_pct unchanged): B22 STRK 20× → 8× (× 0.4) · B23 AGT / GTC 10× → 8× (× 0.8; their 10× was a bracket leverage cut, stamp 0 → leverage leg only). Still NOT re-priced: Bear-Run size 0.2 invest (360); FLATBASE_SHORT (348) as traded. Prior 10-26a — 10-26a (DECISION_LOG 377): 🎲 FRENZY_WILLY / FRENZY_WILLY_HT re-priced at the LIVE V2b exit (DECISION_LOG 356 → 358) — WILLY_EXIT_FROZEN "V2b:T=max(1.25,min(8,net@H*0.99))/-4/90/late30@+0.25/rtp/nofloor": per-fill target T = the engine's frenzy_willy_high_target on the spike high H (stamp entry_frenzy_willy_spike_high / the stamped T since DL 356; older fills H rebuilt from the 5m / 1m / tick caches exactly like frenzy_walk's peak — 9 / 9 stamped H and 14 / 14 stamped T reproduced exactly), resting maker TP at T, −4 throughout, late +0.25 after 30 min for every trade, 90 cap, no floor (scripts/build_willy_exit_cf.py, scout_willy_exit_v2.walk_v2); WILLY_HT rows (0 in the master today) priced from the same CF at their as-traded quarter size. Moves 18 of 38 kept WILLY rows (stack_pct / stack_pnl only; nothing else): FRENZY_WILLY pre-356 → V2b 38 · 84 % → 82 % · +0.31 → +0.71 %/fill · +$863 → +$1,538 (B19 +0.73 → +0.80 · B20 −0.51 → +1.67 · B21 +1.25 → +1.22 · B22 −0.19 → +0.01 · B23 −0.02 → −0.05 · B24 +1.25 → +4.34 %/fill; in-sample, 30–50 % haircut); INIT 10-23 +1.25 → +7.42 (booked +1.06 under the V2 floor). 0 unpriced (ICNT 10-16 has no H but stops before +1.25 → T-invariant). SCREENED_BASELINE unchanged. Still NOT re-priced: Bear-Run size 0.2 invest (360); FLATBASE_SHORT (348) as traded (own sleeve). Prior 10-25a — 10-25a (+ B24 archived: fills 10-23 04:00 → 10-23 16:30 UTC, 4 bot fills + 0 MANUAL — the 10-23 LIVE batch saved without the operator's app trades, export → reports/BASELINE24_batch1023_LIVE_orders.csv; its WILLY fills re-walked in WILLY_EXIT_CF.csv). ⚠ NOT re-priced to rules shipped since 10-21b: FRENZY_WILLY / WILLY_HT are still priced at the pre-356 exit (+1.25 / −4 / 90 / late 30 @ +0.25) — the live V2b exit (DECISION_LOG 356 → 358: target just below the spike high, stored per order, no floor) is NOT modelled; Bear-Run size 0.2 invest (360) not applied; FLATBASE_SHORT (348) fills kept as traded (own sleeve). Prior 10-21b — 10-21b (operator-approved fix): 🪜 re-prices respect the EXCHANGE LEVERAGE BRACKET each fill traded under — bracket_cap_scale / today_size_rule_row (ONE rule, shared with screen_pool.pnl_current): a re-price never exceeds entry_bracket_max_leverage (≤ the as-traded leverage when bracket_capped) and clips the notional ONLY where entry_bracket_cap_notional is the tier cap for the leverage being priced (a stamp of 0 / NaN = a leverage cut, the lower tier never stamped → leverage leg only); unstamped pre-Oct-1 fills = no cap (unknown limits, documented). Moves 7 kept rows, size_note +BRACKET_CAP: B23 SURGE_LONG AGT 10-18 / GTC 10-19 (priced 20× on 10×-max pairs → 10×, $319.95 → $159.98 / $191.44 → $95.72) and 5 SPIKE_FADE fills B16–B18 (AZTEC / PARTI / VTHO / ZRX / BRETT) whose CF_FADE_CAP05 bigger ticket sat above the tier cap at their own leverage (clipped to it); non-probe kept $6,485.28 → $6,184.30. · fade late-arm settings now frozen as FADE_LATE_ARM_AFTER_MIN_FROZEN / _PEAK_FROZEN (15 / 0.30, pinned to trading_config.json by a test; no pricing change). Prior 10-21a — 10-21a (+ B23 archived — the SECOND LIVE batch: fills Oct-16 19:58 → Oct-20 22:10 UTC, 40 bot fills + 24 MANUAL (MANUAL_EXEMPT), export scalpars_orders_live_2026-10-21_02-14-46 → reports/BASELINE23_batch1016-1020_LIVE_orders.csv, journal beside it; its WILLY fills re-walked in WILLY_EXIT_CF.csv — ICNT 10-20 18:10 unresolved (no path cache) → as traded). No rule change since 10-19a re-prices: DL 316 retry = LITE exit (as traded), DL 317 LONG −4 as traded, DL 318–328 plumbing / UI / manual tools. Prior 10-19a — 10-19a (DECISION_LOG 309, operator "set frenzy lite back to 8x"): FRENZY_LITE lev 0.5 → 0.4 (10× → 8×) in SLEEVE_SIZE_FROZEN — size-only (stack_pnl × 0.8 on LITE rows, stack_pct unchanged). Prior 10-16a — 10-16a (+ B22 archived — the FIRST LIVE batch: go-live 2026-10-14 18:36:30 UTC, 22 live bot fills Oct-14 21:40 → Oct-16 11:58, export scalpars_orders_live_2026-10-16_19-07-25 → reports/BASELINE22_batch1014-1016_LIVE_orders.csv; 0 paper fills between B21's last fill (Oct-14 15:55) and the go-live — the mode-agnostic decisions journal shows no OPEN in that gap; the journal export BASELINE22_*_LIVE_decisions.csv is not an orders archive (discover_eras skips *_decisions*)) · brings the stack up to the live rules shipped since 10-14b (DECISION_LOG 296 / 297 / 298 / 301): ① FRENZY_WILLY exit re-walked with the ⏰ late TP (297: from minute 30 the TP line is +0.25) and the 🎯 resting maker TP (296: a TP books EXACTLY the line, not the first print through it) — scripts/build_willy_exit_cf.py → reports/WILLY_EXIT_CF.csv (scout_willy_timecap.evaluate_late book="live"), WILLY_EXIT_FROZEN "+1.25/-4/90/late30@+0.25/rtp" · ② FRENZY_LITE priced at ITS LITE-C take profit (301): +3 when entry_frenzy_vol_mult ≥ 20 ∧ entry_btc_1h_slope > 0, else +2 (a missing stamp → +2, the engine's fail-to-lower; services.frenzy.frenzy_lite_c_tp on the frozen values below) — a recorded net peak ≥ the row's TP books it (same first-touch assumption as 10-08a / 10-12d), below it the as-traded pct · ③ LITE resting TP (296): no pricing change — the master already books a LITE TP exactly at the line · ④ momentum LONG 5× at 0.2 margin (298): size-only, the SAME notional as 1× at the full margin → momentum_long_traded_lev (momentum_long_ref_leverage stamp / post-298 fallback) keeps $ = the 1× price; MOMENTUM_LONG_LEV_FROZEN stays 0.05 · nothing else in DECISION_LOG 292–306 changes what the bot takes or how it exits (292–295 go-live plumbing / shadows; 299 / 300 / 302 / 305 observe lines; 303 / 304 / 306 research). Prior 10-14b — 2026-10-14b  # (+ B21 archived: Oct-13 05:45 → Oct-14 15:55, 17 bot fills, export 2026-10-14 17-24-40; its 2 WILLY fills re-walked in WILLY_EXIT_CF.csv) · 10-14b (DECISION_LOG 291, operator-approved): FRENZY_WIDE switched OFF (frenzy_wide_enabled false) — every FRENZY_WIDE fill refused FRENZY_WIDE_OFF (mirrors SURGE_SHORT_OFF; a blacklisted pair keeps its blacklist reason); FRENZY_LONG stays ON at blocker size. Prior 10-14a — 10-14a (DECISION_LOG 289, operator-approved): FRENZY_LONG / FRENZY_WIDE at BLOCKER size — LONG lev 0.1 → 0.05 (2× → 1×) and invest 1.0 → 0.2, WIDE invest 1.0 → 0.2 (lev 0.05 = 1× unchanged) — SLEEVE_SIZE_FROZEN; MOMENTUM LONG fills at momentum_long_lev_mult 0.05 (MOMENTUM_LONG_LEV_FROZEN 0.5 → 0.05: a 20× long → 1×, a 2.0-lev cell → 2×, a 1× probe stays 1×). Size-only (stack_pct unchanged); the engine's $100 min-investment floor is NOT modelled here (0.2 × as-traded base; a fill whose 0.2 margin fell below $100 is under-priced). Prior 10-13a — 10-13a (DECISION_LOG 286, operator rollback): FRENZY_LONG lev 0.5 → 0.1 (~2×, strong bump 0) and FRENZY_WIDE 0.5 → 0.05 (~1×) — the DL 280 sizes; TP +1.5 and LITE / WILLY unchanged. Prior 10-12e — 10-12e (DECISION_LOG 284, operator "keep LITE TP in 3%"): FRENZY_LITE priced at its OWN +3 take profit (FRENZY_LITE_TP_FROZEN 3.0 = frenzy_lite_tp_pct) — LONG / WIDE stay +1.5; nothing else moves. Prior 10-12d — 10-12d (+ B20 archived: Oct-12 05:08 → 15:15, 12 bot fills, export 18-02-13; its WILLY fills re-walked in WILLY_EXIT_CF.csv) · 10-12d (DECISION_LOG 283, operator declared override "Ship all as asked"): FRENZY_LONG / WIDE / LITE priced at TODAY's FIXED +1.5 / −3 exit (FRENZY_TP_FROZEN 3.0 → 1.5: a recorded net peak ≥ +1.5 books +1.5 — same first-touch assumption as 10-08a; peak < +1.5 keeps the as-traded pct) and TODAY's size — lev 0.5 = 10× for all three (SLEEVE_SIZE_FROZEN; LONG was 0.1 = 2×, WIDE 0.05 = 1×, LITE 0.4 = 8×) · MOMENTUM LONG fills at TODAY's momentum_long_lev_mult 0.5 (MOMENTUM_LONG_LEV_FROZEN, in the shared today_size_rule → screen_pool pnl_current too): leverage → max(1, round(20 × today's cell lev × 0.5)), held at the fill's own leverage when that was already lower (a bracket / schedule cap, or a fill that traded under the factor) — a 20× long's $ halves, a 1× probe stays 1×; tag +ML_LEV. Prior 10-12c — 10-12c (DECISION_LOG 282): B19 archived (Oct-8 18:30 → Oct-12 03:33, 51 bot fills, export 03-33-22) and every FRENZY_WILLY fill priced at TODAY's WILLY exit (+1.25 / −4 / 90) re-walked on its own path (reports/WILLY_EXIT_CF.csv) at today's 10× · FRENZY rows re-levered to today's size carry size_note traded_Nx→Mx. Prior 10-12b — 10-12b (DECISION_LOG 280, operator): FRENZY_LONG lev 0.32 → 0.1 (~2×) with the strong bump off (0), FRENZY_WIDE 0.2 → 0.05 (~1×), FRENZY_WILLY 1.0 → 0.5 (10×) — SLEEVE_SIZE_FROZEN; WILLY exit (+1.25 / −4 / 90, DL 281) is path-dependent and NOT re-priced here (master holds no WILLY row). Prior 10-12a — 10-12a (DECISION_LOG 277, operator declared override): FRENZY_LITE priced at TODAY's size — lev 0.4 (~8×, was 0.32 ~6×), invest 1.0 (SLEEVE_SIZE_FROZEN); every other rule as 10-08c. Prior 10-08c — 10-08c (SPIKE_FADE recall trace §E): FADE_FRESHBREAK on pre-ship fades (opened < FADE_FB_SHIP_UTC) judged on the engine's own rsi_prev1 rebuilt from the 5m kline cache (fade_fb_recompute: 99 closed bars + forming close = entry_price, bar anchored by the fill's own rsi_prev2 stamp; scanner path _spike_rsi12, top-50 hook ta RSI; pgap = stamp G) instead of the rsi_prev2 stamp proxy (kept only as the unanchored fallback) — the proxy kept fades the live gate refuses and refused fades it admits · today's pair blacklists applied on every era (stack_pair_blacklist_reason: global pair_blacklist for every bot sleeve, no_trade_pairs for SPIKE_FADE / FRENZY / SURGE, the sleeve lists for BULLRUN / BEARRUN / SURGE / FRENZY; frozen here, pinned to trading_config.json by tests/test_master_fade_screen.py). Prior 10-08b — 10-08b (DECISION_LOG 252, operator): TODAY's sizing — FAN flips (FLIP:FAN_RATIO_GATE) at registry lev 0.5 = 10× (today_size_rule FLIP_FAN_LEV: as-traded size → 1×, leverage → min(10, the as-traded bracket/schedule cap when one bound) — 20× rows' $ halve, the 10×-bracket-capped BTW 10-06 row is unchanged) · BEARRUN_SHORT at lev 0.25 = 5× (operator declared override; its fills priced at 5× and no longer PROBE_EXEMPT — is_probe follows TODAY's frozen lev, a 1× probe only while bearrun_lev_mult ≤ 0.05) · B18 archived (Oct-6→Oct-8). Prior 10-08a — 10-08a (DECISION_LOG 250, operator declared overrides): FRENZY sleeve fills (LONG / WIDE / LITE, every era) priced at TODAY's FIXED +3 / −3 exit — a fill whose recorded peak_pnl (net, the TP's own basis) reached +3 books +3 (ASSUMPTION: the +3 TP fills first, at the line; a fill live-stopped at −3 before touching +3 never has peak ≥ 3 and stays as traded; 12 h-cap / other closes below +3 keep their actual) — replaces the 10-06d lock pricing · WIDE hold-green ATR cap 2.5 → 3.0 (frenzy_max_atr_pct 3.0; the builder replays no FRENZY_LONG ATR gate — every master FRENZY_LONG fill had ATR ≤ 2.5, and refusals 2.5–3.0 are not in the pool) · FRENZY_BEARISH_DAY: FRENZY / WIDE / LITE fills with entry_btc_1d_ret_pct < 0 ∧ entry_btc_trend_gap_pct < 0 refused (services.frenzy.frenzy_bearish_day; unreadable = kept, fail-open like the engine; judged after hold-green like the engine's last gate, before the chop-burst pass). Prior 10-06d — 10-06d: B17 archived (Oct-3→Oct-6) · FRENZY sleeve fills opened before the live lock (DECISION_LOG 205, deploy 2026-10-05 15:49) priced with the lock — peak ≥ +3 books max(min(+2, +3), peak − 2) — instead of the retired fixed +3 TP (later fills keep their real pct) · FRENZY_WIDE hold-green rule (DECISION_LOG 231) replayed with the engine's own function before the chop-burst pass (streak: stamp entry_frenzy_above_streak, else reports/WIDE_STREAK_REBUILD.csv, else refused = fail-closed) (DECISION_LOG 234). Prior 10-06c — 10-06c: TODAY's cell sizing = ONE pure rule, today_size_scale() (DECISION_LOG 233), shared with scripts/screen_pool.py pnl_current — closes the two gaps vs the engine: W2+W1 momentum shorts 2× → 1× (cell de-muxed 2026-07-30; every SHORT pattern cell is 1× today) and UNMATCHED longs at pair-vol ratio ≥ 0.90 → 1× (the Jul-10 crowded-entry de-mux; was 1.5× here, the "pre-Jul-10 gap"). The rule also strips the cell LEVERAGE multiplier (SOL 06-18 W2+W1 short traded 2× at 30× → 1× at 20×) and applies to the unrounded P&L (single rounding: 21 rows move ±$0.01). The crowd-sprint de-mux moved from the first pass to the final re-price (an ARM040 row in a sprint window now de-muxes too; stack_pct untouched; a re-sized path-CF row folds the factor into stack_ticket_scale so stack_pnl / scale / notional stays its pct). Non-probe kept $7,583.59 → $7,458.50. Prior 10-06b — 10-06b: NONEXP_CALM3D door 2× → 1× (its cell verdict fired: fresh 2× fires since Sep-23 net-negative; operator, DECISION_LOG 225): kept CALM3D rows above 1× re-priced stack_pnl ÷ cell multiplier (size-only; stack_pct unchanged). Prior 10-06a — 10-06a: FLIP short 2× cells NEGDI15 + TG_SHALLOW → 1× (NEGDI15's own revert gate fired, TG_SHALLOW ✗ HARMFUL on real fills; operator, DECISION_LOG 220): every kept FLIP row above 1× (the tagged cells + one pre-tag June ×2 BASE row) re-priced stack_pnl ÷ cell multiplier — no flip cell sizes above 1× today. Prior 10-05b — 10-05b: LONG_HEAT_BLOCK re-scope REVERTED to the Sep-18 3-leg rule (BTC slope ≥ 0.07 ∧ BTC RSI prev ≥ 64 ∧ bull ≥ 80, washed-out exempt; DECISION_LOG 208 — the re-scope's pre-committed gate fired). Prior 10-05a — 10-05a: UNMATCHED momentum-long cell 2× → 1.5× (and the quiet boost 2 → 1.5; operator, DECISION_LOG 206): kept UNMATCHED longs above 1.5× re-priced × 1.5 / cell multiplier (CALM3D door unchanged at 2×; rows the sprint de-mux already set to 1× are left at 1×; known pre-Jul-10 gap: PVR ≥ 0.90 rows are not de-muxed to 1×). The FRENZY lock-then-trail exit (205) is path-dependent → NOT re-priced (kept at the +3 TP pricing; forward read = scout FRENZY_LOCK gate). Prior 10-04b — 10-04b: LONG_CHOP_BURST — MOMENTUM longs refused when BTC eff72 ≤ 0.007 (live stamp entry_btc_eff72, else the validated 864-bar rebuild from the k5m_full BTC cache) AND another kept non-probe non-MANUAL bot fill of the same era opened 0…120 s earlier (sub-line A; operator ARMED override, DECISION_LOG 201; rule = engine long_chop_burst_block). Prior 10-04a — 10-04a: SURGE_SHORT_OFF (surge_short_enabled false) + sleeve fills (FRENZY / WIDE / SURGE_LONG / BEARRUN) re-priced at today's size and the FRENZY +3 TP (DECISION_LOG 200). Prior 10-03a — 10-03a: FRENZY_LONG / FRENZY_WIDE tagged FRENZY_SLEEVE (own-sleeve observation, never a momentum row; before this a FRENZY fill fell into the momentum-long gates). Prior 10-01b — 10-01b: EVERY kept capped fade re-priced at the 0.5 % ticket (+ stack_ticket_scale column; DECISION_LOG 168). 10-01a: CF_FADE_CAP05 — kept fades on pairs ≥ $10M throttled by the old 0.1 % cap re-priced at min(desired, 0.5 % × vol) (DECISION_LOG 165/167; 3 rows). Prior 09-29b — b: FADE_LAGGARD — SPIKE_FADE refused when pair daily Wilder −DI(14) > 16.1 AND BTC 4h EMA50/EMA200 gap > 0 (laggard squeeze; operator ARMED override at master N=10 on 295 backtest fills, DECISION_LOG 128; rule = indicators.fade_laggard_block; inputs = stamps entry_pair_1d_ndi / entry_btc_4h_ema50_200_gap_pct, else the closed-bar feature factory from k5m_full). Prior: "2026-09-29a"  # a: LONG_RSI_MOM_LOADX — momentum longs (unmatched + doors) refused when RSI(12) < RSI two candles ago AND pair ADX < long_rsi_momentum_adx_max (21; declared override at master N=10, DECISION_LOG 126; rule = indicators.rsi_mom_loadx_block; stamps entry_rsi / entry_rsi_prev (= rsi_prev2) / entry_adx). Prior: "2026-09-27b"  # b: CALM3D_BTC_ATR_MIN — NONEXP_CALM3D door longs refused at BTC 5m ATR% < 0.08 (dead tape; operator ARMED override, DECISION_LOG 118; rule = engine calm3d_btc_atr_floor_block). Prior: "2026-09-27a"  # a: FADE_FRESHBREAK stamp proxy applied to PRE-SHIP fills only (opened < 2026-08-10T13:48:19 UTC, commit a10a879) — the live gate reads RSI(12) rsi_prev1 at trigger, the stamp entry_rsi_prev is rsi_prev2, so post-ship fills (which already passed the live gate) were wrongly removed (6 winners, Sep-27 audit). Prior: 2026-09-25c # c: LONG_HEAT_BLOCK re-scoped to bull breadth ≥85 only (BTC slope/RSI legs off, washed-out exemption kept; declared override, DECISION_LOG 116). Prior: 2026-09-25b # b: MOM_SHORT_C1_REGIME — C1 momentum shorts refused when BTC is STRONG_BEAR (operator ARMED override, DECISION_LOG 114; rule = engine mom_short_c1_regime_block). Prior: 2026-09-25a # a: FLIP_FAN_WEAK_BOUNCE — FAN flip-shorts refused when pair EMA13−EMA50 gap < 0 AND EMA20 slope < 0.15 (operator ARMED override at N=8, DECISION_LOG 113; rule = engine flip_fan_weak_bounce); B12 snapshot as-of 09-25. Prior: 2026-09-24b # b: FADE_BRSI 45→50 — the Aug-5 ceiling's own pre-committed revert fired (DECISION_LOG 112); label FADE_BRSI45→FADE_BRSI50. Prior: 2026-09-24a # a: CF_FADE_LATE_ARM — SPIKE_FADE never armed, open past 15 min, peak after 15 in [0.30,0.40) → re-priced to the late trail floor (stamps-only, optimistic: exposed late winners not repriced; DECISION_LOG 111). Prior: 2026-09-23a # a: LONG_MEGACAP_BLOCK — momentum longs (unmatched + doors) refused at raw eligible-universe rank ≤ 10 (operator override at N=10, DECISION_LOG 110; rule = engine long_megacap_block). Prior: 2026-09-18b # b: LONG_HEAT_BLOCK — momentum longs (unmatched + doors) refused at BTC slope≥0.07 ∧ BTC RSI prev≥64 ∧ bull≥80 unless BTC ≤−10% vs its 30d high (DECISION_LOG Sep-18 (70); rule = engine long_heat_eval, 30d reading = stamped column else reports/btc_off30d_hourly.csv); era B8 (Sep 16-18) added. Prior: 2026-09-18a # a: MOM_SHORT_PAIRVOL — momentum shorts blocked at pair-vol ratio ≥ 0.86 (ceiling tightened 1.0→0.86, DECISION_LOG Sep-18 (68)). Prior: 2026-09-16a # a: FLIP_FAN_BTC_EMA13 — FAN_RATIO_GATE shorts blocked when BTC dist-EMA13 > -0.08 (Aug-23 live gate, builder gap caught Sep-16). Prior: 2026-09-15a # a: gate 60 BEARRUN_SHORT — 1× probe fills PROBE_EXEMPT, armed fills own-sleeve label (never MOM-short). Prior: 2026-09-14a # a: FADE_MAXVOL — SPIKE_FADE blocked at 24h vol ≥ $20M (Sep-14 operator override, DECISION_LOG 55); engine tests it FIRST among the fade gates. Prior: 2026-08-16a # a: FAKE_BULL_GUARD gate REMOVED (guard reverted by locked gate 47 after forward refutation — 12-block replay 6W/6L). Restores the 2026-08-10c keep-set. NOTE: cap35 (8108a60) is EXIT-side and path-dependent — stack_pnl deliberately NOT re-priced for it (floor-bound CF is optimistic; forward accounting = bound='cap' tallies).
WIDE_HG_STREAK_FROZEN, WIDE_HG_MAX_ATR_FROZEN = 12.0, 3.0   # frenzy_wide_hold_green_streak (231) / frenzy_max_atr_pct — 2.5 at the 231 ship, 3.0 since 10-08a (DECISION_LOG 250; pinned by tests)
WIDE_HG_MAX_ATR_PRE_1008 = 2.5                               # 10-08a (deep review): the cap in force BEFORE the raise
FRENZY_ATR30_FROM = "2026-10-09T00:00:00"                    # 10-08a: fills opened from here are judged at 3.0. CONSERVATIVE (≥ the Oct-8 deploy, push
#   pending): a WIDE fill in between is judged at 2.5. Pin it to the deploy (push + 10 min) at the next archive. (No master fill is that late today.)
FRENZY_LITE_TP_FROZEN = 3.0                                  # 10-12e (DECISION_LOG 284): FRENZY_LITE's own TP (frenzy_lite_tp_pct 3.0; > 0 overrides FRENZY_TP_FROZEN for LITE)
# 🎯 10-16a (DECISION_LOG 301) LITE C, FROZEN with STACK_VERSION (tests/test_master_lite_c.py pins them to trading_config.json): a LITE fill runs
# FRENZY_LITE_TP_FROZEN inside the zone (vol mult ≥ 20 ∧ BTC 1h slope > 0), else FRENZY_LITE_C_TP_FROZEN.
FRENZY_LITE_C_ENABLED_FROZEN, FRENZY_LITE_C_VOL_FROZEN, FRENZY_LITE_C_SLOPE_FROZEN, FRENZY_LITE_C_TP_FROZEN = False, 20.0, 0.0, 2.0   # False since 10-30a (DL 420)
FRENZY_TP_FROZEN = 1.5                                       # 10-12d (DECISION_LOG 283): the live fixed take profit (frenzy_tp_pct 1.5, lock off); 3.0 from 10-08a to 10-12c
FRENZY_LOCK_LIVE_FROM = "2026-10-05T15:49"   # RETIRED 10-08a (fixed TP back, every era priced the same) — kept for the record. 10-06c: the live lock (DECISION_LOG 205) deploy 8743989 — fills opened later already carry its exit
G = 'entry_pair_ema20_ema50_gap_pct'   # holds EMA13-50 (known misnomer — do not rename)

# 🧯 FADE_FRESHBREAK stamp-proxy scope (Sep-27). The live gate reads the RSI(12) of the candle BEFORE the trigger
# (rsi_prev1 — the base the spike launched from: scanner = hand-rolled Wilder `_spike_rsi12`, top-50 hook =
# indicators['rsi_prev1']); the order stamp `entry_rsi_prev` is ta-RSI rsi_prev2, one bar earlier. pgap has the same
# source in both (EMA13/EMA50 of the trigger-cycle indicators). A fill opened after the gate shipped already passed the
# real gate, so re-screening it on the wrong bar can only remove a live-admitted fade (6 winners, Sep-27 audit).
# Pre-ship fills have no rsi_prev1 stamp → the rsi_prev2 proxy is the best available (approximate, kept as-is).
# ⚠ Valid only while the live thresholds equal the shipped ones — a retune means fills opened under the old values need
# re-screening (tests/test_fade_freshbreak_scope.py pins these to trading_config.json, so a retune fails the suite).
FADE_FB_SHIP_UTC = "2026-08-10T13:48:19"   # commit a10a879 (10:48:19 −03). Last pre-ship fade 08-10 10:04, none until the
                                           # B3 reset → ≥3h buffer, so commit-vs-deploy lag / tz cannot misplace a fill
FADE_FB_RSI_PREV_MIN, FADE_FB_PGAP_MIN = 44.0, -0.40   # live spike_fade_fb_rsi_prev_min / spike_fade_fb_pgap_min
FADE_LAG_SHIP_UTC = "2026-09-29T20:30:00"   # 🪤 fade laggard gate ship (stamps exist on every fade fill opened after this)


FRENZY3 = ("FRENZY_LONG", "FRENZY_WIDE", "FRENZY_LITE") + ("FRENZY_LITE_RETRY",)   # 🔁 10-19 (DECISION_LOG 316): the retry = LITE's exit / bearish gate (no master fill yet → nothing re-prices, STACK_VERSION unchanged)
LITE_FAMILY = ("FRENZY_LITE", "FRENZY_LITE_RETRY")


def wide_hg_cap_at(opened_at):
    """⬆ 10-08a (deep review): the WIDE hold-green ATR cap for a fill — the cap IN FORCE when it opened (2.5 before FRENZY_ATR30_FROM, 3.0 from
    it). A pre-raise WIDE fill with ATR in (2.5, 3.0] on a red / flat candle was FRENZY_LONG territory under today's 3.0 — never re-coded
    GREEN_BAR and kept as WIDE: at 2.5 it codes ATR_HIGH → FRENZY_WIDE_ATR_HIGH (refused as a WIDE row; the pool cannot show the FRENZY_LONG
    fill today's rules would have opened instead)."""
    return WIDE_HG_MAX_ATR_PRE_1008 if str(opened_at)[:19].replace(" ", "T") < FRENZY_ATR30_FROM else WIDE_HG_MAX_ATR_FROZEN


def wide_hg_code(opened_at, atr):
    """the FRENZY_LONG refusal code a WIDE fill carried, as the engine judges it (ATR before colour) with the era's cap."""
    a = pd.to_numeric(atr, errors="coerce")
    return "FRENZY_ATR_HIGH" if (pd.isna(a) or float(a) > wide_hg_cap_at(opened_at)) else "FRENZY_GREEN_BAR"


def frenzy_tp_frozen(strat):
    """10-12e (DECISION_LOG 284): the frozen take profit a FRENZY sleeve fill is priced at — LITE its own (when > 0), LONG / WIDE the shared."""
    return FRENZY_LITE_TP_FROZEN if (str(strat) in LITE_FAMILY and FRENZY_LITE_TP_FROZEN > 0) else FRENZY_TP_FROZEN


def frenzy_lite_c_tp_frozen(vol_mult, btc_1h_slope):
    """🎯 10-16a (DECISION_LOG 301): the take profit TODAY's engine gives a FRENZY_LITE fill — the engine's own rule (services.frenzy.frenzy_lite_c_tp)
    on the fill's stamps with the FROZEN LITE-C values: +3 inside the zone (vol mult ≥ 20 ∧ BTC 1h slope > 0), else +2 (a missing stamp → +2)."""
    from types import SimpleNamespace
    from services.frenzy import frenzy_lite_c_tp
    th = SimpleNamespace(frenzy_tp_pct=FRENZY_TP_FROZEN, frenzy_lite_tp_pct=FRENZY_LITE_TP_FROZEN, frenzy_lite_c_enabled=FRENZY_LITE_C_ENABLED_FROZEN,
                         frenzy_lite_c_vol_mult=FRENZY_LITE_C_VOL_FROZEN, frenzy_lite_c_btc_slope_min=FRENZY_LITE_C_SLOPE_FROZEN,
                         frenzy_lite_c_tp_pct=FRENZY_LITE_C_TP_FROZEN)
    return float(frenzy_lite_c_tp(th, vol_mult, btc_1h_slope)[0])


LONG_STOP_FROZEN = 3.0   # 🧱 11-11a (DL 524): FRENZY_LONG's live stop (frenzy_long_stop_pct 3) — −4-era fills are re-priced onto it


def frenzy_fixed_pct(strat, peak, pct, tp=None):
    """tp None = the sleeve's frozen TP (frenzy_tp_frozen). 🎯 10-08a (DECISION_LOG 250): a FRENZY sleeve fill's pct under TODAY's fixed exit — a recorded net peak ≥ +tp books +tp (the TP fills
    first, at the line); otherwise the as-traded pct (a −3 stop before +3, a 12 h cap, any other close). Non-FRENZY / unreadable → pct."""
    if tp is None:
        tp = frenzy_tp_frozen(strat)
    try:
        if str(strat) in FRENZY3 and tp > 0 and peak is not None and np.isfinite(float(peak)) and float(peak) >= tp:
            return float(tp)
    except (TypeError, ValueError):
        pass
    return pct


def frenzy_bearish_stack_block(strat, ret1d, gap):
    """🐻 10-08a (DECISION_LOG 250): True when today's stack refuses a FRENZY / WIDE / LITE fill for a bearish day — the engine's pure rule
    (services.frenzy.frenzy_bearish_day) on the fill's own stamps; undecidable → False (kept, fail-open like the engine)."""
    from services.frenzy import frenzy_bearish_day
    if str(strat) not in FRENZY3:
        return False
    return frenzy_bearish_day(ret1d, gap) is True


def fade_cap05_scale(desired, vol, notional, capped, ceiling=500_000.0):
    """🐳 Oct-1 (DECISION_LOG 165/167/168): ticket scale for a kept fade that an older liquidity cap (0.1 / 0.2 / 0.3 %) throttled —
    today's size = min(desired, 0.5 % × 24h volume, hard ceiling) / lived notional, on EVERY pair (operator 10-01: "re-price all
    of them at 0.5%"). 1.0 (no-op) when not capped, any input missing / non-positive, or the new ticket is not > 0.1 % bigger
    (fills already at 0.5 %). Same pct on a bigger ticket — OPTIMISTIC (no market-impact haircut; least credible on $2–5M pairs)."""
    try:
        d, v, nv = float(desired), float(vol), float(notional)
    except (TypeError, ValueError):
        return 1.0
    if str(capped).lower() != 'true' or not all(np.isfinite(x) and x > 0 for x in (d, v, nv)):
        return 1.0
    new = min(d, 0.005 * v, ceiling)
    return new / nv if new > nv * 1.001 else 1.0


# 📏 Oct-6 10-06c (DECISION_LOG 233): TODAY's cell sizing, FROZEN with STACK_VERSION (never the live JSON — a later settings change must
# not silently re-price history; a sizing ship = new STACK_VERSION + these values). tests/test_today_size_scale.py pins them against
# trading_config.json. ONE source of truth: this builder's stack_pnl AND scripts/screen_pool.py pnl_current (SCREENED_BASELINE).
UNMATCHED_LONG_INV_FROZEN = 1.5             # 10-05a (DECISION_LOG 206): UNMATCHED long cell 2× → 1.5× (quiet boost 1.5 too)
UNMATCHED_SPRINT_GVR_MIN_FROZEN = 0.74      # Aug-10 crowd-sprint de-mux: global vol ratio > 0.74 ∧ BTC 5m EMA20 slope > 0.07 → 1×
UNMATCHED_SPRINT_B20SLOPE_MIN_FROZEN = 0.07
UNMATCHED_PVR_MAX_FROZEN = 0.90             # Jul-10 crowded-entry de-mux: pair-vol ratio ≥ 0.90 → 1×
FLIP_FAN_LEV_FROZEN = 0.5                   # 10-08b (DECISION_LOG 252): flip_entry_sources FAN_RATIO_GATE:1.0:0.5 → 10× at the 20× STRONG_BUY base
BEARRUN_LEV_FROZEN = 0.25                   # 10-08b (DECISION_LOG 252): bearrun_lev_mult 0.05 → 0.25 = 5× (operator declared override)
BASE_LEV_FROZEN = 20                        # STRONG_BUY / VERY_STRONG leverage (flips open at STRONG_BUY)
UNMATCHED_LONG_LEV_FROZEN = 1.0             # every re-priced cell's leverage multiplier is 1× today (UNMATCHED LONG rule lev_mult 1.0)
MOMENTUM_LONG_LEV_FROZEN = 0.05             # 10-14a (DECISION_LOG 289): momentum_long_lev_mult — every MOMENTUM LONG 20× → 1× (× the cell lev; was 0.5 = 10× since 10-12d, DL 283)


_PATH_CF_RE = re.compile(r"ARM040|LATE_ARM|FADE_SL|FAN_TP05")   # path counterfactuals: their stack_pct is re-derived from stack_pnl

# ⏱ 10-21b: the FADE LATE-ARM settings the CF_FADE_LATE_ARM counterfactual uses, FROZEN with STACK_VERSION and pinned to trading_config.json
# (spike_fade_late_arm_after_min / _peak) by tests/test_master_fade_late_arm_frozen.py — a retune fails the suite until the stack is bumped.
# Values unchanged since 09-24a (DECISION_LOG 111). Note: 0 would switch the rule off (the engine's fade_late_arm_cf returns None).
FADE_LATE_ARM_AFTER_MIN_FROZEN = 15.0
FADE_LATE_ARM_PEAK_FROZEN = 0.30


def _fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def momentum_long_lev_scale(cell_lev_today, lev=None, traded_lev=None, mll=None):
    """⚖️ 10-12d (DECISION_LOG 283): the $ factor that takes a MOMENTUM LONG fill — already priced by the cell rule at leverage
    L_base = the as-traded leverage × cell_lev_today / its as-traded cell lev (round(20 × cell_lev_today) when the fill's leverage is unknown)
    — to TODAY's leverage = min(max(1, round(20 × cell_lev_today × MOMENTUM_LONG_LEV_FROZEN)), L_base): the engine's compose_leverage, held at
    L_base when the fill already traded lower (a bracket / schedule cap, or a fill opened under the factor itself → factor 1, never
    double-counted). A 20× long → 0.5; a 1× probe (0.05 cell lev) → 1.0. Pure."""
    m = MOMENTUM_LONG_LEV_FROZEN if mll is None else float(mll)
    lv = _fnum(lev) or 1.0
    tl = _fnum(traded_lev)
    l_base = tl * cell_lev_today / lv if (tl is not None and tl > 0) else max(1, int(round(BASE_LEV_FROZEN * cell_lev_today)))
    want = max(1, int(round(BASE_LEV_FROZEN * cell_lev_today * m)))
    return (min(want, l_base) / l_base) if l_base > 0 else 1.0


MOMENTUM_LONG_DL298_LEV = 0.25              # DECISION_LOG 298: momentum_long_lev_mult 0.25 paired with momentum_long_invest_mult 0.2 — the SAME
DL298_DEPLOY_GREP = "(DECISION_LOG 298)"    # notional as MOMENTUM_LONG_LEV_FROZEN 0.05 at the full margin (5× at 0.2 margin)
_DL298_FLOOR = []


def _dl298_floor():
    """the "(DECISION_LOG 298)" commit time (UTC, naive) or None (not committed / git unavailable) — cached per process."""
    if not _DL298_FLOOR:
        t = None
        try:
            import subprocess, os as _os
            out = subprocess.run(["git", "-C", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "log", "--format=%ct",
                                  "--grep=" + DL298_DEPLOY_GREP, "--fixed-strings", "--reverse"], capture_output=True, text=True, timeout=10)
            t = pd.Timestamp(int(out.stdout.strip().splitlines()[0]), unit="s")
        except Exception:
            t = None
        _DL298_FLOOR.append(t)
    return _DL298_FLOOR[0]


def momentum_long_traded_lev(r):
    """⚖️ (DECISION_LOG 298) the leverage the size rule must read as a momentum LONG fill's `traded_lev`: since 298 a momentum long opens at 5×
    with 0.2 of the margin — the SAME notional as the paired leverage at the full margin — so its as-traded leverage overstates its size 5×.
    · the stamp `momentum_long_ref_leverage` (the paired leverage at the full margin, set by the engine) when present;
    · else, for a MOMENTUM LONG opened at/after the 298 commit: leverage × round(20 × cell × 0.05) / round(20 × cell × 0.25) (a bracket-
      capped fill keeps its proportion);
    · else (every pre-298 fill, every other row) the as-traded leverage — today's behaviour. Pure apart from the cached commit time."""
    lev = r.get("leverage")
    s, d = str(r.get("entry_strategy") or ""), str(r.get("direction") or "")
    if d != "LONG" or s not in ("", "nan", "None", "MOMENTUM"):
        return lev
    ref = _fnum(r.get("momentum_long_ref_leverage"))
    if ref is not None and ref > 0:
        return ref
    fl = _dl298_floor()
    tl = _fnum(lev)
    if fl is None or tl is None or tl <= 0:
        return lev
    try:
        t = pd.Timestamp(str(r.get("opened_at"))[:19])
    except Exception:
        return lev
    if pd.isna(t) or t < fl:
        return lev
    cl = _fnum(r.get("cell_lev_multiplier")) or 1.0
    ref = max(1, int(round(BASE_LEV_FROZEN * cl * MOMENTUM_LONG_LEV_FROZEN)))
    intended = max(1, int(round(BASE_LEV_FROZEN * cl * MOMENTUM_LONG_DL298_LEV)))
    return tl * ref / intended


def today_size_rule(strat, direction, src, cm, gvr=None, b20slope=None, pvr=None, lev=None, traded_lev=None):
    """(factor, tag) — the cell rule below (_today_cell_rule) × the momentum-long leverage factor (10-12d, DECISION_LOG 283): every
    MOMENTUM LONG row (strategy MOMENTUM / blank) also takes momentum_long_lev_scale — tag '<cell tag>+ML_LEV' (or 'ML_LEV' alone);
    shorts / sleeves / flips / fades never."""
    f, tag = _today_cell_rule(strat, direction, src, cm, gvr, b20slope, pvr, lev, traded_lev)
    s = str(strat or '')
    if str(direction) == 'LONG' and s in ('', 'nan', 'None', 'MOMENTUM') and not str(src or '').startswith('FLIP'):
        cl_today = UNMATCHED_LONG_LEV_FROZEN if tag in ('CALM3D_1X', 'SPRINT_DEMUX', 'PVR_DEMUX', 'UNMATCHED_INV') else (_fnum(lev) or 1.0)
        f *= momentum_long_lev_scale(cl_today, lev, traded_lev)
        tag = f"{tag}+ML_LEV" if tag else "ML_LEV"
    return f, tag


def _today_cell_rule(strat, direction, src, cm, gvr=None, b20slope=None, pvr=None, lev=None, traded_lev=None):
    """(factor, tag): re-prices a MOMENTUM / FLIP fill's $ from its as-traded cell size — invest multiplier `cm` × leverage multiplier
    `lev` (cell_lev_multiplier; e.g. SOL 06-18 W2+W1 short traded 2× at 30× lev) — to TODAY's size (size-only — the P&L % does not
    change). Every re-priced cell runs at leverage multiplier 1× today. Engine order = trading_engine open_position pattern-cell block:
      · FLIP (any cell) → 1×                         (10-06a, DECISION_LOG 220: no flip cell sizes above 1×)
      · NONEXP_CALM3D door → 1×                      (10-06b, 225)
      · momentum SHORT (any cell) → 1×               (C1 2026-06-29, W2+W1 2026-07-30: every SHORT pattern cell is 1× today)
      · UNMATCHED momentum LONG: crowd-sprint → 1×, else pair-vol ≥ 0.90 → 1×, else min(cm, 1.5)   (a missing stamp fails that leg open)
    tag '' = not a sized cell (sleeves, fades, chase, a fill already at ≤ 1× invest and lev; probes 0.5×/0.05×) → factor 1.0.
      · FAN flip (FLIP:FAN_RATIO_GATE, 10-08b, DECISION_LOG 252) → size min(cm, 1)/cm × leverage today/as-traded, where today's lev mult =
        max(0.05, FLIP_FAN_LEV_FROZEN × min(lev, 1)) (the engine: registry 0.5 × cell lev, every flip cell ≤ 1 today, 0.05 floor) and today's
        leverage = round(20 × that), held at `traded_lev` when the fill's own leverage was already capped below its intended round(20 × lev)
        (bracket / balance schedule — the same cap binds today). `traded_lev` missing → the ratio of the intended leverages. Tag FLIP_FAN_LEV
        on EVERY FAN row (factor 1.0 when nothing changes, e.g. a 10×-bracket fill)."""
    cm, lv = _fnum(cm) or 1.0, _fnum(lev) or 1.0
    s, src = str(strat or ''), str(src or '')
    if (s.startswith('FLIP') or src.startswith('FLIP')) and ('FAN_RATIO_GATE' in s or 'FAN_RATIO_GATE' in src):
        # 10-12d fix: a FAN fill opened after the 252 deploy already STAMPS the registry 0.5 in cell_lev_multiplier (lev ≤ 0.5, traded 10×) —
        # applying the registry again halved it to 5× (B20 MUBARAK $18.94 → $9.47). Pre-252 fills (cell lev ≥ 1) still take the registry.
        lv_today = lv if lv <= FLIP_FAN_LEV_FROZEN + 1e-9 else max(0.05, FLIP_FAN_LEV_FROZEN * min(lv, 1.0))
        want = max(1, int(round(BASE_LEV_FROZEN * lv_today)))
        intended = max(1, int(round(BASE_LEV_FROZEN * lv)))
        tl = _fnum(traded_lev)
        if tl is not None and tl > 0:
            today = min(want, tl) if tl < intended else want
            flev = today / tl
        else:
            flev = want / intended
        return min(cm, 1.0) / cm * flev, 'FLIP_FAN_LEV'
    if cm <= 1.0 and lv <= 1.0:
        return 1.0, ''
    if s.startswith('FLIP') or src.startswith('FLIP'):
        return 1.0 / (cm * lv), 'FLIP_1X'
    if s not in ('', 'nan', 'None', 'MOMENTUM'):
        return 1.0, ''
    if 'CALM3D' in src:
        return 1.0 / (cm * lv), 'CALM3D_1X'
    if str(direction) == 'SHORT':
        return 1.0 / (cm * lv), 'SHORT_1X'
    if str(direction) == 'LONG' and src == 'UNMATCHED':
        g, sl, pv = _fnum(gvr), _fnum(b20slope), _fnum(pvr)
        if g is not None and sl is not None and g > UNMATCHED_SPRINT_GVR_MIN_FROZEN and sl > UNMATCHED_SPRINT_B20SLOPE_MIN_FROZEN:
            return 1.0 / (cm * lv), 'SPRINT_DEMUX'
        if pv is not None and pv >= UNMATCHED_PVR_MAX_FROZEN:
            return 1.0 / (cm * lv), 'PVR_DEMUX'
        return min(cm, UNMATCHED_LONG_INV_FROZEN) / cm * UNMATCHED_LONG_LEV_FROZEN / lv, 'UNMATCHED_INV'
    return 1.0, ''


def today_size_scale(strat, direction, src, cm, gvr=None, b20slope=None, pvr=None, lev=None, traded_lev=None):
    return today_size_rule(strat, direction, src, cm, gvr, b20slope, pvr, lev, traded_lev)[0]


def _truthy(x):
    return str(x).strip().lower() in ("true", "1", "1.0")


def bracket_cap_scale(lev_today, size_ratio, traded_lev, traded_notional, bracket_capped=None, max_lev=None, cap_notional=None):
    """🪜 10-21b — the exchange LEVERAGE-BRACKET cap on a re-priced fill (the ONE rule; every re-price site and screen_pool.pnl_current
    go through it). A re-price may never put a fill above what Binance allowed for THAT fill (B23 SURGE_LONG AGT 10-18 / GTC 10-19 traded 10×
    on a 10×-max pair but were priced at today's 20×). Inputs: `lev_today` = the leverage the re-price assumes, `size_ratio` = re-priced
    notional ÷ as-traded notional (before this cap), the fill's own `traded_lev` / `traded_notional` and its bracket stamps.
      allowed leverage = entry_bracket_max_leverage (the pair's max at entry) when stamped; when bracket_capped is true also ≤ the as-traded
        leverage (the engine had to cut it there; a smaller ticket might have been allowed more — the tiers are not stamped)
      notional clip — ONLY when the stamp is the tier cap for the leverage actually being priced: entry_bracket_cap_notional > 0, the
        re-price runs at the as-traded leverage, and the stamp belongs to that leverage (an uncapped fill: the engine stamps the cap at the
        leverage it traded; a capped fill whose as-traded notional is ≤ the stamp: the cut was on notional at an unchanged leverage). Clip at
        max(stamp, as-traded notional). Otherwise NO notional clip (leverage leg only): a stamp of 0 / NaN means the requested leverage was
        above the pair max (the cut was on LEVERAGE; the lower tier's notional was never stamped), a capped fill traded above its stamp sits
        on a lower tier than the stamp describes, and a re-price at a lower leverage may be allowed more — clipping there would be a guess,
        not a cap (it flattered capped losers such as KOMA B18).
      a leverage above the allowed one keeps the margin and drops the leverage (the engine's own move: margin is never increased).
    No stamp and bracket_capped not true (every pre-Oct-1 fill — the engine had no bracket cap and stamped nothing) → no cap (factor 1):
    the exchange limits of those fills are unknown, documented as a known optimistic gap. Returns (factor on the re-priced $, capped?,
    effective leverage). Pure."""
    lt, sr = _fnum(lev_today), _fnum(size_ratio)
    if lt is None or lt <= 0 or sr is None or sr <= 0:
        return 1.0, False, lt
    tl, tn = _fnum(traded_lev), _fnum(traded_notional)
    ml, cn = _fnum(max_lev), _fnum(cap_notional)
    capped = _truthy(bracket_capped)
    allow_lev = ml if (ml is not None and ml >= 1) else None
    if capped and tl is not None and tl > 0:
        allow_lev = tl if allow_lev is None else min(allow_lev, tl)
    if allow_lev is not None and tl is not None and tl > allow_lev:
        allow_lev = tl                     # the exchange DID accept the traded leverage — never cap below it (stamp anomaly guard)
    f, lev_eff = 1.0, lt
    if allow_lev is not None and lt > allow_lev + 1e-9:
        f, lev_eff = allow_lev / lt, allow_lev
    allow_n = None
    if (cn is not None and cn > 0 and tn is not None and tn > 0 and tl is not None and tl > 0
            and abs(lev_eff - tl) <= 1e-9 and (not capped or tn <= cn * (1 + 1e-6))):
        allow_n = max(cn, tn)              # the stamp IS the cap at the priced (= traded) leverage; never below what the exchange accepted
    if allow_n is not None and tn is not None and tn > 0:
        n_today = tn * sr * f
        if n_today > allow_n * (1 + 1e-6):
            f *= allow_n / n_today
    return (f, True, lev_eff) if f < 1.0 - 1e-9 else (1.0, False, lt)


def bracket_cap_row(r, lev_today, size_ratio):
    """bracket_cap_scale on an orders / master row (the row's leverage, notional_value and bracket stamps)."""
    g = r.get
    return bracket_cap_scale(lev_today, size_ratio, g("leverage"), g("notional_value"), g("bracket_capped"),
                             g("entry_bracket_max_leverage"), g("entry_bracket_cap_notional"))


def today_size_rule_row(r):
    """(factor, tag) — today_size_rule on a row, then the 10-21b bracket cap: the ONE sizing rule for the builder's cell re-price AND
    scripts/screen_pool.py pnl_current. The cell rules never price a fill above its as-traded leverage (they only de-lever / de-mux), so the
    leverage leg is judged at the traded leverage and only the notional leg can bind; tag '+BRACKET_CAP' when it does."""
    g = r.get
    f, tag = today_size_rule(g("entry_strategy"), g("direction"), g("cell_multiplier_source"), g("cell_multiplier"),
                             g("entry_global_volume_ratio"), g("entry_btc_ema20_slope"), g("entry_pair_volume_ratio"),
                             g("cell_lev_multiplier"), momentum_long_traded_lev(r))   # ⚖️ DL 298: margin-scaled momentum longs
    bf, bc, _ = bracket_cap_row(r, _fnum(g("leverage")) or 1.0, f)
    if bc:
        f *= bf
        tag = f"{tag}+BRACKET_CAP" if tag else "BRACKET_CAP"
    return f, tag


def fade_laggard_inputs(df):
    """🪤 Sep-29 FADE_LAGGARD inputs per row: (pair 1d −DI, BTC 4h EMA50/200 gap) — stamped columns first, feature factory for the
    SPIKE_FADE rows that lack them (pre-ship fills). Rows the factory cannot price stay NaN → the rule fails open (never blocks)."""
    ndi = pd.to_numeric(df['entry_pair_1d_ndi'], errors='coerce') if 'entry_pair_1d_ndi' in df else pd.Series(np.nan, index=df.index)
    gap = pd.to_numeric(df['entry_btc_4h_ema50_200_gap_pct'], errors='coerce') if 'entry_btc_4h_ema50_200_gap_pct' in df else pd.Series(np.nan, index=df.index)
    # post-ship fills carry the stamps; a post-ship NaN means live FAILED OPEN on that fill (kept it) — never rebuild it here,
    # else builder/ledger would block a fill the live gate admitted (caveman review). Pre-ship fills: factory (closed-bar klines).
    pre_ship = df.opened_at.astype(str).str[:19].str.replace(' ', 'T') < FADE_LAG_SHIP_UTC
    need = (df.entry_strategy.astype(str) == 'SPIKE_FADE') & (ndi.isna() | gap.isna()) & pre_ship
    if need.any():
        try:
            import sys, os
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
            import entry_feature_factory as EF
            X = EF.features(df.loc[need])
            ndi.loc[need] = ndi.loc[need].fillna(pd.to_numeric(X['PAIR_1d_ndi'], errors='coerce'))
            gap.loc[need] = gap.loc[need].fillna(pd.to_numeric(X['BTC_4h_gap_ema50_200'], errors='coerce'))
        except Exception as e:                                        # noqa: BLE001
            print(f"WARNING: fade laggard inputs could not be rebuilt ({e}) — FADE_LAGGARD fails open on {int(need.sum())} unstamped fade(s)")
    return ndi, gap


def fade_freshbreak_stamp_block(opened_at, rsi_prev, pgap):
    """Builder FADE_FRESHBREAK: stamp proxy for pre-ship fills; post-ship fills defer to the live gate (never blocked)."""
    # opened_at is part of the locked dedup key, so never NaN here (a NaN would read "nan" ≥ cutoff → fail-open)
    if str(opened_at)[:19].replace(' ', 'T') >= FADE_FB_SHIP_UTC:
        return False
    return (pd.notna(rsi_prev) and rsi_prev < FADE_FB_RSI_PREV_MIN
            and pd.notna(pgap) and pgap > FADE_FB_PGAP_MIN)


# 🧯 10-08c FADE_FRESHBREAK kline recompute (SPIKE_FADE recall trace §E). The stamp proxy above reads rsi_prev2 where the live gate
# reads rsi_prev1, so pre-ship fills were screened on the wrong bar BOTH ways (9 kept fades the live gate refuses, 5 blocked fades
# it admits). The recompute rebuilds the engine's own inputs from the 5m kline cache: the 100-bar get_ohlcv(…, '5m', 100) view
# = 99 CLOSED bars + the forming bar (close = the fill's entry_price). rsi_prev1 reads closed bars only (forming-bar independent):
# scanner path (rank > FADE_FB_HOOK_RANK_MAX, the full-universe _spike_scanner_cycle) = TradingEngine._spike_rsi12 → rsi_prev1;
# top-50 hook path = calculate_indicators()['rsi_prev1'] (ta RSI). pgap = the stamp G (same EMA13/EMA50 source as the live gate),
# else the recompute's EMA13/EMA50 with the forming close.
# BAR CHOICE (caveman review): by seconds into the 5m bar — a fill opened ≤ FADE_FB_PREV_BAR_MAX_S s after a boundary was decided in
# the PREVIOUS bar (the scan → open latency), else in its own bar. Verified on every anchored fade at 10-08c: all 6 fills at 0–20 s
# match the stamp ONLY on the previous bar, every fill at ≥ 21 s matches on its own bar (PROM 07-29 at 21 s matches both, same
# verdict). The chosen bar must be CONFIRMED by the fill's own stamp entry_rsi_prev (= ta rsi_prev2 of the same indicator call); if
# it is not but the other bar is, the other bar is used and flagged 'anchor_override'. When BOTH bars match the rsi_prev2 stamp (flat
# closes: 14 fades at 10-08c, e.g. SNX / PROM / EGLD) the pgap stamp G breaks the tie (the bar whose recomputed EMA13/50 gap equals
# it): it agrees with the seconds rule on 13/14 and moves PROM 07-29 (21 s in; pgap −0.7753 = the previous bar exactly) to the
# previous bar ('pgap_tiebreak'; same verdict either way). Both bars confirmed with DIFFERENT verdicts = 'ambiguous', printed
# (0 pre-ship rows at 10-08c; post-ship KAIA / QTUM are, but post-ship rows are never re-screened).
# No confirmed bar (cache gap / no stamp) = a build ERROR unless --allow-proxy (then the legacy stamp proxy, warned): a missing cache
# must never silently produce a different master under the same STACK_VERSION. Post-ship fills are never re-screened.
FADE_FB_KLINE_DIRS = ("reports/backtest_cache/k5m_full", "reports/backtest_cache/k5m", "reports/backtest_cache/k5m_ext")
FADE_FB_HOOK_RANK_MAX = 50        # PINNED historical value: trading_pairs_limit = 50 when the gate shipped (Aug-10) and through every
                                  # pre-ship fill — the top-50 hook; ranks above it reach the fade via the spike scanner. Do NOT read live config.
FADE_FB_ANCHOR_TOL = 0.01         # |recomputed rsi_prev2 − stamp| (stamp rounded to 2 dp)
FADE_FB_PREV_BAR_MAX_S = 20       # ≤ this many seconds into the bar → the decision bar is the previous one (split verified above)
FADE_FB_PGAP_TIEBREAK = 0.001     # both bars confirm on rsi_prev2 → the one whose recomputed pgap is closer to the stamp G by > this wins
_M5 = 300_000


class FadeFreshbreakUnanchored(SystemExit):
    """Pre-ship fades the kline recompute cannot anchor — the build refuses to fall back silently (pass --allow-proxy to accept)."""


def fade_freshbreak_rule(rsi_prev1, pgap, rmin=None, gmin=None):
    """The engine's FRESHBREAK predicate (scanner + hook): rsi_prev1 < rmin ∧ pgap > gmin, strict; missing input = pass (fail-open)."""
    rmin = FADE_FB_RSI_PREV_MIN if rmin is None else rmin
    gmin = FADE_FB_PGAP_MIN if gmin is None else gmin
    return bool(rmin > 0 and rsi_prev1 is not None and pd.notna(rsi_prev1) and rsi_prev1 < rmin
                and pgap is not None and pd.notna(pgap) and pgap > gmin)


def fade_fb_load_klines(pair, dirs=FADE_FB_KLINE_DIRS):
    """Union of the cached 5m klines for a pair (open_time ms, o, h, l, c, vol); None when no cache file exists.
    Duplicate open_time across the cache dirs: a k5m / k5m_ext file can end on a bar snapshotted while it was still FORMING (lower
    volume, early close — 7 such bars across the fade pairs at 10-08c, e.g. HEMI / 1000RATS 2026-08-19). The most complete snapshot
    wins = the larger cumulative volume (a bar's volume only grows while it forms); the open must agree, else the cache is corrupt."""
    import os
    fr = [pd.read_csv(os.path.join(d, f"{pair}.csv")) for d in dirs if os.path.exists(os.path.join(d, f"{pair}.csv"))]
    if not fr:
        return None
    d = pd.concat(fr, ignore_index=True)
    dup = d[d.duplicated("open_time", keep=False)]
    if len(dup):
        bad = dup.groupby("open_time").o.nunique()
        if (bad > 1).any():
            raise SystemExit(f"FATAL: {pair} 5m cache disagrees on the OPEN of {int((bad > 1).sum())} bar(s) across {dirs} — corrupt cache")
    return d.sort_values(["open_time", "vol"]).drop_duplicates("open_time", keep="last").reset_index(drop=True)


def _fade_fb_bar(k5, ts, cur, px, stamp_rsi_prev2, rank, hook_rank_max):
    """Engine inputs on decision bar `cur` → dict, or None when the cache lacks the 99-bar view / the stamp does not confirm it."""
    from services.indicators import calculate_indicators
    from services.trading_engine import TradingEngine
    n = int(np.searchsorted(ts, cur))                          # bars strictly before the forming bar
    if n < 99:
        return None
    w = k5.iloc[n - 99:n]
    if int(w.open_time.iloc[-1]) != cur - _M5 or not (np.diff(w.open_time.values.astype(np.int64)) == _M5).all():
        return None                                            # gap in the cache → not the engine's 100-bar view
    ohl = w[["open_time", "o", "h", "l", "c", "vol"]].values.tolist() + [[cur, px, px, px, px, 0.0]]
    ind = calculate_indicators(ohl)
    # the anchor compares the ta-RSI rsi_prev2 on EVERY path: the stamp entry_rsi_prev is ind['rsi_prev2'] from calculate_indicators
    # on both the scanner (`ind = calculate_indicators(ohlcv)`) and the hook — only the GATE's rsi_prev1 differs by path
    if not ind or ind.get("rsi_prev2") is None or abs(ind["rsi_prev2"] - float(stamp_rsi_prev2)) > FADE_FB_ANCHOR_TOL:
        return None
    hook = pd.notna(rank) and float(rank) <= hook_rank_max
    rp1 = ind.get("rsi_prev1") if hook else TradingEngine._spike_rsi12([float(b[4]) for b in ohl])[1]
    e13, e50 = ind.get("ema13"), ind.get("ema50")
    pg = (e13 - e50) / e50 * 100.0 if (e13 is not None and e50) else None
    return dict(rsi_prev1=rp1, pgap=pg, bar_open_ms=cur, path="hook" if hook else "scanner")


def fade_fb_recompute(k5, opened_at, entry_price, stamp_rsi_prev2, rank, hook_rank_max=FADE_FB_HOOK_RANK_MAX, stamp_pgap=None):
    """Rebuild the live FRESHBREAK inputs for one fade fill → dict(rsi_prev1, pgap, bar_open_ms, shift, path, anchor_override,
    ambiguous) or None (no stamp-confirmed bar). shift 1 = the previous bar (seconds-into-bar rule, FADE_FB_PREV_BAR_MAX_S)."""
    if k5 is None or pd.isna(stamp_rsi_prev2) or pd.isna(entry_price):
        return None
    t_ms = int(pd.Timestamp(str(opened_at)[:19]).value // 1_000_000)
    ts = k5.open_time.values.astype(np.int64)
    floor = (t_ms // _M5) * _M5
    pref = 1 if (t_ms - floor) / 1000.0 <= FADE_FB_PREV_BAR_MAX_S else 0
    got = {sh: _fade_fb_bar(k5, ts, floor - sh * _M5, float(entry_price), stamp_rsi_prev2, rank, hook_rank_max) for sh in (pref, 1 - pref)}
    sh = pref if got[pref] else (1 - pref if got[1 - pref] else None)
    if sh is None:
        return None
    tiebreak, ambiguous = False, False
    if got[0] and got[1]:
        has_pg = stamp_pgap is not None and pd.notna(stamp_pgap)
        if has_pg and all(got[x]["pgap"] is not None for x in (0, 1)):
            d0, d1 = abs(got[0]["pgap"] - stamp_pgap), abs(got[1]["pgap"] - stamp_pgap)
            if abs(d0 - d1) > FADE_FB_PGAP_TIEBREAK:       # the pgap stamp names the bar the engine read
                best = 0 if d0 < d1 else 1
                tiebreak, sh = best != sh, best
        pg = lambda g: stamp_pgap if has_pg else g["pgap"]
        ambiguous = fade_freshbreak_rule(got[0]["rsi_prev1"], pg(got[0])) != fade_freshbreak_rule(got[1]["rsi_prev1"], pg(got[1]))
    return dict(got[sh], shift=sh, anchor_override=(sh != pref), pgap_tiebreak=tiebreak, ambiguous=ambiguous)


def fade_freshbreak_inputs(df, kline_dirs=FADE_FB_KLINE_DIRS, verbose=True, allow_proxy=False):
    """{row index: recompute dict | None} for every SPIKE_FADE row (post-ship rows only feed the parity print, never a verdict).
    Raises FadeFreshbreakUnanchored when a pre-ship fade has no stamp-confirmed bar, unless allow_proxy."""
    out, cache = {}, {}
    fades = df[df.entry_strategy.astype(str) == "SPIKE_FADE"]
    for i, r in fades.iterrows():
        if r.pair not in cache:
            cache[r.pair] = fade_fb_load_klines(r.pair, kline_dirs)
        out[i] = fade_fb_recompute(cache[r.pair], r.opened_at, r.get("entry_price"), r.get("entry_rsi_prev"), r.get("entry_pair_rank"),
                                   stamp_pgap=r.get(G))
    pre = fades.opened_at.astype(str).str[:19].str.replace(" ", "T") < FADE_FB_SHIP_UTC
    lab = lambda i: f"{fades.at[i, 'pair']}@{str(fades.at[i, 'opened_at'])[:19]}"
    miss = [i for i in fades.index[pre] if not out[i]]
    if verbose:
        a_pre = [i for i in fades.index[pre] if out[i]]
        a_post = [i for i in fades.index[~pre] if out[i]]
        post_blk = [i for i in a_post if fade_freshbreak_rule(out[i]["rsi_prev1"], fades.at[i, G] if pd.notna(fades.at[i, G]) else out[i]["pgap"])]
        pg = [(out[i]["pgap"], fades.at[i, G]) for i in a_pre + a_post if out[i]["pgap"] is not None and pd.notna(fades.at[i, G])]
        pg_ok = sum(abs(a - b) < 0.02 for a, b in pg)
        print(f"FADE_FRESHBREAK recompute: anchored pre-ship {len(a_pre)}/{int(pre.sum())} · post-ship {len(a_post)}/{int((~pre).sum())} "
              f"(live-admitted, recompute refuses {len(post_blk)}) · previous-bar {sum(1 for i in a_pre + a_post if out[i]['shift'] == 1)} · "
              f"pgap recompute vs stamp |Δ|<0.02 on {pg_ok}/{len(pg)}")
        ovr = [lab(i) + (" (pgap tie-break)" if out[i]["pgap_tiebreak"] else "") for i in a_pre + a_post if out[i]["anchor_override"]]
        amb = [lab(i) for i in a_pre if out[i]["ambiguous"]]
        if ovr:
            print(f"NOTE: FADE_FRESHBREAK bar ≠ seconds rule (stamp-confirmed) on {len(ovr)}: " + ", ".join(ovr))
        if amb:
            print(f"WARNING: FADE_FRESHBREAK ambiguous pre-ship bar (both bars match the stamp, verdicts differ) on {len(amb)}: " + ", ".join(amb))
    if miss:
        msg = (f"FADE_FRESHBREAK recompute unanchored on {len(miss)} pre-ship fade(s): " + ", ".join(lab(i) for i in miss))
        if not allow_proxy:
            raise FadeFreshbreakUnanchored(f"FATAL: {msg} — restore the 5m kline cache ({', '.join(kline_dirs)}) or rerun with "
                                           f"--allow-proxy (legacy rsi_prev2 stamp proxy; the master then differs from STACK_VERSION)")
        print(f"WARNING: {msg} — --allow-proxy: legacy stamp proxy used")
    return out


def fade_freshbreak_block(opened_at, rec, stamp_rsi_prev2, stamp_pgap):
    """10-08c builder FADE_FRESHBREAK verdict: post-ship → never (live gate owns it); pre-ship → the engine rule on the kline
    recompute (pgap = stamp, else recompute); unanchored (only reachable with --allow-proxy) → the legacy rsi_prev2 stamp proxy."""
    if str(opened_at)[:19].replace(' ', 'T') >= FADE_FB_SHIP_UTC:
        return False
    if rec is None:
        return fade_freshbreak_stamp_block(opened_at, stamp_rsi_prev2, stamp_pgap)
    return fade_freshbreak_rule(rec["rsi_prev1"], stamp_pgap if (stamp_pgap is not None and pd.notna(stamp_pgap)) else rec["pgap"])


# 🚫 10-08c pair blacklists, FROZEN with STACK_VERSION (tests/test_master_fade_screen.py pins them to trading_config.json). The engine
# drops pair_blacklist pairs from the trading universe before any sleeve sees them (top_pairs, the spike scanner, FRENZY, SURGE);
# the spike-scanner-fed sleeves (SPIKE_FADE / SPIKE_CHASE / SPIKE_BOUNCE) also skip no_trade_pairs (scanner `cands` filter; the
# top-50 hook `pair not in _nt_sc`); sleeve lists apply to their own sleeve. Momentum / flip no_trade_pairs = MAJORS_PROBE-only
# opens, so not applied there. PROBE rows are exempt from every list (main loop): a probe is never a stack trade — it sits on its
# own full-size-only line and keeps PROBE_EXEMPT (e.g. the B1 USDCUSDT spike-chase probe), as with every other stack gate.
PAIR_BLACKLIST_FROZEN = frozenset("ALLOUSDT,EIGENUSDT,ESPORTSUSDT,FILUSDT,MUSDT,PAXGUSDT,RAVEUSDT,SYNUSDT,TRUMPUSDT,USDCUSDT,"
                                  "VELVETUSDT,VVVUSDT,XAGUSDT,XAUTUSDT,XAUUSDT,龙虾USDT".split(","))
NO_TRADE_PAIRS_FROZEN = frozenset({"BTCUSDT", "ETHUSDT"})
NO_TRADE_SLEEVES = ("SPIKE_FADE", "SPIKE_CHASE", "SPIKE_BOUNCE", "FRENZY", "SURGE_LONG", "SURGE_SHORT")
SLEEVE_BLACKLISTS_FROZEN = {
    "BULLRUN_LONG": frozenset("ONGUSDT,ETHUSDT,BTCUSDT,ONEUSDT,ZECUSDT".split(",")),   # bullrun_pair_blacklist
    "BEARRUN_SHORT": frozenset({"BTCUSDT", "ETHUSDT"}),                                 # bearrun_pair_blacklist
    "SURGE_LONG": frozenset({"BTCUSDT", "ETHUSDT"}),                                    # surge_long_pair_blacklist
    "SURGE_SHORT": frozenset({"BTCUSDT", "ETHUSDT"}),                                   # surge_short_pair_blacklist
    "FRENZY": frozenset({"BTCUSDT", "ETHUSDT"}),                                        # frenzy_pair_blacklist (+ no_trade_pairs)
}


def stack_pair_blacklist_reason(strat, pair):
    """First blacklist that refuses `pair` for sleeve `strat` under today's frozen lists ('' = allowed)."""
    p = str(pair).strip().upper()
    s = str(strat)
    if p in {x.upper() for x in PAIR_BLACKLIST_FROZEN}:
        return "PAIR_BLACKLIST"
    key = "FRENZY" if (s.startswith("FRENZY_") or s in ("FLATBASE_SHORT", "EXHAUSTION_SHORT", "DISTRIBUTION_SHORT", "ENCORE_LONG", "ENCORE_SHORT", "NOSPOT_SHORT")) else s   # 🩳 10-22 (DECISION_LOG 348): FLATBASE reads the FRENZY pass's universe
    if key in NO_TRADE_SLEEVES and p in NO_TRADE_PAIRS_FROZEN:
        return "PAIR_NO_TRADE"
    if p in SLEEVE_BLACKLISTS_FROZEN.get(key, ()):
        return "SLEEVE_PAIR_BLACKLIST"
    return ""

# 🌊 11-10 (DECISION_LOG 518, operator: "apply Bull-Run live gates in master pool stack") — the builder used to screen BULLRUN_LONG with the
# pair blacklist ONLY, so stack_keep kept 99 v2 fills where today's engine admits 24 (DL 104's own count). Frozen with STACK_VERSION;
# tests/test_master_bullrun_stack.py pins every value to trading_config.json. Engine order (trading_engine Bull-Run scan hook): door state
# (monitor) → off-24h (GREEN only) → BTC ≥ 5m EMA13 → BTC 1h slope → breadth → REARM entry age → [spacing / slots: runtime, not
# replayable] → own 1h EMA50 (every master fill passed it — gate since founding) → PVR ceiling → open-path dislocation guard.
BULLRUN_STACK_FROZEN = dict(
    bullrun_green_r72_on=10.0, bullrun_green_eff_off=0.095,     # GREEN door: the stamped r72 / eff / above must clear today's door
    bullrun_green_above_off=53.0,                               # (r72 at its turn-on, eff / above at their stay bands — review DL 518)
    bullrun_btc_off24h_max=-2.0, bullrun_btc_ema13_required=True, bullrun_btc_1h_slope_min=0.0,
    bullrun_breadth_enabled=True, bullrun_breadth_min=40.0, bullrun_rearm_max_entry_age_min=60.0,
    bullrun_pvr_max=1.2, bullrun_max_entry_dislocation_pct=0.3)
# REARM door episodes rebuilt from the server logs (DL 104 / CURRENT_STATE 57l — the door clock was not stamped before 2026-09-21 14:04),
# to the second with their ends (= current_stack_ledger.REARM_EPISODES; #44's end is an assumption, the door was open at the log dump):
# a REARM fill without entry_br_door_age_min inside an episode takes that episode's age; outside every episode = unknown (fail-open, as
# the engine). ENAUSDT 2026-09-20T17:13:14 sits at 60.3 min — seconds decide it (the ledger's "fragile by seconds" note).
BULLRUN_REARM_EPISODES_LOG = (("2026-09-20T16:12:54", "2026-09-20T18:17:11"), ("2026-09-21T00:42:59", "2026-09-21T01:36:55"),
                              ("2026-09-21T08:42:50", "2026-09-22T00:00:00"))
BULLRUN_V2_FLOOR = "2026-08-21T19:16"   # gate-57 v2 cohort floor (memory / DL 2026-08-21): v1 fills (pre-gate) are never a stack trade
# 🌊 11-10b (DL 521, the replay diagnosis): a REARM door opens only ≤ bullrun_rearm_after_green_hours after a GREEN episode ended. The
# stamped door came from the live monitor of its day — on 09-18/19 GREEN ran on the OLD bar (r72 5/4; today 10/8), so the 09-20/21 REARM
# fills had a GREEN today's monitor never opens. Rebuild today's GREEN from the BTC 5m cache (the monitor composite: r72 = 72 h return,
# above = % of the 72 h above EMA20, eff = 72 h efficiency; on / stay bands below; the crash latch is not rebuilt → GREEN
# usually runs a little long = keeps; RARELY a latch-ended GREEN that the rebuild keeps in the 8–10 stay band hides a real end → a REARM after
# it would be over-blocked — review 521; the 1h-EMA50 leg of the latch is not computable from the cache) and refuse a REARM fill with no today-GREEN end in the 48 h before it.
BULLRUN_GREEN_ON, BULLRUN_GREEN_OFF = (10.0, 56.0, 0.10), (8.0, 53.0, 0.095)
BULLRUN_REARM_AFTER_GREEN_H = 48.0
_GREEN_ENDS = [None]


def bullrun_green_ends(path=None, on=BULLRUN_GREEN_ON, off=BULLRUN_GREEN_OFF):
    """→ (sorted GREEN-episode end times, (cache first, cache last)) from the BTC 5m cache under today's door bands, or ([], None) when the
    cache is unreadable. Hysteresis like the engine: turn on at `on`, stay while ≥ `off`. Cached per process."""
    if path is None and _GREEN_ENDS[0] is not None:
        return _GREEN_ENDS[0]
    try:
        d = pd.read_csv(path or BTC5M_CACHE)
        t = pd.to_datetime(d.open_time, unit="ms")
        c = pd.to_numeric(d.c, errors="coerce").to_numpy(dtype=float)
    except Exception as e:   # noqa: BLE001
        if path is None:   # (review 521) the builder must not silently re-freeze a pool with REARM fills let through
            raise RuntimeError(f"BTC 5m cache unreadable ({BTC5M_CACHE}: {e}) — the Bull-Run REARM door check needs it; restore the cache "
                               "(reports/backtest_cache/k5m_full/BTCUSDT.csv) before rebuilding the pool") from e
        print(f"WARNING: BTC 5m cache unreadable ({e}) — REARM fills keep their stamped door (fail-open)")
        return [], None
    W = 864                                                          # 72 h of 5m bars
    ema = pd.Series(c).ewm(alpha=2 / 21, adjust=False).mean().to_numpy()
    above = pd.Series((c > ema).astype(float)).rolling(W).mean().to_numpy() * 100
    r72 = (c / np.roll(c, W - 1) - 1) * 100
    cs = np.cumsum(np.abs(np.diff(c, prepend=c[0])))
    eff = np.abs(c - np.roll(c, W - 1)) / (cs - np.roll(cs, W - 1))
    g, ends = False, []
    for i in range(W, len(c)):
        was = g
        lim = off if g else on
        g = bool(r72[i] >= lim[0] and above[i] >= lim[1] and eff[i] >= lim[2])
        if was and not g:
            ends.append(t.iloc[i])
    out = (ends, (t.iloc[W], t.iloc[-1]))
    if path is None:
        _GREEN_ENDS[0] = out
    return out


_GREEN_UNCOVERED = []


def bullrun_rearm_has_green(door_open_at, ends_span, hours=BULLRUN_REARM_AFTER_GREEN_H):
    """True when a today-GREEN episode ended ≤ `hours` before the REARM DOOR OPENED (the engine checks `_post_ok` only when the door arms —
    review 521); None when the cache does not cover it (fail-open, counted in _GREEN_UNCOVERED and reported by the builder)."""
    ends, span = ends_span
    t = pd.to_datetime(str(door_open_at or "")[:19], errors="coerce")
    if span is None or pd.isna(t) or not (span[0] + pd.Timedelta(hours=hours) <= t <= span[1]):
        if span is not None and not pd.isna(t):
            _GREEN_UNCOVERED.append(str(t)[:16])
        return None
    return any(t - pd.Timedelta(hours=hours) <= e <= t for e in ends)


def bullrun_door_open_at(r, episodes=BULLRUN_REARM_EPISODES_LOG):
    """when the fill's REARM door opened: open − the stamped door age, else open − the log-episode age, else the fill's own open."""
    t = pd.to_datetime(str(r.get("opened_at") or "")[:19], errors="coerce")
    if pd.isna(t):
        return None
    age = bullrun_door_age(r, episodes)
    return t - pd.Timedelta(minutes=float(age)) if age is not None else t


def bullrun_door(r):
    """'REARM' / 'GREEN' — the stamped door, else era B4 = the Aug-25 REARM window (the exit sweep's convention), else GREEN."""
    d = str(r.get("entry_br_door") or "").strip().upper()
    if d in ("REARM", "GREEN"):
        return d
    return "REARM" if str(r.get("era") or "") == "B4" else "GREEN"


def bullrun_door_age(r, episodes=BULLRUN_REARM_EPISODES_LOG):
    """REARM door age (min) at entry: the stamp, else the log-derived episode clock, else None."""
    v = _fnum(r.get("entry_br_door_age_min"))
    if v is not None:
        return v
    t = pd.to_datetime(str(r.get("opened_at") or "")[:19], errors="coerce")
    if pd.isna(t):
        return None
    inside = [pd.Timestamp(a) for a, b in episodes if pd.Timestamp(a) <= t <= pd.Timestamp(b)]
    return (t - max(inside)).total_seconds() / 60.0 if inside else None


def bullrun_stack_block(r, th=None, episodes=BULLRUN_REARM_EPISODES_LOG, green_ends=None):
    """First of today's Bull-Run entry gates that refuses fill `r` ('' = admitted). Fail-open on a missing stamp, like the engine — except
    breadth on the REARM door, which fails CLOSED on a missing / warm-up reading (the engine's bullrun_breadth_ok). Pure on the row + frozen
    thresholds. Door approximation (no hysteresis state in the stamps): r72 at its turn-on (10), eff / above at their stay bands — the one
    fill it judges differently from a running door is GUSDT 2026-09-18 22:18 (r72 8.05, −$144, admitted live while the door was green)."""
    from types import SimpleNamespace
    from services.trading_engine import bullrun_breadth_ok, bullrun_entry_age_ok
    th = th or SimpleNamespace(**BULLRUN_STACK_FROZEN)
    if str(r.get("opened_at") or "")[:16] < BULLRUN_V2_FLOOR:
        return "BULLRUN_V1"   # (deep review 518) a pre-gate v1 fill with no stamps would otherwise fail open through every gate
    door = bullrun_door(r)
    f = lambda c: _fnum(r.get(c))   # noqa: E731
    if door == "REARM" and bullrun_rearm_has_green(bullrun_door_open_at(r, episodes), green_ends if green_ends is not None else bullrun_green_ends()) is False:
        return "BULLRUN_REARM_NO_GREEN"   # (DL 521) the door could not open: no GREEN on today's bar ended in the 48 h before
    if door == "GREEN":
        r72, eff, above = f("entry_br_r72"), f("entry_br_eff"), f("entry_br_above")
        if ((r72 is not None and r72 < th.bullrun_green_r72_on) or (eff is not None and eff < th.bullrun_green_eff_off)
                or (above is not None and above < th.bullrun_green_above_off)):
            return "BULLRUN_DOOR_GREEN"
        off = f("entry_br_off24h")
        if th.bullrun_btc_off24h_max < 0 and off is not None and off <= th.bullrun_btc_off24h_max:
            return "BULLRUN_BTC_OFF24H"
    d13 = f("entry_btc_dist_from_ema13_pct")
    if th.bullrun_btc_ema13_required and d13 is not None and d13 < 0:
        return "BULLRUN_BTC_EMA13"
    s1h = f("entry_btc_1h_slope")
    if th.bullrun_btc_1h_slope_min is not None and s1h is not None and s1h <= th.bullrun_btc_1h_slope_min:
        return "BULLRUN_BTC_1H_SLOPE"
    if not bullrun_breadth_ok(th, f("entry_bull_pct"), f("entry_bear_pct"), door=door):
        return "BULLRUN_BREADTH"
    if not bullrun_entry_age_ok(th, door, bullrun_door_age(r, episodes)):
        return "BULLRUN_REARM_STALE"
    pvr = f("entry_pair_volume_ratio")
    if th.bullrun_pvr_max > 0 and pvr is not None and pvr > th.bullrun_pvr_max:
        return "BULLRUN_PVR_MAX"
    slip = f("entry_slippage_pct")   # proxy for the open-path dislocation guard (fill vs the signal price; measured after the fill, so it can over-block)
    # 🚦 (DL 661) slip + = cost to us. DEARER beyond max → refused (the fallback leg: never chase). CHEAPER beyond max → refused only when the
    # fill was NOT the taker fallback: a resting limit that far below = a gapped book (the PLACEMENT leg, unchanged); a fallback that met a
    # better price is admitted since DL 661 (the fallback leg is one-sided).
    _mx = th.bullrun_max_entry_dislocation_pct
    if _mx > 0 and slip is not None and (slip > _mx or (slip < -_mx and str(r.get("entry_order_type") or "").upper() != "TAKER_FALLBACK")):   # strict >
        return "BULLRUN_DISLOC"
    return ""


SPIKE_CHASE_ENABLED_FROZEN = False    # (DL 518 audit) pinned to trading_config.json by tests/test_master_bullrun_stack.py
SPIKE_BOUNCE_ENABLED_FROZEN = False

BTC5M_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "backtest_cache", "k5m_full", "BTCUSDT.csv")   # (review 521) anchored


def btc_eff72_rebuild(open_ms, T, C):
    """The engine's bull-run monitor eff (864 closed 5m bars, |net| / path, truncated to 3 dp) at a fill time — the SAME formula as
    scripts/ml_watchlist_adjudicate.py / ml_regime_observe_read.py eff72_rebuild (validated vs live stamps, corr 0.999). NaN when the
    history is short or the last closed bar is > 15 min old (a fill past the cache end keeps only its live stamp → fail-open)."""
    if not len(T):
        return np.nan
    i = np.searchsorted(T, open_ms, side="right") - 1
    if i < 0:
        return np.nan
    lc = i - 1 if T[i] + 300_000 > open_ms else i
    if lc < 999 or open_ms - T[lc] > 15 * 60_000:
        return np.nan
    w = C[lc - 863: lc + 1]; d = np.abs(np.diff(w)).sum()
    return int(abs(w[-1] - w[0]) / d * 1000) / 1000.0 if d > 0 else 0.0


def chop_eff72(df):
    """🌀 Oct-4 eff72 per row: live stamp entry_btc_eff72 first, else the rebuild from the BTC 5m cache (deterministic — no network).
    Returns (Series, n_rebuilt)."""
    eff = pd.to_numeric(df['entry_btc_eff72'], errors='coerce') if 'entry_btc_eff72' in df else pd.Series(np.nan, index=df.index)
    need = eff.isna()
    if not need.any():
        return eff, 0
    try:
        k = pd.read_csv(BTC5M_CACHE, usecols=["open_time", "c"]).drop_duplicates("open_time").set_index("open_time").sort_index()
        T, C = k.index.values.astype("int64"), k.c.values
        om = ((pd.to_datetime(df.loc[need, 'opened_at'].astype(str).str[:19].str.replace('T', ' '), errors='coerce')
               - pd.Timestamp(0)).dt.total_seconds() * 1000)
        rb = pd.Series([btc_eff72_rebuild(int(x), T, C) if pd.notna(x) else np.nan for x in om], index=om.index)
        eff.loc[need] = rb
        return eff, int(rb.notna().sum())
    except Exception as e:                                        # noqa: BLE001
        print(f"WARNING: BTC 5m cache unreadable ({e}) — LONG_CHOP_BURST fails open on {int(need.sum())} unstamped row(s)")
        return eff, 0


def chop_burst_pass(df, keep, eff, th, rule, window_s=120.0):
    """🌀👥 Oct-4 LONG_CHOP_BURST over the first-pass keep list (engine order: the last momentum-long gate). Per era, in opened_at
    order: a kept non-probe MOMENTUM LONG is refused when long_chop_burst_block(th, eff72, gap) holds, gap = seconds since the most
    recent OTHER kept, non-probe, non-MANUAL fill of the same era (0…window_s; a refused fill is no longer a neighbour — live never
    opened it). Returns the set of refused row indices."""
    ts = pd.to_datetime(df.opened_at.astype(str).str[:19].str.replace('T', ' '), errors='coerce')
    kept = pd.Series(keep, index=df.index).astype(bool)
    nb_ok = kept & ~df.is_probe.astype(bool) & (df.entry_strategy.astype(str) != 'MANUAL') & ts.notna()
    slv = df.screen_sleeve.astype(str) if 'screen_sleeve' in df else pd.Series('', index=df.index)
    ml = (nb_ok & (df.entry_strategy.astype(str).str.startswith('MOMENTUM') | slv.str.startswith('MOM'))
          & (df.direction.astype(str) == 'LONG'))
    blocked = set()
    for era in df.era.unique():
        idx = df.index[(df.era == era) & nb_ok]
        order = sorted(idx, key=lambda j: (ts[j], j))
        for j in order:
            if not ml[j]:
                continue
            gaps = [(ts[j] - ts[m]).total_seconds() for m in order
                    if m != j and m not in blocked and 0 <= (ts[j] - ts[m]).total_seconds() <= window_s]
            if gaps and rule(th, eff.get(j), min(gaps)):
                blocked.add(j)
    return blocked


# Era registry (Sep-11: B3/B4/B5 were previously stacked by a one-off — the builder only knew
# BASE/B1/B2, so the committed MASTER_POOL had B3/B4 rows with NULL stack columns and no B5).
# Fixed eras are listed explicitly; every later batch is auto-discovered from the archive naming
# convention reports/BASELINE<n>_*.csv (n ≥ 6 → era B<n>). Archive each batch under that name
# at its pre-reset export and the pool picks it up on the next regen.
# (era, path, min_opened_at, lenient_status) — lenient_status=True keeps NaN-status rows as CLOSED
# (the B1 anchor file's legacy quirk); every other era is strict `status == "CLOSED"`.
BASE_ERA_END = "2026-07-11"   # B1/ANCHOR starts here; see the BASE cap in load()

FIXED_ERAS = [
    ('BASE', "reports/SCREENED_BASELINE.csv", None, False),
    ('B1',   "reports/BASELINE2_ANCHOR_batch0711-31_current_stack.csv", None, True),
    ('B2',   "reports/BASELINE2_batch0731-0810_orders_prereset.csv", "2026-07-31", False),
    ('B3',   "reports/BASELINE3_batch0811-0824_orders_prereset.csv", None, False),
    ('B4',   "reports/BASELINE4_batch0824-0826_first_live_orders_prereset.csv", None, False),
    ('B5',   "reports/BASELINE5_batch0826-0903_orders.csv", None, False),
]

def discover_eras():
    """FIXED_ERAS + reports/BASELINE<n>_*.csv for n ≥ 6 (one file per n; ambiguity is fatal)."""
    import glob, re
    eras = list(FIXED_ERAS)
    found = {}
    for f in sorted(glob.glob("reports/BASELINE[0-9]*_*.csv")):
        m = re.match(r"reports/BASELINE(\d+)_.*\.csv$", f)
        # 10-16a: '_decisions' = the decisions-journal export archived beside a batch (B22) — not an orders archive
        if not m or int(m.group(1)) < 6 or '_split_report' in f or 'ANCHOR' in f or '_decisions' in f:
            continue
        n = int(m.group(1))
        if n in found:
            raise SystemExit(f"FATAL: two archive files for BASELINE{n}: {found[n]} and {f} — keep one")
        found[n] = f
    for n in sorted(found):
        eras.append((f'B{n}', found[n], None, False))
    return eras

def load():
    frames = []
    for era, path, min_open, lenient in discover_eras():
        d = pd.read_csv(path, low_memory=False)
        if era == 'BASE':
            # 🔒 BASE ERA CAP (2026-09-21 fix): SCREENED_BASELINE.csv is the SCREENED COMBINED pool,
            # and every new batch gets appended to COMBINED at its review (v17 appended B9's three
            # momentum longs on Sep-19). Those rows then appear BOTH here and in their own
            # BASELINE<n> archive → the locked dedup key collides and the build dies. BASE is an
            # ERA (Jun-17 → Jul-10, before B1/ANCHOR starts Jul-11), so cap it at that boundary and
            # let each later era come from its own archive. Restores BASE to its historical 83 rows.
            d = d[d.opened_at < BASE_ERA_END]
        else:  # BASE is already the screened CLOSED set
            st = d.status.fillna("CLOSED") if lenient else d.status
            d = d[st == "CLOSED"]
            if min_open:
                d = d[d.opened_at >= min_open]
        d = d.copy(); d['era'] = era
        frames.append(d)
    n_eras = len(frames)
    # Schema: the gate-load-bearing `required` columns must be present in EVERY era (strict
    # intersection, fails loudly on drift); everything else is UNIONED (NaN where an era predates
    # the column) so later-era shadow/BE-lock columns survive the regen (review Sep-11: a strict
    # intersection silently dropped 23 B3/B4 columns).
    # ONE exception on record: the stack's MOM fallback reads `screen_sleeve` (union-only, BASE-populated) —
    # verified Sep-11 it never disagrees with the required `entry_strategy`, so the union is stack-neutral.
    inter = set.intersection(*[set(d.columns) for d in frames])
    cols = set.union(*[set(d.columns) for d in frames])
    # gate-load-bearing columns must survive the N-way intersection — a schema
    # drift in ONE era file would otherwise silently shrink the analysis surface
    required = ['opened_at', 'pair', 'direction', 'pnl', 'pnl_percentage', 'peak_pnl',
                'entry_strategy', 'entry_rsi_prev', 'entry_pos_di', 'entry_adx',
                'entry_btc_rsi', 'entry_btc_dist_from_ema13_pct', G,
                'entry_pair_volume_24h_usd', 'entry_atr_pct', 'entry_ema5_stretch',
                'entry_btc_regime', 'entry_global_volume_ratio', 'entry_btc_ema20_slope',
                # 🪃 Sep-25 FLIP_FAN_WEAK_BOUNCE inputs (review fix: a missing era column must fail loudly, not fail open)
                'entry_ema20_slope', 'entry_pair_ema20_ema50_gap_pct',
                # 🧊 Sep-25 MOM_SHORT_C1_REGIME inputs (a missing era column must fail loudly)
                'entry_pattern_c1_match',
                # FAKE_BULL_GUARD gate columns (2026-08-14a) — schema drift must fail loudly
                'confidence', 'entry_bull_pct', 'entry_btc_trend_gap_pct',
                'cell_multiplier', 'cell_multiplier_source', 'pattern_cell_source', 'status',
                # fade-SL/lock CF load-bearing (review fix: schema drift here must fail loudly,
                # else every fade loser silently re-prices to the full stop)
                'close_reason', 'entry_price', 'post_exit_running_high', 'post_exit_final_pnl']
    missing = [c for c in required if c not in inter]
    if missing:
        raise SystemExit(f"FATAL: gate columns missing from the {n_eras}-way intersection: {missing}")
    cols.discard('id')  # locked rule: NEVER use `id` (resets on paper reset) — keep it out of the pool
    cols = sorted(cols)  # deterministic column order (review fix: set order reshuffled every regen)
    df = pd.concat([d.reindex(columns=cols) for d in frames], ignore_index=True, sort=False)
    dup = df.duplicated(subset=['opened_at', 'pair', 'direction'])
    if dup.any():
        raise SystemExit(f"FATAL: {dup.sum()} duplicate rows on the locked dedup key "
                         f"(opened_at, pair, direction) — era boundaries overlap")
    return df

def main(allow_proxy=False):
    df = load()
    src = df.cell_multiplier_source.fillna('') + df.pattern_cell_source.fillna('')
    df['is_probe'] = src.str.upper().str.contains('PROBE')
    # Sep-15 gate 60: BEARRUN_SHORT probe fills (lev mult < 1 = 1× effective) are PROBE-EXEMPT like every other 1× probe
    # (full-size-only rule); armed sleeve fills keep their own entry_strategy and must never be read as MOM-short.
    if 'cell_lev_multiplier' in df.columns:
        _lev = pd.to_numeric(df.cell_lev_multiplier, errors='coerce')
        # 10-08b (252): judged at TODAY's frozen lev (the master prices every BEARRUN fill at it) — a 1× probe only while it is ≤ 0.05
        if BEARRUN_LEV_FROZEN <= 0.05:
            df['is_probe'] = df['is_probe'] | ((df.entry_strategy.astype(str) == 'BEARRUN_SHORT') & (_lev < 1.0))
    # 🎲¼ 10-21 (DECISION_LOG 341): FRENZY_WILLY_HT = a QUARTER-size WILLY on turnover-blocked setups — a reduced-size line under the
    # full-size-only rule (PROBE_EXEMPT, its own line; never blended into FRENZY_WILLY's full-size row, never re-SIZED). 10-26a (DECISION_LOG
    # 377): its EXIT is WILLY's (V2b) → its pct is re-walked from WILLY_EXIT_CF.csv like WILLY's, $ at its as-traded quarter size (0 master fills at 10-26a).
    df['is_probe'] = df['is_probe'] | (df.entry_strategy.astype(str) == 'FRENZY_WILLY_HT')
    df['is_door'] = src.str.contains('CALM3D')
    vol = df.entry_pair_volume_24h_usd
    # 🔥 Sep-18 long heat block parity — the engine's own pure rule with the SHIPPED thresholds pinned here
    # (builder convention: the stack version freezes its numbers). 30d reading: stamped column when the
    # fill has it, else the hourly series from scripts/build_btc_off30d.py; missing → fail-open like live.
    import os, sys
    from types import SimpleNamespace
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from services.trading_engine import long_heat_eval, long_megacap_block, long_chop_burst_block, fade_late_arm_cf, flip_fan_weak_bounce, mom_short_c1_regime_block, calm3d_btc_atr_floor_block
    from services.indicators import rsi_mom_loadx_block, fade_laggard_block
    # ⏱ Sep-24 frozen fade exit constants for the late-arm CF (live values at ship; builder pins a STACK_VERSION)
    _FADE_TH = SimpleNamespace(spike_fade_late_arm_after_min=FADE_LATE_ARM_AFTER_MIN_FROZEN, spike_fade_late_arm_peak=FADE_LATE_ARM_PEAK_FROZEN,   # 10-21b: frozen-to-config constants
                               runner_trail_short_arm_peak=0.40, runner_trail_short_atr_mult=0.5,
                               runner_trail_short_giveback_frac=0.35, runner_trail_short_be_ratchet_enabled=False,
                               runner_trail_short_be_lock_pct=0.10)
    # frozen stack constants (the builder pins a STACK_VERSION, it does not read hot config) — Sep-23: mega-cap rank ≤10
    # Oct-5 (DECISION_LOG 208): REVERTED to the 3-leg rule 0.07 / 64 / 80 (values below). History — Sep-25 (DECISION_LOG 116): heat block re-scoped to breadth only — BTC legs 0 (off), bull 80 → 85, washed-out exemption kept
    _HEAT_TH = SimpleNamespace(long_heat_block_enabled=True, long_heat_btc_slope_min=0.07, long_heat_btc_rsi_prev_min=64.0,
                               long_heat_bull_pct_min=80.0, long_heat_exempt_off30d_max=-10.0,
                               long_megacap_rank_max=0)   # 🧱 11-11a (DL 527, operator "master should reflect the real current filters"): OFF as live since DL 506 (was 10)
    # 🪃 Sep-25 frozen fan-flip weak-bounce constants (live values at ship; DECISION_LOG 113)
    _FLIP_TH = SimpleNamespace(flip_fan_weak_bounce_enabled=True, flip_fan_weak_bounce_gap_max=0.0,
                               flip_fan_weak_bounce_slope_max=0.15)
    # 🧊 Sep-25 frozen C1 momentum-short regime block (live value at ship; DECISION_LOG 114)
    _C1_TH = SimpleNamespace(momentum_short_c1_block_regimes='STRONG_BEAR')
    # 🌫 Sep-27 frozen CALM3D BTC-ATR floor (live value at ship; DECISION_LOG 118)
    _CALM3D_TH = SimpleNamespace(nonexp_calm3d_btc_atr_min=0.08)
    _LOADX_TH = SimpleNamespace(long_rsi_momentum_adx_max=21.0)   # 🧭 Sep-29 freeze (DECISION_LOG 126) — ledger warns if live drifts
    # 🪤 Sep-29 fade laggard gate (DECISION_LOG 128): frozen thresholds; inputs = the order stamps when present (post-ship fills),
    # else rebuilt from the closed-bar 5m kline cache by the research feature factory (the exact columns the rule was found on).
    _LAG_TH = SimpleNamespace(spike_fade_lag_ndi_min=16.1, spike_fade_lag_btc_gap_min=0.0)
    _lag_ndi, _lag_gap = fade_laggard_inputs(df)
    _fb_rec = fade_freshbreak_inputs(df, allow_proxy=allow_proxy)   # 🧯 10-08c FRESHBREAK kline recompute (pre-ship verdicts; post-ship = parity print only)
    # 🌀👥 Oct-4 frozen chop ∧ burst block (live values at ship; DECISION_LOG 201) — ledger/test pin these to trading_config.json
    _CB_TH = SimpleNamespace(long_chop_burst_block_enabled=True, long_chop_burst_eff72_max=0.007, long_chop_burst_window_s=120.0)
    # 📐 Oct-13 frozen SURGE_LONG EMA13−EMA50 gap floor (live value at ship; DECISION_LOG 287) — tests/test_surge_long_ema_gap.py pins it to trading_config.json
    from services.surge import surge_long_ema_gap_block
    _SURGE_GAP_TH = SimpleNamespace(surge_long_min_ema13_50_gap_pct=0.0)
    _off30 = {}
    if os.path.exists("reports/btc_off30d_hourly.csv"):
        _o = pd.read_csv("reports/btc_off30d_hourly.csv")
        _off30 = dict(zip(_o.hour_utc, _o.btc_off30d_high_pct))
    else:
        print("WARNING: reports/btc_off30d_hourly.csv missing — LONG_HEAT_BLOCK fails open on unstamped rows")
    def _row_off30d(r):
        v = r.get('entry_btc_off30d_high_pct')
        if v is not None and pd.notna(v):
            return float(v)
        return _off30.get(str(r.opened_at)[:13].replace('T', ' ') + ':00')
    keep, reason, spnl, scale = [], [], [], []
    _brk_rows = set()   # 🪜 10-21b: rows the bracket cap re-sized (size_note +BRACKET_CAP)
    # door same-pair <=90min re-fire detection (cooldown), computed per era
    df['_ts'] = pd.to_datetime(df.opened_at.str[:19], errors='coerce')
    cooldown_idx = set()
    for era in df.era.unique():
        last = {}
        d = df[(df.era == era) & df.is_door].sort_values('_ts')
        for i, r in d.iterrows():
            if r.pair in last and (r._ts - last[r.pair]).total_seconds() <= 90 * 60:
                cooldown_idx.add(i)
            last[r.pair] = r._ts
    for i, r in df.iterrows():
        p = r.pnl; strat = str(r.entry_strategy); slv = str(r.get('screen_sleeve') or '')
        v = vol[i] if pd.notna(vol[i]) else None
        k, why = True, ''
        if strat == 'MANUAL':
            k, why = False, 'MANUAL_EXEMPT'   # 🖐 Sep-29: operator-opened — never a stack trade, never in the ledger
        elif r.is_probe:
            why = 'PROBE_EXEMPT'
        # probes stay PROBE_EXEMPT even on a blacklisted pair (never a stack trade; separate full-size-only line) — deliberate
        _blr = stack_pair_blacklist_reason(strat, r.pair) if (not r.is_probe and strat != 'MANUAL') else ''
        if _blr:
            k, why = False, _blr   # 🚫 10-08c: today's universe / sleeve blacklists refuse the pair before any sleeve gate (engine order)
        elif not r.is_probe and strat != 'MANUAL':
            if strat == 'BULLRUN_LONG':
                _brb = bullrun_stack_block(r)   # 🌊 11-10 (DL 518): today's full Bull-Run gate chain (was: blacklist only)
                if _brb:
                    k, why = False, _brb
            elif strat == 'BEARRUN_SHORT':
                why = 'BEARRUN_SLEEVE'   # kept, but its OWN sleeve — MOM-short reads must filter entry_strategy == 'MOMENTUM'
            elif strat == 'SURGE_SHORT':
                k, why = False, 'SURGE_SHORT_OFF'   # 🐻⚡ Oct-4 (DECISION_LOG 200): surge_short_enabled = false → today's stack never opens it
            elif strat == 'SURGE_LONG':
                why = 'SURGE_SLEEVE'     # ⚡ Sep-30: kept as its OWN sleeve (BTC spike trigger) — never a momentum row; Oct-4: probe size (lev 0.05)
                # 📐 Oct-13 (DECISION_LOG 287): EMA13−EMA50 gap < 0 refused (services.surge.surge_long_ema_gap_block on the stamp G; unreadable =
                # kept, fail-open like the engine). The master holds NO SURGE_LONG fill at ship → nothing re-prices, STACK_VERSION stays.
                if surge_long_ema_gap_block(_SURGE_GAP_TH, r.get(G)) == 'SURGE_LONG_EMA_GAP':
                    k, why = False, 'SURGE_LONG_EMA_GAP'
            elif strat == 'FRENZY_WIDE':
                k, why = False, 'FRENZY_WIDE_OFF'   # ⛔ 10-14b (DECISION_LOG 291): frenzy_wide_enabled = false → today's stack never opens it
            elif strat == 'EXHAUSTION_SHORT':
                why = 'EXHAUSTION_SLEEVE'  # 🪫 11-18 (DECISION_LOG 578): its own SHORT sleeve (FRENZY coin RSI exhaustion) — never a momentum / flip row; priced as traded (no master fill at ship)
            elif strat == 'DISTRIBUTION_SHORT':
                why = 'DISTRIBUTION_SLEEVE'  # 📉 11-18 (DECISION_LOG 586): its own SHORT sleeve (FRENZY coin red volume candle + top traders cutting) — never a momentum / flip row; priced as traded
            elif strat == 'NOSPOT_SHORT':
                why = 'NOSPOT_SLEEVE'  # 🚫🔭 12-11 (DECISION_LOG 727): its own SHORT sleeve (EXH signal on a no-spot coin) — never a momentum / flip row; priced as traded (no master fill at ship)
            elif strat == 'ENCORE_SHORT':
                why = 'ENCORE_SHORT_SLEEVE'  # 🔁🩳 12-29 (DECISION_LOG 870): its own SHORT sleeve (re-short after an EXH take profit) — never a momentum / flip row; priced as traded (no master fill at ship)
            elif strat == 'ENCORE_LONG':
                why = 'ENCORE_SLEEVE'  # 🔁💰 12-01 (DECISION_LOG 677): its own LONG sleeve (re-buy of an HT coin) — never a momentum row; priced as traded (no master fill at ship)
            elif strat == 'FLATBASE_SHORT':
                why = 'FLATBASE_SLEEVE'  # 🩳 10-22 (DECISION_LOG 348): its own SHORT sleeve (FRENZY episode on a flat base) — never a momentum / flip row; priced as traded (first master fill B24)
            elif strat == 'FRENZY_LITE_RETRY':
                why = 'FRENZY_SLEEVE'    # 🔁 10-19 (DECISION_LOG 316): LITE's green-bar retry — its own entry_strategy, never a momentum row (no master fill yet)
            elif strat in ('FRENZY_LONG', 'FRENZY_LITE', 'FRENZY_WILLY'):   # 🎲 Oct-8 (251) WILLY: same tag, never a momentum row
                why = 'FRENZY_SLEEVE'    # 🔥 Oct-3: OBSERVATION — the volume-frenzy sleeve's own row (40-fill review), never a momentum row · 🪶 Oct-7 LITE (243): same (no LITE fill in the master yet → nothing re-prices, STACK_VERSION stays)
            elif strat == 'SPIKE_FADE':
                if v is not None and v >= 20e6: k, why = False, 'FADE_MAXVOL'   # Sep-14 ceiling — engine order: first fade gate
                elif r.entry_btc_rsi > 50: k, why = False, 'FADE_BRSI50'  # engine uses strict > (50.0 passes); Sep-24 45→50 (DECISION_LOG 112)
                elif pd.notna(r.entry_btc_dist_from_ema13_pct) and r.entry_btc_dist_from_ema13_pct > 0: k, why = False, 'FADE_BD13'
                elif v is not None and v < 2e6: k, why = False, 'FLOOR_2M'
                # 🧯 10-08c: pre-ship fills judged on the engine's own rsi_prev1 (kline recompute, stamp-anchored), not the rsi_prev2 proxy
                elif fade_freshbreak_block(r.opened_at, _fb_rec.get(i), r.entry_rsi_prev, r[G]): k, why = False, 'FADE_FRESHBREAK'
                # 🪤 Sep-29: laggard squeeze — pair daily −DI > 16.1 while BTC 4h EMA50 > EMA200 (indicators.fade_laggard_block; engine
                # tests it LAST among the fade gates; fail-open on a missing reading). DECISION_LOG 128.
                elif fade_laggard_block(_LAG_TH, _lag_ndi.get(i), _lag_gap.get(i)): k, why = False, 'FADE_LAGGARD'
            elif strat == 'SPIKE_CHASE' and not SPIKE_CHASE_ENABLED_FROZEN:
                k, why = False, 'SPIKE_CHASE_OFF'   # 🌊 11-10 (DL 518 audit): spike_chase_enabled = false since 2026-08-21 → today's stack never opens it
            elif strat == 'SPIKE_BOUNCE' and not SPIKE_BOUNCE_ENABLED_FROZEN:
                k, why = False, 'SPIKE_BOUNCE_OFF'  # 🌊 11-10 (DL 518 audit): spike_bounce_enabled = false since 2026-08-10
            elif strat == 'SPIKE_CHASE':
                sa = (r.entry_ema5_stretch / r.entry_atr_pct) if (pd.notna(r.entry_atr_pct) and r.entry_atr_pct) else None
                if v is not None and v < 2e6: k, why = False, 'FLOOR_2M'
                elif sa is not None and sa > 1.5: k, why = False, 'CHASE_STRETCH15'
            elif strat == 'SPIKE_BOUNCE':
                pg = r[G] if pd.notna(r[G]) else None
                if v is not None and v < 2e6: k, why = False, 'FLOOR_2M'
                elif pg is not None and not (-1.0 < pg <= -0.125): k, why = False, 'BOUNCE_PGAP'
                elif pd.notna(r.entry_btc_rsi) and r.entry_btc_rsi < 50: k, why = False, 'BOUNCE_BRSI'
                elif any(x in str(r.entry_btc_regime) for x in ('STRONG_BEAR', 'HEALTHY_BEAR')): k, why = False, 'BOUNCE_REGIME'
            elif strat.startswith('FLIP:FAN') and str(r.direction) == 'SHORT':
                # Aug-23 FAN-gate bearish-BTC filter (flip_fan_btc_ema13_max=-0.08): a FAN_RATIO_GATE short is
                # refused while BTC sits above -0.08% vs its 5m EMA13. Engine: strict >, fail-open on a missing
                # distance. Added Sep-16 (builder never carried the flip gates; GIGGLE/ONDO/TRB read as kept).
                bd13 = r.entry_btc_dist_from_ema13_pct
                if pd.notna(bd13) and float(bd13) > -0.08: k, why = False, 'FLIP_FAN_BTC_EMA13'
                # Sep-25: 🪃 weak-bounce block — pair below its trend (EMA13−EMA50 gap < 0) AND gentle EMA20 slope (< 0.15).
                # Rule = engine flip_fan_weak_bounce (fail-open on unstamped fields). Live parity, DECISION_LOG 113.
                elif flip_fan_weak_bounce(_FLIP_TH, r.get('entry_pair_ema20_ema50_gap_pct'), r.get('entry_ema20_slope')):
                    k, why = False, 'FLIP_FAN_WEAK_BOUNCE'
            elif strat.startswith('MOMENTUM') or slv.startswith('MOM'):
                if i in cooldown_idx: k, why = False, 'CALM3D_REENTRY'
                elif r.is_door and pd.notna(r.entry_pos_di) and r.entry_pos_di < 28: k, why = False, 'CALM3D_DMI_DI'
                elif r.is_door and pd.notna(r.entry_adx) and r.entry_adx < 21: k, why = False, 'CALM3D_DMI_ADX'
                # Sep-27: 🌫 CALM3D BTC-ATR floor — a door long on a DEAD tape (BTC ATR < 0.08) is refused (engine
                # calm3d_btc_atr_floor_block; fail-open on a missing stamp). Live parity, DECISION_LOG 118.
                elif r.is_door and calm3d_btc_atr_floor_block(_CALM3D_TH, r.get('entry_btc_atr_pct')): k, why = False, 'CALM3D_BTC_ATR_MIN'
                elif (str(r.direction) == 'LONG'
                      and long_heat_eval(_HEAT_TH, r.entry_btc_ema20_slope, r.get('entry_btc_rsi_prev'), r.entry_bull_pct, _row_off30d(r))[1]):
                    k, why = False, 'LONG_HEAT_BLOCK'
                # Sep-23: 🏦 mega-cap exclusion — momentum longs refused at RAW eligible-universe rank ≤ long_megacap_rank_max
                # (engine long_megacap_block; fail-open on an unstamped rank). Live parity, DECISION_LOG 110.
                elif str(r.direction) == 'LONG' and long_megacap_block(_HEAT_TH, r.get('entry_pair_rank')):
                    k, why = False, 'LONG_MEGACAP_BLOCK'
                # Sep-29: 🧭 low-ADX RSI-momentum leg — momentum longs refused when RSI(12) < RSI two candles ago AND pair ADX <
                # long_rsi_momentum_adx_max (indicators.rsi_mom_loadx_block; stamp entry_rsi_prev IS rsi_prev2; fail-open). DECISION_LOG 126.
                elif str(r.direction) == 'LONG' and rsi_mom_loadx_block(_LOADX_TH, r.get('entry_rsi'), r.get('entry_rsi_prev'), r.get('entry_adx')):
                    k, why = False, 'LONG_RSI_MOM_LOADX'
                # Sep-25: 🧊 C1 momentum shorts refused in STRONG_BEAR (engine mom_short_c1_regime_block, checked BEFORE the
                # pair-vol ceiling like the engine; fail-open on missing flag/regime). Live parity, DECISION_LOG 114.
                elif (str(r.direction) == 'SHORT'
                      and mom_short_c1_regime_block(_C1_TH, r.get('entry_pattern_c1_match'), r.get('entry_btc_regime'))):
                    k, why = False, 'MOM_SHORT_C1_REGIME'
                # Sep-18: momentum_short_pair_vol_max 1.0 → 0.86 (live parity; engine: strict >=, fail-open on missing PVR).
                elif (str(r.direction) == 'SHORT' and pd.notna(r.entry_pair_volume_ratio)
                      and float(r.entry_pair_volume_ratio) >= 0.86): k, why = False, 'MOM_SHORT_PAIRVOL'
                # 🛡 FAKE_BULL_GUARD gate REMOVED 2026-08-16 (guard reverted by its own locked
                # gate 47: forward 12-block replay 6W/6L·net+4.65pp — see DECISION_LOG). The
                # stack no longer blocks this cohort; columns stay load-bearing for the record.
        # CF P&L for kept trades
        sp = p
        # fade SL -1.5 (41e): SL-stopped fade losers re-priced — survive if worst-ever
        # adverse < 1.5% (post-exit running high vs entry, short side), outcome = held
        # trajectory endpoint; else full stop at -1.5. Non-SL exits (EMA13/SPIKE_LOCK) untouched.
        if (k and not r.is_probe and strat == 'SPIKE_FADE' and p < 0
                and str(r.get('close_reason') or '').startswith(('STOP_LOSS', 'SPIKE_LOCK'))
                and pd.notna(r.pnl_percentage) and r.pnl_percentage != 0):
            dpp = abs(p / r.pnl_percentage)
            worst = None
            if pd.notna(r.get('post_exit_running_high')) and pd.notna(r.entry_price) and r.entry_price:
                worst = (r.post_exit_running_high / r.entry_price - 1) * 100  # adverse % for the short
            if worst is not None and worst < 1.5 and pd.notna(r.get('post_exit_final_pnl')):
                sp = r.post_exit_final_pnl * dpp
            else:
                sp = -1.5 * dpp
            why = why or 'CF_FADE_SL15'
        # ⏱ Sep-24 FADE LATE-ARM (DECISION_LOG 111): stamps-only CF — a never-armed fade still open past 15 min whose
        # (max) peak came AFTER minute 15 inside [0.30, 0.40) is re-priced to the late trail floor. It supersedes the
        # SL15 reprice (the late trail fires at the post-15 peak, before any later stop). Exposed late winners (armed
        # normally after 15) stay as lived — their post-15 path is not stamped, so this CF is OPTIMISTIC by design.
        if k and not r.is_probe and strat == 'SPIKE_FADE' and pd.notna(r.pnl_percentage) and r.pnl_percentage != 0:
            _o = pd.to_datetime(r.opened_at, errors='coerce')
            _pmin = (pd.to_datetime(r.get('peak_reached_at'), errors='coerce') - _o).total_seconds() / 60 if pd.notna(r.get('peak_reached_at')) else None
            _dmin = (pd.to_datetime(r.closed_at, errors='coerce') - _o).total_seconds() / 60 if pd.notna(r.get('closed_at')) else None
            _cf = fade_late_arm_cf(_FADE_TH, r.pnl_percentage, r.peak_pnl, _pmin, _dmin, r.entry_atr_pct)
            if _cf is not None:
                sp = _cf * abs(p / r.pnl_percentage); why = 'CF_FADE_LATE_ARM'
        # 🐳 Oct-1 FADE CAP 0.5 % ON ALL PAIRS (DECISION_LOG 165/167/168): every kept fade an older cap throttled is re-priced at
        # today's ticket = min(desired, 0.5 % × 24h volume, ceiling) — same pct, bigger ticket, applied AFTER the SL15 / late-arm
        # CFs (losers scale too). The scale is stored in stack_ticket_scale: a pct derived from stack_pnl MUST divide by it
        # (stack_pnl / stack_ticket_scale / notional_value). Untagged rows get the CF_FADE_CAP05 tag; CF-tagged rows keep theirs.
        # current_stack_ledger --batch rows do not mirror this (a fresh batch fade already sits at the live 0.5 % ticket).
        tsc = 1.0
        if k and not r.is_probe and strat == 'SPIKE_FADE':
            tsc = fade_cap05_scale(r.get('entry_desired_notional'), r.get('entry_pair_volume_24h_usd'), r.get('notional_value'), r.get('liquidity_capped'))
            if tsc != 1.0:
                # 🪜 10-21b: the bigger ticket may not exceed what the exchange brackets allowed this fill (same leverage, notional leg)
                _bf, _bc, _ = bracket_cap_row(r, _fnum(r.get('leverage')) or 1.0, tsc)
                if _bc:
                    tsc *= _bf; _brk_rows.add(i)
                if tsc != 1.0:
                    sp = sp * tsc; why = why or 'CF_FADE_CAP05'
        scale.append(tsc)
        if k and not r.is_probe and (strat.startswith('MOMENTUM') or slv.startswith('MOM')) and str(r.direction) == 'LONG':
            pk, atr = r.peak_pnl, (r.entry_atr_pct if pd.notna(r.entry_atr_pct) else 99)
            if pd.notna(pk) and 0.40 <= pk < 0.45 and pd.notna(r.pnl_percentage) and r.pnl_percentage < max(pk - atr, 0.10) and r.pnl_percentage != 0:
                sp = max(pk - atr, 0.10) / 100 * abs(p / (r.pnl_percentage / 100)); why = why or 'CF_ARM040'
            # (the crowd-sprint de-mux lives in today_size_rule since 10-06c — applied in the final re-price, after stack_pct)
        keep.append(k); reason.append(why); spnl.append(sp if k else 0.0)
    # 🌀👥 Oct-4 LONG_CHOP_BURST (operator ARMED override, DECISION_LOG 201): second pass — needs every row's first-pass keep (the
    # neighbours are fills of ANY sleeve). Rule = engine long_chop_burst_block with the frozen 0.007 / 120 s.
    # 🟢 10-06d (DECISION_LOG 231/234): today FRENZY_WIDE opens only hold-green setups — replay the engine's own rule on the stamps, BEFORE
    # the chop-burst pass (review: a WIDE fill refused today must not count as a burst neighbour). Streak: stamp entry_frenzy_above_streak
    # (B18+), else reports/WIDE_STREAK_REBUILD.csv (frenzy_walk on 1499 public 5m bars), else refused = fail-closed like the engine.
    from services.frenzy import frenzy_wide_hold_green_block
    _hg_th = SimpleNamespace(frenzy_wide_hold_green_streak=WIDE_HG_STREAK_FROZEN)
    try:
        _w = pd.read_csv("reports/WIDE_STREAK_REBUILD.csv")
        _wsr = {(str(a)[:19].replace(" ", "T"), p, d_): (s_, c_) for a, p, d_, s_, c_ in zip(_w.opened_at, _w.pair, _w.direction, _w.above_streak, _w.code)}
    except FileNotFoundError:
        _wsr = {}
    _pos0 = {ix: n for n, ix in enumerate(df.index)}
    _hg_src = {"stamp": 0, "rebuild": 0, "none (fail-closed)": 0}
    for i, r in df[df.entry_strategy.astype(str) == "FRENZY_WIDE"].iterrows():
        n = _pos0[i]
        if not keep[n]:
            continue
        _code = wide_hg_code(r.opened_at, r.get("entry_atr_pct"))   # the engine judges ATR before colour · 10-08a: the era's cap (2.5 pre-raise)
        _st = pd.to_numeric(r.get("entry_frenzy_above_streak"), errors="coerce")
        if pd.notna(_st):
            _hg_src["stamp"] += 1
        else:
            _hit = _wsr.get((str(r.opened_at)[:19].replace(" ", "T"), r.pair, str(r.direction)))
            if _hit is not None:
                _st = _hit[0]; _hg_src["rebuild"] += 1
                assert _hit[1] == _code, f"WIDE_STREAK_REBUILD code {_hit[1]} != stamp-derived {_code} for {r.pair} {r.opened_at}"
            else:
                _st = None; _hg_src["none (fail-closed)"] += 1
        _ret = pd.to_numeric(r.get("entry_frenzy_bar_ret_pct"), errors="coerce")
        _blk = frenzy_wide_hold_green_block({"above_streak": (None if _st is None or pd.isna(_st) else int(_st)),
                                             "bar_ret_pct": (None if pd.isna(_ret) else float(_ret))}, _code, _hg_th)
        if _blk:
            keep[n] = False; reason[n] = _blk; spnl[n] = 0.0
    print(f"WIDE hold-green replay: streak from {_hg_src}")
    # 🐻 10-08a (DECISION_LOG 250): FRENZY / WIDE / LITE refused on a bearish day — the engine's own pure rule on the two stamps the fill
    # carries (the very values the live gate reads); undecidable (a stamp missing / NaN with the other not ≥ 0) = kept (fail-open).
    _bd = {"blocked": 0, "kept": 0}
    for i, r in df[df.entry_strategy.astype(str).isin(list(FRENZY3))].iterrows():
        n = _pos0[i]
        if not keep[n]:
            continue
        if frenzy_bearish_stack_block(r.entry_strategy, pd.to_numeric(r.get("entry_btc_1d_ret_pct"), errors="coerce"),
                                      pd.to_numeric(r.get("entry_btc_trend_gap_pct"), errors="coerce")):
            keep[n] = False; reason[n] = "FRENZY_BEARISH_DAY"; spnl[n] = 0.0; _bd["blocked"] += 1
        else:
            _bd["kept"] += 1
    print(f"FRENZY_BEARISH_DAY: {_bd}")
    # 📏 (DECISION_LOG 528) TRIPWIRE: the C5 re-size put momentum longs at 1 × 10× (and LITE / RETRY / WILLY / HT / Flatbase at new margins); this
    # builder still freezes the 11-11a sizes and its momentum-long margin rule cannot price a fill above the leverage it traded at → a momentum
    # long opened after the DL 528 deploy would be priced wrong SILENTLY. Was a stop until 11-14a (DL 549): those fills (momentum shorts and
    # probes included — they were at their live size anyway) are now priced AS TRADED at the end of the build, until the $ re-freeze ships.
    _c5_late = set()
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import scout_gatekit as _GK528
        _c5_ms = _GK528.dl_deploy_ms(528, lag_min=0, label="C5 re-size (master tripwire)")
    except Exception:
        _c5_ms = None
    if _c5_ms is None:   # (DL 549 deep review) never price post-C5 fills at the frozen sizes silently
        raise SystemExit("DL 528 / 549: the C5 re-size deploy time could not be read (scout_gatekit / git log) — cannot tell which fills are AS_TRADED_C5")
    if _c5_ms is not None:
        _o528 = pd.to_datetime(df.opened_at.astype(str).str.replace(" ", "T").str[:19], format="ISO8601", errors="coerce")
        _late = df[(_o528 >= pd.Timestamp(_c5_ms, unit="ms")) & df.entry_strategy.astype(str).isin(["MOMENTUM", "FRENZY_LITE", "FRENZY_LITE_RETRY",
                                                                                                    "FRENZY_WILLY", "FRENZY_WILLY_HT", "FLATBASE_SHORT"])]
        # 11-14a (DECISION_LOG 549): no longer a stop — these fills keep their AS-TRADED size ($ = stack_pct × their own notional, ticket
        # scale 1, size_note AS_TRADED_C5) instead of the frozen 11-11a sleeve sizes the builder cannot price them at; % columns are
        # size-free. The full $ re-freeze (sleeve sizes + momentum-long margin rule) stays a reviewed step of its own.
        _c5_late = set(_late.index)
        if len(_late):
            print(f"DL 528 / 549: {len(_late)} fill(s) opened after the C5 re-size keep their AS-TRADED $ (size_note AS_TRADED_C5)")
    # 🧱 11-11a (DECISION_LOG 527): the ARMED WATCH-LINE FILTERS — the engine's own pure rules (services/watch_filters.py, frozen cuts) on the
    # stamps each fill carries (the very values the live gates read); an unreadable input never blocks (fail-open, as live). Two inputs older
    # fills do not carry are rebuilt the best case's way: the market-hot share (scout_ml_mkt_hot_watch — a fill's own entry_mkt_up4h_pct stamp
    # wins, the rest from the rolling top-100 1 h closes) and the BTC 1 d EMA50 / EMA200 gap (scout_fade_late_weak.late_gap on its cached
    # daily bars). A rebuild that cannot complete stops the build (never a partial market-hot set). The namespace = each line's live switch (DL 576).
    import time as _wtime
    from services import watch_filters as WF
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import scout_ml_mkt_hot_watch as _MH, scout_fade_late_weak as _LW
    # (DL 576) today's stack = each line's switch as in trading_config.json (a line switched OFF — e.g. LITE_BTC_RSI_HOT, DL 570 — no longer
    # blocks master rows); a key missing from the JSON = ON (the frozen 527 behaviour for every armed line)
    _wf_cfg = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trading_config.json"))).get("thresholds", {})
    _WF_TH = SimpleNamespace(**{k: (_wf_cfg.get(k, True) is True) for k in WF.TOGGLES.values()},
                             frenzy_willy_ht_min_dip_pct=_wf_cfg.get("frenzy_willy_ht_min_dip_pct", 0))   # 🧱 (594) the HT near-high cut (0 / missing = off)
    _wo = pd.to_datetime(df.opened_at.astype(str).str.replace(" ", "T").str[:19], format="ISO8601", errors="coerce")
    _es = df.entry_strategy.astype(str)
    _prb = (df.is_probe.astype(str).str.lower().isin(("true", "1", "1.0")) if "is_probe" in df else pd.Series(False, index=df.index))
    for _pc in ("cell_multiplier_source", "pattern_cell_source"):
        if _pc in df:
            _prb = _prb | df[_pc].astype(str).str.upper().str.contains("PROBE")
    _mlm = (_es.isin(["MOMENTUM", "", "nan"]) & (df.direction.astype(str) == "LONG") & ~_prb)   # review: probes are exempt live (open_position guard)
    _hot = pd.Series(np.nan, index=df.index)
    if _mlm.any():
        _hd = pd.DataFrame({"o": _wo[_mlm]}, index=df.index[_mlm])
        if _MH.STAMP in df:
            _hd[_MH.STAMP] = pd.to_numeric(df.loc[_mlm, _MH.STAMP], errors="coerce")
        _need = _hd[_MH.needs_rebuild(_hd)].o
        _closes, _complete = pd.DataFrame(), True
        for _try in range(6):
            if not len(_need):
                break
            _now = int(_wtime.time() * 1000)
            _closes, _complete = _MH.fetch_closes(int(_need.min().value // 10**6), _now, days=sorted(set(_need.dt.normalize())))
            if _complete:
                break
            if _MH.LS._cooling(_now + 5 * 60_000):
                raise SystemExit("WATCH filters: Binance cooldown active (429 / 418) — re-run the build once it has expired")
            print(f"WATCH filters: market-hot read incomplete (try {_try + 1} / 6) — waiting 65 s")
            _wtime.sleep(65)
        if not _complete:
            raise SystemExit("WATCH filters: market-hot read incomplete — re-run the build in a few minutes")
        _br = _MH.breadth_series(_closes) if len(_closes) else pd.Series(dtype=float)
        _sc = _MH.score(_hd, _br)
        _hot.loc[_hd.index] = pd.to_numeric(_sc.breadth, errors="coerce").values if "breadth" in _sc else np.nan
    _msm = (_es.eq("MOMENTUM") & df.direction.astype(str).eq("SHORT") & ~_prb)   # 🧱 (561) momentum shorts (probes exempt live, like _mlm)
    _fdm = _es.eq("SPIKE_FADE") | _msm
    _gap1d = pd.Series(np.nan, index=df.index)
    if _fdm.any():
        _k1d, _k1d_note = _LW.load_btc_1d(int(_wtime.time() * 1000), fetch=True)
        if _k1d is None:
            raise SystemExit(f"WATCH filters: BTC 1d bars unavailable ({_k1d_note}) — re-run the build")
        _gap1d.loc[_fdm] = _LW.late_gap(_k1d, df.loc[_fdm].opened_at.astype(str).str.replace(" ", "T").str[:19])
    _num = lambda r, c: pd.to_numeric(r.get(c), errors="coerce")
    _wb = {}
    for i, r in df.iterrows():
        n = _pos0[i]
        if not keep[n]:
            continue
        e = str(r.entry_strategy)
        if e in ("FRENZY_WILLY", "FRENZY_WILLY_HT", "FRENZY_LITE_RETRY", "FRENZY_LITE", "FRENZY_LONG"):
            lines = WF.frenzy_blocks(_WF_TH, e, adx=_num(r, "entry_adx"), ema_gap_8_13=_num(r, "entry_ema_gap_8_13"),
                                     vs_vwap_pct=_num(r, "entry_frenzy_vs_vwap_pct"), btc_1h_slope=_num(r, "entry_btc_1h_slope"),
                                     btc_ema20_slope_raw=_num(r, "entry_btc_ema20_slope"), frenzy_vol_mult=_num(r, "entry_frenzy_vol_mult"),
                                     btc_rsi=_num(r, "entry_btc_rsi"),   # 🧱 (554) LITE_BTC_RSI_HOT — applied at the next master re-freeze
                                     above_share=_num(r, "entry_frenzy_above_share"),   # 🧱 (556) LITE_WEAK_HOLD — same
                                     price=_num(r, "entry_price"), spike_high=_num(r, "entry_frenzy_willy_spike_high"))   # 🧱 (594) WILLY_HT_NEAR_HIGH on the FILL price (the scout_willy_ht_lines measure) — same
        elif e == "SPIKE_FADE":
            lines = WF.fade_blocks(_WF_TH, _gap1d[i], _num(r, "entry_pos_di"), _num(r, "entry_dist_from_ema13_pct"))
        elif _msm[i]:
            lines = WF.ms_blocks(_WF_TH, _gap1d[i], _num(r, "entry_quality_score"))   # 🧱 (561) MS_REGIME_ENDS — applied at the next master re-freeze
        elif _mlm[i]:
            lines = WF.ml_blocks(_WF_TH, _hot[i], _num(r, "entry_bull_pct"), entry_gap=_num(r, "entry_gap"),
                                 global_volume_ratio=_num(r, "entry_global_volume_ratio"),   # 🧱 (555) ML_WEAK_RESCUE — applied at the next master re-freeze
                                 btc_adx=_num(r, "entry_btc_adx"), adx_delta=_num(r, "entry_adx_delta"), atr_pct=_num(r, "entry_atr_pct"))   # 🧱 (559)
        else:
            continue
        if lines:
            _sl = "MOMENTUM_LONG" if _mlm[i] else ("MOMENTUM_SHORT" if _msm[i] else e)
            keep[n] = False; reason[n] = WF.block_code(_sl, lines); spnl[n] = 0.0
            _wb[_sl] = _wb.get(_sl, 0) + 1
    print(f"WATCH filters (DL 527): blocked {_wb}")
    _cb_eff, _cb_nrb = chop_eff72(df)
    _cb_blk = chop_burst_pass(df, keep, _cb_eff, _CB_TH, long_chop_burst_block, _CB_TH.long_chop_burst_window_s)
    _pos = {ix: n for n, ix in enumerate(df.index)}
    for j in _cb_blk:
        n = _pos[j]; keep[n] = False; reason[n] = 'LONG_CHOP_BURST'; spnl[n] = 0.0
    print(f"LONG_CHOP_BURST: eff72 = live stamp on {int(pd.to_numeric(df.get('entry_btc_eff72'), errors='coerce').notna().sum())} rows, "
          f"rebuilt on {_cb_nrb}; refused {len(_cb_blk)}: " + ", ".join(f"{df.at[j, 'pair']}@{str(df.at[j, 'opened_at'])[:19]}({df.at[j, 'era']})" for j in sorted(_cb_blk)))
    # 🎯 11-16a (DECISION_LOG 563 → 568): FAN flips priced at TODAY's FAN exit — a resting maker TP at net +0.5 %, today's stop, 180-min close, no
    # trail — from their own 1m path (scripts/build_fan_flip_tp_cf.py → reports/FAN_FLIP_TP05_CF.csv; live stops keep their real fill). A path CF:
    # stack_pnl = cf % × the as-traded notional (the size loop then applies today's size), stack_pct re-derived from it (CF_FAN_TP05).
    FAN_EXIT_FROZEN = "TP+0.5net/rtp/sl=-max(0.70,min(1.5ATR,1.20))/180m/no-trail"
    _fcf = {}
    if os.path.exists("reports/FAN_FLIP_TP05_CF.csv"):
        _fc = pd.read_csv("reports/FAN_FLIP_TP05_CF.csv")
        _bad = sorted(set(_fc.exit_rule.astype(str)) - {FAN_EXIT_FROZEN})
        assert not _bad, f"FAN_FLIP_TP05_CF.csv priced under {_bad}, the stack freezes {FAN_EXIT_FROZEN} — re-run scripts/build_fan_flip_tp_cf.py"
        _fcf = {(str(o)[:19], pr): float(c) for o, pr, c in zip(_fc.opened_at, _fc.pair, _fc.cf_pct) if pd.notna(c)}
    _fan_n, _fan_miss = 0, []
    for j, r in df[df.entry_strategy.astype(str).eq("FLIP:FAN_RATIO_GATE")].iterrows():
        n = _pos[j]
        if not keep[n]:
            continue
        _k = (str(r.opened_at)[:19], r.pair)
        _nv = _fnum(r.get("notional_value"))
        if _k not in _fcf or not _nv:
            _fan_miss.append(f"{r.pair}@{_k[0][:16]}"); continue
        spnl[n] = _fcf[_k] / 100.0 * _nv; scale[n] = 1.0
        reason[n] = (str(reason[n]) + "+CF_FAN_TP05") if str(reason[n] or "") not in ("", "nan", "None") else "CF_FAN_TP05"
        _fan_n += 1
    print(f"FAN exit CF ({FAN_EXIT_FROZEN}): {_fan_n} kept FAN flips re-priced" + (f" · ⚠ AS TRADED (no CF / notional): {', '.join(_fan_miss)}" if _fan_miss else ""))
    df['stack_keep'] = keep; df['stack_block_reason'] = reason
    _spnl_raw = dict(zip(df.index, spnl))   # 10-06c review: the today's-size factor applies to the UNROUNDED P&L (no double rounding)
    df['stack_pnl'] = np.round(spnl, 2); df['stack_ticket_scale'] = np.round(scale, 6); df['stack_version'] = STACK_VERSION
    # 📐 stack_pct = the P&L % under today's rules. Size-only re-prices (ticket CAP05, sprint de-mux, UNMATCHED 1.5×, flip cells → 1×,
    # sleeve sizing) change stack_pnl but NOT the pct, so a pct must never be read off a stack_pnl / pnl ratio. Path CFs (ARM040 /
    # LATE_ARM / FADE_SL) re-price the pct (same convention as validate_against_master M1); the FRENZY +TP re-price is set below.
    _cf = df.stack_keep & df.stack_block_reason.fillna("").astype(str).str.contains(_PATH_CF_RE.pattern)
    df['stack_pct'] = np.where(_cf, df.stack_pnl / df.stack_ticket_scale.fillna(1) / pd.to_numeric(df.notional_value, errors="coerce") * 100,
                               pd.to_numeric(df.pnl_percentage, errors="coerce"))
    df.loc[~df.stack_keep.astype(bool), 'stack_pct'] = np.nan   # blocked trades have no today's-rules pct (stack_pnl is 0 there)
    df = df.drop(columns=['_ts'])
    # 🔥 Oct-4 (DECISION_LOG 193/197/199/200): sleeve fills re-priced at TODAY's size (pct is size-free; $ = pct × today's notional).
    # Margin today = as-traded margin ÷ its cell multiplier × today's invest mult; leverage today = max(1, round(20 × today's lev mult)) —
    # FRENZY_LONG 1 × 0.32 (6×), or 0.5 (10×) when its ADX-rising ∧ +DI-above stamps say so; FRENZY_WIDE 1 × 0.2 (4×);
    # BEARRUN_SHORT 1 × 0.25 (5×, 10-08b / DECISION_LOG 252; was 0.05 = 1×); SURGE_LONG 1 × 0.4 (8×) since 10-27a (DECISION_LOG 396; was 1 × 1.0 = 20× since Oct-4 option B, DECISION_LOG 202 — then the master held no SURGE_LONG fill, so
    # nothing re-prices and STACK_VERSION stays). 10-06d priced the lock (retired 10-08a); 10-08a: every FRENZY fill with a recorded peak ≥ +3 books the fixed +3.
    # FROZEN with STACK_VERSION (review: never read the live JSON — a later settings change must not silently re-price history; a sizing
    # change = a new STACK_VERSION with these values updated; tests/test_long_chop_burst.py pins them against trading_config.json)
    _th = dict(frenzy_long_invest_mult=0.2, frenzy_long_lev_mult=0.05, frenzy_long_lev_mult_strong=0.0, frenzy_wide_invest_mult=0.2,   # 10-14a (289): LONG / WIDE blocker size 0.2 × 1× · WILLY 10× · LITE 8× (309)
               frenzy_wide_lev_mult=0.05, frenzy_lite_invest_mult=1.0, frenzy_lite_lev_mult=0.4, frenzy_lite_retry_invest_mult=1.0, frenzy_lite_retry_lev_mult=0.2, frenzy_willy_invest_mult=0.5, frenzy_willy_lev_mult=0.25, surge_long_invest_mult=1.0, surge_long_lev_mult=0.4, bearrun_invest_mult=1.0, bearrun_lev_mult=0.25, flatbase_invest_mult=0.2, flatbase_lev_mult=0.25,
               frenzy_tp_pct=FRENZY_TP_FROZEN, frenzy_lite_tp_pct=FRENZY_LITE_TP_FROZEN, frenzy_lite_c_enabled=FRENZY_LITE_C_ENABLED_FROZEN, frenzy_lite_c_vol_mult=FRENZY_LITE_C_VOL_FROZEN, frenzy_lite_c_btc_slope_min=FRENZY_LITE_C_SLOPE_FROZEN, frenzy_lite_c_tp_pct=FRENZY_LITE_C_TP_FROZEN, frenzy_lock_arm_pct=0.0, frenzy_lock_floor_pct=2.0, frenzy_lock_trail_pct=2.0,   # 10-08a: fixed TP, lock off (250) · +1.5 since 10-12d (283)
               frenzy_wide_hold_green_streak=WIDE_HG_STREAK_FROZEN, frenzy_max_atr_pct=WIDE_HG_MAX_ATR_FROZEN)        # WIDE hold-green (231) · ATR 3.0 (250)
    SLEEVE_SIZE_FROZEN = _th
    WILLY_EXIT_FROZEN = "V2b:T=max(1.25,min(8,net@H*0.99))/-4/90/late30@+0.25/rtp/nofloor"   # 10-26a (DECISION_LOG 377): the LIVE V2b exit (356 → 358) — per-fill target near the spike high, no floor · was "+1.25/-4/90/late30@+0.25/rtp" (10-16a: + late TP (297) + resting maker TP (296) · 10-12c (DECISION_LOG 281): the WILLY exit this stack prices (reports/WILLY_EXIT_CF.csv exit_rule must match)
    def _today(strat, r):
        if strat == "FRENZY_LONG":
            strong = (pd.notna(r.get("entry_frenzy_adx_delta")) and pd.notna(r.get("entry_frenzy_di_spread"))
                      and float(r["entry_frenzy_adx_delta"]) > 0 and float(r["entry_frenzy_di_spread"]) > 0 and float(_th.get("frenzy_long_lev_mult_strong", 0) or 0) > 0)
            return float(_th.get("frenzy_long_invest_mult", 1.0)), float(_th.get("frenzy_long_lev_mult_strong") if strong else _th.get("frenzy_long_lev_mult", 1.0))
        if strat == "FRENZY_WIDE":
            return float(_th.get("frenzy_wide_invest_mult", 1.0)), float(_th.get("frenzy_wide_lev_mult", 1.0))
        if strat == "FRENZY_LITE":   # 🪶 Oct-7 (243): 1 × 0.2 (4×) → 0.32 (247) → 0.4 (~8×, 277) → 0.5 (10×, 283 operator override), never the strong bump
            return float(_th.get("frenzy_lite_invest_mult", 1.0)), float(_th.get("frenzy_lite_lev_mult", 1.0))
        if strat == "FRENZY_LITE_RETRY":   # 🔁 10-19 (DECISION_LOG 316): 1 × 0.2 (4×) until its main read steps it to 0.4
            return float(_th.get("frenzy_lite_retry_invest_mult", 1.0)), float(_th.get("frenzy_lite_retry_lev_mult", 0.2))
        if strat == "FRENZY_WILLY":   # 🎲 Oct-8 (251): frozen 1 × 1.0 (20×), priced AS TRADED (not in FRENZY3: no +3 re-price, no bearish block — it has neither)
            return float(_th.get("frenzy_willy_invest_mult", 1.0)), float(_th.get("frenzy_willy_lev_mult", 1.0))
        if strat == "FLATBASE_SHORT":   # 🩳 10-22 (DECISION_LOG 348): the momentum-long mults 0.2 × 0.25 (5×), priced as traded until a STACK_VERSION re-prices it
            return float(_th.get("flatbase_invest_mult", 0.2)), float(_th.get("flatbase_lev_mult", 0.25))
        if strat == "SURGE_LONG":
            return float(_th.get("surge_long_invest_mult", 1.0)), float(_th.get("surge_long_lev_mult", 1.0))
        if strat == "BEARRUN_SHORT":
            return float(_th.get("bearrun_invest_mult", 1.0)), float(_th.get("bearrun_lev_mult", 1.0))
        return None
    # 🎲 10-12c (DECISION_LOG 282): FRENZY_WILLY's exit is path-dependent → every archived WILLY fill re-walked under TODAY's WILLY exit on
    # its own ticks-first path (scripts/build_willy_exit_cf.py → reports/WILLY_EXIT_CF.csv); a fill missing from it keeps its as-traded pct
    # 10-26a (DECISION_LOG 377): today's exit = V2b (per-fill target T from the spike high) and FRENZY_WILLY_HT rows are priced from it too
    import os as _os_lcf
    _lcf_p = _os_lcf.path.join(_os_lcf.path.dirname(_os_lcf.path.dirname(_os_lcf.path.abspath(__file__))), "reports", "LITE_C_REVERT_CF.csv")   # 10-30a (420)
    _lcf = ({(str(a)[:19], b): float(c) for a, b, c in pd.read_csv(_lcf_p)[["opened_at", "pair", "cf_pct"]].itertuples(index=False)} if _os_lcf.path.exists(_lcf_p) else {})
    # 🧱 11-11a (DECISION_LOG 527, operator "Master should reflect the real current filters"): FLATBASE_SHORT on TODAY's entry + exit — FB_CONFIRM
    # (DL 428) + the +5 / −10 exit (DL 408): reports/FLATBASE_CONFIRM_CF.csv (from scripts/best_case/fb_combo.py) — SKIP = the confirm never came →
    # refused FLATBASE_CONFIRM_SKIP · CONFIRMED_LIVE = it ran today's entry live → as traded · else the confirm entry walked at +5 / −10. A master
    # Flatbase fill missing from the file stops the build (never kept on the old entry / exit silently).
    _fbcf = {}
    _fbcf_p = _os_lcf.path.join(_os_lcf.path.dirname(_os_lcf.path.dirname(_os_lcf.path.abspath(__file__))), "reports", "FLATBASE_CONFIRM_CF.csv")
    try:   # the FB_CONFIRM deploy (DECISION_LOG 428 commit + 10 min): later Flatbase fills ran today's entry + exit live → as traded, no file entry
        import scout_gatekit as _GKf
        _fbc_ms = _GKf.dl_deploy_ms(428, lag_min=10, label="FB_CONFIRM deploy (master)")
    except Exception:
        _fbc_ms = None
    if os.path.exists(_fbcf_p):
        _fbd = pd.read_csv(_fbcf_p, comment="#")
        _fbcf = {(str(o)[:19], p): (str(w), float(c)) for o, p, w, c in zip(_fbd.opened_at, _fbd.pair, _fbd.cf_why, _fbd.cf510)}
    # 🔺 11-14a (DECISION_LOG 549, closes DL 540 known gap ①): FLATBASE_HIGHER_HIGH on fills opened BEFORE the DL 540 deploy + 10 min — the
    # frozen per-fill read reports/FLATBASE_HH_CF.csv (hh True → refused FLATBASE_HIGHER_HIGH); later fills ran the filter live. A pre-540 fill
    # kept by FB_CONFIRM but missing from the file (or unread) stops the build — never kept silently.
    _fbhh_p = _os_lcf.path.join(_os_lcf.path.dirname(_os_lcf.path.dirname(_os_lcf.path.abspath(__file__))), "reports", "FLATBASE_HH_CF.csv")
    try:
        _fbhh_ms = _GKf.dl_deploy_ms(540, lag_min=10, label="FLATBASE_HIGHER_HIGH deploy (master)")
    except Exception:
        _fbhh_ms = None
    _fbhh = {}
    if os.path.exists(_fbhh_p):
        _hd = pd.read_csv(_fbhh_p, comment="#")
        _fbhh = {(str(o)[:19], p): (None if pd.isna(h) else str(h).strip().lower() == "true") for o, p, h in zip(_hd.opened_at, _hd.pair, _hd.hh)}
    # 🧱 11-11a (DL 524 / 527): FRENZY_LONG fills that ran the −4 stop, on TODAY's −3 (LONG_STOP_FROZEN) from their OWN first −3 touch stamp — the
    # best case's rule (scripts/best_case/master_exits.reprice_b25_exits): no touch = as traded · a −4 stop close = booked + 1 (own slip) · touched
    # then recovered = −3 + the median −4 stop slip. No TP credit from a pre-touch peak.
    _l4 = df[(df.entry_strategy.astype(str) == "FRENZY_LONG") & (pd.to_numeric(df.get("entry_frenzy_stop_pct"), errors="coerce") >= 3.5)]
    _l4s = (pd.to_numeric(_l4.pnl_percentage, errors="coerce") + 4.0)[_l4.close_reason.astype(str).str.upper().str.contains("STOP")
                                                                       & (pd.to_numeric(_l4.pnl_percentage, errors="coerce") < -LONG_STOP_FROZEN)]
    _l4slip = float(_l4s.clip(upper=0).median()) if len(_l4s) else 0.0
    _wcf = {}
    if os.path.exists("reports/WILLY_EXIT_CF.csv"):
        _w = pd.read_csv("reports/WILLY_EXIT_CF.csv")
        _bad = sorted(set(_w.exit_rule.astype(str)) - {WILLY_EXIT_FROZEN})
        assert not _bad, f"WILLY_EXIT_CF.csv priced under {_bad}, the stack freezes {WILLY_EXIT_FROZEN} — re-run scripts/build_willy_exit_cf.py"
        _wcf = {(str(o)[:19], p): float(c) for o, p, c in zip(_w.opened_at, _w.pair, _w.cf_pct) if pd.notna(c)}
    WILLY_CF_STRATS = ("FRENZY_WILLY", "FRENZY_WILLY_HT")   # 10-26a (377): HT runs WILLY's exit
    _wk = df[df.entry_strategy.astype(str).isin(WILLY_CF_STRATS) & df.stack_keep.astype(bool)]
    _wmiss = [f"{str(a)[:19]} {p}" for a, p, st, nv in zip(_wk.opened_at, _wk.pair, _wk.entry_strategy.astype(str), _wk.get("notional_value", pd.Series(index=_wk.index, dtype=float)))
              if (str(a)[:19], p) not in _wcf or (st == "FRENZY_WILLY_HT" and not _fnum(nv))]   # an HT row without notional stays as traded
    print(f"WILLY exit CF ({WILLY_EXIT_FROZEN}): {len(_wk) - len(_wmiss)}/{len(_wk)} kept WILLY / WILLY_HT fills re-priced"
          + (f" · ⚠ AS TRADED (missing / unpriced): {', '.join(_wmiss)}" if _wmiss else ""))
    df["size_note"] = ""   # 10-08b: '' = priced at the size it traded (or a size-only cell re-price); 'traded_Nx→Mx' = a sleeve fill re-levered to today's size
    for i, r in df.iterrows():
        strat = str(r.entry_strategy)
        if bool(r.stack_keep) and not bool(r.is_probe) and pd.notna(r.get("stack_pnl")):
            # 📏 10-06c: TODAY's cell size (CALM3D / FLIP / momentum SHORT → 1×, UNMATCHED long sprint / PVR → 1× else 1.5×; lev 1×) — one
            # rule, shared with screen_pool.pnl_current. Size-only: stack_pct (computed above) is not touched.
            _f, _tag = today_size_rule_row(r)   # ⚖️ DL 298 margin-scaled momentum longs · 🪜 10-21b bracket cap — the screen_pool rule too
            if _tag.endswith("BRACKET_CAP"):
                _brk_rows.add(i)
                _tag = _tag[:-len("BRACKET_CAP")].rstrip("+") or "BRACKET_CAP"
            if _tag:
                _rsn = r.get("stack_block_reason")
                _rsn = "" if pd.isna(_rsn) else str(_rsn).strip()
                if _f != 1.0:
                    df.at[i, "stack_pnl"] = round(float(_spnl_raw[i]) * _f, 2)
                    if _PATH_CF_RE.search(_rsn):
                        # a path-CF row's pct is read back as stack_pnl / stack_ticket_scale / notional (validate_against_master M1 and
                        # ~12 analysis scripts) — fold the size factor into the ticket scale so that formula stays exact (0 rows at 10-06c)
                        df.at[i, "stack_ticket_scale"] = round(float(r.stack_ticket_scale or 1.0) * _f, 6)
                _tag0 = _tag.split("+")[0]                        # 10-12d: "+ML_LEV" rides the cell tag (the momentum-long leverage factor)
                if _tag0 in ("SPRINT_DEMUX", "PVR_DEMUX") and not _rsn:
                    df.at[i, "stack_block_reason"] = "CF_" + _tag0   # label kept from the old first-pass de-mux (CF_SPRINT_DEMUX) + its PVR twin
                continue
        if strat == "FRENZY_WILLY_HT" and bool(r.stack_keep) and (str(r.opened_at)[:19], r.pair) in _wcf:
            # 10-26a (DECISION_LOG 377): a quarter-size WILLY (DL 341) — today's (V2b) exit pct, $ at the notional it traded (never re-sized)
            _nv = _fnum(r.get("notional_value"))
            if _nv:
                df.at[i, "stack_pct"] = _wcf[(str(r.opened_at)[:19], r.pair)]
                df.at[i, "stack_pnl"] = round(df.at[i, "stack_pct"] / 100.0 * _nv, 2)
            continue
        t = _today(strat, r) if bool(r.stack_keep) else None
        if t is None or pd.isna(r.get("investment")) or pd.isna(r.get("pnl_percentage")):
            continue
        cm = float(r.get("cell_multiplier") or 1.0) or 1.0
        lev = max(1, int(round(20 * t[1])))
        pct = float(r.pnl_percentage)
        _tp_row = (frenzy_lite_c_tp_frozen(pd.to_numeric(r.get("entry_frenzy_vol_mult"), errors="coerce"),
                                           pd.to_numeric(r.get("entry_btc_1h_slope"), errors="coerce")) if strat in LITE_FAMILY else None)
        _fp = frenzy_fixed_pct(strat, pd.to_numeric(r.get("peak_pnl"), errors="coerce"), pct, _tp_row)   # the sleeve's frozen TP · 10-16a: LITE = its LITE-C TP (301)
        if strat in LITE_FAMILY and (str(r.opened_at)[:19], r.pair) in _lcf:
            _fp = _lcf[(str(r.opened_at)[:19], r.pair)]                       # 10-30a (420): closed at the old +2, today's +3 / −3 re-walked
        if strat == "FRENZY_WILLY" and (str(r.opened_at)[:19], r.pair) in _wcf:
            _fp = _wcf[(str(r.opened_at)[:19], r.pair)]                       # 10-12c (282): today's WILLY exit, re-walked
        if strat == "FLATBASE_SHORT":                                          # 🧱 11-11a (527): FB_CONFIRM + +5 / −10
            _fb = _fbcf.get((str(r.opened_at)[:19], r.pair))
            if _fb is None and _fbc_ms is not None and pd.Timestamp(str(r.opened_at)[:19]).value // 10**6 >= _fbc_ms:
                _fb = ("CONFIRMED_LIVE", float("nan"))                       # opened after the FB_CONFIRM deploy: it ran today's entry live
            if _fb is None:
                raise SystemExit(f"FLATBASE fill {r.pair} {str(r.opened_at)[:19]} missing from reports/FLATBASE_CONFIRM_CF.csv — rebuild it (best case fb_combo.py)")
            if _fb[0] == "SKIP":
                df.at[i, "stack_keep"] = False; df.at[i, "stack_block_reason"] = "FLATBASE_CONFIRM_SKIP"
                df.at[i, "stack_pnl"] = 0.0; df.at[i, "stack_pct"] = np.nan
                continue
            _o_ms = pd.Timestamp(str(r.opened_at)[:19]).value // 10**6
            if _fbhh_ms is None or _o_ms < _fbhh_ms:                           # 🔺 11-14a (549): pre-filter fill → the frozen read
                _hh = _fbhh.get((str(r.opened_at)[:19], r.pair))
                if _hh is None:
                    raise SystemExit(f"FLATBASE fill {r.pair} {str(r.opened_at)[:19]} has no higher-high read in reports/FLATBASE_HH_CF.csv — add it"
                                     + ("" if _fbhh_ms is not None else " (the DL 540 deploy time could not be read — scout_gatekit / git log failed)"))
                if _hh:
                    df.at[i, "stack_keep"] = False; df.at[i, "stack_block_reason"] = "FLATBASE_HIGHER_HIGH"
                    df.at[i, "stack_pnl"] = 0.0; df.at[i, "stack_pct"] = np.nan
                    continue
            if _fb[0] != "CONFIRMED_LIVE":
                if not np.isfinite(_fb[1]):
                    raise SystemExit(f"FLATBASE fill {r.pair} {str(r.opened_at)[:19]}: no confirm price in FLATBASE_CONFIRM_CF.csv — rebuild it")
                _fp = _fb[1]
        if (strat == "FRENZY_LONG" and _fnum(r.get("entry_frenzy_stop_pct")) is not None and _fnum(r.get("entry_frenzy_stop_pct")) >= 3.5
                and LONG_STOP_FROZEN < 3.5):                                   # 🧱 11-11a: a −4-era fill on today's −3
            _t3 = r.get("touch3_at")
            if "STOP" in str(r.close_reason).upper() and pct < -LONG_STOP_FROZEN:   # a −4 stop close passed −3 whatever the stamp says
                _fp = pct + (4.0 - LONG_STOP_FROZEN)
            elif _t3 is not None and str(_t3) not in ("", "nan", "None") and not (isinstance(_t3, float) and _t3 != _t3):
                _fp = -LONG_STOP_FROZEN + _l4slip                              # touched −3, recovered live
            elif pct <= -LONG_STOP_FROZEN:
                raise SystemExit(f"FRENZY_LONG {r.pair} {str(r.opened_at)[:19]}: booked {pct:.3f} ≤ −3 without a −3 touch stamp — cannot place it on −3")
        if _fp != pct:
            # 10-08a (DECISION_LOG 250): TODAY's fixed take profit — a recorded net peak ≥ +tp books +tp (frenzy_exit_for closes at once on a
            # peak ≥ tp); every era (the lock / trail fills that rode past it included). Peak < +tp → the as-traded pct (−3 stop / cap / other).
            # tp = FRENZY_TP_FROZEN: +3 until 10-12c, +1.5 since 10-12d (DECISION_LOG 283); FRENZY_LITE +3 again since 10-12e (284).
            pct = _fp
            df.at[i, "stack_pct"] = pct
        # 🪜 10-21b: never above the leverage / notional the exchange brackets allowed THIS fill (AGT / GTC SURGE_LONG: 10×-max pairs)
        _nv = _fnum(r.get("notional_value"))
        _bf, _bc, _lev_eff = bracket_cap_row(r, lev, (float(r.investment) / cm * t[0] * lev / _nv) if _nv else None)
        if _bc:
            _brk_rows.add(i)
        df.at[i, "stack_pnl"] = round(pct / 100.0 * float(r.investment) / cm * t[0] * lev * _bf, 2)
        lev = int(round(_lev_eff)) if _bc else lev
        _tl = pd.to_numeric(r.get("leverage"), errors="coerce")
        if (strat == "BEARRUN_SHORT" or strat.startswith("FRENZY_")) and pd.notna(_tl) and int(round(float(_tl))) != lev:   # 10-12c: FRENZY too
            # 10-08b (252 review): a BEARRUN fill priced at a leverage it did NOT trade at (the B18 1× probes → 5×) — full-size tables
            # show these on their own line (size_note), never blended silently with fills that really traded at today's size
            df.at[i, "size_note"] = f"traded_{int(round(float(_tl)))}x→{lev}x"
    _brk_rows = {i for i in _brk_rows if bool(df.at[i, "stack_keep"])}
    for i in sorted(_brk_rows):
        _sn = str(df.at[i, "size_note"] or "")
        df.at[i, "size_note"] = f"{_sn}+BRACKET_CAP" if _sn else "+BRACKET_CAP"
    print(f"BRACKET_CAP (10-21b): {len(_brk_rows)} kept re-priced rows clipped to the exchange bracket: "
          + ", ".join(f"{df.at[j, 'pair']}@{str(df.at[j, 'opened_at'])[:16]}({df.at[j, 'era']})" for j in sorted(_brk_rows)))
    for i in sorted(_c5_late):   # 11-14a (549): post-C5 fills at their AS-TRADED size (see the DL 528 / 549 note above)
        if not bool(df.at[i, "stack_keep"]):
            continue
        _p, _n = _fnum(df.at[i, "stack_pct"]), _fnum(df.at[i, "notional_value"])
        if _p is None or _n is None:
            raise SystemExit(f"AS_TRADED_C5: {df.at[i, 'pair']} {str(df.at[i, 'opened_at'])[:19]} has no stack_pct / notional — cannot price it")
        df.at[i, "stack_pnl"] = round(_p / 100.0 * _n, 2); df.at[i, "stack_ticket_scale"] = 1.0
        _sn = str(df.at[i, "size_note"] or "")
        df.at[i, "size_note"] = f"{_sn}+AS_TRADED_C5" if _sn else "AS_TRADED_C5"   # keeps +BRACKET_CAP / traded_Nx→Mx (review)
    # 📦 12-22a (DECISION_LOG 811) / 12-31a (DECISION_LOG 873): B28 (PAPER 11-18 → 12-22) and B29 (LIVE 12-22 → 12-31) are priced from their own
    # per-fill files reports/B28_ / B29_TODAY_STACK_CF.csv (scripts/build_b29_today_stack.py: today's filters, exits and sizes from the reviewed
    # studies) — the rules above predate EXHAUSTION / DISTRIBUTION / ENCORE / NOSPOT and HT's +6 / 24 h exit. stack_pnl = today's % × the notional
    # traded × the size factor (= stack_ticket_scale). HT traded at full size in both → not a reduced-size line here. FLATBASE / NOSPOT rows stay
    # kept although both are off (size_note SLEEVE_OFF). B29's 20 MANUAL rows keep the generic MANUAL_EXEMPT path.
    _rep = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
    for _era in ("B28", "B29"):
        _ix = df.index[(df.era == _era) & (df.entry_strategy.astype(str) != "MANUAL")]
        if not len(_ix):
            continue
        _cfn = f"{_era}_TODAY_STACK_CF.csv"
        _bf = pd.read_csv(os.path.join(_rep, _cfn))
        _bk = {(o, p, d): q for o, p, d, q in zip(_bf.opened_at.astype(str).str[:19], _bf.pair, _bf.direction, _bf.to_dict("records"))}
        if len(_bk) != len(_bf) or len(_bf) != len(_ix):
            raise SystemExit(f"{_cfn} holds {len(_bf)} rows ({len(_bk)} unique) for {len(_ix)} {_era} fills — re-run scripts/build_b29_today_stack.py")
        for i in _ix:
            q = _bk.get((str(df.at[i, "opened_at"])[:19], df.at[i, "pair"], df.at[i, "direction"]))
            if q is None or q["entry_strategy"] != df.at[i, "entry_strategy"]:
                raise SystemExit(f"{_era} fill {df.at[i, 'pair']} {str(df.at[i, 'opened_at'])[:19]} missing from {_cfn} — re-run scripts/build_b29_today_stack.py")
            _k = bool(q["keep"])
            df.at[i, "is_probe"] = False
            df.at[i, "stack_keep"] = _k
            df.at[i, "stack_block_reason"] = f"{_era}_TODAY_STACK" if _k else str(q["reason"])
            df.at[i, "stack_pct"] = float(q["today_pct"]) if _k else np.nan
            df.at[i, "stack_ticket_scale"] = float(q["size_factor"]) if _k else 1.0
            df.at[i, "stack_pnl"] = round(float(q["today_pct"]) / 100.0 * float(df.at[i, "notional_value"]) * float(q["size_factor"]), 2) if _k else 0.0
            df.at[i, "size_note"] = (f"TODAY_SIZE_{_era}" + ("" if bool(q["sleeve_on"]) else "+SLEEVE_OFF")) if _k else ""
    # 🎲 12-31a (DECISION_LOG 873): HT fills before B28 → today's HT exit (+6 / −4 / 24 h) and WILLY_HT_FLAT_QUIET (DL 850), read from the era-OLD
    # rows of reports/TODAY_RULES_2026-12-31.csv ($ at the notional they traded, as before). Every kept older HT row must be listed.
    _rl = pd.read_csv(os.path.join(_rep, "TODAY_RULES_2026-12-31.csv"))
    _rl = {(o, p): (a, x, w) for o, p, a, x, w in zip(*[_rl[_rl.era == "OLD"][c] for c in ("opened_at", "pair", "action", "pct", "why")])}
    for i in df.index[(df.entry_strategy.astype(str) == "FRENZY_WILLY_HT") & ~df.era.isin(("B28", "B29")) & df.stack_keep.astype(bool)]:
        _k = (str(df.at[i, "opened_at"])[:19], df.at[i, "pair"])
        if _k not in _rl:
            raise SystemExit(f"older HT fill {_k} has no row in TODAY_RULES_2026-12-31.csv — price it on today's HT exit first")
        _a, _x, _w = _rl[_k]
        df.at[i, "stack_keep"] = _a != "BLOCK"
        df.at[i, "stack_pct"] = float(_x) if _a != "BLOCK" else np.nan
        df.at[i, "stack_pnl"] = round(float(_x) / 100.0 * float(df.at[i, "notional_value"]), 2) if _a != "BLOCK" else 0.0
        if _a == "BLOCK":
            df.at[i, "stack_block_reason"] = _w
    out = "reports/MASTER_POOL_stacked.csv"
    df.to_csv(out, index=False)
    print(f"MASTER_POOL_stacked.csv written — {len(df)} rows, stack v{STACK_VERSION}\n")
    fs = df[~df.is_probe]
    for era in [e[0] for e in discover_eras()]:
        d = fs[fs.era == era]; k = d[d.stack_keep]
        print(f"  {era:4s} full-size raw {len(d):3d}·{100*(d.pnl>0).mean():4.1f}%·${d.pnl.sum():+9.2f}"
              f"  |  stack-kept {len(k):3d}·{100*(k.pnl>0).mean():4.1f}%·${k.stack_pnl.sum():+9.2f}")
    if _GREEN_UNCOVERED:   # (review 521) REARM fills the BTC 5m cache does not cover pass the door check fail-open — say so
        print(f"⚠ {len(_GREEN_UNCOVERED)} BULLRUN REARM fill(s) outside the BTC 5m cache — door check fail-open: {', '.join(sorted(set(_GREEN_UNCOVERED))[:8])}")
    print("\nblock reasons (full-size):")
    for rz, g in fs[~fs.stack_keep].groupby('stack_block_reason'):
        print(f"  {rz:18s} {len(g):3d} · ${g.pnl.sum():+8.2f}")

if __name__ == '__main__':
    import sys as _sys
    main(allow_proxy='--allow-proxy' in _sys.argv[1:])   # --allow-proxy: accept the legacy FRESHBREAK stamp proxy on unanchored pre-ship fades
