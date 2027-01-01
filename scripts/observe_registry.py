#!/usr/bin/env python3
"""🧭 OBSERVATION-LINE EXIT-ERA REGISTRY (DECISION_LOG 406, operator 2026-10-28). Alert-only; changes nothing.

Every scripts/scout_*.py (+ the scout's forward reads) is classified here — a test fails on an unclassified scout file, so a new line
cannot ship without deciding:
  EXIT   — the line prices / walks fills under specific exit values; `walks` = the trading_config.json thresholds keys it effectively
           assumes and the value it assumes (e.g. a WILLY line walking the flat +1.25 exit assumes frenzy_willy_high_target_enabled
           False; a FRENZY_LONG walk at frenzy_stop_pct assumes frenzy_long_stop_pct 3.0). When the live config differs → ⚠ STALE:
           the line measures against an exit that no longer runs → the SAME DAY the exit changes: re-base it (fresh count) or retire
           it (operator decides). Its verdict is not read while STALE.
  PROXY  — prices a designed proxy exit that was never the live engine exit (Bear-Run baskets) — shown, never STALE.
  BOOKED — booked P&L only (exit-agnostic). `era` = the line still drops fills by exit era (registered on an old exit) → STALE too.
  NONE   — no trade outcome (infra, coverage, tooling).
Classification source: the 2026-10-28 audit of all 53 scout files (DECISION_LOG 406). Update an entry whenever its line is re-based.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "trading_config.json")

_OLD_WILLY = {"frenzy_willy_high_target_enabled": False}          # the flat +1.25 / −4 / 90 exit (pre-V2b, DL 356 / 358)
_FZ_STOP3 = {"frenzy_long_stop_pct": 3.0}                         # FRENZY_LONG walked at −3 — live again since DL 524 (−4 DL 317 → 524: those lines' cohorts may hold −4-era LONG fills, read with that caveat)
_FB_STACK = {"flatbase_funding_above_base_block": True, "flatbase_max_entry_funding_rate": 0.00005,   # 🔧 (723) the filters the pinned
             "flatbase_higher_high_block": False, "flatbase_min_dist_above_base_pct": 2.09,              # today's-stack master cohort
             "flatbase_confirm_hours": 24.0}                                                              # (DL 704) was built on → a change = ⚠ STALE, re-pin
_NO_LITE_C = {"frenzy_lite_c_enabled": False}                     # LITE walked at +3 for every fill (live LITE C +2 out of zone, DL 301)

EXIT = {
    # 🔁 (685) re-based 2026-12-02: the Flatbase stop is price-only again (DL 607 reverted) — every walk of today's exit reads the walk key
    # that follows the live switch (scout_fb_net_tp_653.today) → pinned False; quiet-base (654) restarts its booked count at the DL 685 deploy
    # 🔁 (656) re-based 2026-11-27 on the net TP: every walk of today's exit (TP6 · FS per era · HH / NB / FA gates · skipped · M1) prices
    # TP +5 net of the funding paid / stop +10 counting it (scout_fb_net_tp_653.walk_fill, real funding) → pinned to both funding switches
    # 🔧 (723) BANK-TYPE / M1 read TODAY'S STACK: the pinned master cohort (DL 704) assumes today's Flatbase filters → pinned (_FB_STACK)
    "scout_flatbase_confirm_watch.py": dict(dl="417 · 428 · 604 · 607 · 656 · 685 · 723", sleeves="FLATBASE_SHORT", walks={"flatbase_tp_pct": 5.0, "flatbase_stop_pct": 10.0, "flatbase_max_hold_hours": 72.0,
                                                                                         "flatbase_tp_counts_funding": True, "flatbase_stop_counts_funding": False,
                                                                                         "flatbase_confirm_hours": 24.0, **_FB_STACK}),   # ✅ (428) the revert gate reads confirmed fills
    # ⛔ (609) the DL 579 EXHAUSTION exit-override gate (TP 10 vs the study's TP 5) RETIRED 2026-11-21 — the sleeve runs TP 7 now; the module
    # stays as the shared pricing library (scout_exh_ssc_oivol / scout_distribution_586 / scout_exh_tp6_793 import it) → listed in NONE
    # ⛔ (794) the DL 609 EXH_TP7 gate (TP 7 vs TP 10) RETIRED 2026-12-19 — superseded by EXH_TP6 (DL 793) → listed in NONE
    # 🔁 (794) re-based 2026-12-19 on the DL 793 TP-6 exit: every EXH / NOSPOT line below counts from the later of its own DL and the DL 793
    # deploy + 10 min on a fresh _rb793 state file / @793 key → pinned to exhaustion_tp_cap_pct 6.0
    # 🎯🔒 (793) EXH_TP6: real EXH fills walked at TP 6 (the row's level) vs TP 7 + the 👁 TP 5 × 0.75 watch → pinned to the TP-6 exit
    "scout_exh_tp6_793.py": dict(dl="793", sleeves="EXHAUSTION_SHORT", walks={"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0,
                                                                         "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                                                         "exhaustion_max_hold_hours": 24.0}),
    # 4️⃣5️⃣👁 (729) EXH_TP4 / TP5_SHADOW: real EXH fills walked at TP 4 / 5 vs today's TP 7 → pinned to the TP-7 exit (another change → ⚠ STALE)
    "scout_exh_tp_shadow_729.py": dict(dl="729 · 794", sleeves="EXHAUSTION_SHORT", walks={"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0,
                                                                               "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                                                               "exhaustion_max_hold_hours": 24.0}),
    # 🧯 (582) the EXH_SSC_OIVOL shadow revert gate prices every blocked signal with the live EXHAUSTION exit (DL 579) → STALE on an exit change
    "scout_exh_ssc_oivol.py": dict(dl="582 · 609 · 794", sleeves="EXHAUSTION_SHORT (blocked EXH_SSC_OIVOL signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                   "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                   "exhaustion_max_hold_hours": 24.0}),
    # 💸 (653) FB net TP revert gate walks each fill under the old price TP and the net TP (stop +10 incl. funding, 72 h) → STALE on a change
    "scout_fb_net_tp_653.py": dict(dl="653 · 685", sleeves="FLATBASE_SHORT", walks={"flatbase_tp_pct": 5.0, "flatbase_stop_pct": 10.0, "flatbase_tp_counts_funding": True, "flatbase_stop_counts_funding": False,
                                   "flatbase_max_hold_hours": 72.0}),
    # 📉🌡 (651) DIST_CRASH_FUNDING revert gate prices blocked DIST signals with Exit B → STALE on a DIST exit change
    "scout_dist_crash_funding_651.py": dict(dl="651 · 807 · 829", sleeves="DISTRIBUTION_SHORT (blocked DIST_CRASH_FUNDING signals)", walks={"distribution_tp_floor_enabled": True, "distribution_tp_floor_margin_pct": 5.0, "distribution_tp_floor_min_room_pct": 2.0, "distribution_tp_atr_mult": 20.0,
                                            "distribution_tp_cap_pct": 10.0, "distribution_sl_atr_mult": 1.5, "distribution_sl_cap_pct": 6.0,
                                            "distribution_max_hold_hours": 24.0, "distribution_trail_enabled": False}),   # ↩ (807) priced with Exit B again
    # 🫥 (849) DIST_FLAT_BTC alert: same pricing as 835
    "scout_dist_flat_btc_849.py": dict(dl="849", sleeves="DISTRIBUTION_SHORT (blocked DIST_FLAT_BTC signals)", walks={"distribution_tp_floor_enabled": True, "distribution_tp_floor_margin_pct": 5.0, "distribution_tp_floor_min_room_pct": 2.0, "distribution_tp_atr_mult": 20.0,
                                       "distribution_tp_cap_pct": 10.0, "distribution_sl_atr_mult": 1.5, "distribution_sl_cap_pct": 6.0,
                                       "distribution_max_hold_hours": 24.0, "distribution_trail_enabled": False,
                                       "distribution_flat_btc_adx1h_max": 20.0, "distribution_flat_btc_eth24h_max_pct": -0.5}),   # + the rule's own cuts
    # 🔥 (835) DIST_HOT_SMALL alert prices blocked DIST signals with Exit B and the row's own (floor) target → STALE on a DIST exit change
    "scout_dist_hot_small_835.py": dict(dl="835", sleeves="DISTRIBUTION_SHORT (blocked DIST_HOT_SMALL signals)", walks={"distribution_tp_floor_enabled": True, "distribution_tp_floor_margin_pct": 5.0, "distribution_tp_floor_min_room_pct": 2.0, "distribution_tp_atr_mult": 20.0,
                                        "distribution_tp_cap_pct": 10.0, "distribution_sl_atr_mult": 1.5, "distribution_sl_cap_pct": 6.0,
                                        "distribution_max_hold_hours": 24.0, "distribution_trail_enabled": False,
                                        "distribution_hot_small_rsi1h_min": 95.0, "distribution_hot_small_red_pct": -3.0}),   # + the rule's own cuts
    # 🌡⏱ (650) EXH_BEAR80 + EXH_EARLY_SPIKE shadow revert gates price every blocked signal with the live EXHAUSTION exit → STALE on a change
    # 🫂 (694) EXH_CROWDED_SHORTS revert alert: blocked signals priced on the live EXHAUSTION exit → STALE on an exit change
    "scout_exh_crowded_694.py": dict(dl="694 · 794", sleeves="EXHAUSTION_SHORT (blocked EXH_CROWDED_SHORTS signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                     "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                     "exhaustion_max_hold_hours": 24.0}),
    # 🕯 (747) EXH_E2 revert alert: blocked signals priced on the live EXHAUSTION exit → STALE on an exit change
    "scout_exh_e2_747.py": dict(dl="747 · 794", sleeves="EXHAUSTION_SHORT (blocked EXH_E2 signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                "exhaustion_max_hold_hours": 24.0}),
    # 📉 (760) EXH_DD_BTCRSI revert alert: blocked signals priced on the live EXHAUSTION exit → STALE on an exit change
    "scout_exh_ddrsi_760.py": dict(dl="760 · 794", sleeves="EXHAUSTION_SHORT (blocked EXH_DD_BTCRSI signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                   "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                   "exhaustion_max_hold_hours": 24.0}),
    # 🏔 (832) EXH_OLD_TOP revert alert: skipped signals priced on the live EXHAUSTION exit → STALE on an exit change
    "scout_exh_old_top_832.py": dict(dl="832", sleeves="EXHAUSTION_SHORT (blocked EXH_OLD_TOP signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                     "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                     "exhaustion_max_hold_hours": 24.0}),
    # 🐂 (865) EXH_RALLY alert: skipped signals priced on the live EXHAUSTION exit → STALE on an exit change
    "scout_exh_rally_865.py": dict(dl="865", sleeves="EXHAUSTION_SHORT (blocked EXH_RALLY signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                     "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                     "exhaustion_max_hold_hours": 24.0}),
    # 🔄 (868) EXH_REVERSAL alert: skipped signals priced on the live EXHAUSTION exit → STALE on an exit change
    "scout_exh_reversal_868.py": dict(dl="868", sleeves="EXHAUSTION_SHORT (blocked EXH_REVERSAL signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                     "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                     "exhaustion_max_hold_hours": 24.0}),
    # 🔁🩳👁 (871) Short ENCORE after a losing EXH: paper shorts priced on Short ENCORE's exit; the cases = EXH's own stops → STALE on a change of either
    "scout_encore_short_loss_871.py": dict(dl="871", sleeves="EXHAUSTION_SHORT (after its stop)", walks={"encore_short_tp_pct": 10.0, "encore_short_stop_pct": 10.0,
                                     "encore_short_max_hold_hours": 120.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0}),
    # 🧨 (838) EXH_SQUEEZE alert: skipped signals priced on the live EXHAUSTION exit → STALE on an exit change
    "scout_exh_squeeze_838.py": dict(dl="838", sleeves="EXHAUSTION_SHORT (blocked EXH_SQUEEZE signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                     "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                     "exhaustion_max_hold_hours": 24.0}),
    # 📉 (761) NOSPOT_DD_BTCRSI revert alert: blocked NOSPOT signals priced on the live EXHAUSTION exit (NOSPOT runs it) → STALE on an exit change
    "scout_nospot_ddrsi_761.py": dict(dl="761 · 794", sleeves="NOSPOT_SHORT (blocked NOSPOT_DD_BTCRSI signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                      "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                      "exhaustion_max_hold_hours": 24.0}),
    "scout_exh_regime_650.py": dict(dl="650 · 794", sleeves="EXHAUSTION_SHORT (blocked EXH_BEAR80 / EXH_EARLY_SPIKE signals)", walks={"exhaustion_tp_atr_mult": 20.0,
                                    "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                    "exhaustion_max_hold_hours": 24.0}),
    # 🚫🔭 (630) EXH_NO_SPOT forward watch: no-spot setups that pass every other rule, priced on the live EXHAUSTION exit → STALE on a change
    "scout_exh_nospot_630.py": dict(dl="630 · 794", sleeves="EXHAUSTION_SHORT (refused EXH_NO_SPOT setups)", walks={"exhaustion_tp_atr_mult": 20.0,
                                    "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
                                    "exhaustion_max_hold_hours": 24.0}),
    # 🔁 (409) re-based 2026-10-29: every fill walked under today's V2b exit (the old +1.25 / −4 / 90 ruler printed as context only)
    "scout_willy_mktdip.py": dict(dl="305", sleeves="FRENZY_WILLY", walks=_OLD_WILLY),
    "scout_willy_avgdown.py": dict(dl="313", sleeves="FRENZY_WILLY", walks=_OLD_WILLY),
    "scout_willy_hold.py": dict(dl="251", sleeves="FRENZY_WILLY · FRENZY family", walks={**_OLD_WILLY, **_FZ_STOP3, **_NO_LITE_C}),
    "scout_willy_hold_frenzy.py": dict(dl="266", sleeves="FRENZY_LONG / WIDE / LITE", walks={**_FZ_STOP3, **_NO_LITE_C}),
    "scout_willy_exit_v2.py": dict(dl="356 · 357 · 358", sleeves="FRENZY_WILLY · HT", walks={"frenzy_willy_high_target_enabled": True,
                                   "frenzy_willy_high_k_pct": 1.0, "frenzy_willy_high_tp_max_pct": 8.0, "frenzy_willy_stop_pct": 4.0,
                                   "frenzy_willy_late_tp_minutes": 30.0, "frenzy_willy_late_tp_pct": 0.25}),
    "scout_willy_latejoin.py": dict(dl="366", sleeves="FRENZY_WILLY", walks={"frenzy_willy_high_target_enabled": True,
                                    "frenzy_willy_stop_pct": 4.0, "frenzy_willy_late_tp_minutes": 30.0, "frenzy_willy_late_tp_pct": 0.25}),
    # 🔁 (408) re-based the day the exit changed: the shadows stay priced at the frozen DL 348 rule (+8 / −15) and every comparison against
    # traded fills reads them under the SAME exit (real_by_exit_fn); the FBX switch-back gate walks both. The exit-shadow reads (DL 367 / 370
    # / 390) and OBS-FB1 stay FROZEN to the +8 / −15 rule by design (labelled in their lines; parity is era-aware) — not stale, not the live exit.
    # 🔁 (656) re-based 2026-11-27: the two OPEN reads on today's exit (FBX_RISK · OBS-FB2's +5 / −10 cell → LOW×NET5_SL10) price the net TP +
    # funding stop with real funding; the frozen TP-shadow / FBX EARLY-FINAL / +8 / −15 reads stay history by design
    # ⛔ (657) the ③ blocked-WILLY / WILLY_HT leg RETIRED 2026-11-27 (counted, never priced) → no WILLY pin; the other ③ legs read the live exit
    # 🔧 (723) the sleeve gate's today's-stack line reads the pinned DL 704 master cohort → today's Flatbase filters pinned (_FB_STACK)
    "scout_flatbase_short.py": dict(dl="348 · 367 · 370 · 390 · 407 · 408 · 656 · 657 · 685 · 723", sleeves="FLATBASE_SHORT (+ blocked FRENZY LONG / WIDE / LITE leg)",
                                    walks={"flatbase_tp_pct": 5.0, "flatbase_stop_pct": 10.0, "flatbase_max_hold_hours": 72.0,
                                           "flatbase_tp_counts_funding": True, "flatbase_stop_counts_funding": False, **_FB_STACK}),
    # 🚪 (411) exit shadows on FLIPS only (fades / momentum answered by history, operator 10-29) — the walks use each fill's LIVE stop
    # (−0.7 widened to 1.5 × entry ATR, capped −1.2) and Δ reads the BOOKED flip exit (FAN flips' short runner trail, flip_fan_runner_strpk):
    # a change to any of these keys makes the line STALE (the −0.7 base is a confidence-tier stop_loss outside `thresholds` — not pinned)
    "scout_exit_shadows.py": dict(dl="411 · 431", sleeves="FLIP", walks={
                                  "sl_atr_multiplier": 1.5, "sl_atr_widen_floor_pct": -1.2, "flip_fan_runner_strpk": True,
                                  "runner_trail_short_enabled": True, "runner_trail_short_arm_peak": 0.4, "runner_trail_short_k": 0.5,
                                  "runner_trail_short_use_atr": True, "runner_trail_short_atr_mult": 0.5,
                                  "runner_trail_short_giveback_frac": 0.35, "flip_runner_strpk_shorts": True}),
    "scout_frenzy.py": dict(dl="195 · 196 · 205", sleeves="FRENZY_LONG / WIDE", walks=_FZ_STOP3),
    "scout_frenzy_exits.py": dict(dl="214 · 243 · 250 · 251 · 263 · 272 · 284 · 333 · 336", sleeves="FRENZY family + WILLY gate",
                                  walks={**_FZ_STOP3, **_NO_LITE_C, **_OLD_WILLY}),
    "scout_frenzy_tp_revert.py": dict(dl="283 · 284 · 531", sleeves="FRENZY_LONG / WIDE", walks=_FZ_STOP3),
    "scout_frenzy_v2b_shadow.py": dict(dl="379 · 526", sleeves="FRENZY_LITE · LONG", walks={"frenzy_long_stop_pct": 3.0, "frenzy_stop_pct": 3.0,
                                       "frenzy_lite_c_enabled": False, "frenzy_tp_pct": 1.5}),   # re-based on +3 (DL 420)
    "scout_lite_c.py": dict(dl="301", sleeves="FRENZY_LITE", walks={"frenzy_lite_c_enabled": True, "frenzy_lite_c_tp_pct": 2.0,
                                                                    "frenzy_lite_tp_pct": 3.0, "frenzy_stop_pct": 3.0}),
    "scout_lite_green_retry.py": dict(dl="315 · 316 · 355", sleeves="FRENZY_LITE · RETRY", walks={"frenzy_lite_c_enabled": True, "frenzy_lite_c_tp_pct": 2.0,
                                      "frenzy_lite_tp_pct": 3.0, "frenzy_stop_pct": 3.0}),
    "scout_revert_gates.py": dict(dl="110 … 252 (TP3_VS_LOCK · BEARISH_BLOCKED stale; ML / flip / MS replicas live)",
                                  sleeves="FRENZY family · ML · flips · MS", walks={**_FZ_STOP3, **_NO_LITE_C}),
    "scout_stop_slip.py": dict(dl="244", sleeves="every stopped sleeve", walks=_FZ_STOP3),
    # 🔁 (534) re-based 2026-11-12: every refusal / control priced at RP.BASE + the live second chance (fresh store) → pinned to its knobs
    "scout_ml_matched_refusals.py": dict(dl="380 · 383 · 534", sleeves="MOMENTUM", walks={"ema13_cross_exit_long_enabled": False,
                                         "ml_second_chance_enabled": True, "ml_second_chance_adx_delta_max": 0.0, "ml_second_chance_floor_pct": 0.3,
                                         "ml_second_chance_trail_atr_mult": 1.0, "ml_second_chance_clock_min": 180.0}),
    # 🎯 (479) ML_FIXED_TP: "before" = today's booked momentum-long exit (runner trail + ladder + recovery hold); the TP walk continues profit exits on
    # the 45-min post-exit record against the −0.70 stop → a change to the long runner / ladder / hard-TP keys makes the line STALE
    "scout_ml_fixed_tp_watch.py": dict(dl="479 · 534", sleeves="MOMENTUM LONG", walks={
                                       "runner_trail_enabled": True, "runner_trail_arm_peak": 0.4, "runner_trail_k": 0.5, "runner_trail_use_atr": True,
                                       "runner_trail_atr_mult": 1.0, "runner_trail_be_ratchet_enabled": True, "runner_trail_be_lock_pct": 0.1,
                                       "runner_trail_giveback_frac": 0.0, "hard_tp_enabled": True,
                                       "hard_tp_ladder_long": "1.25:0.25,1.5:0.30,2.0:0.40,3.0:0.60,4.0:0.80", "recovery_hold_enabled": True,
                                       # 🔁 (534) re-based 2026-11-12: "before" = today's exit incl. the second chance (scripts/ml_sc_history.py,
                                       # frozen replica delta at the shipped knobs) → a change to any second-chance knob makes it STALE
                                       "ml_second_chance_enabled": True, "ml_second_chance_adx_delta_max": 0.0, "ml_second_chance_floor_pct": 0.3,
                                       "ml_second_chance_trail_atr_mult": 1.0, "ml_second_chance_clock_min": 180.0}),
    # 🏃 (541) WILLY runner revert gate: the live runner vs today's V2b exit at the row's target, walked on each fill's path → pinned to the V2b
    # exit keys + the shipped runner knobs (a change to either makes the line STALE)
    "scout_willy_runner_watch.py": dict(dl="541", sleeves="FRENZY_WILLY (1h EMA20 < EMA200)", walks={
                                        "frenzy_willy_tp_pct": 1.25, "frenzy_willy_max_hold_minutes": 90, "frenzy_willy_high_target_enabled": True,
                                        "frenzy_willy_stop_pct": 4.0, "frenzy_willy_high_k_pct": 1.0, "frenzy_willy_high_tp_max_pct": 8.0,
                                        "frenzy_willy_late_tp_minutes": 30.0, "frenzy_willy_late_tp_pct": 0.25, "frenzy_willy_runner_enabled": True,
                                        "frenzy_willy_runner_atr_k": 2.0, "frenzy_willy_runner_floor_pct": 0.10}),
    "study_surge_exit_grid.py": dict(dl="397", sleeves="SURGE_LONG", walks={"surge_long_exit_no_lock": True}),
}
# 🔂 (532) the second-chance revert gate: today's-exit shadow (sc_base_pnl) is the runner trail / ladder level at the trigger; the
# booked side is the second chance at the shipped knobs → a change to either makes the line STALE
# 🎯👁 (605) DIST_TP_SHADOW walks real DIST fills at TP 5 / 8 vs today's Exit B TP with the fill's own stop, 24 h → pinned to Exit B
# 🪢 (647) DIST_TRAIL_SHADOW (Exit B + the +2 % / 0.5 × ATR trail) rides the same file and the same Exit B pins
# 4️⃣ (728) DIST_TP4_SHADOW (TP 4 % vs Exit B) rides the same file and the same Exit B pins
# 🪢 (792) every Exit B DIST line also pins the trail OFF: the DL 792 trail replaces Exit B's TP on new fills → these lines go ⚠ STALE at that
# deploy (their forward cohorts are Exit B fills; re-base on trail fills or retire — operator decides)
# ↩ (807) 2026-12-22: the trail is rolled back → the DIST lines run on Exit B again (pre-794 files, states and counts; the DL 792 trail rows are
# left out by scout_gatekit.exit_b_rows); the DL 792 revert gate is decided by the operator and retired → NONE
# 🧱 (829) 2026-12-24: the target may stop 5 % above the 24 h low. Every DIST line reads the ROW's / the journal's own stored target, so new fills
# run on the live exit and older ones on theirs — counts go on, pins moved to the floor rule
EXIT["scout_dist_tp_shadow.py"] = dict(dl="605 · 647 · 728 · 807 · 829", sleeves="DISTRIBUTION_SHORT", walks={"distribution_tp_floor_enabled": True, "distribution_tp_floor_margin_pct": 5.0, "distribution_tp_floor_min_room_pct": 2.0, "distribution_tp_atr_mult": 20.0, "distribution_tp_cap_pct": 10.0,
                                       "distribution_sl_atr_mult": 1.5, "distribution_sl_cap_pct": 6.0, "distribution_max_hold_hours": 24.0,
                                       "distribution_trail_enabled": False})
# ⚡👁 (721) quick take-profit lines: a fired fill books +X − 0.07, every other fill keeps its BOOKED % under today's exit → Δ is measured
# against the live exit; a change of the sleeve's TP / stop / hold makes the comparison stale → ⚠ STALE (re-base or retire the same day)
EXIT["scout_fb_quick_tp_721.py"] = dict(dl="721", sleeves="FLATBASE_SHORT (+1.5 % within 2 min)", walks={
    "flatbase_tp_pct": 5.0, "flatbase_stop_pct": 10.0, "flatbase_max_hold_hours": 72.0, "flatbase_tp_counts_funding": True,
    "flatbase_stop_counts_funding": False})
EXIT["scout_dist_quick_tp_721.py"] = dict(dl="721 · 807 · 829", sleeves="DISTRIBUTION_SHORT (+4 % within 5 min)",
                                          walks=dict(EXIT["scout_dist_tp_shadow.py"]["walks"]))
# 👁🌊 (724) DIST_THIN_CRASH reads BOOKED (re-priced) DIST fills on today's stack under Exit B, tagged thin coin ∧ BTC bear crash → pinned to
# Exit B AND the filters that define its today's-stack cohort (RSI1h DL 586 · DIST_CRASH_FUNDING DL 651) — a change to either → ⚠ STALE
EXIT["scout_dist_thin_crash_724.py"] = dict(dl="724 · 807 · 829", sleeves="DISTRIBUTION_SHORT (thin coin ∧ BTC bear crash)", walks={
    **EXIT["scout_dist_tp_shadow.py"]["walks"], "distribution_rsi1h_min": 74.07, "distribution_crash_funding_block_enabled": True,
    "distribution_crash_btc_dd_pct": -20.0, "distribution_crash_funding_min": 0.00005,
    "distribution_hot_small_block_enabled": True, "distribution_hot_small_rsi1h_min": 95.0, "distribution_hot_small_red_pct": -3.0,
    "distribution_flat_btc_block_enabled": True, "distribution_flat_btc_adx1h_max": 20.0, "distribution_flat_btc_eth24h_max_pct": -0.5})
# 👁🌋 (724) FB_BEAR_CRASH reads REAL Flatbase fills on today's stack (re-walked on today's exit / booked) tagged by the BTC bear-crash
# state → pinned to today's Flatbase exit (net TP +5 / price stop +10 / 72 h) AND the today's-stack filters (_FB_STACK) → a change = ⚠ STALE
EXIT["scout_fb_crash_724.py"] = dict(dl="724", sleeves="FLATBASE_SHORT (entered in the BTC bear crash)", walks={
    **EXIT["scout_fb_net_tp_653.py"]["walks"], **_FB_STACK})
EXIT["scout_ml_second_chance.py"] = dict(dl="532", sleeves="MOMENTUM LONG (ADX falling at entry)", walks={
    **EXIT["scout_ml_fixed_tp_watch.py"]["walks"]})
# 🧱💲 (DECISION_LOG 529) the blocked-trade pricer reads every sleeve's exit from trading_config.json AT RUN TIME (never a pinned era) → no walks to
# go stale; its frozen gate verdicts carry their run date
# FRENZY / fade exits are read live and every stored price carries its exit era (re-priced on a change); the momentum-long replica
# (RP.BASE) is PINNED — registered here so an ML exit change shows ⚠ STALE (review M2)
EXIT["scout_blocked_filters.py"] = dict(dl="527 · 529 · 532 · 608", sleeves="the 7 armed-filter sleeves", walks={**EXIT["scout_ml_fixed_tp_watch.py"]["walks"],
    # 🔂 (532) re-based the day of the ship: its ML legs price RP.BASE + the live second chance (MM.apply_second_chance, era-keyed on the knobs)
    "ml_second_chance_enabled": True,
    # the WILLY V2b target is built by the pinned scout_frenzy_v2b_shadow.V2B_TH (review LOW-2) — a live change shows ⚠ STALE
    "frenzy_willy_high_target_enabled": True, "frenzy_willy_tp_pct": 1.25, "frenzy_willy_high_k_pct": 1.0, "frenzy_willy_high_tp_max_pct": 8.0,
    # 🎲 (587 exit; 🎯 re-based again 2026-11-21 at DL 608, TP +6) HT is priced on its OWN exit (scout_blocked_filters.ht_exit, read live; every
    # stored HT price re-priced on a change via era_of) and its gate state is namespaced FRENZY_WILLY_HT@608 → a later HT exit change shows ⚠ STALE
    "frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_late_tp_enabled": False,
    "frenzy_willy_ht_max_hold_minutes": 1440.0, "frenzy_willy_stop_pct": 4.0})
# 🏃👁 (636) TP_RUNNER observe lines: the runner is priced from each REAL booked TP fill (HT +6 / EXH TP 7) → a change to either sleeve's TP,
# stop or hold makes the lines measure a TP that no longer runs → ⚠ STALE (re-base or retire the same day). 🪜 (647) EXH_RUNNER_F6 (the floored
# EXH runner, floor +6 net) rides the same file and the same EXH pins.
EXIT["scout_tp_runner_636.py"] = dict(dl="636 · 647 · 794", sleeves="FRENZY_WILLY_HT · EXHAUSTION_SHORT (TP hits)", walks={
    "frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_late_tp_enabled": False,
    "frenzy_willy_ht_max_hold_minutes": 1440.0, "frenzy_willy_stop_pct": 4.0,
    "exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5, "exhaustion_sl_cap_pct": 6.0,
    "exhaustion_max_hold_hours": 24.0})
# 🔁💰 (677) ENCORE130 = the same +6 touches with the ≥ $130M volume gate (+ 🔉 ENCORE_LOW $80–130M, DL 680 · 🔒 ENCORE_LOCK, DL 681) → the same exit pins
EXIT["scout_ht_encore130_677.py"] = dict(dl="677 · 689 · 690 · 848", sleeves="FRENZY_WILLY_HT (+6 touches, ≥ $130M)", walks=dict({
    "frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_late_tp_enabled": False,
    "frenzy_willy_ht_max_hold_minutes": 1440.0, "frenzy_willy_stop_pct": 4.0}, encore_stop_pct=10.0, encore_atr_trail_mult=5.0,
                                                                                                                  encore_oi_exit_drop_pct=0.0, encore_max_hold_hours=120.0,
                                                                                                                  encore_fade_exit_min_gain_pct=30.0, encore_ema_exit_hours=20.0))   # 🕐 (848) re-based 12-27: A5 / LOCK / LOW walk the fade + the hourly EMA exit, fresh @848 keys
# 🧊₿ (833) HT FAILED_SPIKE exceptions on watch: refusals priced on HT's live exit → STALE on an exit change (or when a filter they are counted against changes)
EXIT["scout_ht_fs_lines_833.py"] = dict(dl="833", sleeves="FRENZY_WILLY_HT (WILLY_FAILED_SPIKE refusals)", walks={
    "frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_late_tp_enabled": False,
    "frenzy_willy_ht_max_hold_minutes": 1440.0, "frenzy_willy_stop_pct": 4.0, "watch_block_willy_ht_failed_spike": True,
    "frenzy_willy_ht_burst_rejection_enabled": True, "frenzy_willy_ht_premium_gap_enabled": True, "frenzy_willy_ht_min_dip_pct": 0.7})   # 🌫 (850) not counted against WILLY_HT_FLAT_QUIET: check it by hand before arming an exception
EXIT["scout_market_crash_693.py"] = dict(dl="693", sleeves="FRENZY_WILLY · FRENZY_WILLY_HT (MARKET_CRASH refusals)",   # 🌋 (693) priced by scout_blocked_filters on each sleeve's live exit
                                         walks=dict(EXIT["scout_blocked_filters.py"]["walks"]))
PROXY = {"scout_bearrun_v2.py": "359", "scout_bearrun_r24.py": "369",
         "scout_g51_band1_watch.py": "463"}   # 👁 (463) refused band-① signals on the audit's +0.40 / −0.70 ruler, never the live exit
BOOKED = {   # booked P&L — `era` = drops fills by WILLY exit era (registered on the old +1.25 exit)
    # 🔁 (794) every EXH / NOSPOT booked line below re-based 2026-12-19 on the DL 793 TP-6 exit (fresh count from that deploy + 10 min,
    # fresh _rb793 state) → exhaustion_tp_cap_pct pinned 6.0; their frozen TP-7 breakevens stay pre-committed (a TP-6 breakeven is higher)
    # 🤫 (654) FB_QUIET_BASE judges booked FLATBASE fills (quiet base vs the rest) → pinned to the exit the sleeve runs (net TP 653, funding stop 607)
    # 🧱✂ (678) the HT dip-zone revert alert judges booked HT fills under the 0.7 cut → pinned to the cut and the exit HT runs
    "scout_ht_dip_zone_678.py": {"frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_late_tp_enabled": False,
                                 "frenzy_willy_ht_max_hold_minutes": 1440.0, "frenzy_willy_stop_pct": 4.0, "frenzy_willy_ht_min_dip_pct": 0.7},
    # 💧 (873) HT on a thin coin (24 h volume < $130M) vs the other HT fills → pinned to the exit HT runs
    "scout_ht_low_volume_873.py": {"frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_late_tp_enabled": False,
                                   "frenzy_willy_ht_max_hold_minutes": 1440.0, "frenzy_willy_stop_pct": 4.0},
    # 🔁💰 (677) ENCORE_LONG's revert alert judges booked fills → pinned to the exit the sleeve runs
    # 🫗 (689) re-based 2026-12-03 on the buyers-fade exit: the revert alert counts fills from the DL 689 deploy; the FADE gate walks today's trail vs each fade sale
    "scout_encore_long_677.py": {"encore_stop_pct": 10.0, "encore_atr_trail_mult": 5.0, "encore_oi_exit_min_gain_pct": 100.0, "encore_oi_exit_drop_pct": 0.0,
                                 "encore_max_hold_hours": 120.0, "encore_fade_exit_min_gain_pct": 30.0, "encore_ema_exit_hours": 20.0},   # 🕐 (848) its own gate; the 15-fill alert keeps counting from 12-03 (never restarted by a loss-side change)
    # 🔁🩳 (870) ENCORE_SHORT's review alert judges booked fills → pinned to its rule and exit
    "scout_encore_short_870.py": {"encore_short_down_pct": 10.0, "encore_short_base_range_max_pct": 25.0, "encore_short_base_above_min_pct": 30.0, "encore_short_btc4h_max_pct": 0.0,
                                  "encore_short_tp_pct": 10.0, "encore_short_stop_pct": 10.0, "encore_short_max_hold_hours": 120.0},
    # 🚫🔭 (727) NOSPOT_SHORT's revert alert + go-live read judge booked fills → pinned to the exit it runs (EXHAUSTION's) AND its frozen filters
    # (a filter / entry / exit change restarts the go-live count — protocol ①; a size change does not)
    "scout_nospot_short_727.py": {"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5,
                                  "exhaustion_sl_cap_pct": 6.0, "exhaustion_max_hold_hours": 24.0, "exhaustion_vol_decay_min": 0.6366,
                                  "nospot_vol_decay_min": 0.9685, "nospot_gla_chg1h_min": 0.0},
    "scout_fb_quiet_base_654.py": {"flatbase_tp_pct": 5.0, "flatbase_stop_pct": 10.0, "flatbase_max_hold_hours": 72.0,
                                   "flatbase_tp_counts_funding": True, "flatbase_stop_counts_funding": False},
    # 🪫 (578) the EXHAUSTION_SHORT revert gate reads booked fills (re-priced with the modelled slippage) → pinned to the exit the sleeve runs
    # 🔁 (579) re-based 2026-11-18 on the exit override (TP 10 % / SL ≤ 6 %): it counts only fills of that exit era
    "scout_exhaustion_short.py": {"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5,
                                  "exhaustion_sl_cap_pct": 6.0, "exhaustion_max_hold_hours": 24.0},
    # 📉 (596) EXH_AFTER_DROP judges booked EXHAUSTION fills (−10 … −5 % hour vs the rest) against the frozen 35 % breakeven → the same exit pins
    "scout_exh_after_drop.py": {"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5,
                                "exhaustion_sl_cap_pct": 6.0, "exhaustion_max_hold_hours": 24.0},
    # 🌡 (644) EXH_BEAR80 judges booked EXHAUSTION fills (> 80 % of coins bearish vs the rest) against the frozen 44.1 % TP-7 breakeven → the same exit pins
    "scout_exh_bear80_644.py": {"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5,
                                "exhaustion_sl_cap_pct": 6.0, "exhaustion_max_hold_hours": 24.0},
    # ⏱ (648) EXH_EARLY_SPIKE judges booked EXHAUSTION fills (< 0.5 h after the spike vs the rest) against the frozen 43.3 % TP-7 breakeven → same pins
    "scout_exh_early_spike_648.py": {"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5,
                                     "exhaustion_sl_cap_pct": 6.0, "exhaustion_max_hold_hours": 24.0},
    # 🕯 (741) EXH_E2 judges booked EXHAUSTION fills (small 3 h run-up under an old 24 h high vs the rest) against the frozen 48.1 % breakeven → same pins
    "scout_exh_e2_741.py": {"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5,
                            "exhaustion_sl_cap_pct": 6.0, "exhaustion_max_hold_hours": 24.0},
    # 📉 (759) EXH_BTC_DD30 judges booked EXHAUSTION fills (BTC ≤ −30 % under its 30-day high at entry vs the rest) under today's TP-7 exit → same pins
    "scout_exh_btc_dd30_759.py": {"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5,
                                  "exhaustion_sl_cap_pct": 6.0, "exhaustion_max_hold_hours": 24.0},
    # 🧨 (674) EXH_SQUEEZE judges EXHAUSTION fills at the TP-7 exit (booked, or re-walked for the TP-10 era) against the frozen 43.3 % breakeven → same pins
    "scout_exh_squeeze_674.py": {"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5,
                                 "exhaustion_sl_cap_pct": 6.0, "exhaustion_max_hold_hours": 24.0},
    # 📖 (583) the depth-guard band gate reads booked $ and slippage of shrunk band fills (exit-agnostic: same trade, smaller size)
    "scout_depth_band_583.py": None,
    # 📖📐 (584) the impact-mode gate reads the ENTRY cost only (realised entry slippage vs the stamped modelled walk) — exit-agnostic
    "scout_depth_impact_584.py": None,
    # 🌐 (585) the WIDE-universe revert gate reads booked (re-priced) WIDE fills → pinned to the EXHAUSTION exit they run (DL 579)
    "scout_exh_wide_585.py": {"exhaustion_tp_atr_mult": 20.0, "exhaustion_tp_cap_pct": 6.0, "exhaustion_sl_atr_mult": 1.5,
                              "exhaustion_sl_cap_pct": 6.0, "exhaustion_max_hold_hours": 24.0},
    # 📉 (586) the DISTRIBUTION_SHORT revert gate (booked, re-priced) + the 🔒 RSI1h filter's two gates (kept fills booked · blocked signals
    # priced with Exit B on 1m klines) → pinned to Exit B AND the filter cut (a change to either → ⚠ STALE)
    "scout_distribution_586.py": {"distribution_tp_floor_enabled": True, "distribution_tp_floor_margin_pct": 5.0, "distribution_tp_floor_min_room_pct": 2.0, "distribution_tp_atr_mult": 20.0, "distribution_tp_cap_pct": 10.0, "distribution_sl_atr_mult": 1.5,
                                  "distribution_sl_cap_pct": 6.0, "distribution_max_hold_hours": 24.0, "distribution_rsi1h_min": 74.07,
                                  "distribution_trail_enabled": False},
    "scout_b1h_negflank.py": None, "scout_fade_watch.py": None,
    # review M5: booked WR judged against TODAY's breakeven over FRENZY fills spanning exit eras (LONG −3 → −4, LITE pre-C)
    "scout_frenzy_entry_lines.py": {**_FZ_STOP3}, "scout_frenzy_wl_lines.py": {**_FZ_STOP3, **_NO_LITE_C}, "scout_lite_ob_thin.py": None, "scout_lite_off30.py": None,
    "scout_lite_z3.py": None, "scout_liquidity_capacity.py": None, "scout_alpha_sleeves_watch.py": None, "scout_long_resize.py": None, "scout_ml_cooldown.py": None,
    "scout_ml_trend_lines.py": None, "scout_ml_w4_watch.py": None, "scout_ml_mkt_hot_watch.py": None, "scout_megacap_readmit_watch.py": None,
    # (481) ML_LEAD_A judges booked WR / avg against the Pattern W bar → pinned to today's momentum-long exit keys (as ML_FIXED_TP;
    # 🔁 534 re-based 2026-11-12 on the second-chance exit — the same frozen delta, the same knob pins)
    "scout_ml_lead_a_watch.py": {**EXIT["scout_ml_fixed_tp_watch.py"]["walks"]},
    # (413) FADE_NOSTRETCH judges booked WR against the frozen breakeven of today's fade exit (72.1 %) → pinned to its keys
    "scout_fade_nostretch_watch.py": {"hard_tp_enabled": True, "runner_trail_short_enabled": True, "runner_trail_short_use_atr": True, "runner_trail_short_be_ratchet_enabled": False,
                                      "runner_trail_short_be_lock_pct": 0.1, "runner_trail_short_atr_min": 0.0, "spike_lock_exempt_fade": True, "spike_fade_sl_pct": -1.5, "runner_trail_short_arm_peak": 0.4, "runner_trail_short_atr_mult": 0.5,
                                      "runner_trail_short_giveback_frac": 0.35, "spike_fade_late_arm_after_min": 15.0, "spike_fade_late_arm_peak": 0.3,
                                      "hard_tp_ladder_short": "1.0:0.25,1.5:0.30,2.0:0.40,3.0:0.60,4.0:0.80"},
    # (415) RETRY_BTC1H judges booked WR against the frozen breakeven of today's LITE exit (+3 / −3: 50.0 %, DL 420) → pinned to its keys
    # (437) LITE_BTC1H_RISING judges booked WR against the frozen breakeven of today's LITE exit (+3 / −3: 50.0 %, DL 420) → pinned to its keys
    "scout_lite_btc1h_rising_watch.py": {"frenzy_lock_arm_pct": 0.0, "frenzy_stop_pct": 3.0, "frenzy_lite_tp_pct": 3.0, "frenzy_lite_c_enabled": False, "frenzy_max_hold_minutes": 720},
    # (522) LITE_BTC_EMA20_DOWN judges booked WR against the frozen breakeven of today's LITE exit (+3 / −3: 50.0 %, DL 420) → pinned to its keys
    # (523) ML_BULL90 judges booked WR against the frozen momentum-long breakeven (61.1 %) → pinned to today's momentum-long exit keys (as ML_LEAD_A)
    # (425) WILLY_5X judges booked WR against the frozen V2b breakeven (69.0 %) at 5× → pinned to the leverage + the V2b exit keys
    # (420) LITE_C_REVERT: fills booked on +3 / −3 / 12 h vs the old +2 shadow
    # (418) LONG_ADX35 judges booked WR against the frozen +1.5 / −4 breakeven (72.7 %) → pinned to that exit
    # (525) LONG_WEAK_FRENZY judges booked WR against the frozen +1.5 / −3 breakeven (66.7 %) → pinned to the reverted LONG exit (DL 524: frenzy_long_stop_pct 3)
    # (427) SURGE_WL judges booked WR against SURGE_LONG's frozen breakeven (31.5 %) → pinned to its exit keys
    # (533) the B26 leverage step: booked WR judged against FROZEN breakevens of today's exits (ML 61.1 % pre-second-chance — stricter ·
    # RETRY +3 / −3 · WILLY V2b · Flatbase +5 / −10) → pinned to those exit keys
    "scout_lev_step.py": {"frenzy_stop_pct": 3.0, "frenzy_lite_tp_pct": 3.0, "frenzy_lite_c_enabled": False, "frenzy_willy_high_target_enabled": True,
                          "frenzy_willy_stop_pct": 4.0, "flatbase_tp_pct": 5.0, "flatbase_stop_pct": 10.0},
    # (535) the keep-position gate reads BOOKED % × the added position (exit-agnostic: the same trade, the same exit, only the size differs)
    "scout_bracket_keep.py": None,
    # (567) FAN_BTC_EMA13_DEEP judges BOOKED FAN-flip P&L under the DL 563 +0.5 % resting TP → pinned to that exit
    "scout_fan_btc_ema13_watch.py": {"flip_fan_fixed_tp_pct": 0.5, "resting_tp_flip_fan_enabled": True},
    "scout_surge_wl_watch.py": {"surge_long_exit_no_lock": True, "surge_max_hold_minutes": 240, "sl_atr_multiplier": 1.5, "sl_atr_widen_floor_pct": -1.2, "bullrun_base_sl_pct": -0.7, "bullrun_be_arm_pct": 1.0, "surge_long_trail_atr_mult": 1.0},
    # (509) WILLY_FAILED_SPIKE + the WILLY OFF trigger judge booked WR against the same frozen V2b breakeven (69.0 %) → the same pins
    # 👁 (580) CROWDED_LONGS · NEAR_SPIKE_HIGH · REANCHORED judge booked WILLY / HT P&L against frozen breakevens → the same V2b pins
    # 📊 (596) + HT PRE_VOL_SURGE · BTC5M_UP (booked HT P&L, the same frozen HT breakeven — 40.0 % since DL 608; from the HT floor) → the same pins
    "scout_willy_ht_lines.py": {"frenzy_willy_high_target_enabled": True, "frenzy_willy_stop_pct": 4.0, "frenzy_willy_high_k_pct": 1.0,
                                "frenzy_willy_high_tp_max_pct": 8.0, "frenzy_willy_max_hold_minutes": 90, "frenzy_willy_ht_tp_pct": 6.0,   # 🔁 (587 → 608) re-based
                                "frenzy_willy_ht_late_tp_enabled": False, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_max_hold_minutes": 1440.0,
                                "frenzy_willy_late_tp_minutes": 30.0, "frenzy_willy_late_tp_pct": 0.25},
    # 🔁 (608 exit, re-based 2026-11-21; 587 before) the HT half: HT fills ≥ the DL 608 commit + 10 min vs the frozen 40.0 % (+6 / −4) breakeven → the HT exit keys
    "scout_willy_failed_spike_watch.py": {"frenzy_willy_high_target_enabled": True, "frenzy_willy_stop_pct": 4.0, "frenzy_willy_high_k_pct": 1.0,
                                  "frenzy_willy_high_tp_max_pct": 8.0, "frenzy_willy_max_hold_minutes": 90,
                                  "frenzy_willy_late_tp_minutes": 30.0, "frenzy_willy_late_tp_pct": 0.25,
                                  "frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False,
                                  "frenzy_willy_ht_late_tp_enabled": False, "frenzy_willy_ht_max_hold_minutes": 1440.0},
    # 🎯🔒 (608) HT_TP6: booked HT fills that reached +5 net (Σ booked − 5) → pinned to the HT +6 / −4 / 24 h exit
    "scout_ht_tp6_608.py": {"frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_late_tp_enabled": False,
                            "frenzy_willy_ht_max_hold_minutes": 1440.0, "frenzy_willy_stop_pct": 4.0},
    # 📈🔒 (669) the WILLY / HT 0.75 revert gates read booked % under each sleeve's live exit and frozen breakevens → pinned to both exits
    "scout_willy_size_669.py": {"frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_late_tp_enabled": False,
                                "frenzy_willy_ht_max_hold_minutes": 1440.0, "frenzy_willy_stop_pct": 4.0, "frenzy_willy_tp_pct": 1.25,
                                "frenzy_willy_high_target_enabled": True, "frenzy_willy_high_k_pct": 1.0, "frenzy_willy_high_tp_max_pct": 8.0,
                                "frenzy_willy_max_hold_minutes": 90, "frenzy_willy_late_tp_minutes": 30.0, "frenzy_willy_late_tp_pct": 0.25},
    # 🎚🔒 (717) the HT 8× revert gate reads booked HT % (first 15 after the deploy) under HT's live exit + the day-loss leg → pinned to HT's exit
    # and the 8× setting itself (a revert to 0 → ⚠ STALE: the gate is then moot)
    "scout_ht_lev8_717.py": {"frenzy_willy_ht_tp_pct": 6.0, "frenzy_willy_ht_high_target_enabled": False, "frenzy_willy_ht_late_tp_enabled": False,
                             "frenzy_willy_ht_max_hold_minutes": 1440.0, "frenzy_willy_stop_pct": 4.0, "frenzy_willy_ht_lev_mult": 0.4},
    "scout_ml_turn.py": None, "scout_rebound.py": None, "scout_willy_hold_off.py": None,
    "scout_willy_ht.py": _OLD_WILLY, "scout_willy_nomiss.py": _OLD_WILLY,
    # (496) FRENZY max-duration read: fills that closed before X keep their BOOKED % → the read is tied to today's FRENZY / WILLY TP + stop
    # (caps are re-read live every run; LITE / RETRY are split at the DL 420 revert) → a TP / stop change makes it STALE
    "scout_frenzy_duration.py": {"frenzy_lock_arm_pct": 0.0, "frenzy_tp_pct": 1.5, "frenzy_stop_pct": 3.0, "frenzy_long_stop_pct": 3.0,
                                 "frenzy_lite_tp_pct": 3.0, "frenzy_lite_c_enabled": False, "frenzy_willy_high_target_enabled": True,
                                 "frenzy_willy_stop_pct": 4.0, "frenzy_willy_high_k_pct": 1.0, "frenzy_willy_high_tp_max_pct": 8.0,
                                 "frenzy_willy_late_tp_minutes": 30.0, "frenzy_willy_late_tp_pct": 0.25},
}
NONE = {"scout_features.py", "scout_features_parity.py", "scout_gatekit.py", "scout_gvol.py", "scout_staircase.py",
        "scout_stamp_coverage.py", "scout_sweep_all.py", "scout_path_decomposition.py",
        # ⛔ (DECISION_LOG 678) RETIRED 2026-12-01 — unhooked: the operator cut NEAR_HIGH to 0.7, its SLICE refusals are real fills now (scout_ht_dip_zone_678.py)
        "scout_ht_near_high_split_675.py",
        # ⛔ (DECISION_LOG 526) RETIRED lines — no outcome read any more: LONG_ADX35 (unhooked) · LONG_STOP4 (its DL 317 gate decided REVERT;
        # the module stays as the shared budgeted-kline / path library other scouts import)
        "scout_long_adx35_watch.py", "scout_long_stop4.py",
        # ⛔ (DECISION_LOG 609) RETIRED 2026-11-21 — the DL 579 EXHAUSTION exit-override gate (unhooked; the module stays as the shared library)
        "scout_exh_exit_override.py",
        # ⛔ RETIRED by DL 794 (superseded by scout_exh_tp6_793) — the DL 609 EXH_TP7 gate (TP 7 vs TP 10) measured an exit that no longer runs
        # (TP 6 since DL 793); unhooked, the module stays (pure walkers + its TP-7-era history read pinned at cap 7)
        "scout_exh_tp7_609.py",
        # ⛔ (DECISION_LOG 840) RETIRED 2026-12-26 — EXH_TOPPOS_CUT unhooked: no difference on 1,673 readable backtest fills; the module stays
        # (toppos_chg is imported by past studies)
        "scout_exh_toppos_771.py",
        # ⛔ (DECISION_LOG 842) RETIRED 2026-12-26 — HT_ENCORE unhooked: its frozen read at 30 cases said DROP; the module stays (the ENCORE scouts
        # 677 import its cases, triggers and pricing)
        "scout_ht_encore_668.py",
        # ⛔ (807) DIST_TRAIL revert gate retired with the trail (walk_trail_792 kept as a library for the tests)
        "scout_dist_trail_792.py",
        # ⛔ (DECISION_LOG 530) RETIRED 2026-11-11 — unhooked from the opportunity scout, no outcome read any more:
        # decided / stale exit lines (WILLY_TP125 · WILLY_STOP · WILLY_BTC1H · WILLY_5X · FRENZY_WILLY_TP grid · LITE_C revert · LITE_LATE_BTCFALL ·
        # LITE stretch re-entry · ML regime lines · SURGE obs · heat × regime) and the 6 ARMED lines (DL 527) whose verdict now lives in
        # scout_blocked_filters.py (the blocked trades priced) — RETRY_BTC1H · LITE_BTC_EMA20_DOWN · LONG_WEAK_FRENZY · ML_BULL90 · WILLY_GAP · OBS-F1
        "scout_willy_tp125.py", "scout_willy_stop.py", "scout_willy_btc1h.py", "scout_willy_5x_watch.py",
        "scout_frenzy_willy_exit.py", "scout_lite_c_revert_watch.py", "scout_lite_late_btcfall.py", "scout_lite_stretch_reentry.py",
        "scout_ml_regime_lines.py", "scout_surge_obs.py", "scout_heat_regime.py", "scout_retry_btc1h_watch.py",
        "scout_lite_btc_ema20_down_watch.py", "scout_long_weak_frenzy_watch.py", "scout_ml_bull90_watch.py", "scout_willy_gap_watch.py",
        "scout_fade_late_weak.py",
        # ⛔ (DECISION_LOG 587) RETIRED 2026-11-18 — unhooked: the DL 537 TP2 revert gate + RUN15 + the DL 546 / 548 HT stop lines priced the
        # +2 HT exit; HT now runs TP +5 / SL −4 (a new exit era — the operator re-registers a line on it if wanted)
        "scout_willy_ht_exit_lines.py",
        # ⛔ (DECISION_LOG 590) RETIRED 2026-11-19 (operator) — unhooked: WILLY_ADX55 was pinned to the V2b exit; plain WILLY is off and HT
        # runs TP +5 / SL −4. (WILLY_GAP's watch scout was already retired by DL 530; its filter only applies to plain WILLY, which is off.)
        "scout_willy_adx_watch.py",
        # ⛔ (DECISION_LOG 696) RETIRED 2026-12-09 (operator: "retire timecap") — unhooked: CAP15 / CAP20 / S4 cells priced the flat +1 / +1.25 TP
        # that no longer exists (V2b 358 · runner 541 · HT own exit 587); its walker parity could never pass. The module stays as the shared library
        "scout_willy_timecap.py"}


def thresholds(path=CONFIG):
    with open(path) as f:
        c = json.load(f)
    return c.get("thresholds", c)


def diffs(walks, th):
    """→ [(key, assumed, live)] where the line's assumption differs from the live config. Pure."""
    out = []
    for k, v in (walks or {}).items():
        if k not in th:
            out.append((k, v, "MISSING from config"))
            continue
        live = th.get(k)
        try:
            same = (live == v) if isinstance(v, bool) or isinstance(live, bool) else (abs(float(live) - float(v)) < 1e-9)
        except (TypeError, ValueError):
            same = str(live) == str(v)
        if not same:
            out.append((k, v, live))
    return out


def status(th=None):
    """→ rows (script, kind, dl, sleeves, state, diffs) for every registered line. Pure on th."""
    th = th if th is not None else thresholds()
    rows = []
    for s, e in sorted(EXIT.items()):
        d = diffs(e["walks"], th)
        rows.append((s, "EXIT", e["dl"], e["sleeves"], "STALE" if d else "OK", d))
    for s, dl in sorted(PROXY.items()):
        rows.append((s, "PROXY", dl, "BEARRUN_SHORT", "PROXY", []))
    for s, era in sorted(BOOKED.items()):
        d = diffs(era, th) if era else []
        rows.append((s, "BOOKED", "", "", "STALE" if d else "OK", d))
    return rows


def classified():
    return set(EXIT) | set(PROXY) | set(BOOKED) | NONE


def run(now_ms=None, th=None):
    rows = status(th)
    stale = [r for r in rows if r[4] == "STALE"]
    L = ["## 🧭 OBSERVATION LINES vs the LIVE EXIT (DECISION_LOG 406, alert-only)", "",
         f"{len(rows) + len(NONE)} scout files classified ({sum(r[1] == 'EXIT' for r in rows)} exit-priced · {len(PROXY)} proxy · "
         f"{len(BOOKED)} booked · {len(NONE)} no outcome). A line whose assumed exit differs from today's config is ⚠ STALE: its "
         "verdict measures an exit that no longer runs → re-base it (fresh count) or retire it — operator decides; never read a STALE "
         "line's verdict.", ""]
    if not stale:
        return L + ["✅ every exit-priced line matches today's exits.", ""]
    L += ["| Line | Sleeves | DL | Assumes → live |", "|---|---|---|---|"]
    for s, kind, dl, sl, st, d in stale:
        L.append(f"| ⚠ {s} ({kind}) | {sl or '–'} | {dl or '–'} | " + " · ".join(f"{k} {a} → {b}" for k, a, b in d) + " |")
    return L + [""]


if __name__ == "__main__":
    print("\n".join(run()))
