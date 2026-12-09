# Next batch review — operator plan (registered 2026-10-10)

Run all of this when the operator sends the next batch export (`scalpars_orders_paper_*.csv` + decisions).

## 🎯 NEXT-REVIEW FOCUS (operator 2026-11-27 — read FIRST, in this order)
1. **FLATBASE_SHORT — still unsolved, highly negative.** Lead the review with it: path decomposition (entry never worked vs exit gave back vs size vs funding vs slippage), every Flatbase watch line on the net-TP era (DL 656), the FBX_RISK / OBS-FB2 / FS / TP6 / HH / NB / FA reads, and the size question (item 3). Prior-study check first (DL 652 / 653 / 654 found no filter / exit fix) — only genuinely new angles.
2. **New-exit watch lines (shadows) — EXH and HT first:** every exit-shadow line for EXHAUSTION_SHORT (EXH_TP7 DL 609 · EXH_BEAR80 / EARLY_SPIKE DL 650 · TP runner DL 636) and FRENZY_WILLY_HT (HT_TP6 DL 608 · HT runner DL 636 · HT lines DL 580 / 596), each read on its own exit era (no ⚠ STALE verdict read), with a keep / switch / retire call.
3. **Sizing per sleeve (size by edge, DL 547):** Kelly at the one-sided 95 % Wilson WR floor per sleeve + clustering + capacity — operator's prior: HT probably HIGHER, Flatbase LOWER. Show today's size vs the Kelly-floor size for every sleeve before any change.
4. **WILLY late joins on WILLY_HT's exit (DL 663, research only):** never priced on +6 / −4 / 24 h (DL 366's frozen KEEP used the V2b exit); needs each coin's market cap at the spike to class HT. Re-read first: reports/SCOUT_WILLY_LATEJOIN.csv (local; regenerate with scripts/scout_willy_latejoin.py).
5. **WILLY_HT filters (DL 664):** re-read FAILED_SPIKE's marginal effect after 30 more refusals (since 2026-11-28); NEAR_HIGH (15; refusals under today's 0.7 cut only, DL 678) and BURST (10) gates as frozen. Every HT re-walk enters at the floored entry minute.
6. **WILLY_HT entry drift + FAILED_SPIKE at the decision price (DL 666, watch only):** re-run scripts/HT_MARGIN_STUDY_2026-11-29.py on new fills; **price cap 0.95 since DL 667** — read its revert line by hand (scout_blocked_filters § 🚦 "Price cap 1.0 → 0.95"; ≈ 1 setup in 2 years, the gate may never fill); read FAILED_SPIKE judged at the decision price BOTH ways (what it refuses: TAG only, N 1 · what it would admit).
7. **🔁🎤 HT_ENCORE — the possible NEW sleeve, at EVERY batch review until it is decided (DL 668):** run scripts/scout_ht_encore_668.py (also in the opportunity scout); report ① N · WR · average · average WITHOUT its best case · control · kept vs refused · top-coin share, ② / 3 × / 5 × ATR / volume split (info), and the frozen read (30 → 60 → PAPER CANDIDATE / DROP). Say plainly how many of the giants (≥ +40 %) carry it. **+ 🔁💰 ENCORE_LONG (DL 677, paper sleeve):** run scripts/scout_encore_long_677.py (revert alert, HT sold vs refused, with / without best, 20 % trail and open-interest shadows, setups tally). **+ 🔁💰 ENCORE130 (DL 677):** run scripts/scout_ht_encore130_677.py — the re-buy only on ≥ $130M coins, 5 days, 20 % trail and 5 × ATR(1h) apart: real / refused / < $130M control, average without its best case, frozen read (30 → 60) and the unseen 2021–2024 read (reports/ENCORE_OOS_2026-12-01.md). **+ 🔉 ENCORE_LOW (DL 680, same scout):** the same re-buy at $80–130M — would a lower volume floor pay? (30 → 60, LOWER_FLOOR_CANDIDATE / KEEP_130M; reports/ENCORE_VOLCUT_2026-12-01.md). **+ 🔒 ENCORE_LOCK (DL 681, same scout):** 5 × ATR vs 5 × ATR + stop at +5 once +15 was reached — wins, average, streak, drawdown, cut giants (30 cases; reports/ENCORE_LOCK_2026-12-01.md). **Size 0.3 (DL 681):** read ENCORE's drawdown beside HT's at 0.3; 0.5 only after 15 fills positive without the best.
8. **FLATBASE at 0.2 (DL 668):** re-read the DL 363 ladder on the 0.2 fills (STEP_UP → 0.5 only there; the ladder line, not the sleeve gate line, is the size verdict). Tools that use one size 0.61 for every sleeve overstate Flatbase ≈ 2.5× now — say it; the EXH / DIST 0.35 size suggestion stays open (EXH kept at 0.5 by the operator 11-29); HT / WILLY went to 0.75 (DL 669).
9. **WILLY + WILLY_HT at 0.75 (DL 669):** run scripts/scout_willy_size_669.py (first 8 fills each, revert gate), re-run scripts/RESULTS_PF_SIZE_2026-11-29.py on the new export (edit its batch dates), and report what the depth guard shrank at 0.75. Tools that use one size 0.61 understate HT / WILLY ≈ 1.5× and overstate Flatbase ≈ 2.5×; scripts/best_case `sleeve_x` re-scales WILLY to today's margin but not HT. Ladder: 0.75 is off the DL 365 rungs (no verdict).
10. **🧨 EXH_SQUEEZE_RISING + EXH_SQUEEZE_4of5 (DL 674) — at the EXH step of every batch review until decided:** run scripts/scout_exh_squeeze_674.py (also in the opportunity scout); report each line's zone vs rest on the whole batch under today's filters and the TP-7 exit, the fresh part apart, and blocking before → after (DCR / max DD); say plainly the motivating fills are in-sample and that the backtest cell of 4of5 is 12 trades. Also price the FUNDING_GUARD refusals (scripts/EXH_FUNDING_GUARD_REFUSALS_2026-11-30.py; 3 EXH so far: +6.63 · +5.78 · −6.30).
11. **🧱✂🔎 HT DIP ZONE 0.7–1.4 % (DL 678) — the FIRST thing to look at in HT's losers, at EVERY batch review (operator 12-01: "the losers of HT first thing to look is at this now accepted zone"):** run scripts/scout_ht_dip_zone_678.py BEFORE any other HT loser read; report HT losers in the zone (count, share, lost points, never-worked), zone vs rest ≥ 1.4 %, HT with / without the zone (DCR, DD, one size), the frozen 10-fill revert read; path decomposition of the zone losers (entry never worked vs exit). The operator decides: keep 0.7 or back to 1.4.
12. **📉 BTC CRASH 12-03 → 12-05 × the live LONG sleeves (operator 12-09: "while it was crashing we enter longs that for sure we shouldnt have taken") — read BEFORE any WILLY / WILLY_HT / ENCORE_LONG W/L:** reports/BTC_MACRO_2026-12-09.md (phases P1 slide 11-17→21 · P2 range 11-22→12-02 · P3 crash 12-03 04:00→12-05 13:00 · P4 base 12-06→). None of the three live long sleeves has a BTC-macro rule or BTC watch line. Split each sleeve's fills by phase + BTC state at entry (1d EMA50 vs 200, 1h close vs EMA200, 1h EMA13 vs 50, 1h slope / RSI, % under 24 h / 30 d high, funding, L/S); $ by cause; the crash = ONE window. Prior-study check first (WILLY_BTC1H DL 275/279/409 retired 527 · FRENZY bearish-day block DL 239/250 · ENCORE never tested vs BTC); a new long-side BTC gate is tested on master + B28 + 2021–26 backtest at sign granularity, cost in bull regimes shown; built around one crash = in-sample → observe unless the history passes.

## 🧭 Method (binding, operator 2026-10-26)
**🧭 BATCH REVIEW METHOD (operator 2026-10-26, binding for every batch review): ONE SLEEVE AT A TIME — ① master batch trades: before → after per batch for each watchlist item / candidate · ② current batch: before → after · ③ backtest: before → after · ④ the quant recommendation for that sleeve (a clear call per watchlist item) · ⑤ STOP for the operator's OK, then the next sleeve. New strategies: winners vs losers FIRST, then exits; momentum longs: W/L on the full master. Starts with the regenerated checklist (scripts/batch_review_checklist.py).**
**🧭 ENTRY × EXIT — EVERY sleeve (operator 2026-10-28, DECISION_LOG 406: "exits cannot be looked at independently of entries … optimize
both" · "used for all sleeves, in B25 analysis, in scout, everywhere"):** per sleeve, right after the theory card ⓪: ⓐ the LOSER / WINNER
DECOMPOSITION (Scout 🧭 section or `venv/bin/python -I scripts/path_labels.py <export> --fetch`; master block from the scout) — NEVER_WORKED
· STOPPED_RECOVERED · GAVE_BACK · DRIFT_LOSS · LEFT_ON_TABLE · CAPTURED with $ → the larger REALISED loss side is studied first ·
ⓑ W/L on the ENTRY label + REACH FIRST (`sweep_separators.py <SLEEVE> --label path` / `--label reach` + the Scout ENTRY-LABEL sweep table), booked P&L second (a 15 % stop makes the +1 label near-certain — read REACH there, e.g. FLATBASE) ·
ⓒ exits next, on the fills a candidate entry filter would keep AND on all fills (stop-width CFs on the live-stopped cohort) · ⓓ JOINT
check before any ship (no flip between reads; every entry × exit combo counted in the luck test) · ⓔ every before → after with the
🧮 leave-one-out line and the 📈 DCR on the real account path (actual notionals; B25 start $2,900, +$7,100 top-up 10-26 13:50) ·
ⓕ the sleeve's ⚠ STALE observation lines (Scout 🧭 OBSERVATION LINES vs the LIVE EXIT) → a re-base / retire call per line for the
operator — never read a STALE verdict.
**🩳🔒 FLATBASE step (DECISION_LOG 407):** read OBS-FB2 (low-turnover switch, both cells) + the full exit table (`venv/bin/python -I scripts/study_flatbase_exit_b25.py <export>`: three blocks, hold before → after, real-path DCR, split, LOO, haircut) + ask for the exit study re-run split by turnover.
**🔎 PER-SLEEVE STANDARD — EVERY sleeve, no exception (operator 2026-10-27, DECISION_LOG 398: "all SLEEVES should have it" · "Winners vs
losers and before and after per batch"):** for EACH of SPIKE_FADE · FRENZY_WILLY · FRENZY_WILLY_HT · FLATBASE_SHORT · FRENZY_LITE ·
FRENZY_LITE_RETRY · FRENZY_LONG · MOMENTUM LONG · MOMENTUM SHORT · FLIP:FAN_RATIO_GATE (+ FS / ML / MS screened pools) · BULLRUN_LONG ·
BEARRUN_SHORT · SURGE_LONG · SPIKE_BOUNCE / SPIKE_CHASE — ⓪ **THEORY CARD FIRST (operator 2026-10-28, DECISION_LOG 402: "the theory of
what the trade is about is important to understand where to look at in 2D or 3D, or even 1D" · "i wouldnt pre select 2D, i will test
every but considering the theory")** — BEFORE any screen, one paragraph per sleeve: the bet (what the trade expects), why it should win,
what makes it fail → the variables each failure mode names + the expected DIRECTION. Written and dated before the sleeve's sweep is
read. Then: **1D and 2D = ALWAYS EXHAUSTIVE** (every variable, every pair — NEVER a pre-registered or pre-selected list, operator
2026-10-28: "i dont want a pre registered test list, i want full test to be done"); the theory only decides how the full results are
READ: theory-named variables / pairs are read first and marked, a theory-named split in the predicted direction is the strongest kind
of candidate, a split the theory cannot explain needs a mechanism before it goes anywhere. Verdict = the full screen's family-wise
luck test (Scout 🔎 row). 3D = FROM 2D (operator 2026-10-28, DECISION_LOG 403): the 10 strongest 2D cells, each split inside by every other variable, with its own whole-path luck test; each level at p ≤ 0.017. Every survivor still faces the locked gates + haircut · ① **WINNERS vs LOSERS on every variable**: `venv/bin/python
scripts/sweep_separators.py <SLEEVE>` on the sleeve's REAL fills (master on today's stack + the current batch; `ALL` runs every sleeve) +
the Scout 🔎 SEPARATOR SWEEP row (1D / EVERY-PAIR 2D survivors vs a shuffled null, blind spots < 80 % listed and read on their scored subset), then
OOS per the W/L rule · ② **BEFORE → AFTER per batch** for every candidate filter / exit / size (master per batch + the
current batch, N · WR · avg % · $ · daily compound return) · ③ backtest = cross-check only. A sleeve below 6 fills (or too thin for two
eras) is written down as "keep collecting — N" — never skipped silently. 10-27 baseline (scout run, family-wise vs a day-block
shuffled null): no sleeve's best split beats luck's best (MOMENTUM LONG p 0.67, SPIKE_FADE 0.78, FRENZY_WILLY 1.00, FRENZY_LITE 0.20,
Bull-Run 0.29, FLIP 0.67 — FLIP's survivor count is the closest, count p 0.08) → today's single-variable "consistent" splits are luck-level;
the review must beat the null, not just pass both eras.

**🧭 + six method points (operator 2026-10-26, binding):** ⓪ STEP 0 before any sleeve — data first: master WILLY priced at the live V2b exit, the batch added to the master (provisional if it still runs) + validate_against_master ALL PASS, size boundaries marked (B25: the 10-26 13:50 UTC paper top-up; compare in %) · ① sleeve ORDER by stake (money at risk / open decisions): SPIKE_FADE (size question triggered) → WILLY + WILLY_HT (V2b exit, HT questions) → FLATBASE → LITE / FRENZY_LONG → momentum long → momentum short → FAN flips → Bear-Run / SURGE / rest · ② every before → after on TODAY's stack (re-simulate first) — per sleeve, master per batch AND current batch, ALWAYS with the DAILY COMPOUND RETURN before → after (operator 10-27) — DCR-cal = (Π_d (1 + r_d))^(1/D) − 1 over every calendar day D of the batch, r_d = the sleeve's realised day P&L (net of fees + funding, on the close's UTC day) ÷ start-of-day ACCOUNT equity on that path (batch start balance + realised account P&L so far; "after" adds the sleeve's counterfactual Δ), 0 % on no-fill days, a flow day (e.g. the 10-26 13:50 paper top-up) split at the flow; before AND after both on today's stack + sizing; not the dashboard %/day (fixed batch-start denominator), in-sample results labelled with the 30–50 % haircut, market-wide effects in DAY units, per-pair / per-day concentration checked; the backtest never proves alone — ⚖ EVIDENCE WEIGHT (operator 2026-10-26, DL 378): real fills (master per batch re-priced on today's stack + current batch) are the PRIMARY evidence; the backtest is less accurate than real fills (as-was replay recalls only W 66 % / L 62 % of ML fills; no slots / holds / HT routing; reconstructed mcap etc.), so it is a SECONDARY cross-check: when master and backtest disagree, the master read leads and the backtest's disagreement is reported as a caveat (with its fidelity on that sleeve), never as a veto on its own; a backtest refutation only decides an item when the master evidence is itself thin or absent · ③ each watchlist item classified: DECIDED by its frozen gate (follow it) / OPERATOR CALL below the bar (recommendation stated as below-bar) / KEEP OBSERVING (count + expected date, no debate) · ④ after all sleeves, a PORTFOLIO view: shared slots, concurrent exposure, worst day, max peak-to-trough drawdown (B25 reference: net P&L −$1,350.73 at 10-26 13:50 UTC ≈ −45 % of the original $3,000 base after the 10-23 reset), sleeve overlap · ⑤ ship ONE change at a time even with several approvals (risk-first; size/filter changes apart from exit changes) → final one-page decisions list + go-live criteria.

## ⭐ Operator priorities — next batch review (2026-10-19)
① **FRENZY_LITE_RETRY step-up read (DECISION_LOG 316)** — "is LITE retry ready for 8× same as LITE": frozen gate on its CLOSED fills —
   EARLY KILL Σ pnl% ≤ −6 pts → off · FIRST READ 10 fills avg < 0 → off · MAIN READ 20 fills on ≥ 10 UTC days: avg > 0 ∧ ≥ the
   same-period live FRENZY_LITE avg → lev 0.2 → 0.4 (8×), else off (FRENZY Fills row prints the live verdict). Plus parity vs the
   LITE_GREEN_RETRY scout (`venv/bin/python scripts/scout_lite_green_retry.py`): same green refusals → same entry bar / outcome?
   Never re-fit the 15 min.
② **FRENZY_LONG −4 live (DECISION_LOG 317)** — its revert gate (back to −3 if < 3 of the first 10 −3 touches recover to the TP before −4,
   or at 20 touches on ≥ 8 days the −4 result is net negative vs the −3 walk) + `scripts/scout_long_stop4.py` (live −4 vs −3 shadow) +
   the **touch2_* / touch3_* split-SL observation**: which features at −2 / −3 separate recovered vs deeper on the live −4 LONG trades —
   frozen splits touch3_min < 5 vs ≥ 5 · entry_adx ≥ 36 vs < 36 · touch3_vs_ema50_pct > 0 vs ≤ 0 · touch3_btc_since_entry_pct > 0 vs ≤ 0,
   then the −2 set and RSI / ADX / VWAP / vol ratio / ATR / BTC 1h (goal: "close at −2/−3 if X, else hold to −4"; research only, locked
   gates). **LONG RE-SIZING read** — only if −4 performs well: ≥ 20 live LONG −4 fills on ≥ 8 days with the revert gate NOT fired, avg
   %/fill > 0 at day-bootstrap P ≥ 0.80 ∧ WR ≥ ≈ 73 % (+1.5/−4 breakeven) ∧ no day / pair ≥ 50 % of the gain → propose ONE step (blocker
   invest 0.2 · lev 0.05 ≈ $100 → invest 1.0 · lev 0.05 ≈ 5× the $, or the operator's step; revert if the next 15 fills average < 0 or a
   UTC day's LONG fills lose > 10 % of the book). The blocker role is size-independent (LITE is refused on any held pair).
②b **👁 LITE / LITE_RETRY 4-h state split (DECISION_LOG 327; study reports/LITE_TIMECAP_2026-10-20.md: no cap 1–8 h beats 12 h)** —
   every real LITE + LITE_RETRY fill still open at 4 h, split ABOVE vs BELOW entry at 4 h (frozen T = 4 h, net-of-fee P&L at the 4-h
   mark): its actual outcome by 12 h vs a market close at 4 h (taker + 0.10 slip, ticks first). REVISIT the 720-min cap only when
   ≥ 15 such fills exist; a cap ships only if the closed-at-4-h counterfactual beats holding on real fills (day-bootstrap, haircut,
   revert gate). Backtest (frozen ref): below-entry hold −0.67 vs close −1.20; above-entry +0.011/trade on LITE_RETRY only (noise).
②c **👁 SPIKE_FADE live execution (DECISION_LOG 327; live 0/2: KMNO 10-17 −2.13 %, SOLV 10-20 ≈ −1.8 %)** — per live fade: entry drift
   ([ENTRY_EXEC] / decision vs fill), stop slippage ([EXIT_SLIPPAGE]), size vs target (CELL_MULT_CAPPED by balance?), live avg %/fill
   vs master +0.09 % (124 fills · 69 % WR). 🔒 REVIEW (fade sizing / entry timing) if the first 10 live fades average < −0.5 %/fill OR
   their median stop slippage exceeds the backtest's assumption. Observe-only; the $200M/$300M mcap line (41i) runs alongside.
②d **👁 WILLY global hold OFF (DECISION_LOG 340, 2026-10-21)** — every bot fill opened while a FRENZY_WILLY was open (the trades the
   hold used to block): per sleeve N · WR · avg % · Σ $ vs the same sleeve's fills with no WILLY open (same batch); worst UTC day's combined
   bot P&L % of the account on days with WILLY + other bot positions concurrent. Run scripts/scout_willy_hold_off.py (also embedded in the
   opportunity scout). 🔒 REVERT gates (alert-only): (a) a UTC day on which ≥ 1 non-WILLY bot fill was OPENED while a FRENZY_WILLY was
   open (≥ the DL 340 deploy; positions opened before the WILLY never count) and that day's bot P&L ≤ −10 % of the account (ASSUMED $1,225
   unless --account) → switch frenzy_willy_global_hold back on, then review · (b) the first 8 non-WILLY bot fills opened
   while a WILLY was open (≥ the DL 340 deploy, frozen once reached) average < 0 AND Σ ≤ −4 pts → ALERT: review turning the hold back ON.
   Reference (hold ON, reports/SCOUT_WILLY_HOLD.csv): 13 blocked 10-09 → 10-17 = 5 WILLY entries (still slot-blocked) + the 8 non-WILLY
   setups the switch frees: 8 · 50 % · −0.56 %/trade · Σ −4.5 pts (one window, inconclusive). Operator override below the evidence bar.
②e0 **💥 WILLY_HT · HT_BURST_REJECTION (DECISION_LOG 618 line · 🔒 ARMED DL 619, 2026-11-21, declared override — operator: "make sure the next batch analysis or WILLY_HT analysis we see this again")** — at EVERY batch review and every WILLY_HT read: ① the blocked-trade pricer gate — run scripts/scout_blocked_filters.py and show FRENZY_WILLY_HT · WILLY_HT_BURST_REJECTION (+ sole): priced refusals N · days · WR · avg % on HT's exit, and the TIGHT gate state (first 10 priced on ≥ 5 days, avg ≥ 0 → REVERT CANDIDATE, alert-only); ② the watch line — run scripts/scout_willy_ht_lines.py, BURST_REJECTION zone vs rest on HT fills (zone ≈ 0 now: refused at the decision); ③ the engine counters FRENZY_WILLY_HT_BLOCK_WILLY_HT_BURST_REJECTION and WILLY_HT_BURST_REJECTION_UNREAD (a high UNREAD share = the filter is not judging) and the HT fills' `entry_frenzy_burst_read_ms` (≈ 0 = the in-memory buffer; ~100–1,500 = a decision-time read). Evidence reports/WILLY_HT_THEORY_2D_2026-11-21.md.
②e **🎲¼ FRENZY_WILLY_HT (DECISION_LOG 341, 2026-10-21, alert-only)** — quarter-size WILLY fills on turnover-only refusals: run
   scripts/scout_willy_ht.py (also in the opportunity scout). Per fill: R (entry_vol_mcap_ratio), mcap, 24 h volume, size check (notional ≈ ¼ of
   the same-period WILLY tickets at the same leverage), exit reason vs WILLY's. Three blocks: ① batch HT vs WILLY · ② master per batch (HT is
   its own PROBE_EXEMPT line) · ③ backtest turnover-blocked cohort (reports/WILLY_TURNOVER_REPRICE_2026-10-19.md: blocked −0.24 vs kept +0.08).
   🔒 Gates: Σ ≤ −8 pts → review · first 10 avg < 0 → review · main read at the frozen first 30 on ≥ 10 days vs full-size WILLY: HT ≥ WILLY →
   recommend turnover ratio 0 + HT off · HT ≤ WILLY − 0.20 → filter confirmed, HT off · else re-read at 60.
   📈 + the HT RE-SIZE LADDER line (DL 365): 0.25 → 0.5 → 1.0 of WILLY's margin, judged under today's V2b exit on the current run at this size
   (entry_willy_ht_size_frac) vs same-period WILLY → STEP-UP (frozen 30 / 10 days: Pattern-W WR ≥ 70 % ∧ avg ≥ +0.10 ∧ Σ > 0, and HT ≥
   WILLY − 0.10) / STEP-DOWN (CONFIRMED / KILL / FIRST / avg < 0 / first-60 avg < 0) / full size by the DL 341 rule (HT ≥ WILLY + Pattern-W,
   advisory until the DL 341 gate agrees).
   ❓ OPERATOR QUESTIONS (2026-10-25) — answer each with a clear recommendation, three blocks (① batch · ② master per batch · ③ backtest):
     (1) should WILLY_HT exist at all? — answered by scout_willy_ht.py's FROZEN DL 341 gate (main read at the first 30 HT fills on ≥ 10 days
         vs same-period WILLY) + the DL 365 ladder; any answer before that is an operator-discretion read BELOW the gate, labelled so
         ✅ OPERATOR 2026-10-26 (point 5, DECISION_LOG 378): the DL 341 gate starves under V2b (V2 runner fills are excluded), so Q1 is
         DECIDED BY the today's-exit comparison — HT vs same-days WILLY, both under V2b, read with the DL 365 ladder EXACTLY as frozen in ②e
         above (STEP-UP / STEP-DOWN incl. KILL Σ ≤ −8 and FIRST first-10 < 0; a STEP-DOWN at the 0.25 stage = HT off) — presented as an
         OPERATOR CALL below the DL 341 gate, labelled so
     (2) or exist with its OWN exit / protection? (the DL 373 per-sleeve split: every V2b shadow — floor, ladders, NOLATE, TGT15 / TGT20,
         LATE45 / LATE60 — on HT fills vs WILLY fills; compare on the 'same days only' line)
     (3) or filter HT winners vs losers so the kept HT fills can share WILLY's exit? (W/L separator screen on HT fills FIRST — stamped
         entry columns, turnover R, mcap, 24 h volume, spike stats, BTC state: scripts/sweep_separators.py (cite its output) + exhaustive
         2D with a shuffled null + OOS confirmation + the screen's blind-spot list; a filter needs the expectancy bar (N ≥ 15, ≥ 8 windows,
         95 % window-bootstrap) else it ships OBSERVE-ONLY — HT N will be small, so expect a watchlist item, not a filter; then the exit read)
②f **🩳 FLATBASE_SHORT (DECISION_LOG 348, 2026-10-22, alert-only, discipline override)** — run scripts/scout_flatbase_short.py (also in the
   opportunity scout): real CLOSED fills from the deploy + 10 min (operator-closed out) → flatbase_gate verdict (3 stop-outs in a row / Σ ≤ −30 →
   review · first 10 avg < 0 → review · 30 fills on ≥ 10 days: ≥ +0.5 % step up, < 0 off, else re-read at 60). Per fill: flat14, turnover, mcap,
   VWAP distance, peak drop, funding, exit reason, MISSED / REFUSED / SHADOW tallies from the e=FLATBASE decision rows. After 30 real fills: the
   SHADOW (turnover ≤ 1) cohort priced from klines vs real, same period → shadow better = review adding them. Three blocks: ① batch · ② master per
   batch (FLATBASE_SLEEVE rows) · ③ the study's 2026 cell (+0.93 all / +1.65 turnover > 1, in-sample) as the backtest reference.
   + the three OBSERVE lines (DL 348 addendum, no gate — report them, never switch on them): 🩳① NON-FLAT pumps priced like the sleeve
   (turnover > 1 vs FLAT real, ≤ 1 vs FLAT shadows, same period; unscored turnover apart) · 🩳② MISSED / MAX_OPEN / UNREADABLE / refused
   setups per reason (N · avg · Σ) · 🩳③ FRENZY longs blocked PAIR_HELD by an open FLATBASE short per sleeve vs the short's own pnl + funding
   (LITE unpriced while LITE C is on; generic PAIR_HELD = unattributed). Read each section's coverage line first (waiting / unpriced / unscored ≠ rest).
   🎯 + the EXIT SHADOW lines (DL 367 / 370 / 390): TP5 · TP3 · TP5_SL10 · TP5_SL5 · TP8_SL10 · TP1 · TP1_SL10 · TP1_SL5 (Bonferroni ×8, frozen) + TP1_SL4 · TP1_SL3 · TP1_SL2 · TP2_SL5 (DL 390, ×12, levels picked after the 10-27 read) vs the live TP −8 / stop 15 on the same path — priced / hold / UNPRICEABLE_FINAL, parity n/n (+ live-stopped 100 %), per-fill list, split lines (stopped saved / deeper · TP give-back / cut winners), FB_TP_* verdicts (bootstrap LB, top day, haircut, backtest Δ).
   🩳📋 + OBS-FB1 (DL 389, frozen observe, no verdict): the scout's zone split (run ≤ 67.82 % ∧ off-peak > −27.21 %) under the live exit and TP1_SL5 — FRESH fills only as evidence (opened ≥ 2026-10-27 19:30 UTC), the 12 registration fills apart; judge with the expectancy bar at the deep review, never re-fit. W/L coverage: FLATBASE fills from the 10-27 deploy carry the shared pair + market stamps (DL 389 backfill; still NULL by design: the exit / hold rulers, macro_trend, rank) — earlier FLATBASE fills need the klines rebuild. ⏱ + HOURS SINCE THE PEAK (DL 401): the scout section "⏱ FLATBASE — hours since the episode peak" (stamp `entry_flatbase_peak_age_h` from 10-28, older fills rebuilt from klines) — read it in the W/L table with every other variable.
   📈 + the RE-SIZE LADDER line under the gate verdict (DL 363): stage (0.2 / 0.5 / 1.0), current run at this size · days · avg, the gate on that run → STEP-UP (also re-decide flatbase_max_open) / STEP-DOWN / next-step.
   ⭐ DEEP REVIEW (operator 2026-10-26 — little history, huge potential; run AT the batch review, not before): ① THEORY first — why a flat base
   then a short pays, who is on the other side, which states break it (BTC regime, squeezes, funding), predicted separators frozen BEFORE the
   W/L read · ② ALL EXIT alternatives — TP 1–10 × stop 2–20 / none (incl. stops 2 / 3 / 4 under TP 1–3 — operator 10-27, DL 390: the study grid never went below 5; rebuild it there) × time caps 12–96 h, break-even after +x, trailing from the trough, partial
   TP, ATR-scaled TP/SL; MAE/MFE (how many reach −1/−3/−5/−8 and when); two-sided CF read on the live-stopped cohort, day-block bootstrap,
   Bonferroni + shuffled null; ranked per trade AND per slot-day · ③ WINNERS vs LOSERS on EVERY variable — every dashboard W/L column (Conf, FanR, RSI,
   ADX, ADXDir, RSIDir, Gap, Gap5-8, Gap8-13, Stretch, EMA20Slp, BTCSlp, BTCRSI, BTCADX, BTCADXDir, BTCRSIDir, ADXΔ, RngPos, Breadth, ATR%,
   BTCTrend, PairTrend, GlobalVol, PairVol$, Ext%, BTCExt%, 1hSlope), every entry_* stamp + the FLATBASE stamps (flat14, turnover, mcap, VWAP
   distance, peak drop, funding), multi-TF ATR / slopes / RSI / ADX, BTC macro; coverage table + blind spots first · cohort = EVERY FLATBASE fill
   (master + B25 + motivating in-sample, COUNT THEM) + the 12-month signal rebuild ONLY after engine-bar parity on every live fill. Backtest
   reference already built: reports/PREP_B25_BACKTEST_BLOCKS.md §2 (live TP −8 / 15 / 72 h +1.42 %/fill; all 8 shadows worse).
②g **🧭 WILLY A R_NOMISS (DECISION_LOG 350, 2026-10-23, alert-only)** — run scripts/scout_willy_nomiss.py (also in the opportunity
   scout): CLOSED WILLY-class fills from the deploy + 10 min (operator-closed out) split by `entry_frenzy_willy_nomiss` — R_NOMISS vs normal
   WILLY (WILLY + HT) same period: N · days · WR · avg % · Σ pts · $. Journal tallies (e = WILLY): A_NOMISS (allowed) · _MISSED (a red bar
   already closed → refused as before) · _LATE (no red missed, red wait from the spike over) · _OFF (eligible while the switch was off) ·
   _VOL24_LOW (refused at the red bar by the $20M floor). Per fill: bars late at the read, wait bars from the spike, turnover route (HT share
   vs the study's 27 %). 🔒 Gate (frozen): at the first 15 R_NOMISS fills, avg < the same-period normal WILLY avg − 0.30 pts → review
   switching `frenzy_willy_a_nomiss` off; else keep (never re-fit). Expect ≈ 0.66 fills / week (study), so the gate is months away —
   report the tally anyway. Backtest reference: reports/WILLY_VOLUME_FLOOR_2026-10-23.md § R_NOMISS (62 · 69.4 % · −0.525 vs on-time
   −0.456, Δ −0.07, CI −0.81…+0.63).
②g′ **🕰 WILLY LATE-JOIN refusals (DECISION_LOG 366, 2026-10-24, observe-only)** — run scripts/scout_willy_latejoin.py (also in the
   opportunity scout; fetches public 5m klines within the budget, cached). Every refusal R_NOMISS still logs (_MISSED / _LATE / _OFF)
   priced as an armed-at-join WILLY on today's V2b exit: table L bucket (4–12 · 13–36 · 37+) × class (LOWVOL < $20M at the spike /
   LIQUID) — N · priced · WR · avg % · Σ pts · expired · held; per-refusal list (pair, spike, L, vol24, entry, target, exit, net %);
   the same-period on-time WILLY comparator; the timing line (TIMING? count, spike bar not green count, status counts). 🔒 Gate (frozen, the
   2026-10-22 study's): L 4–12, first 30 priced on ≥ 10 days → RE-OPEN CANDIDATE iff avg > 0 ∧ day-boot 95 % LB > 0, else KEEP; freezes only
   once the prefix's last spike ≤ the newest decisions export − 65 min; *_FINAL / TIMING? / OVERLAP rows are out (counted in the gate text).
   LOWVOL-only and L 13–36 (LIGHTUSDT 10-24 was L 28) / 37+ = observe-only. The study's −0.27 is a reference, not the same cohort (the gated
   rows here are _MISSED reads; R_NOMISS takes the rest). Expect ≈ 2 L 4–12 refusals / week (study) → months to the gate. Check the CSV
   reports/SCOUT_WILLY_LATEJOIN.csv, its `status` column (PENDING / NODATA / UNPRICED / UNRES = held; *_FINAL / TIMING? / OVERLAP = out).
   Not modelled: HT routing, slots / pair held / disloc, the 25-pair cap, reads with no journal row, VOL24_LOW kills at the red bar.
②h **📏 FRENZY_LONG RE-SIZE read (locked DECISION_LOG 317 · scout DECISION_LOG 351, observe-only)** — run scripts/scout_long_resize.py
   (also in the opportunity scout): CLOSED FRENZY_LONG fills on the live −4 stop (entry_frenzy_stop_pct ≥ 3.5) from EVERY export → the
   locked DL 317 verdict (REVERT to −3 · COLLECTING · HOLD · RESIZE = propose blocker → invest 1.0 at lev 0.05, operator decides) + the
   info-only confidence line (N ≥ 30 / 10 days · WR > breakeven ≈ 74 % · avg ≥ +0.10 at P ≥ 0.95 · Σ $ > 0 · haircut). Show it next to
   ② master (32 fills re-walked at +1.5 TP: −4 +0.22 %/fill · 78 % vs −3 −0.27 · 63 %) and ③ backtest (623 · 73 % · −0.04 at −4).
②i **🕰🧭 LITE_LATE_BTCFALL (DECISION_LOG 353, observe-only, frozen gate)** — run scripts/scout_lite_late_btcfall.py (also in the opportunity
   scout): LITE + LITE_RETRY fills ≥ 12 h after the spike with BTC's 1 h slope ≤ 0 vs the rest of LITE — per sleeve (DL 415): MASTER history · FORWARD · master + forward
   (N · days · WR · avg · Σ · $), the cell fill list, the gate verdict (read at 15 fills on 8 days), next to LITE_BTC1H_FALLING and the
   backtest ref (cell −0.57 vs rest +0.03; failed 2026 OOS). Save the batch export first — an unsaved reset loses the forward fills.
②s **🧭 POST-EXIT REGRET AT EVERY EXIT REVIEW (DECISION_LOG 421, operator 2026-10-30)** — whenever a sleeve's exits are reviewed, a deep read of its post-exit behaviour comes with it: run `scripts/post_exit_regret_by_sleeve.py --since "<batch start UTC>" <SLEEVE>` (per sleeve × exit name, current batch and master apart; the dashboard Post-Exit Regret Deep Dive table groups all sleeves together, so it is the overview, not this read). 🔴 Operator: go through EACH TRADE of the sleeve, not only the averages: the script lists every fill with its exit, peak in trade, P&L at +1 / +5 / +15 / +30 min, post peak and trough with their minutes, and final. Per exit and per trade: how far price ran after it, how soon, peak before or after the trough, where it ended, and which trades have no data. It describes what price did, it is not a counterfactual: any exit change it suggests still goes through the entry × exit joint check and the live-stopped, two-sided test. Fills before DL 419 can lack post-exit data, for example MAX_HOLD_TIME, manual, external and reconciled closes; the script's "No post-exit data" line is the full list, report it as gaps. Rows marked ⚠ past 45 min overran the tracker: check them first (AVA 10-24 at 316 min).
②x **✅🩳 FB_CONFIRM REVERT GATE → RE-SIZE (DECISION_LOG 428, operator 2026-11-02)** — run scripts/scout_flatbase_confirm_watch.py at the FLATBASE step, unprompted: first 8 confirmed fills, avg < 0 or ≥ 3 stops → REVERT (flatbase_confirm_hours 0). A KEEP opens the RE-SIZE step (operator: "if FB_CONFIRM performs well, the re-sizing is next"): DL 363 ladder 0.2 → 0.5 on the confirmed fills only, before → after with real-path DCR, flatbase_max_open re-decided. Also read the 🏦 BANK-TYPE tracker (DL 429: shallow confirms < 1 % below the S4 close; frozen at 10 shallow fills → 1 % margin candidate or keep), the SKIPPED side line (what the skips gave up) and split FBX / OBS-FB1 / exit shadows at the ship (S4-entered vs confirm-entered). 🎰 **SLOTS AT PROMOTION (DECISION_LOG 451, operator 2026-11-03: "once we promote Flatbase trades, we have to decide what to do with the Slots — if we keep them separate or not")** — decide BEFORE any size step: own lane (today: cap 10 by COUNT, outside the 4 bot slots) vs shared slots vs own lane capped by a MARGIN budget (% of account). Facts at 11-03: one fill ≈ $340–450 margin at 0.2 (≈ $1.7–2.2k notional) · 10 open ≈ $4k ≈ 40 % of the account · at 0.5 ≈ $1k each → 10 open ≈ the whole book · bot slots size equal_split on TOTAL equity (Flatbase margin not deducted) ≈ $1.7k median each, so Flatbase margin starves the last bot slot (count NO_BALANCE / capped refusals while a FLATBASE short is open) · B25 max concurrent Flatbase 3, study bursts 24. Read: concurrency per day (master + batch + backtest), bot refusals caused by Flatbase margin and what they gave up, PAIR_HELD blocks, daily compound before → after per option, worst day with all lanes full.
②y **📈 RE-SIZE IDEAS (DECISION_LOG 430, operator 2026-11-02)** — 🔎 **EVERY SLEEVE, no 10× ceiling (DECISION_LOG 450, operator 2026-11-03: "the re sizing should be checked in all sleeves, the ones with high confidence could go higher than 10x lev"):** one re-size row per sleeve (each apart), not only the three named below — size from its CLEAN per-fill mean / spread at today's exit and stack (a fractional-Kelly reading, ≤ ½ Kelly, shown with the concurrency of open sleeves), the size it allows ABOVE 10× where its call is ① / GO LIVE, capped by: one stop as % of the account (ruin limit, DL 435) · the worst real day at the new size · Binance leverage brackets / notional caps per pair (bracket_cap_scale) · liquidity at the fill (fade cap) — daily compound before → after (master per batch + current batch). A sleeve still pre-checkpoint or straddling 0 gets no step up, whatever its in-sample number. ⛔ (DL 503) the best-case re-size rows are now the 5 % cap (C1 RETRY ×1.70 · Flatbase ×2.05 · LITE ×0.86 · C2 step-ups only); the DL 430 / 452 rows (WILLY 8× / 10×, FRENZY_LONG ×5, Flatbase 0.5, Momentum Long ×5 / ×10, C3–C6) are RETIRED — the steps named below are history, ②y3 + reports/SIZING_5PCT_CAP_2026-11-08.md are the targets. 💧📏 **CAPACITY (DECISION_LOG 454):** read the scout section LIQUIDITY CAPS & CAPACITY per sleeve beside every re-size row — a step whose cap binds below its multiple (volume cap AND exchange brackets: e.g. WILLY 8–10× vs binds ×3.6 volume · ×2.0 any cap, LITE ×2.8 · ×1.1) gains less than the best case shows; 🔓 OPEN DECISION: the real cap PER SLEEVE (today 0.1 % all / 0.5 % spike trades, set by override, 'unverifiable until live') — decide from LIVE slippage vs order size at the go-live review. 🧹 Re-run `sweep_separators.py MOMENTUM:LONG` / `MOMENTUM:SHORT` (and the Scout sweep rows) on FULL-SIZE fills — every momentum sweep before DL 452 carried probes. at the WILLY, FRENZY_LONG and FLATBASE steps: WILLY 5× → 8× / 10× only after WILLY_GAP passes · FRENZY_LONG invest 0.2 → 1.0 at the DL 317 read · FLATBASE 0.2 → 0.5 at the FB_CONFIRM KEEP. 🧮 EVERY re-size check (these steps, the FLATBASE ladder, WILLY_5X, the HT ladder, the FRENZY_LONG DL 317 read, the fade size question) shows, beside its own gate: ① the sleeve's real-path daily compound return before → after the size change (master per batch + current batch) and ② one stop as % of the account at the new size — a step whose single stop exceeds the ruin limit does not ship (operator 2026-11-02). Re-run the best-case table (per sleeve + total, master + batch, before → lines → re-sized) with fresh fills and show it — method in DECISION_LOG 430 (the 11-02 script was scratch, not kept: rebuild it from that entry). 🎚 (DL 502) The sizes named here (FRENZY_LONG invest 0.2 → 1.0, Flatbase 0.2 → 0.5, WILLY 8× / 10×) are EXAMPLES — the targets come from the ②y3 joint grid; "ruin limit" (DL 435) = one trade ≤ 5 % of the account · peak-to-trough < 30 % (operator 11-08, DL 502); Flatbase 0.5 ≈ −6 % per stop breaks it.
②y2 **💧 FRENZY LIQUIDITY CAP 0.1 % → 0.5 %? (DECISION_LOG 470, operator 2026-11-05: "add in the review the cap of 0.1% review for frenzy trades, maybe we should raise it to 0.5% same we did with spike fades")** — at each FRENZY step (LITE · LITE_RETRY · LONG · WILLY · WILLY_HT, each its own row): ① run scripts/scout_liquidity_capacity.py — volume-capped vs bracket-capped N, median cut, $ left out, capped vs uncapped WR · avg, and the account multiple where the 0.1 % cap binds; ② re-price every capped fill at 0.2 / 0.3 / 0.5 % (master per batch + B25, as the DL 119 fade re-pricing did — losers scale too), daily compound before → after, one stop as % of the account at each level, LOO; ③ the exchange leverage bracket runs AFTER the volume cap — a higher volume cap only pays where the bracket does not bind first (show both); ④ LIVE entry / exit slippage vs order size (% of the coin's 24h volume) from the live FRENZY fills — the only evidence for market impact; paper fills simulate ≈ 0 slip. Note: the fade precedent (spike_lowvol_liq_cap_pct 0.5) applies only to coins under $10M volume — FRENZY coins need ≥ $20M, so this would be a NEW per-sleeve cap (a config field per D11), not the fade rule extended. Registration read (export 11-05 13:20, B25): the 0.1 % cap cut 1 WILLY fill (−$4) and no LITE / RETRY / LONG / HT fill; the exchange bracket cut 7 LITE + 8 WILLY. Binds at (median × today's account, volume · any cap): LITE ×3.0 · ×1.1 · WILLY ×3.6 · ×2.1 · RETRY ×7.9 · HT ×25 · LONG ×100+. → at today's size raising the cap changes almost nothing; it matters at the re-size steps (WILLY 8–10×, FRENZY_LONG invest 1.0) — decide it together with ②y, from live slippage, per sleeve (the DL 454 OPEN DECISION).
②y3 **🎚 FRENZY SIZES RE-THOUGHT TOGETHER (operator 2026-11-08: "why Flatbase at 0.5 and not 1? why FRENZY_LONG ×5 and not ×8? we should re think all frenzy leverage levels" · "checked in the B25 review after filters applied and with the best information of WR per sleeve")** — at §7 (sizing LAST): ONE joint grid over LITE · RETRY · LONG · WILLY · WILLY_HT · Flatbase (stake × leverage ≈ 0.25× … 2× of today each), every FRENZY fill (master + current batch) on today's exits AND each sleeve's best line from the best case (KEPT fills only), replayed in time order on the real account path (shared equity, overlapping trades, shared slots). Per sleeve from the kept fills: WR, avg win / avg loss, breakeven WR, ≤ ½ Kelly. Per combination: daily compound, worst day, deepest peak-to-trough, largest single-trade loss % of account, streaks below a floor. Pick = best daily compound inside the operator's risk limits (🔒 CONFIRMED 2026-11-08, DECISION_LOG 502: one trade ≤ 5 % of the account · deepest peak-to-trough < 30 %), luck test + 30–50 % in-sample cut, staged steps, a step only for a sleeve whose line passed its gate. Run it at the B25 review as PROVISIONAL target sizes — every step still waits for its sleeve's own line checkpoint (RETRY_BTC1H ≈ Nov 13, WILLY_GAP ≈ Nov 14, FB_CONFIRM ≈ Nov 17–19, ML / HT Market-hot ≈ Nov 20, LONG_ADX35 ≈ Nov 22, LITE_BTC1H_RISING ≈ Nov 27) and for §7's bars (Pattern W, the −stop × full leverage × max concurrent slots line, staging). Replaces the round DL 430 examples (FRENZY_LONG ×5 = invest 0.2 → 1.0 · Flatbase 0.2 → 0.5, never optimized). Reference 11-08, one stop as % of the account at today's size (median notional ÷ account-path equity × stop, B25): LITE −5.8 (ALREADY over 5 %) · RETRY −2.9 · WILLY −2.4 · Flatbase −2.4 · HT −1.2 · FRENZY_LONG −0.20; the baseline row breaches both limits (B25 drawdown ≈ −45 %). Flatbase 0.5 ≈ −6 % (over 5 %; ≤ ≈ 0.4 fits). ❓ OPEN for the operator at this step: do the 5 % / 30 % limits also bind TODAY's sizes (LITE −5.8 % per stop, an uncapped Spike Fade stop ≈ 14.6 % of the account, DL 435; B25 drawdown ≈ −45 %) → a size-down item, or only step-ups? judged PER SLEEVE on its WHOLE history (master + B25 on today's stack), never on one stop (operator 11-08: "this cannot be isolated of the WR … we should see all sleeve history"): WR vs breakeven WR, avg win / avg loss, ½ Kelly vs today's size, longest losing streak and its account cost at today's size, worst day, the sleeve's share of the B25 drawdown — the 5 % / 30 % limits are read through that (a high-WR sleeve's rare large stop ≠ a low-WR sleeve's frequent ones). Every sleeve or FRENZY + Flatbase only?
②y4 **💧 CAPACITY × LIQUIDITY CAP PER SLEEVE (operator 2026-11-09: "for how many days could the 10 % be valid considering the max cap per trade of 0.1 % or 0.5 % volume … per sleeve" → "LITE and RETRY … 0.5 % like spike fade?" → "calibrate it and add it to the B25 review" → "+ Flatbase"; DECISION_LOG 505, research only)** — at §7 with ②y3 (sizes and caps interact) and ②y2 (DL 470): run `scripts/best_case/run_best_case.py <export>` then `scripts/study_capacity_caps.py <export>` → reports/CAPACITY_CAPS_<export>.md (① path from $10k per cap choice · ② per sleeve × cap × account size · ③ best cap per sleeve · ④ ⚠ sensitivity to the big-order impact level). First sketch: reports/CAPACITY_FIRST_SKETCH_2026-11-09.md (account size where the 0.1 % / 0.5 % cap starts cutting each sleeve's median trade: LITE ≈ $27k / $135k, RETRY ≈ $56k / $282k, Flatbase ≈ $364k / $1.8M). **11-09 read: UNRESOLVED.** Live impact is measured only for tiny orders (≈ 0.004 % of volume); like-for-like calibration (× 0.69 of the book walk) → LITE + RETRY + Flatbase at 0.5 % LOSES (day 90 ≈ $186k vs $212k today); at × ≤ 0.35 it WINS ($568k vs $360k); break-even ≈ × 0.6. Decide at the review: keep 0.1 % until measured; option = a live TEST of a higher cap on ONE sleeve (LITE first — the earliest capped), a new per-sleeve cap field (D11: the engine has one global cap + the spike rule), 🔒 revert on its first 15 live fills' slippage vs the book. Caveats: the path assumes the ② C3 re-sizes; Momentum / FAN / Spike Fade have no live calibration fills; Binance brackets, the $500k notional ceiling and max gross leverage 25 not modelled; Spike Fade's 0.5 % reads worse than 0.1 % here — check against its live fills.
②y5 **🌐 CAPACITY SLEEVES — what keeps the curve rising past ≈ $250k (operator 2026-11-09: "trading on top 10 or 20 coins … like BULLRUN sleeve (not tested btw, will need to demux)" → "add it to the B25 review after the commit" → "1× is too low")** — at §7 with ②y3 / ②y4. The small-coin sleeves cap early at 0.1 % (LITE ≈ $27k, RETRY ≈ $56k, WILLY ≈ $51k — reports/CAPACITY_FIRST_SKETCH_2026-11-09.md); the tradable top-10 (BTC / ETH excluded by no_trade_pairs + the bull-run blacklist) trade ≈ $0.2–5B a day (kept bull-run fills: median ≈ $0.97B; rank ≤ 10 momentum longs median ≈ $0.73B) — they cap only at multi-$M accounts, and the engine's $500k `max_notional_hard_ceiling` binds first; ranks 11–20 (median ≈ $0.16B) are close to ranks 11–50 (median $81M) — NOT cap-free. Read: ① **BULLRUN_LONG** (top-10 universe, `bullrun_universe_size` 10) — ⚠ the master as built (102 kept fills, 5 eras but only 8 days, 08-21 → 09-21) applies only the bull-run pair blacklist, not the sleeve's own gates (GREEN r72 10 / 8, dislocation, breadth 40, BTC EMA13 / 1 h slope, REARM, pvr 1.2) nor the REARM 1.0 trail → 48 % vs ≈ 50 % breakeven as built; FIRST re-screen those fills under today's bull-run gates + exits (the Sep-19 ledger method / scripts/bullrun_replay.py; the Sep-21 "24 · 92 % · 2 eras" is that re-screen, gates + exit fitted to it → in-sample), THEN read N · WR vs breakeven on stack_pct. No multiplier to strip (every kept fill cell 1.0 at 20×; "1×" = the cell multiplier, not 1× leverage) — size it via one size X (DL 503) and the DL 502 premise (½ Kelly at the cautious WR, one stop ≤ 5 % of the account, peak-to-trough < 30 %): a PROVISIONAL read only, no step before N ≥ 30 re-screened fills and its own line; any step = a sleeve re-size (not a Pattern W cell; 48 % fails Pattern W anyway) with a registered line + 🔒 revert (first 15 fills / ≥ N GREEN windows at the new size WR < breakeven or avg < 0 → bullrun_invest_mult 1.0). Current batch B25: 0 bull-run fills (last 09-21; GREEN-gated) → frequency = GREEN-window days per month over the replay year, evidence in WINDOW units (market-wide on / off sleeve). ② **Momentum Long on the top 10** — mega-cap block OFF since DL 506: MEGACAP_READMIT decides at 15 top-10 fills on ≥ 8 days; if not decided by B25 → report its running tally only, top-10 rows stay out of the path. ③ any other sleeve that could run on the top 20 · ④ the platform path with what passes (scripts/study_capacity_caps.py picks up every sleeve in the export; a BULLRUN row is to be produced). Decide nothing below the sleeves' own gates; report capacity next to edge.
②z3 **⏱ DURATION vs WIN / LOSS, every FRENZY sleeve (DECISION_LOG 438, operator 2026-11-02)** — at each FRENZY step (LITE · LITE_RETRY · LONG · WILLY · WILLY_HT, each its own row; then the other sleeves if it shows anything): GOAL (operator): define the MAX DURATION (time cap) per FRENZY sleeve — do winners and losers separate by time in trade, and where does holding stop paying? Today's caps: LITE / RETRY / LONG 12 h, WILLY / HT 90 min. Duration is POST-ENTRY → never an entry filter; the only use is an EXIT rule (e.g. 'not at TP by X min → close', or a tighter stop / lower TP after X min). Method: ① from each fill's own 1m path (scripts/path_labels.py) the time to TP vs time to stop, and where a still-open trade sits at X = 15 / 30 / 60 / 120 / 240 min — what holding vs closing at market (taker + slip) books from there · ② master per batch + B25, WR · avg % · daily compound before → after, LOO · ③ live-stopped rule and two-sided CF for any stop / time change · ④ joint check with the pending entry lines · ⑤ start from the earlier refutations — LITE / RETRY hard caps 1–8 h all ≤ 12 h (reports/LITE_TIMECAP_2026-10-20.md) and the WILLY time-cap lines (scout_willy_timecap, V2b 90-min cap + late TP) — and say what is NEW vs those. Registration glance (B25, not analysed): median minutes winners vs losers — LITE 27 / 20 · RETRY 19 / 20 · LONG 17 / 27 · WILLY 3 / 17 · WILLY_HT 22 / 46. 🔴 **Operator re-ask 2026-11-07** (TAUSDT FRENZY_LITE #240 opened 08:20 UTC, still open > 5 h — inside the 12 h cap, by design): re-check the max duration PER FRENZY SLEEVE at the B25 review and END each sleeve's row with a RECOMMENDATION — keep the cap / a shorter cap (which X) / a time-based exit (not at TP by X → close or tighten) — with its evidence and a pre-committed revert gate; include every B25 fill held ≥ 4 h (TAUSDT #240 first) with how it ended vs a market close at 4 h. **Tool (DECISION_LOG 496): `venv/bin/python -I scripts/scout_frenzy_duration.py <B25 export> --fetch`** — hold profile, shorter caps at 15 min … 8 h with Δ / bootstrap / LOO / daily compound, every fill ≥ 4 h, fee-ruler parity; run it first, then the path-label / joint-check steps above. **Joint check with the filters (DECISION_LOG 497, operator 11-07: "if it helps to winners on the filters"): best-case ①c** (`scripts/best_case/run_best_case.py <export>`) — each cap on ALL trades vs on the trades the sleeve's best line KEEPS, current batch + master, winners vs losers cut, luck test; first read: no cap passes on the kept trades (WILLY 15 min's gain was WILLY_GAP's). **Lower TP after X (DECISION_LOG 498, operator 11-07: "after X time we lower the TP? … LITE 2% instead of 3%"): best-case ①d** — LITE / RETRY / LONG, X 1–6 h × TP 0.25–2 on the kept trades; first read: none passes (LITE 1 h → +2 cuts 8 winners, saves 0 losers; RETRY 4 h noise, NOT ABOVE LUCK) — re-read with the B25 fills.
②z4 **🎯 CONFIDENCE → SIZE / GO-LIVE / DISABLE / COLLECT AT LOW SIZE (DECISION_LOG 447, operator 2026-11-03: "lets consider this for the review, and sizing! confidence whether to go live or not, to disable a sleeve or not, or to continue collecting data with low size investment")** — run `scripts/best_case/run_best_case.py <export>` first; its table ③ (DL 441 / 444) is the input. Every LINE and every SLEEVE gets one of four calls, from CLEAN fills only (master history = context, never the clean count) and with its 95 % day-clustered range:
   · LINE — ① past its checkpoint (15 new zone fills on ≥ 8 days; FAN TP +2: 20) AND the clean 95 % range wholly on its side → SHIP candidate under its own frozen bar (no 30–50 % cut on the clean result) · ② past the checkpoint, range straddles 0 → KEEP OBSERVING, no ship · ③ past the checkpoint, clean result against it → RETIRE (frozen bar) · ④ before the checkpoint → in-sample, the 30–50 % cut stays, no ship (a DECLARED live-bleed override only, DL 428 style, with a tighter revert gate). Show the "N to prove it adds money" and "N to prove blocked < kept" counts beside it.
   · ④+ IN-SAMPLE-ONLY lines (before the checkpoint, e.g. WILLY_HT market-hot 8 · 100 % · +1.64 vs 6 · 50 % · −0.49 with 0 clean; DECISION_LOG 449, operator 2026-11-03: "we should check THEORY and backtest, to see if it supports the filter, also keep gathering trades"): give each one a SUPPORT read beside its call — ⓐ THEORY: a first-principles reason the zone should lose (memory: theory first), stated before the numbers · ⓑ BACKTEST: the zone vs the rest on today's stack, per seed and per half-year (memory: backtest refs on today's stack), shown as agrees / mixed / disagrees — a cross-check, never a veto (MASTER OVER BACKTEST) and never a substitute for clean fills · ⓒ keep gathering: the line stays observe and its clean count + next-read date are shown. Support decides how much weight the line gets in the review (ship priority, a declared override only with theory AND backtest agreeing), never a ship on its own.
   · SLEEVE — its clean daily compound + per-fill 95 % range on today's stack: lower bound > 0 → GO LIVE at its planned size · range straddles 0 → GO LIVE / STAY at a LOW "collect" size (state the size, the fills / days it needs, and the date of the next read) · upper bound < 0 → filters first (memory: filters, not sizing), and a sleeve switch-off ONLY after the full sleeve-kill checklist (CLAUDE.md, items ①–④ with the sweep output). Low size here is a DATA-COLLECTION mode with its own exit date, never the loss fix itself.
   · Re-size ideas (②y, DL 430) only for lines / sleeves at call ① or GO LIVE; every re-size shows the daily compound before → after and one stop as % of the account (DL 435).
   · Output: one table — sleeve · line · clean N / days · 95 % range · call · size · next read date — feeding ②z2 (go-live per sleeve).
②z2 **🟢 GO-LIVE ≈ MID-NOVEMBER (DECISION_LOG 432, operator 2026-11-02)** — after this review's adjustments: run the go-live checklist in CURRENT_STATE (paper = live stops / exits · changes since B24 with no live fill: FB_CONFIRM confirm entry, WILLY 5×, LITE C off · CloudWatch flat-book check · the operator's app positions · live balance vs reserve / min sizes · fade live-execution watch · a pre-committed live step-back rule) and give a go / no-go per sleeve.
②z **🚀 SCALING ROADMAP → $1M (DECISION_LOG 432, operator 2026-11-02)** — at the PORTFOLIO step: where the account stands vs the milestones ($25k / $100k / $150k / $200k / $500k / $1M banked), the best-case daily compound with each re-size, the ruin rule (max single-day loss, −30 % peak step-back — owed), the capacity study status (owed before $50k: liquidity-capped share + slippage vs size per sleeve), the $25k leverage step (not smoothed), concurrency, withdrawals.
②w **👁 SURGE_WL (DECISION_LOG 427)** — run scripts/scout_surge_wl_watch.py at the SURGE step, unprompted: BTC RSI ≥ 78 and pair volume < $150M, each line frozen at zone N ≥ 15 on ≥ 8 windows. Also re-run scripts/study_surge_exit_grid.py --reuse: its real-fill table now carries B25's 3 stopped fills on 1m bars and lists any fill it could not price.
②t **🩳⏱ FLATBASE MAX DURATION (operator 2026-11-01: "96 hs is crazy")** — too long a hold for this sleeve? Setting at registration: `flatbase_max_hold_hours` 72 h (the 96 is `flatbase_max_hours_after_spike` — the ENTRY window after the spike, not a hold; found 11-02). Longest B25 fill through the 10-31 22:16 export: 18.3 h, none reached the cap (17 closed · 47 % · −3.73 %). Price shorter caps per fill on the 1m path, entry × exit joint, live-stopped rule, funding incl., master + batch, daily compound before → after.
②u **⏱ MAX DURATION, EVERY SLEEVE (operator 2026-11-01)** — ✅ answered 2026-11-21 with funding charged (DECISION_LOG 622, reports/MAX_HOLD_STUDY_2026-11-21.md): keep every cap; re-run only on its re-open triggers. — one row per sleeve, each apart: its cap (at registration: WILLY and WILLY_HT 90 min · other FRENZY 12 h · SURGE 4 h · FLATBASE 72 h · global 1200 min; re-read the live config), median and longest hold, fills reaching the cap, their WR and avg, winners' vs losers' hold, what each shorter or longer cap would have done (post-exit paths), master + batch, daily compound before → after.
②u2 **🌊 ROUTE B PEAK / ORDER-FLOW EXIT (DECISION_LOG 626)** — at the end of the freeze, REAL fills only, frozen definitions: run scripts/route_b_peak_1121_{data,eval,lagcheck,posthoc,tables_md}.py then scripts/route_b_peak_1122_vs_real_exit.py + route_b_peak_1122_wr_table.py + route_b_peak_1122_reprice_today.py (REAL fills under today's TP). Read ① EXH + CAPITULATION_LIQ add-on exit vs today (TP 7, re-priced) AND vs plain ½-TP (WR · avg % · $ · hold), ② the WILLY_HT first real peak read (~28 fills) incl. CAPITULATION_LIQ as an add-on exit on REAL HT fills — does it let the fills that went on to TP +6 run, or cut them like the plain TP +3 (master 49: −0.73 %/fill; no liquidation data before 11-19, so the master can only test the +3 % exit), ③ pre-register the full-book variables (recorded from 11-21 22:00). HT ½-TP gains = a TP-level question (DL 608), not this line.
②v **🧹 DEMUX / DISABLE / UNPROVEN SLEEVES (operator 2026-11-01)** — a table of every sleeve: proven or unproven at its N, today's leverage, candidate action (lower leverage · demux · disable), master + batch, daily compound before → after. Named by the operator: SURGE_LONG = candidate to disable (at registration 8×; B25 3 · 0 % · −1.20 %, thin) · BULL-RUN = candidate to lower leverage (`bullrun_lev_mult` 1.0; no B25 fill through the 10-31 export, read master). Before any proposal: the entry and exit filter hunt first, and a disable needs the full sleeve-kill checklist.
②r2 **⚖️ WILLY_5X (DECISION_LOG 425)** — run scripts/scout_willy_5x_watch.py at the WILLY step, unprompted: first 15 fills at 5× decide back to 10× / stay / sleeve review. WILLY $ reads split at the change; compare in %, never raw $.
②r **👁 LITE_C_REVERT (DECISION_LOG 420)** — run scripts/scout_lite_c_revert_watch.py at the LITE and RETRY steps, unprompted (full item under "LITE C REVERTED").
②q **👁 LONG_ADX35 (DECISION_LOG 418)** — run scripts/scout_long_adx35_watch.py at the FRENZY_LONG step (frozen read at 15 zone fills on 8 days → OPERATOR CALL; the cut was post-hoc and the backtest reversed at registration; read beside the DL 317 re-size tally).
②p **👁 FB_CONFIRM (DECISION_LOG 417)** — run scripts/scout_flatbase_confirm_watch.py at the FLATBASE step (frozen read at 15 priced signals on 8 days → OPERATOR CALL; a candidate redoes real-sizing daily compound + leave-one-out).
②n **👁 ML_MKT_HOT (DECISION_LOG 416)** — run scripts/scout_ml_mkt_hot_watch.py at the momentum-long step (frozen read at 15 zone fills on 8 days → OPERATOR CALL on the operator's own bar; before → after with the daily compound in the line); also WILLY and WILLY_HT, decided apart, and LITE display only. A FILTER CANDIDATE redoes the daily compound on real sizing (review_math.dcr_account) + leave-one-out before the operator call.
②n2 **👁 ML_BULL90 (DECISION_LOG 523)** — run scripts/scout_ml_bull90_watch.py at the momentum-long step (MOMENTUM LONG with ≥ 90 % of coins bullish at entry, entry_bull_pct; counts from DL 523, breakeven 61.1 %; frozen read at 15 zone fills on 8 days → OPERATOR CALL; > 3 months at ≈ 0.16 zone fills / day); Momentum Long's best-case line WITH ML_MKT_HOT (complementary: different breadth read) — found on the 11-09 worst day it fixes (BCH / TAO / LTC 01:08, bull 93.5 %), NOT ABOVE LUCK.
②n3 **⛔ FRENZY_LONG −3 (DECISION_LOG 524) + 👁 LONG_WEAK_FRENZY (DECISION_LOG 525)** — at the FRENZY_LONG step: confirm the −3 stop runs (entry_frenzy_stop_pct 3 on new fills); run scripts/scout_long_weak_frenzy_watch.py (zone entry_frenzy_vol_mult ≤ 119, breakeven 66.7 %, frozen read at 15 zone fills on 8 days); operator: arm LONG_WEAK_FRENZY now (passes the expectancy bar in-sample, family shuffle P 0.33) or wait; the 4 −4 lines were resolved (DL 526: LONG_ADX35 + long_stop4 retired · v2b shadow LONG + frenzy duration re-based on −3).
②n4 **🧱 ARMED FILTERS (DECISION_LOG 527) — B26 first 48 h + every review:** each filter fires about as often as in B25 (WILLY 35/41 blocked, HT 34/42, RETRY 24/43, LITE 11/38, LONG 12/19, fade 13/30, ML 24/53 in the B25 best case) — far more / fewer = a wiring bug · every refusal has a BLOCKED row · no slot / pair side effects beyond the expected (a blocked FRENZY_LONG frees the pair for LITE) · per line: blocked N / days vs the 15 / 8 revert gate (scout_blocked_filters.py once built) · B26 reads split by line, sole-blocker first.
②n5 **B26 REVIEW — operator 11-11: deep dives + ON / OFF verdicts** — ① **FAN flips deep dive** (theory first; W/L every variable master + B26; TP +2 observe line read; the breadth-extremes idea re-read on new days; sleeve-kill checklist before any OFF) · ② **SURGE Long ON / OFF** (B25 5 · 0 % · −1.01; BTC RSI ≥ 78 line; kill checklist ①–④ before OFF) · ③ **Bear-Run Short ON / OFF** (B25 2 trades; regime dependence; kill checklist) · ④ **FRENZY_LONG deep dive + ON / OFF** (on −3 since DL 524; LONG_WEAK_FRENZY armed — its blocked trades vs the kept; theory H1–H7 re-read; DL 503 size rule; kill checklist). Each verdict: master per batch + B26, daily compound before → after, the blocked-trade shadows, then the operator decides.
②o **📏 MOMENTUM LONG RE-SIZE ON ML_MKT_HOT (operator 10-30, DECISION_LOG 416)** — when ML_MKT_HOT freezes, price full-size momentum longs sized up in the rest side (market not hot) against the Pattern W multiplier bar (N ≥ 30, WR ≥ 70 %, avg ≥ +0.10 %, Total $ > 0; first step 1.5×), before → after with the daily compound on real account sizes, worst-loss check, exchange / liquidity caps that may already bind.
②o2 **🎯 MOMENTUM LONG FIXED TAKE-PROFITS × ML_MKT_HOT (DECISION_LOG 479, operator 2026-11-05: "i find it very important")** — at the momentum-long step read `scripts/scout_ml_fixed_tp_watch.py` (HISTORY + FORWARD, operator: "the decision will be based on forward + history") and re-run `scripts/study_ml_fixed_tp_recorded.py <export>` → reports/ML_FIXED_TP_RECORDED.md. Show BEFORE → AFTER for fixed TP +0.5 / +1 / +2 / +3 % vs today's exit, ① master per batch · ② current batch · ③ all — each for ALL fills and for the fills ML_MKT_HOT KEEPS (and the blocked side), with WR, avg %, Σ %, the B25 daily compound on the real account path, new stops, fills still open at 45 min (holding longer ≠ a TP), luck p after the 4-level search, leave-one-out by fill AND by day. Registration read (11-05, after the deep-review fixes; in-sample): all fills avg +0.12 → +0.02 / +0.13 / +0.14 / +0.15 (master) · +0.17 → +0.02 / +0.21 / +0.32 / +0.42 (B25), B25 DCR +0.159 %/day → +0.340 at +3 (kept by MKT_HOT +0.207 → +0.375); kept by MKT_HOT today +0.23 (master) / +0.43 (B25) → TP +3 +0.18 / +0.81; master never beats today's exit on kept fills, B25's gain is mostly fills still open at 45 min (10-26, 11-04). Also re-read the replica joint table (reports/ML_ENTRY_EXIT_JOINT.md, DL 477: ≤ 180-min paths, tick split) — the two reads disagree on +1 %; a ship needs both + the joint entry × exit check + the 30–50 % haircut + a pre-committed revert.
②o3 **👁 ML_LEAD_A — not-hot winner cell, MULTIPLIER (DECISION_LOG 481, operator 2026-11-06: "here there is a massive multiplier opportunity … not correct … to do it forward looking")** — read `scripts/scout_ml_lead_a_watch.py` at the momentum-long step: cell = `entry_ema20_slope` > 0.1481 ∧ `entry_rsi_prev` ≤ 60.9 inside the fills ML_MKT_HOT keeps (frozen at the 11-04 read). Verdict on HISTORY + B25 + FORWARD pooled, every run (Pattern W + day-bootstrap P ≥ 0.95 + no day / pair ≥ 50 % + newest not contradicting). At registration: **MULTIPLIER CANDIDATE** — 30 · 90 % · +0.81 on 22 d vs rest 76 · 71 % · +0.06, P 1.000, biggest day / pair 19–21 %; 22 of its 30 fills already ride today's 1.5× UNMATCHED cell — read REPLACE vs COMPLEMENT on a 1× base (DL 481 correction: REPLACE ×1.5 master +0.022 / B25 +0.193 vs cell kept +0.015 / +0.194; REPLACE ×2 +0.032 / +0.238; stacked 2.25× +0.027 / +0.262). Caveats: best cell of a 2D search not above luck (p 0.57), 7 of 11 batches positive, the same cell on the hot side loses (30 · −0.13) → a live multiplier needs the engine to score market breadth first (a build: operator call), first step 1.5×, haircut, tight revert. Never a block on the rest.
②o4 **⚖️ MOMENTUM LONG — REPLACE today's 1.5× UNMATCHED cell with Lead A? (DECISION_LOG 481, operator 2026-11-06: "save this to the B25 review plan")** — full read with both blocks (B25 + master), per-fill and per-batch: reports/ML_CELL_REPLACE_LEADA_2026-11-06.md. Daily compound before → Market-hot only → Market-hot + replace Lead A ×1.5 → ×2: **B25** +0.183 → +0.194 → +0.193 → +0.238 · **master** −0.016 → +0.015 → +0.022 → +0.032 %/day. The cell's edge is almost all Lead A (22 of 30 Lead A fills already 1.5×; the cell's other not-hot fills ≈ +0.02). Replace ×1.5 ≈ complement in money, 7 better / 7 worse batches — not batch-consistent; Lead A at 1.5× overrides the pair-vol / sprint de-mux in the read (the build must match). With Momentum Long ×10: total B25 +6.55 → +6.54 (1.5×) / +6.75 (2×), master +2.55 → +2.61 / +2.69. **Order:** ① decide Market-hot on its clean fills (blocked money nets ≈ 0 in master; blocking winners since its freeze; not above luck) · ② if it holds, REPLACE the cell with Lead A 1.5× after reading the cell's DL 206 / 227 / 233 gate · ③ ×2 only after Lead A's new fills confirm · ④ engine build first (live breadth + size rule, D11, 1.5× first, haircut, tight revert). · ⑤ **if replaced — the Open Orders + Closed Orders STRATEGY badge (operator 11-06: "consider the batch that appears in open trades and closed trades … the new 1.5x should be in the lead A ones")**: today `doorBadges()` (templates/index.html ~L9269) tags UNMATCHED longs QUIET / DE-MUX / UNM by pair-vol ratio + the row's `cell_multiplier`. After the replace a Lead A fill must read **LEAD A 1.5×** (then ×2 if stepped) and every other UNMATCHED long its real size (UNM 1×), on BOTH tables, from the row's RECORDED size source (a new `cell_multiplier_source` value such as `LEAD_A` and/or new stamps `entry_mkt_breadth` / `entry_ml_lead_a` with their STAMP_* class, D13), never recomputed in the browser; the dashboard Multiplier-Cell table and both text exports carry the new cell (D12); grep-verify the badge on an open and a closed Lead A row before push. Re-run the read on the review export.
②m **👁 RETRY_BTC1H (DECISION_LOG 415, re-based DL 420)** — run scripts/scout_retry_btc1h_watch.py at the LITE_RETRY step (counts from DL 420, breakeven 50 %; frozen read at 15 zone fills on 8 days → OPERATOR CALL); LITE_LATE_BTCFALL is read per sleeve since DL 415.
②m2 **👁 LITE_BTC1H_RISING (DECISION_LOG 437)** — run scripts/scout_lite_btc1h_rising_watch.py at the LITE step (counts from DL 437, breakeven 50 %; frozen read at 20 zone fills on 8 days → OPERATOR CALL); read beside LITE_BTC1H_FALLING (same split, each decides its own side).
②m3 **👁 LITE_BTC_EMA20_DOWN (DECISION_LOG 522)** — run scripts/scout_lite_btc_ema20_down_watch.py at the LITE step (FRENZY_LITE with BTC 5 m EMA20 slope ≤ 0; counts from DL 522, breakeven 50 %; frozen read at 15 zone fills on 8 days → OPERATOR CALL; ≈ Dec 5); LITE's best-case line — read with LITE_LATE_BTCFALL and LITE_BTC1H_RISING / FALLING (different BTC measure: 5 m EMA20, not 1 h).
②j **🎲²ᵇ WILLY EXIT V2b (DECISION_LOG 358 — the DL 356 floor REMOVED; target at the spike high kept; frozen revert gates)** — run
   scripts/scout_willy_exit_v2.py (also in the opportunity scout). Live exit: stored target TP (resting maker) · stop −4 throughout · late TP
   +0.25 @30 for every trade · cap 90 · no floor. Read, in this order: ⓐ the era line ("exit era: pre-V2 N · V2 N (runner target / floor N)") —
   every WILLY scout prints one; old-exit gates (TIMECAP / S4 / OLD_EXIT, TP125, STOP, BTC1H, HT, R_NOMISS, TURNOVER) keep runner / floor fills
   OUT (listed apart) or re-walk them under the pinned old exit, so never mix eras by hand · ⓑ the V2 (floor) era block — fills closed before
   the DL 358 deploy (INIT 10-23) shown APART: booked vs "what V2b would have booked" vs the +1.25 exit; transition fills counted by line only ·
   ⓒ the PARITY line (V2b re-walk with the fill's stamped target vs booked, ±0.15; < 90 % → "no verdict (parity)": find why before reading
   anything else — stop gaps, maker TP fills, late re-price) · ⓓ the SHADOW LINES on the RUNNER fills (target > +1.25; Δ = shadow − the live
   V2b re-walk, same path): (a) today's +1.25 exit (the gate shadow) · (b) FLOOR10 = the removed DL 356 floor · (c) the DL 357 ladders STEPS /
   TRAIL10 / TRAIL15 / HALF (floor exits pay 0.05) · (d) NOLATE (target until the cap, stop −4) · (e) TGT15 / TGT20 (scout label (e)) = the target 1.5 / 2 %
   below the spike high instead of 1 % (DL 364; check the 'target recompute' line reads n/n) · (f) LATE45 / LATE60 = the
   +0.25 late TP from minute 45 / 60 instead of 30 + the per-fill list (last 20) + the PER-SLEEVE split (DL 373: every
   shadow line and read for FRENZY_WILLY vs FRENZY_WILLY_HT, observe-only hints) · ⓔ the
   per-batch BEFORE (shadow a) → AFTER (live V2b) table split by BTC side at entry (analytics only; the falling side is governed by the
   WILLY_BTC1H gate) · ⓕ gate status (counted from the DL 358 deploy + 10 min, runner fills): V2B_EARLY (first 10 avg < shadow − 0.15 →
   alert) · V2B_MAIN (15 on ≥ 6 UTC days, Σ(live − shadow) < 0 → REVERT to +1.25 = frenzy_willy_high_target_enabled false) · V2B_FINAL (25,
   Σ < 0 → REVERT) · V2B_SH_<shadow> (15 on 6 days: CANDIDATE iff avg Δ ≥ +0.10 ∧ no fill ≥ 50 % of the gain, else KEEP); verdicts persist in
   reports/.willy_exit_v2b_gate.json (fresh file — the DL 356 file is never read). Three blocks: ① batch (live V2b vs shadow) · ② master per
   batch (36 fills: today +0.263, target-no-floor H1_k1 +0.24 Δ) · ③ backtest ref (reports/WILLY_HIGHTARGET_2026-10-23.md H1_k1: 2026 +0.10
   [−0.03, +0.24], 2025 −0.04). Also check: the [WILLY_V2] entry log (H, T_used, "(runner)" / "(base TP)") on every live fill · any post-only
   (GTX) reject of the resting limit when the price already sat above P_H at placement (RESTING_TP heal / safety-net lines) · the late re-price
   of runner limits at 30 min.
②k **🐻⏩ BEARRUN_V2_SHADOW (DECISION_LOG 359, observe-only, the study's pre-committed gate)** — run scripts/scout_bearrun_v2.py
   (also in the opportunity scout). Read per V2 window (closed 1 h bars; fragments ≤ 180 min merged): ON / OFF (reason, fragments), BTC ON
   → low (% drop, capped at +24 h), class, C1 r6 / C2 label, basket d and a' (proxy, not the engine; dropped coins), and the T0 line (did
   today's Bear-Run trade inside / after the window, how late, result). Then the tally: windows · days · ISO weeks + span · V2-d Σ ·
   P(Σ > 0) · clean share · largest window · FS-loss ratio · a' Σ · classes.
   Then: the interim 8 / 8 checkpoint (informational only) · the ARM read (20 windows on 6 weeks, P ≥ 0.90, FS loss ≤ 60 % of the clean
   gain, no window ≥ 50 %, walk-forward ⑤ — fails at today's −253) · the DROP read at 30 windows. Verdicts persist in
   reports/.scout_bearrun_v2_windows.json. Read it next to the false-start exit study.
   Three blocks: ① live shadow windows · ② master Bear-Run fills (2, both 10-07) · ③ backtest ref (5-min machine, proxy exit d V2-C1
   +0.02 %/trade; forced replay loses vs T0).
②l **🐻⏬ BEARRUN_R24_25 shadow (DECISION_LOG 369, observe-only, r24 −2.5 vs 4)** — run scripts/scout_bearrun_r24.py (also in the
   opportunity scout). Read: the parity line (CONTAINMENT of live Bear-Run fills in the replica T0), every extra window (start → end, end
   reason, kind EARLIER / TAIL / EXTRA, BTC move, class, basket a' / d proxies priced on 5m bars from the window start — EARLIER d held to
   V25 OFF), unpriceable / lost records, totals by class and kind, the interim line and the frozen read (20 windows on 6 weeks → CANDIDATE
   / KEEP_4; ④ fails with no clean slide). Check the r24 guard line is absent. Three blocks: ① live extra windows · ② master Bear-Run
   fills (10-07 ×2, 10-22 ×3) · ③ prior evidence (timing study T0 −0.096 %/fill; earlier triggers add losing shorts). Blind spot:
   earlier entries can displace T0's own fills (slots / spacing).
③ **Then EVERY open watchlist gate in CLAUDE_CURRENT_STATE.md and every scout tracker** — run each scout script and report tallies vs
   bars unprompted (the standing batch-watchlist rule).
Goal stated by the operator: make the bot highly profitable going forward (≈ 10 %/day ambition) — FRENZY and SPIKE_FADE are the
high-potential sleeves; MOMENTUM LONG must become profitable now.

**Every analysis shows before → after in three blocks: ① current batch · ② master batch, per batch · ③ backtest (yr5, today's stack,
one seed, eligible pairs, de-duplicated — see memory feedback_backtest_ref_today_stack.md). Columns: N · WR · net $ (and avg %/trade).
Then a clear recommendation (+ pre-committed revert gate if a change is proposed).**

**🔒 THREE BLOCKS IN EVERY TABLE, EVERY SLEEVE (operator 2026-10-12, corrected after a year-only filter table): every filter, watchlist
line, exit variant and sizing test is shown as ① current batch · ② master per batch · ③ backtest — for the trades it would BLOCK and
the trades it KEEPS, before → after (N · WR · avg % · $). Never a "Year:" column alone. When a block cannot be scored (e.g. a live
stamp missing), say how many fills are unscored — never drop the block. This applies to ALL sleeves (WILLY, FRENZY LONG / WIDE / LITE,
MOMENTUM LONG / SHORT, flips, SPIKE_FADE, bull-run, bear-run, surge).**

## 0. Method (operator 2026-10-10: methodical, by sleeve; learnings first; NO recommendation built on a bug)
**0a. Learnings before any recommendation.** Per sleeve, read everything we already know before analysing: CLAUDE_CURRENT_STATE (every
gate / line of that sleeve), the DECISION_LOG entries for that sleeve (operator authorised reading the history for this review),
the sleeve's study reports in reports/, and the relevant memories (refuted lines, cohort floors, known pitfalls). Write a short
"what we already know / already tried / refuted" box per sleeve so nothing refuted is re-proposed.

**0a+. FRENZY theory first (operator 2026-10-11) — BEFORE any batch analysis.** For FRENZY_LONG, FRENZY_WIDE, FRENZY_LITE and
FRENZY_WILLY: what market behaviour each one exploits (who is buying / selling at the entry, why price should continue or revert,
what the spike / VWAP / normal-hour / red-candle / streak / stretch conditions are meant to capture), from services/frenzy.py,
the design reports (reports/FRENZY_SLEEVE_DESIGN.md and the LITE / WIDE / WILLY studies) and DECISION_LOG. Then: how the four relate
— is any one just a small derivative of the core FRENZY_LONG setup (same bars, same pairs, correlated outcomes), measured by signal
overlap and outcome correlation, not asserted. The theory defines which variables SHOULD separate winners from losers (hypotheses
first, then data): write each sleeve's predicted separators (variable + expected sign) and FREEZE them before the 0c screen runs;
data-mined separators the theory did not predict need out-of-sample confirmation before they count. Principle (operator): if a
sleeve's theory is robust it is NOT disabled — the work is finding its correct entries. "Robust" is judged by evidence (theory-
predicted separators confirmed out-of-sample), not asserted; a sleeve switch-off still follows the SLEEVE-KILL CHECKLIST
(sweep_separators.py output cited) — the principle orders the work (entries first), it does not remove the checklist.

**0b. Every Scout line, by sleeve, each with a recommendation.** For every Scout section: what it tests · progress vs its frozen bar ·
data health (parity, unscored / provisional fills, Unavailable sections) · verdict now · recommendation (keep observing / act / retire /
fix the line).

**0c. Bug gate — mandatory before ANY recommendation.**
- Run validate_against_master.py (also step 2 of the order below); read the Scout run log for crashes / "Unavailable".
- State each cohort's definition explicitly (gates on/off as in trading_config.json, bearish block, eligibility, slots, seeds, dedup on
  (opened_at, pair, direction) never id, manual / probe fills out, era floors).
- Replica parity: any walker / replay must reproduce the live fills (reason + %) before its counterfactual is trusted.
- Every headline number derived TWO independent ways (two scripts or script + spreadsheet-style recount); mismatch = stop and find out why.
- Statistics: day/window-clustered bootstrap, both halves, leave-one-month-out, shuffled-label null for any separator, top-pair / top-day
  concentration, 30–50 % in-sample haircut; screens list what they could NOT test.
- An independent reviewer agent re-derives every number behind a recommendation before it is shown (the dual-review idea applied to
  analysis, not only code).
- **Filters:** a block / filter proposal must pass the locked EXPECTANCY bar — WR below the sleeve's breakeven WR at 1×, avg < 0 with
  ≥ 95 % confidence (window-clustered bootstrap), ≥ 8 windows, no window / pair ≥ 50 % of the loss, N ≥ 15; below the bar it ships
  OBSERVE-ONLY (observe-first rule). Frozen Scout bars are never re-fit at decision time.
- **Pools:** flip / short / sleeve cross-batch stats use reports/SCREENED_BASELINE.csv (re-run scripts/screen_pool.py on the new
  batch first), never the raw pool; a rule that extends an existing gate adds back the fills that gate already screened out
  (cohort completeness).
- **Exit / stop counterfactuals:** read on the live-stopped cohort, split saved vs deeper, fills live did not stop must show Δ = 0,
  two-sided, per era.
- **One change at a time** per sleeve (clean attribution), each with a pre-committed revert gate.
- **Winners vs losers = 100 % of the available variables** (operator 2026-10-11): every entry_* / stamped column on the fills (and the
  decision journal where a fill lacks it), 1D at every granularity, exhaustive 2D (EVERY pair, DECISION_LOG 402), and 3D FROM 2D
  (DECISION_LOG 403: the top 2D cells × every other variable; no pre-registered lists, full tests only). Every screen reports how many tests it ran and uses a max-statistic shuffled-label null over ALL
  tests run (or BH-FDR), then out-of-sample confirmation on the half not used to find it; survivors are a SCREEN, not a ship list
  (locked gates + theory + haircut still apply) (memory feedback_exhaustive_2d_screen.md). The UI table
  "Entry Conditions by Strategy" shows only a subset — never treat it as the full screen. Every screen lists the columns it could NOT
  score (coverage first).

Order of work: 0a learnings → 0a+ FRENZY theory (predicted separators frozen) → validate_against_master.py → run Scout on the new
export → batch watchlist check (every open gate in CLAUDE_CURRENT_STATE + every Scout tracker) → 0b Scout line by line → §1–§6
analyses (§3b only after §3) → §7 sizing last → 0c bug gate on every finding → recommendations.

## 🔬 WHEN yr6 (2025 + 2026 engine replay, today's config) IS DONE — winners vs losers, EVERY sleeve (operator 2026-10-12)
Two years on today's exact code = the first data large enough, across regimes (2025 bull · H1 2026 bear · H2 2026), to find real
winner / loser patterns in FRENZY (LONG / WIDE / LITE / WILLY), MOMENTUM LONG / SHORT, fades, flips, surge, bull-run, bear-run. Method:
- DISCOVER on one year, CONFIRM on the other (2025 → 2026 and 2026 → 2025) — the first true out-of-sample test we can run; a pattern
  counts only if it holds in both years (and both halves of each), with the exhaustive 1D / 2D screen (+ 3D from 2D, DECISION_LOG 403) + day-block null.
- Regime first: read every sleeve by regime (bull / bear / chop) — a sleeve that only works in one regime is an on / off switch (window
  units), not a per-trade filter.
- Then the usual bars (expectancy bar for filters, Pattern W for size), three blocks (① live batch · ② master per batch · ③ yr6), the
  30–50 % haircut, observe-first, frozen revert gates. Re-test every open observe line (WILLY_BTC1H / DIP_SUB, LITE stretch,
  GVOL, LITE-after-LONG, …) on yr6 before any arm decision.
- Exit questions to settle on yr6 (operator 2026-10-12, waiting on purpose): LITE TP +1.25 vs +3 and 10× vs 8× (year study: +3 wins by
  ≈ 0.3 %/trade under every entry-slip assumption — reports/B19_LITE_TP125 check in DECISION_LOG context) · WILLY TP +1.25 vs +1.5 / +2
  (year: +1.25 peaks; B19 favoured +1.5 = runner week) · a WILLY SPLIT exit (half at +1.25, half rides a trail) to keep the WR and catch the
  +20 % runners · WILLY 60 vs 90 min cap. Re-read entry slippage too: the studies assume +0.10 % worse fills than live B19 showed (≈ 0 %).
- 🔎 BUG HUNT ON THE FRENZY +1.5 / −3 QUESTION (operator 2026-10-12: "the year backtest is wrong … with +1.5 and −3 the WR needed is not
  high"): the study walker and an independent tick re-walk agree exactly (LONG 63.7 % WR · −0.130, WIDE 63.2 % · −0.149, LITE 67.0 % ·
  +0.030 at +0.10 % entry slip; 0 % slip: −0.074 / −0.106 / +0.098) vs the 66.7 % break-even of +1.5 / −3. yr6 (the real engine, real fills)
  is the third, independent check: compare its FRENZY +1.5 / −3 WR and avg with the study's on the same 2026 days; any gap > 2 WR points
  or > 0.05 %/fill → trace fill by fill before trusting either.
- 🧭 WHEN DOES A SMALL FRENZY TP WIN? (operator 2026-10-12, from B19: LONG at +1.5 hit 73 % WR — a "bounce to +1.5 then collapse" week).
  On yr6 (2025 + 2026) label every FRENZY LONG / WIDE / LITE fill by PATH SHAPE on its own ticks: (A) straight to −3 (never +1.5) ·
  (B) +1.5 first, then −3 ("bounce-and-collapse" — only the small TP saves it) · (C) +1.5 first, then +3 (the small TP cuts a winner) ·
  (D) +3 / cap. +1.5 beats +3 exactly when B outnumbers C (each B gains +4.5, each C loses −1.5 → B > C / 3). Then find what separates
  B-heavy windows from C-heavy ones: (i) per fill — every entry variable (1D / 2D, discover-on-one-year → confirm-on-the-other, null);
  (ii) per DAY / window — market state at entry (BTC 1 h / 4 h / 24 h trend, BTC vs 30-d high, breadth, market volume, number of live
  FRENZY flags, alt-season / dominance) in day units. If a switch holds in both years, the candidate is an ADAPTIVE EXIT: +1.5 in
  "bounce-and-collapse" regimes, +3 otherwise — pre-registered, observe-first, three blocks. (Note: the 10-12 test of switching on the
  sleeve's own last 3 / 5 / 10 results failed — the switch must come from market state, not from recent P&L.)
- SAME DEPTH FOR EVERY SLEEVE (operator 2026-10-12 "for all sleeves") — each gets its own section, in this order, with the same template:
  FRENZY LITE · FRENZY WILLY · FRENZY LONG · FRENZY WIDE · MOMENTUM LONG · MOMENTUM SHORT · SPIKE_FADE · FLIP shorts (FAN / others) · SURGE
  LONG / SHORT · BULL-RUN (GREEN + REARM door / age cap) · BEAR-RUN. Template per sleeve: ① baseline per year AND per MONTH of each year (2025 Jan→Dec, 2026 Jan→Oct) and per regime (N · WR · avg · CI ·
  halves · $ at today's size) → ② winners vs losers → FILTERS FOR THE LOSERS (every entry variable 1D / every-pair 2D / 3D from 2D, discover-on-one-year → confirm-on-the-
  other, day-block null) → ③ exit grid (TP / stop / time cap / trail / split exit where it fits; live-stopped-cohort rule for stops) → ④
  regime switch (BTC trend / 1 h slope / 24 h / breadth / market volume, in day units) → ⑤ sizing (growth-optimal leverage, ruin with real
  maintenance margin) → ⑥ interactions (slots, one-position-per-coin, WILLY hold, LONG→LITE blocking) → recommendation + frozen revert gate,
  three blocks (① live batch · ② master per batch · ③ yr6).

- ⚖️🎯 DECISION_LOG 283 (operator declared override, 2026-10-12 "Ship all as asked") — yr6 MUST compare, per sleeve, per year / half /
  month / regime, three blocks: ① FRENZY LONG / WIDE / LITE exit OLD +3 / −3 / 12 h vs NEW +1.5 / −3 / 12 h on the SAME fills (paired Δ,
  day-bootstrap, both years; the path-shape A/B/C/D labels above decide it) · ② FRENZY sizes OLD (LONG 2× / WIDE 1× / LITE 8×) vs NEW (10× ×3)
  — compounding book, max DD, worst UTC day (the 25 %-of-book revert bar), concurrent stops, liquidation distance at real MMR, and the LITE
  entries LONG / WIDE block · ③ MOMENTUM LONG at 10× (`momentum_long_lev_mult` 0.5) vs 20× — book, DD, growth-optimal leverage; % per fill is
  unchanged, so the read is $ / ruin only. If yr6 runs on a config snapshot from before 283, re-walk / re-lever its fills to both configs.

## 🏁 NEXT BATCH = B22 (B21 archived 2026-10-14 as BASELINE21; config since DL 289 / 291 = FRENZY WIDE OFF, LONG blocker size, momentum longs 1×) — ONE config: FRENZY LONG / WIDE +1.5 / −3 and LITE
## +3 / −3 (own TP, DL 284) — LONG 1× · invest 0.2 and WIDE 1× · invest 0.2 (blocker size, DL 289; 2× / 1× under DL 286; WIDE OFF since DL 291), LITE 10×, momentum longs 1× (DL 289; 10× under DL 283), WILLY 10× +1.25 / −4 / 90. B20 (10-12 05:08 → 15:15, all pre-283) is archived in BASELINE20; B19 is archived (BASELINE19, master STACK 2026-10-12c,
## normalized to today's config); use the normalization table below only when re-reading the archived B19 by era.

### If the batch is NOT reset at the deploy — DECISION_LOG 283 (2026-10-12) changed: FRENZY TP +3 → +1.5 (LONG / WIDE / LITE and the
### manual FRENZY mode) · FRENZY LONG / WIDE / LITE → 10× · momentum LONG lev × 0.5 (20× → 10× on a 1× cell; a 2.0-lev cell 20× → 15× via the schedule cap) (`momentum_long_lev_mult` 0.5)
- ↩ DECISION_LOG 286 (2026-10-13) rolled LONG / WIDE back to 2× / 1× — a batch spanning it has THREE eras: pre-283 · 283→286 (LONG /
  WIDE 10×) · post-286 (2× / 1×). Tag by the "(DECISION_LOG 283)" and "(DECISION_LOG 286)" commits + 10 min.
- Tag every fill by era; compare on Avg P&L %; $ only normalized to today (LONG $ × 2 / traded lev, WIDE × 1 / traded lev,
  LITE × 10/8, momentum long × 10/20 for pre-283 fills — or the fill's own leverage if bracket-capped); FRENZY pre-283 fills:
  re-walk at +1.5 / −3 / 12 h on their own ticks (never scale the %).
- Gates to read (post-283 fills only): Scout FRENZY_TP_REVERT (LONG + WIDE pooled + per sleeve — LITE out since DL 284, N ≥ 20 on ≥ 8 days: old beats new at P ≥ 0.90 or new avg
  < 0 with old avg higher → TP back to +3) · FRENZY 10× revert — LITE only now (first 20 LITE fills at 10× avg < 0, or any UTC day's FRENZY fills > 25 % of the book →
  LITE 8×; the LONG / WIDE leg was resolved by the DL 286 rollback) · FRENZY_WILLY_TP grid (re-based to 283) · momentum long 10×: no gate (de-risking) — report the $ halving
  and confirm `leverage` = 10 on unmatched fills (20 × cell lev × 0.5; bracket-capped rows flagged).

## ⚠ NORMALIZE ALL B19 TRADES — the batch is NOT reset across config changes (operator 2026-10-12: "i will not reset the batch, then
## you will have to remember to normalize all trades in next B19 analysis")
B19 keeps running through several live changes, so raw $ mixes sizing / exit eras. Before ANY B19 table: tag every fill with its era by
opened_at vs the deploy (commit time + 10 min) and normalize to TODAY's rules — and also show "as traded" next to it:
| era starts | change (DECISION_LOG) | what to normalize |
|---|---|---|
| 2026-10-08 ~18:30 | B19 start (deploy 85e6a83) | — |
| 99b9048 + 10 min (2026-10-12 01:59:51 UTC) | 271: paper = live stops — WILLY −4, FRENZY −3 own stop, per-order backstop | WILLY fills before it ran NO stop in paper → re-walk at −4 (BAT 10-11: −1.38 → −4.00) |
| 5fc762d + 10 min | 277: LITE 6× → 8× | LITE $ × 8/6 for earlier fills (same %) |
| the DL 281 commit + 10 min | 280/281: WILLY 20× → 10×, TP +1 → +1.25, cap 120 → 90 · LONG 6× (strong 10×) → 2× (no strong) · WIDE 4× → 1× | WILLY earlier fills: re-walk at +1.25 / −4 / 90 on their own path AND $ × 10/20 (pair-capped fills: their capped notional × 10/lev) · LONG $ × 2/lev · WIDE $ × 1/4 |
| 61ff976 + 10 min (DL 283) | 283: FRENZY LONG / WIDE / LITE TP +3 → +1.5, all 10× · momentum long lev × 0.5 | FRENZY earlier fills: re-walk at +1.5 (first touch on peak); momentum long $ × 10/20 |
| b0f0682 + 10 min (DL 284) | 284: LITE own TP back to +3 | LITE fills of the 283 → 284 hours: re-walk at +3 |
| the DL 286 commit + 10 min | 286: LONG 10× → 2×, WIDE 10× → 1× (rollback) | LONG $ × 2 / traded lev, WIDE $ × 1 / traded lev |
Rules: compare eras on Avg P&L % (leverage-invariant), $ only after normalization; WILLY % itself changes with the exit (re-walk, ticks
first); report both "as traded" and "normalized to today" in all three blocks; never mix pre-/post-change fills in a gate tally (each gate
counts from its own deploy). Use scripts/study_b19_whatif_operator.py as the starting point (it already re-prices sizing + the WILLY −4).

## B19 carry-forward — re-read on the next export (the same batch B19 running longer, more trades) — registered 2026-10-12
Context: B19 review (reports/B19_RERUN_*.md, verified) + DECISION_LOG 271 (paper = live stops; FRENZY −3 / WILLY −4 in both modes,
per-order exchange backstop). The next export is B19 extended: re-run every number below on ALL B19 fills (old + new), and show the
new fills (opened after the 271 deploy, 2026-10-12) as their own line — they are the first trades priced with the same stop live and paper.

**🔴 IMPORTANT — FRENZY WILLY time-based exit (operator 2026-10-13, DECISION_LOG 285; read at EVERY batch review until frozen):**
- Read Scout WILLY_TIMECAP cells **T125C30** (close at 30 min), **LT30_025** (after 30 min the TP drops +1.25 → +0.25) and **LT30_03**
  (→ +0.30) vs today's +1.25 / −4 / 90. Counted from the DL 285 deploy + 10 min; frozen bar N ≥ 20 on ≥ 8 days, mean Δ > 0, day-bootstrap
  P ≥ 0.90, no fill > 50 % of ΣΔ, parity ≥ 90 %. Report N counted / pending, per-fill Δ, saved vs cut, and the verdict state.
- Three blocks every time: ① the batch's WILLY fills (own path, today's size) · ② master per batch (B19 / B20 / later) · ③ backtest
  (yr6 2026 + yr6a 2025 once done — re-run scripts/study_willy_late_sl.py, study_willy_sl_cap_grid.py, study_willy_late_tp_grid.py on 2025).
- Evidence at registration (2026 replay, 606 fills; reports/WILLY_LATE_SL_STUDY.txt · WILLY_SL_CAP_GRID.txt · WILLY_LATE_TP_GRID.txt):
  today avg +0.100 %/fill · −4/30 Δ −0.013 (P 0.35; B19 +$122, B20 +$108) · +0.25 after 30 Δ +0.018 (P 0.79; B19 +$237) · +0.30 after 30
  Δ +0.022 (P 0.83; B19 +$153) — the LT30 cells are bear-half (Jan–Jun) driven, ≈ 0 in Jul–Oct; T125C30 is negative in Jul–Oct (avg −0.04 vs today +0.04). REFUTED: stop −2 (any cap) Δ −0.16…−0.18; tighter late
  stops ≤ 0; +0.3 after 20 min Δ 0.000. Winners: 74 % of fills, median 4.8 min to TP, median trough −0.86, 22 % dip below −2.
- Also show: losers' duration (stops median 17 min, caps 90) and the share of WILLY fills still open at 30 min (≈ 20 %).
- **WILLY higher TP (DECISION_LOG 290, operator 2026-10-14):** read Scout cells T130 / T135 / T140 / T145 / T150 (C90) vs today's +1.25 —
  N counted / pending, per-fill Δ, verdict state; three blocks (batch · master per batch via a +1.30…+1.50 re-walk of every WILLY fill · yr6
  backtest grid). Prior: yr5 +1.50 worse than +1.25.
- **Operator question (2026-10-13): which WILLY exit for slow trades — CLOSE AT 30 MIN (T125C30) vs TP → +0.25 AFTER 30 MIN (LT30_025)
  (+ LT30_03 = TP → +0.30 after 30)?** Baseline today +1.25 / −4 / 90. Master per batch at registration (own paths, today's 10×;
  reports/WILLY_TP03_CAP30_MASTER.txt, scripts/study_willy_tp03_cap30_master.py): TODAY 18 · 78 % · +0.337 % · +$397 (B19 +$397 · B20 −$90
  · B21 +$89) · close@30 +$618 (B19 +$519 · B20 +$10 · B21 +$89) · +0.25@30 +$634 (B19 +$634 · B20 −$90 · B21 +$89) · +0.30@30 +$549.
  Backtest 2026 (606): close@30 Δ −0.013 (P 0.35) · +0.25@30 Δ +0.018 (P 0.79) · +0.30@30 Δ +0.022 (P 0.83). REJECTED: TP +0.3 from
  entry (total +$92; needs 93 % WR at −4). Re-run the master script on the new batch (it walks every WILLY fill: B19 → latest), report
  per batch before / after for all three cells + today, the Scout verdict state, and the 2025 backtest re-check.

**WILLY — recommended exit and leverage (Claude's B19 recommendation; check it still holds with more trades):**
- ~~**Exit: TP +1 %, SL −4 %, 120-min cap**~~ (SUPERSEDED by DECISION_LOG 281: live exit +1.25 / −4 / 90 at 10×) (live in paper and live since 271). +1.25 is still unproven (Scout WILLY_TP125 / combo
  +1.25/−4 frozen bars not met). FRENZY LONG / WIDE / LITE stay at +3 / −3 / 12 h.
  - −4 evidence: on the live-reachable yr5 cohort (532 fills) −4 beats real-money no-stop by +0.076 %/fill (P 0.995, both halves, every
    leave-one-month-out); B19 under −4 = 14 fills +$659 (only BAT stopped).
- **Why 10× beats 20× (operator decision pending — WILLY still runs 20×, `frenzy_willy_lev_mult` 1.0; 10× = 0.5):**
  - at 20× one −4 stop costs ≈ 19.5 % of the book → a few in a row erase the gains even with a positive average (compounding);
  - yr5 year book: 10× ≈ $9,035, the best result under every position-size cap ($10.3–11.8k) vs 20× ≈ $2,356 uncapped (≈ $9,100 only
    with a $10k cap);
  - at 10× the stop is safe from liquidation for any maintenance-margin rate up to 2.5 %; at 20× liquidation on small caps can sit
    inside −4 %, and the bot-stop vs exchange-backstop gap is only ≈ 0.23 % (< the 0.3 % rule — CURRENT_STATE go-live check ⑥);
  - growth-optimal (Kelly) leverage ≈ 6×.
- [ ] Re-check on the extended batch: WILLY fills under TP +1 / −4 / 120 (N · WR · avg % · $) at 20× vs 10× (and 18×); count stops
      (each −4 at 20× ≈ −19.5 % of the book); are the B19 conclusions (−4 > no stop, +1 ≥ +1.25, 10× > 20×) unchanged?
- [ ] New-fill parity: every post-271 WILLY / FRENZY stop closes at its own line (−4 / −3) in paper exactly as live would — any fill
      closing at −2.2 or at a backstop = bug.
- [ ] **WILLY's exit on ALL FRENZY trades** (operator 2026-10-12): FRENZY LONG / WIDE / LITE priced with WILLY's exit (+1 / −4, also
      +1 / −2, +1 / −3, +1.25 / −4; 12 h cap) vs today's +3 / −3, each WITH and WITHOUT the market-volume filter (GVOL ≥ 1.0 blocked),
      in all three blocks (① B19 extended · ② master per batch · ③ backtest). Script: scripts/study_b19_fz_gvol_willyexit.py (re-point
      EXPORT at the new file). B19 first read (reports/B19_FZ_GVOL_WILLYEXIT.txt): LONG +3/−3 → +1/−4: ① 11 · −1.37 → +0.09 · ② 9 · −1.67
      → −1.22 · ③ 320 · −0.04 → +0.01 (P 0.63); LONG GVOL<1 with +3/−3: ① 7 · −1.29 · ② 8 · −1.50 · ③ 170 · +0.21. WIDE +1/−4: ① +1.00 ·
      ② −0.66 · ③ −0.22 (P 0.17). LITE +1/−4: ① −1.28 · ② +1.01 · ③ −0.04 vs +0.27 (P 0.00 — LITE needs its +3).
- [ ] FRENZY carry-forward (B19 §2–§3 verdict "no change"): re-read GVOL ≥ 1.0 LONG (closest filter, P 0.88 on the year — frozen
      GVOL_SPLIT bar), LITE −4 stop near-miss (P 0.93), LONG 30-min cap near-miss (P 0.88), the bearish-day block's LITE cost (blocked
      LITE +0.19 on the year), and the LITE "EMA13/50 gap > 1.87 ∧ not first entry" borderline zone (if the operator registers it).

## 0b. AUDIT FLAGS (learnings-box contradiction audit 2026-10-26, DECISION_LOG 378) — read each AT the sleeve step it names (WILLY → step WILLY, fades → step SPIKE_FADE, FLATBASE → step FLATBASE, MS → step momentum short, the wording row → PORTFOLIO step)

- [ ] **AUDIT FLAG (learnings box 10-26): WILLY DL 281 revert gate shows REVERT CANDIDATE** (new exit avg < 0 over 23 fills, parity 61 % vs the 90 % bar) — read it at STEP 0 with V2b pricing; state whether the gate is still the right ruler under V2b
- [ ] **AUDIT FLAG: SPIKE_FADE 1000LUNC −$308 vs the DL 165 tight revert** (one $10–20M-volume fill losing > $300) — check if it trips, before the size question
- [ ] **AUDIT FLAG: DL 55 fade volume-ceiling reopen (due 2026-10-14: ceiling → 0 + large-cap 0.5× probe) never executed or deferred** — decide or re-date it in the SPIKE_FADE step
- [ ] **AUDIT FLAG: momentum-short `btc_rsi_adx_multiplier_short` cells still 2.0× in config (35-40:33-36, 25-30:28-30) while the master prices MS at 1×** — verify what the engine applies and re-price if needed (MS step)
- [ ] **AUDIT FLAG: FLATBASE Σ −21.5 pts vs the −30 review bar** — one more full stop crosses it; read the gate first in the FLATBASE step
- [ ] **AUDIT FLAG: the 'no more entry filters — exit + sizing is the lever' CURRENT_STATE line contradicts the operator's 10-09 'filters, not sizing' rule** — resolve wording at the PORTFOLIO step

## 1. FRENZY_WILLY
- [ ] **🆚 WILLY vs WILLY_HT — why do the results differ? (operator 2026-10-29)** — B25: WILLY 10 · 40 % · −1.59 %/fill · −$985 (6 stops)
      vs HT 9 · 78 % · +1.23 % · +$168 (1 stop). HT = the WILLY setups refused ONLY by turnover (24 h volume / mcap ≥ 1.0) → read the
      difference as a TURNOVER question first (theory card: is a high-turnover spike a real-demand spike that bounces, a low-turnover one
      a thin pump that keeps dumping?) · same days only (time-matched) · master per batch + B25 + backtest · entry label / reach / booked ·
      per-pair / per-day concentration · leave-one-out. If turnover separates, the candidate is a WILLY turnover FLOOR (or HT at full size)
      — joint with the HT Q1–Q3 items below and the slots study; analysed separately per sleeve.
- [ ] **🎰 WILLY SLOTS 1 → 2 / 3? (operator 2026-10-29: "one WILLY at a time doesn't make sense anymore")** — the original reasons: one-at-a-time
      risk (10× · −4 stop ≈ $200–390 per stop in B25; WILLY setups cluster in hot hours → correlated stop-outs) + the global hold (OFF since
      DL 340, reason gone). B25 journal: 4 FRENZY_WILLY_MAX_SLOTS events in 6 days (ARK 10-25 00:55 → opened later as HT −1.50 · BANK 10-26
      12:55 → HT +4.32 · ERA 10-26 13:00 + CAP 13:20 never opened, HT slot full too); 3 of 4 on one afternoon. STUDY: every slot-full
      setup since the WILLY launch (master + B25 journals; journal 09-28 → 10-14 lost, DL 409 — list the gap), each priced under today's V2b
      exit as if opened at its armed bar → 1 vs 2 vs 3 slots (and HT slot 1 vs 2): total, avg %, DCR before → after on the real account
      path, WORST DAY and same-hour stop clusters, leave-one-out, in-sample haircut; WILLY and WILLY_HT read SEPARATELY (operator 10-29).
      Judged with the WILLY W/L entry work (more slots of a losing cohort = more loss) — joint check, DL 406 ③.
- [ ] **WILLY_HT Q1 (operator 2026-10-25): should HT exist at all?** — scout_willy_ht.py's frozen DL 341 gate (first 30 HT on ≥ 10 days vs same-period WILLY) + the DL 365 ladder — ✅ operator 10-26 (DL 378): decided by the V2b today's-exit comparison vs same-days WILLY (DL 365 bar), an OPERATOR CALL below the starved DL 341 gate; clear keep / off recommendation
- [ ] **WILLY_HT Q2: or HT with its OWN exit / protection?** — the DL 373 per-sleeve split (every V2b shadow on HT vs WILLY fills, read on the 'same days only' line); name the exit if one separates
- [ ] **WILLY_HT Q3: or filter HT winners vs losers so kept HT fills share WILLY's exit?** — W/L screen on HT fills FIRST (sweep_separators.py output, exhaustive 2D + shuffled null + OOS, blind spots); filter only at the expectancy bar (N ≥ 15, ≥ 8 windows, 95 % window-bootstrap), else observe-only; then the exit read
- Reference numbers below come from the yr5 A 1,067-fill cohort (pre-270 recipe): re-derive them on today's stack, one seed,
  eligible pairs, de-duplicated before quoting. The WILLY exit FAMILY on the same fills: TIMECAP, TP125, SL4, combo +1.25/−4, the
  6 EMA-cross variants and the runner leg below — every candidate faces a max-statistic shuffled null over the whole family (state
  the count); ship at most one WILLY exit change per review.
- [ ] TP: +1 vs +1.25 (Scout WILLY_TP125; yr5 ref +0.135 vs +0.191).
- [ ] Time cap: is 120 min right or can it be shorter? Use the hold-time distribution of winners vs losers (Scout WILLY_TIMECAP; yr5
      CAP15/20 lose).
- [ ] Stop besides the time cap: needed? which value? (Scout WILLY_STOP −4 + context −2/−3/−5/−8; combo +1.25/−4 test; yr5: every stop
      costs vs none, −4 ≈ −0.05 %/fill as insurance; +1.25/−4 ≈ today's expectancy with the tail capped).

- [ ] **Price vs EMA13 / EMA20 / EMA50 at entry and at exit** (operator 2026-10-11): the % distance of price from each EMA at WILLY's
      entry and at its exit, winners vs losers (loser = pnl < 0 whatever the close reason, incl. FRENZY_TP_LATE) (5m CLOSED bars only —
      the engine's ta EMAIndicator = ewm(span, adjust=False, min_periods=n), seeded on ≥ 300 bars of history; the engine's own window can
      include the forming bar, so check parity against the stamped entry_dist_from_ema13_pct on every live WILLY fill before use). EMA20 /
      EMA50 distances are not stamped: entry_pair_ema20_ema50_gap_pct is EMA13 − EMA50 (misnamed) — never use it as an EMA20 read.
      exit_price_vs_ema5_pct looks corrupt on WILLY rows (+24 … +37 % on +1 % exits) — rebuild exit distances from klines and flag the
      stamp as a bug (§0c). Only the ENTRY distance is a separator (§0c screen, predicted in 0a+); the exit distance is outcome-
      conditioned and descriptive only (input for the exit test below).
- [ ] **EMA-cross exit for WILLY** (operator): exit on the first 5m close below EMA13 / EMA20 / EMA50 (three pre-registered variants,
      each with and without today's +1 TP kept as a cap), the 120-min cap kept as the backstop, vs today's +1 / no stop / 120 min — same
      entries, same path (ticks / 1m walker, the bot's accounting, live latency). Pre-registered: the cross counts only from the first 5m
      close after entry (an entry already below the EMA — LPT / CAP were below EMA13 — fires there; report those fills as their own line).
      The no-TP variants are a pure EMA cross with no stop at 20×: model liquidation (≈ −4.5 % adverse; 14 % of yr5 WILLY fills dip there)
      or the live backstop, never paper-infinite. Learnings first: the Scout FRENZY / WIDE shadows (scout_frenzy_exits.py EMA20 / EMA50)
      arm only after a +3 peak (−3 stop until then, then a +2 floor) — they never act on a +1-TP sleeve and have no EMA13, so they are not
      evidence for WILLY; the relevant result is reports/FRENZY_ATR_AND_PURE_EMA_EXIT_2026-10-05.md Q2 (a pure EMA20 / EMA50 cross with no
      stop and no floor was clearly worse than the lock, with liquidation tails). 3 EMAs × 2 = 6 variants → best-of-6 guard (day-bootstrap
      P ≥ 0.95) AND the family max-statistic null (§1 intro). Two-sided: winners cut before +1 AND cap losers saved; fills the EMA never
      touches must show Δ = 0 (else the walker is lying). Parity first: reuse the WILLY_TIMECAP walker (it reproduces the live exits).
- [ ] **What WILLY leaves after its +1** (Claude; a WILLY EXIT test — moved here from §3): over ALL WILLY fills (live + yr5 A 1,067,
      today's stack), the distribution of the move from the TP exit to 1 / 2 / 4 / 12 h later (max favourable AND max adverse), not chosen
      examples. Live so far: KAIA +12.5 at 60 min / +18.5 at 120 min after its TP (its "+62.7 %" in the missed-moves table includes the
      pre-entry run; MAGIC's +50 % had no WILLY fill); LPT / MINA / W were −7.8 / −5.2 / −4.0 at 120 min. A runner leg counts in the WILLY
      exit family: freeze its rule (size split, its stop or liquidation model at 20×, its cap) before the read, find on H1, confirm on H2;
      price the longer global hold too (the runner keeps every other sleeve blocked; HOLD_FRENZY_EXEMPT / WILLY_HOLD).

## 2. FRENZY_LONG / FRENZY_WIDE / FRENZY_LITE
- [ ] **🎲🪶 FRENZY_V2B_SHADOW (DECISION_LOG 379, observe-only, frozen gate → OPERATOR CALL):** run scripts/scout_frenzy_v2b_shadow.py (also
      in the opportunity scout; per-fill CSV reports/SCOUT_FRENZY_V2B_SHADOW.csv). LITE (+ RETRY) and FRENZY_LONG fills; Δ = shadow − TODAY's
      exit re-walked on the same path (LITE stored LITE C TP / −3 · LONG +1.5 / −4): V2B (WILLY's exit: T = max(+1.25, min(+8, net@H×0.99)) /
      −4 / late +0.25 @30 / 90) · LITE V2B_OWN (same, −3) · fixed TPs at today's sleeve stop: LITE TP4 / TP5 / TP6 (−3) · LONG TP2 / TP3 /
      TP4 (−4), 12 h. Read per sleeve: the era-replica parity line first (≥ 90 %; the reference misses are all LIVE-mode stop / market-TP
      fills) → N · WR · avg · Σ shadow vs TODAY + paired Δ on the complete fills (same set for every shadow), day-boot CI, Bonferroni LB
      (α 0.05 / m, LITE m 5 · LONG m 4), top day / pair → splits by dist_H (near < 3 · 3–6 · ≥ 6) and LITE zone → T1 check (near-H Δ >
      far-H Δ?) and T2 check (LONG higher TPs predicted WORSE — a beat refutes DL 284). Gate per sleeve × shadow: 30 complete fills on
      ≥ 10 days · avg Δ ≥ +0.10 · LB > 0 · prefix parity ≥ 90 % (else NO_VERDICT) · no day ≥ 50 % of Σ Δ → CANDIDATE = operator call, never
      automatic; HOLD on open / incomplete fills < 3 days old, older ones listed "not evaluable". Cohort from the DL 379 commit + 10 min; the
      MASTER / ARCHIVED block is IN-SAMPLE (10-26 cache-only run, numbers move as paths arrive: LITE 34 complete — V2B −0.45 / V2B_OWN −0.62
      / TP4 −0.12 / TP5 +0.32 / TP6 +0.23; LONG 24 — V2B +0.63 (LB −0.14) / TP2 −0.10 / TP3 −0.57 / TP4 −0.02 → T2 consistent) — never a
      ship basis.
- [ ] **LITE × bearish-day block (operator 2026-10-12 — review in LITE):** the only Scout line is FRENZY_BEARISH_BLOCKED (the DL 250 revert
      gate, scripts/scout_frenzy_exits.py, store reports/SCOUT_FRENZY_BEARISH_BLOCKED.csv): every FRENZY / WIDE / LITE bearish-day refusal
      priced as if opened (+3 / −3 / 12 h, ticks once published), frozen at the first 15 counted blocked signals on ≥ 8 days, blocked mean > 0
      → block off — POOLED over the three sleeves, NO LITE-only read. B19 tally 3 / 15 counted · 1 / 8 days · mean +0.90 %: LITE MAGIC 10-09
      14:15 +2.91 (counted) · LITE BAT 10-09 19:40 −3.11 (same episode, not counted) · WIDE BAT 17:40 −3.11 · WIDE KAIA 21:30 +2.91. Year
      (backtest): blocked LITE 176 · +0.19 % (the block costs LITE ≈ +$1.4k / year; 722 · +0.25 without it vs 546 · +0.27 with it) while
      blocked LONG −0.15 / WIDE −0.04. Review: split the line per sleeve in all three blocks (① batch · ② master per batch · ③ backtest), read
      LITE's blocked side on its own, and bring the "remove the block for LITE only" question back to the operator (a LITE-only Scout sub-read
      with the same frozen bar — added to Scout 2026-10-12, DECISION_LOG 272: read its own tally).
- [ ] **Small / fast TP on LONG & WIDE — B19 "bug?" check (2026-10-12, operator):** no backtest bug — the backtest's own logic on the B19
      days reproduces live (LONG 10/11 matched, 9 same outcome under +3/−3 and +1/−2; WIDE 6/6), and the small TP wins there too (LONG +0.14 vs
      live +0.46). Month by month on the year, LONG +1/−2 beats +3/−3 only in losing months (Jan +0.25, Mar +0.37, Aug +0.27) and loses in
      winning months (Apr −0.58, Jun −1.25); year WR 62 % vs the 67 % break-even (B19 82 %; B19 reach-+3 27 % vs year 49 %). Adaptive switch
      (small TP after the last 3 / 5 / 10 closed trades averaged < 0, no look-ahead) never helps (LONG −0.09 / −0.07 / 0.00; WIDE and LITE
      worse). Re-read on the extended batch: monthly table + the same-days backtest twin, in all three blocks.
- Corrected yr5 refs (DL 270, today's stack): +3/−3 LONG 320 · 49 % · −0.039 %/fill · WIDE 204 · 49 % · −0.047 · LITE 546 · 54 % ·
  +0.267 (≈ +0.23 with slots / caps); no grid cell beats +3/−3 significantly in any sleeve. Live re-priced on +3/−3: LONG 15 · 20 % ·
  −1.81 · WIDE 8 · 38 % · −0.76 · LITE 12 · 58 % · +0.50. Never quote the retracted +0.084 / +0.088 / +0.257.
- [ ] TP grid as WILLY (+1 / +1.25 × −2 / −2.5 / −3, +1.25 / −4) → Scout FRENZY_WILLY_TP (7 cells, per sleeve, 12 h kept).
- [ ] Duration (12 h cap vs shorter) → NEW analysis, no Scout line yet: hold-time distribution of winners vs losers on live fills +
      the yr5 walk.
- [ ] Average trough of winners per sleeve → narrow the −3 stop, keep it, or widen it (live trough_pnl column + yr5 walk). Refs:
      yr5 reach-+3 winners LONG −2.82 / median −1.94 · WIDE −3.14 / −1.78 · LITE −2.65 / −1.75 (pre-270 cohort — re-derive); live
      winners LONG −0.77 · WIDE −0.80 · LITE −1.47.

## 3. FRENZY entry strategy (all FRENZY sleeves incl. WILLY)
- [ ] Winners vs losers per sleeve — the §0c 100 %-of-variables screen (1D / every-pair 2D / 3D from 2D — DECISION_LOG 403 — null + OOS).
- [ ] Every FRENZY watchlist / Scout line: GVOL_SPLIT, HOLD_FRENZY_EXEMPT, FRENZY_REENTRY_AFTER_WIN, FRENZY_STRETCHED, LITE_OFF30H3,
      LITE_GVOL24_LOW, FRENZY_STRONG revert gate (197 — Scout-only, scripts/scout_revert_gates.py, not in CURRENT_STATE), ATR cap 3.0 (250), bearish block (250), GREEN_CLOCK, WILLY_TURNOVER_BLOCKED, WILLY_HOLD.
- [ ] **LITE_BTC1H_FALLING (DECISION_LOG 288, Scout scripts/scout_frenzy_wl_lines.py):** FRENZY_LITE fills with `entry_btc_1h_slope` ≤ 0
      vs > 0, actual pnl %, three blocks: ① the batch's LITE fills (zone · rest · unscored = no stamp: N · days · WR · avg %) · ② master per
      batch (B18 / B19 / B20 / later — say how many LITE fills carry the stamp) · ③ backtest yr6 (2025 −0.674 / H1 +0.321 / H2 −0.495 vs
      kept +0.088 / +0.166 / +0.457; top-50 subset). Frozen bar at zone N ≥ 20 on ≥ 8 days (RETIRE / FILTER CANDIDATE at WR < 50 % ∧ P ≥ 0.95 /
      keep). Also read it by BTC regime (the bear half reversed it) before any arm talk.
- [ ] **LONG_NONTOP50 (DECISION_LOG 288, same script):** FRENZY_LONG fills on pair-days outside top-50(day) ∪ top-50(day − 1) (prior-closed-day
      quote volume, universe_daily_top50.csv rule; rebuilt from cached daily volumes) vs inside, three blocks: ① batch · ② master per batch
      (rebuild membership for master fills from reports/backtest_cache/universe_daily_top50.csv; unknown days = unscored, counted) · ③ yr6
      (non-top-50 −0.273 / −0.351 / −0.516 vs +0.154 / −0.002 / +0.022). Frozen bar at zone N ≥ 20 on ≥ 8 days (breakeven 66.7 % at +1.5 / −3).
      Also show WIDE the same way (information only — yr6 WIDE non-top-50 −0.15 / −0.23 / −0.62) and WILLY by top-50 (§6.3 of the study).

- [ ] **+DI / −DI** (operator): entry_frenzy_di_spread (+DI − −DI, last CLOSED 5m bar) and entry_frenzy_adx_delta (ADX now − 3 bars
      earlier) — NOT entry_pos_di / entry_neg_di / entry_adx_delta, which read the forming bar. FRENZY_STRONG is not a column: rebuild
      it as FRENZY_LONG ∧ adx_delta > 0 ∧ di_spread > 0. DI is already partly used (FRENZY_LONG strong fills at lev 0.5 vs 0.32, revert
      gate 197 in Scout): check the cell registry first, compare in Avg P&L % at 1× (the strong fills carry other leverage), winners vs
      losers per sleeve.
- [ ] **Entry timing — first vs second red candle** (operator). As coded: FRENZY_LONG and FRENZY_LITE do NOT wait — they judge ONE
      signal bar (FRENZY: the fresh ON bar; LITE: the first signal bar of each above-VWAP stretch) and refuse it if it is green (red =
      close ≤ open, flat counts as red); a refused setup is never retried (LITE marks the stretch judged). FRENZY_WIDE is the GREEN-candle
      variant (it takes only FRENZY's green-bar refusals, and with hold_green_streak 12 only when > 12 closes in a row were above VWAP;
      the ATR-high refusals are blocked). Only FRENZY_WILLY waits: it opens on the first STRICTLY red 5m bar (close < open, flat is not
      red; the trigger bar counts) within 60 min of the trigger (entry_frenzy_willy_wait_bars stores the wait). Test per sleeve: re-price
      every fill as if it had entered on the NEXT red (WILLY: second red) bar within a pre-registered max wait (60 min, WILLY's own), same
      exit. Report three cohorts: kept (entry moved) · skipped (no second red within the wait → removed) · added (setups refused today
      that would fire under the new rule, e.g. FRENZY / LITE green signal bars followed by a red bar; slots / pair-day cap freed by the
      skipped ones). The replica must reproduce today's live entry bar and price for the fills (parity) before the counterfactual is
      trusted; read in DAY units, two-sided, both halves. Prior evidence to beat: entering on a later ON bar is refuted (−0.49 %/trade,
      FRENZY_STAIRCASE_STUDY_2026-10-06).

- [ ] **WILLY trigger B re-test — ONE pre-registered run, final either way** (Claude, 2026-10-11): trigger B = an episode's fresh ON bar
      that FRENZY_LONG / WIDE / LITE did not take (DECISION_LOG 251). OFF since 256 on the yr5 tick year: −0.244 %/trade no stop [−0.68,
      +0.16] · −0.325 [−0.59, −0.07] with the ≈ −2.2 % backstop; 251 also found B negative at every turnover R (−0.19). That test ALREADY
      used today's WILLY exit (+1 / no stop / 120 min) and the turnover rule. What changed since: the market-volume gate is OFF (263), so
      B's population (the refusals of today's stack) differs, and 256 did not model LITE — re-test only for that reason. Rule frozen in
      the script docstring BEFORE the read: B = fresh ON bars refused by today's FRENZY_LONG / WIDE / LITE (gate off, bearish block, ATR
      3.0, LITE stretches), turnover R < 1, first strictly red 5m bar within 60 min, today's exit, one seed, eligible pairs, de-duplicated;
      live cross-check = the journal's FRENZY_* refusals priced as B (not WILLY_HOLD rows — those are hold-blocked setups). Bar: WR below
      its breakeven WR and mean < 0 with ≥ 95 % confidence in both halves → closed for good, never re-run; the full locked bar (mean > 0
      with 95 % window-bootstrap confidence, ≥ 8 windows, no window / pair ≥ 50 %, N ≥ 15) → an observe line, never armed directly;
      anything between → closed (no third test).
- [ ] **One timeline per FRENZY episode** (Claude): per FRENZY episode — key = (pair, entry_frenzy_spike_at), as in services/frenzy.py
      (starts at the spike bar, ends after 24 h with no state bar; flag ≤ frenzy_max_hours); SPIKE_FADE and yr5 rows get the key by
      rebuilding with services.frenzy on klines, never by time proximity — when each sleeve fires (WILLY at the flag / first red, LONG at
      the ON bar, LITE per stretch, WIDE on green reclaims) and its outcome by phase (minutes / % since the spike, VWAP distance). Turns
      0a+ into numbers: which phase pays, and whether the four sleeves are one idea at different moments (signal overlap + outcome
      correlation). Include the refused setups from the decision journal (refusal code per bar), not only fills. The phase cuts
      (entry_frenzy_hours, entry_frenzy_vs_vwap_pct, minutes since spike) are separator tests: predict them in 0a+ and count them in the
      §0c screen (null + OOS) — not free extra cuts.

## 3b. FRENZY losers → FRENZY SHORT opportunity (after §3 finds a loser signature)
- [ ] **B19 first read (2026-10-12, operator "LONG converted to SHORT?") — every LONG / WIDE / LITE entry mirrored as a SHORT on the same
      tick path** (scripts/study_b19_fz_short_mirror.py → reports/B19_FZ_SHORT_MIRROR.txt; 16 pre-declared cells TP 1–3 × stop 2–4, 12 h,
      + TP1/SL3 2 h). LONG: ① B19 −1.37 long → best short +1.37 (S +3/−3) · ② master −1.67 → +0.45…+2.23 (every cell +) · ③ year −0.04 →
      every short cell −0.11…−0.35 (P(short better) ≤ 0.37, H2 −0.28…−0.53). WIDE: year −0.05 → −0.18…−0.41. LITE: year +0.27 → −0.27…−0.77
      (P 0.00 — LITE's long edge is real). Read: the second-wave entry has no direction edge after costs on the year; B19 + master (20
      LONG fills, ≈ 9 days) are the losing window the long side already shows. Re-read on the extended batch in all three blocks; a SHORT
      sleeve needs a loser signature or a regime switch that holds out of sample, not the window.
- [ ] Operator 2026-10-11: if §3 isolates a robust LOSER signature on FRENZY_LONG / WIDE / LITE, test SHORTING that signature with a
      fixed TP +1 % or +1.2 % net and a −3 % stop (12 h cap). Mandatory guards: (i) the signature is DISCOVERED and frozen on one half
      (by date) only — the §3 screen for this purpose runs on that half alone; the other half and forward fills are never looked at
      before the freeze. (ii) The short cohort = EVERY fire that matches the signature (winners and losers of the long, plus setups not
      taken for slots / caps), not the long's losers. (iii) Null: the same short (same TP / SL / 12 h cap) on all FRENZY-flagged bars
      without the signature, and on shuffled signatures — the signature must beat the generic pump-fade short. (iv) Breakeven WR: TP +1 /
      SL −3 ≈ 75 %, TP +1.2 ≈ 71 %, plus fees and the FRENZY live ruler (8 s + ≥ 0.10 % slip); pick ONE TP before the out-of-sample read
      (two TPs = two tests). (v) Expectancy bar (window-clustered bootstrap, ≥ 8 windows, N ≥ 15) and the 30–50 % haircut; below it =
      observe-only. Before → after in the three blocks.

## 4. MOMENTUM LONG — make it profitable

- [ ] **🧷📈 ML_MATCHED_REFUSALS + ALT-CORR STAMP (DECISION_LOG 383, observe-only, frozen cells → OPERATOR CALL):** download the Decisions
      CSV (it now carries `e=ML_MATCHED` rows, last 30 days) and run scripts/scout_ml_matched_refusals.py (also in the opportunity scout;
      per-refusal prices in reports/SCOUT_ML_MATCHED_REFUSALS.csv). Read: refusals recorded vs the LONG_UNMATCHED_ONLY counter (a big gap =
      recorder or export broken — check before any read) · post-gate / probe exclusions · priced / pending / not evaluable · ALL matched,
      C-only, W-only, C+W vs the same-days unmatched control → the two frozen cells `W2_CFREE` / `W2_CFREE_SBULL` (gate: 30 priced episodes on
      ≥ 10 days, WR ≥ 61.5 %, avg ≥ +0.10, day-boot LB > 0 at α 0.025, ≥ control, no day / pair ≥ 50 % → OPERATOR CALL; else DECIDED no).
      ALT-CORR: check the stamp coverage on the batch's fills (NULL share; > 10 % NULL = a refresh problem — look at `[ALT_CORR]` warnings)
      and read OBS-R1 / R1b on the momentum longs opened ≥ 2026-10-27 directly from `entry_alt_corr24 > 0.3164` / `entry_alt_beta24 > 1.372`
      (AltCorr / AltBeta columns of the W/L tables), DAY units, ML_REGIME_WL §8 rule unchanged.
- [x] **✅ DONE 10-26 (DECISION_LOG 380: no exit change; the review reads OBS-1 / OBS-2 on fresh fills + the BTC-reactive exit study) — ⭐ ML EXIT DEEP REVIEW (operator 2026-10-26: "maybe the trades are good, the exit strategy is wrong — get more on winners, the same on
      losers"). MASTER-LED (real fills per batch + B25; the 10-05 yr5 study 'no exit change, flat optimum' is the BACKTEST cross-check only):**
      ① POST-EXIT per winner — how far price ran after our exit (+5 / +15 / +30 / +60 min and the max before a −x pullback), giveback = peak
      − exit, per exit reason (runner trail / ladder / lock / time) → money left on the table per trade and per batch · ② MAE / MFE W vs L —
      full trough + peak distributions and their timing (prep ④ medians: W peak +0.76 @ 17 min / trough −0.28 @ 3 min; L peak +0.03 @ 3 min /
      trough −0.75 @ 15 min → most losers never go green, so a stop-side change is the lever on losers and a runner-side change on winners) ·
      ③ two-sided CFs on today's stack: wider / later runner (arm, trail k, lock, ladder rungs, time) to keep winners longer, tighter / earlier
      stop or 'never-green by N min' exit on losers — each read on the live-exited cohort (stop CFs on the live-stopped cohort), winners'
      cost counted, day-block bootstrap, per-batch, haircut · ④ by regime (STRONG_BULL vs rest) and ATR bucket — the exit may need to differ
      by state · then the backtest cross-check (ML_EXIT_OPT_*_YR5) as a caveat.
- [x] **✝ RETIRED 10-26 (DECISION_LOG 382) — the regime study's 13-fill "replay did not take it" lead:** closed-bar re-check refuted by
      parity (taken → CLOSED_PASS 15 %) and live-vs-replay refuted (machinery 8 / 13 = 62 %; replay per-trade selection is path noise).
      Nothing to read.
- [ ] **🌐 ML regime lines (DECISION_LOG 382):** read the Scout section ML_REGIME_LINES — OBS-R1 / R1b / R2 on fills ≥ 2026-10-27 (frozen
      reads at N 15 / 30, ≥ 3 episodes for a switch candidate) read jointly with the DL 289 kill gate · OBS-C1 (R1 zone ∧ corr15 > 0.365)
      scored with study_ml_impulse_fetch.py + _features.py on the R1-zone fills the scout lists (each fill counted once with PREP P6).
- [x] ~~Observe lines registered 2026-10-12 (DECISION_LOG 273): BTC24H_DOWN + ML_ADX_RISING_IN_REGIME~~ — **RETIRED 2026-11-06 (DECISION_LOG 481)**: fresh fills since 10-12, zone 38 on 12 d · 79 % · +0.24 vs kept 26 · 42 % · −0.22 (own RETIRE bar: zone mean ≥ kept mean); step 2 retired with its base.
- [ ] Entry strategy in detail vs CURRENT_STATE + Scout watchlist (ML_B1H_NEGFLANK, NEG_DAILYUP_WEAKPAIR, PAIR_1H_DOWNTREND,
      TREND_ALIGNED, heat lines (heat block × BTC regime, heat re-scope / revert gates), LOADX, LONG_CHOP_BURST, mega-cap, ML cooldown): winners vs losers in current batch, master (per batch) and
      backtest. Start from the MOMENTUM-LONG ANALYSIS PIN in CURRENT_STATE; per DL 204 the master-kept ML figure is in-sample —
      judge ML on as-traded / forward fills. Filters first, not sizing (memory feedback_filters_not_sizing.md). Propose concrete rules with before/after + revert gate.

## 5. Every other sleeve (SPIKE_FADE priority, flips, momentum short, bull-run, bear-run, surge)
- [ ] **🌊 Bull-run REARM door AGE CAP (57l, DECISION_LOG 104 / 274) — NEVER TESTED live** (operator 2026-10-12). Shipped 2026-09-21 16:01
      UTC (`bullrun_rearm_max_entry_age_min` 60, flap-merge 30); 0 REARM episodes since (the door arms only ≤ 48 h after a GREEN end).
      At every review: list REARM episodes since the ship (logs `[BULLRUN_MONITOR]` + `entry_br_door_age_min` on fills + `blocked_age`
      refusals); per episode price kept (age < 60 min) vs refused-by-age entries; apply the 57l gate (first 2 episodes with net-negative
      KEPT fills → age cap 0). The old 3-window REARM gate is superseded (its windows predate the cap) — do not use it to close the door.
      If there is no REARM / GREEN at all, say so and check the logs for why (memory: absence = logs question).
- [ ] Full read of everything in CLAUDE_CURRENT_STATE + Scout; any finding → before/after in the three blocks + recommendation.
- [ ] SPIKE_FADE: high potential and strong in every batch — look for scale-up / more-fills levers as well as risk.
- [ ] **🩸 SPIKE_FADE watch lines (DECISION_LOG 374, CURRENT_STATE 41k–41p)** — re-read `scripts/scout_fade_watch.py`: ① ADX
      rising (`entry_adx_delta` < 2.359 weak side) · ② pair ADX ≤ 19.2 · ③ high-mcap (≥ $200M, since the DL 311 deploy) 1.5× / 1× shadow
      (avg-% read; $ per book; 4 % test at each size) — ⚠ the DL 311 / 41i gate TRIGGERED (1000LUNC 10-25): the mcap / size question is
      REOPENED here · ④ HEALTHY_BEAR at 1× size shadow (+ the 41h sub-zone; the today's-stack backtest contradicts the pool — re-read it) ·
      ⑤ HB ∧ ADX Δ ≤ 2.4341 and ⑥ HB ∧ BTC ADX prev > 24.5874 (41o / 41p; filter candidates from a chance-level HB screen; ⑤ overlaps ① ④).
      For EACH line add the fade backtest block (yr5 / yr6, today's fade stack, per seed) next to the batch and master blocks — the scout
      has none yet. Also answer the fade STOP-SIZE question: at 2× each −1.5 % stop ≈ $305 ≈ 10–12 % of the paper account (B25 RAYSOL
      −$304, 1000LUNC −$308) — price the stop width / size per fill vs the ≈ 72 % breakeven WR, two-sided, live-stopped cohort only. At today's $7.75k book a full-size (uncapped) fade stop = $1,133 ≈ 14.6 % of the account (Sleeve Sizing card, 11-02) — show each size option's daily compound return and 1-stop % (②y rule).
- [ ] **👁 WILLY_GAP (DECISION_LOG 414)** — re-read `scripts/scout_willy_gap_watch.py` beside WILLY_ADX55 at the WILLY step, WILLY and HT apart (frozen read at 15 zone fills on 8 days → OPERATOR CALL; luck search and backtest were against it at registration).
- [ ] **📐 WILLY ADX CUT: 52, 54 or 55? (operator 2026-11-06, DECISION_LOG 487)** — decide at the WILLY step which ADX cut WILLY_GAP / WILLY_ADX55 use.
      Re-run the dose-response (cut 45 → 65, WILLY_GAP = ADX > cut ∨ EMA 8/13 gap ≤ 0.90) on master + every B25 WILLY fill, three blocks
      (master · batch · clean fills since the 10-30 freeze), blocked vs kept N · WR · avg % + daily compound before → after per cut.
      Registration read (export 11-06 15:57, master 38 + B25 29): plateau 52–56 — blocked 38 / 35 / 34 · −1.11 / −1.32 / −1.24 vs kept
      +0.95 / +0.98 / +0.83 at 52 / 54 / 55; 54 beats 55 by EXACTLY ONE trade = ICNT 11-06 (ADX 54.47, −4.01, the trade that prompted the
      question); ≤ 50 blocks master winners (+0.31 / +0.61); master blocked side ≈ breakeven (−0.24) — the edge lives in B25.
      🔒 Rule fixed NOW (before the review's data): 55 stays unless the fills with ADX in (52, 55] that are NOT already blocked by the gap
      leg — counting ONLY fills opened after 2026-11-06 16:00 UTC (never ICNT, never the registration fills) — reach ≥ 5 on ≥ 3 days with
      avg < 0 ∧ WR < WILLY's V2b breakeven 69 % → then lowering to 52 is registered as a NEW line with its own checkpoint (15 fills on 8 days)
      and the 30–50 % haircut; fewer fills or avg ≥ 0 → keep 55. 54 is never chosen on its own (a one-trade refit). Show the (52, 55] band
      fills one by one.
- [ ] **👁 FADE_NOSTRETCH (DECISION_LOG 413)** — re-read `scripts/scout_fade_nostretch_watch.py` (round-number zone ≤ 50 / 45 / 2: frozen read at 15 zone fades on 8 days → OPERATOR CALL; filter definition ≤ 47.15 / 45.91 / 1.65 read beside it; backtest and luck test were against it at registration).
- [ ] **🩸🌙 OBS-F1 LATE-TAPE WEAK SPIKE (DECISION_LOG 384, CURRENT_STATE 41q)** — re-read `scripts/scout_fade_late_weak.py` (zone / control / early / unscored; frozen read at 15 zone fades on 8 days → OPERATOR CALL; gate = fades after the study's 10-26 15:12 cutoff, the in-sample B25 registration block shown beside it, DL 385). Three blocks: master (`reports/FADE_REGIME_WL_2026-10-26_obs_per_batch.csv`), the batch, the backtest (refuted 3 / 3 at registration — caveat, master leads). Also re-read the 41h zone (16 · 69 % · −0.18 at registration) and the uniform-degradation table (`_uniform.csv`) on the new batch: if fades recover while the tape stays late, the degradation was the tape.
- [ ] **SPIKE_FADE vs FRENZY on the same pump** (Claude): the engine never holds both on one pair — open_position refuses any second
      position (generic PAIR_HELD, the counter does not name the holder), a 5-min cooldown follows any close on the pair, LITE / WILLY
      refuse as *_PAIR_HELD, FRENZY / WIDE as *_PAIR_HELD_BY_LITE, and the WILLY global hold blocks fades. So read it as a pair-occupancy
      contest, not a hedge: per FRENZY episode (key above), the fades opened inside it and the FRENZY entries refused because a fade held
      the pair (or the reverse; holder from the fills' open intervals). Price the refused side at its own live exit and the Δ of a priority
      rule (fade-first vs FRENZY-first), DAY units, two-sided, before → after in the three blocks. Fades blocked by the WILLY hold are counted
      once, in §6 "WILLY global hold cost".

## 6. Added by Claude (portfolio-level levers toward the profit target)
- [ ] **Missed moves:** Scout's missed-move diagnosis (FILTER_NEAR gate sets with more good than bad pair-days, FILTER_FAR / SLEEVE
      clusters, shortlist misses like MOVR / NMR) → loosen-a-gate or new-sleeve candidates, engine-replay tested.
- [ ] **WILLY global hold cost:** WILLY_HOLD + HOLD_FRENZY_EXEMPT — what the hold blocks vs what WILLY earns.
- [ ] **Execution realism:** STOP_SLIP (Scout-only, scripts/opportunity_scout.py), entry latency / slippage per sleeve (live vs paper fills) — the gap to real money.
- [ ] **Concurrency and ruin:** a today's-stack portfolio run of all sleeves together (daily compound, max drawdown, worst day, open
      exposure) — the profit target only counts if the book survives it.
- [ ] **Concentration:** per-pair and per-day share of each sleeve's P&L; blacklist candidates (pair-level beats dimension filters).
- [ ] **Several FRENZY sleeves on one coin** (Claude): per episode (key = pair + entry_frenzy_spike_at), the count of FRENZY-family
      entries (e.g. CFX 10-10: WILLY +1.01 · LONG −3.00 · LITE +3.01 · LONG −3.01). Today the per-sleeve cap is frenzy_max_entries_per_pair_day
      = 3 and FRENZY_REENTRY_AFTER_WIN (DECISION_LOG 261) already observes same-pair re-entries — start from them. Candidate rule, defined
      AT ENTRY (no look-ahead): refuse the k-th (k ≥ 2) FRENZY-family entry of an episode; state the priority first (WILLY enters first by
      construction → variants WILLY counts / WILLY exempt). The BLOCKED cohort faces the EXPECTANCY bar per sleeve at 1×: WR below the
      sleeve's breakeven WR, mean < 0 with ≥ 95 % confidence by an EPISODE / day-clustered bootstrap, ≥ 8 distinct episodes, no episode /
      pair ≥ 50 % of the loss, N ≥ 15; then the 30–50 % haircut, observe-first if below the bar, a pre-committed revert gate. Cohort
      completeness: add back the entries the pair-day cap, the LITE once-per-stretch rule, pair-held and the WILLY hold already removed.
      Two-sided: the freed slots / pairs taken by other setups count. Before → after in the three blocks, with the concurrency run.
- [ ] **Time / regime splits:** hour-of-day, weekday, BTC regime per sleeve, read in DAY units (window-units rule).

## 7. Sizing — LAST, after the filters (operator 2026-10-11)
Run only after §1–§5 have set the entries / exits, on the FILTERED cohorts, with the §6 concurrency / ruin run as the binding check.
Sizing is judged on the FILTERED cohort with the 30–50 % in-sample haircut applied to the filters' Δ (the filter and the size-up were
fitted on the same fills). A size-up is a multiplier: it must pass the Pattern W gate (N ≥ 30, WR ≥ 70 %, Avg P&L % ≥ +0.10 %, Total $
> 0) and be STAGED (e.g. 0.32 → 0.5 → 1.0, next step after +50 fills), with a pre-committed revert gate. Avg P&L % does not change with
size — compare $, worst day and max drawdown; the ruin line uses −3 % × full leverage × max concurrent FRENZY slots (2 per sleeve, 7 total)
at once.
- [ ] **FRENZY_LONG / WIDE / LITE at 1× invest × 1× leverage, like WILLY** (today: LONG lev 0.32 (strong 0.5), WIDE 0.2, LITE 0.32,
      invest 1.0; WILLY invest 1.0 × lev 1.0). Before → after $ in the three blocks, worst day / max drawdown with all sleeves together,
      and the ruin line (a −3 stop at full leverage vs the book). Recommend per sleeve, only where the filtered sleeve has a proven edge.
- [ ] **FRENZY leverage / investment OBSERVATION lines — read them all, three blocks each** (operator 2026-10-12: "for frenzies we have
      in observation too the leverage and investment size"). Today's config (re-read trading_config.json at review time): LONG invest
      1.0 × lev 0.32 (6×), strong (ADX rising ∧ +DI > −DI) lev 0.5 (10×) · WIDE 1.0 × 0.2 (4×) · LITE 1.0 × 0.32 (6×) · WILLY 1.0 × 1.0
      (20×; 10× = 0.5 recommended in B19, operator decision pending). Lines to read, each as ① B19 extended · ② master per batch · ③
      backtest, $ / worst day / max drawdown before → after (avg % does not move with size):
      · FRENZY LEVERAGE WATCH (CURRENT_STATE, DECISION_LOG 207) — its review condition and candidate step;
      · strong-leverage gate (DECISION_LOG 197 / 262; 7 / 20 at B19, both legs on the revert side: live strong −1.87 vs normal −1.67;
        year strong +0.20 vs −0.36) — frozen gate decides;
      · 1× invest × 1× leverage for LONG / WIDE / LITE (the item above) and the ALL-FRENZY scenario (B19 scenario TP1 / SL2.5 / 20× →
        book to $0: reports/B19_SCENARIO_ALLFRENZY_TP1_SL25_20X.md);
      · WILLY 20× vs 18× vs 10× (B19 carry-forward section);
      · each sizing line read on the exit / filter the review keeps (sizing LAST), with the −3 / −4 stop × full leverage × max concurrent
        FRENZY slots as the ruin line.
- [ ] **SIZING OBSERVATIONS (DECISION_LOG 276, operator 2026-10-12): WILLY 20× vs 10× (vs 6×) and LITE 6× vs 8× vs 10×** — price the
      live fills at each leverage in all three blocks ($, worst day, max DD, concurrent stops per day, fills past the 20× liquidation
      distance) and read the frozen bars in CURRENT_STATE (WILLY: ≥ 20 fills under −4; LITE: ≥ 30 fills on ≥ 10 days). Year-book refs:
      WILLY 20× / 10× / 6× $2,356 / $9,035 / $10,272; LITE 6× / 8× / 10× (WILLY 10×) $9,035 / $12,160 / $14,615 (DD −67 / −72 / −77 %); LITE-alone book $9,236 / $10,757 / $11,142 (DD −48 / −59 / −68 %) — 8× ≈ growth optimum; B19 +$100 / +$134 / +$167.
- [ ] **⚖️ SHIPPED 2026-10-12 (DECISION_LOG 277) — read its revert gate (first 20 LITE fills at 0.4 avg < 0, or a LITE day < −25 % of the book; judge on the recorded leverage / bracket / liquidity-cap columns — thin pairs can fill below 8×) — LITE to 8× leverage, 1× invest (operator 2026-10-12: "save it for next batch review, increase LITE
      to 8x and 1x inv")** = `frenzy_lite_lev_mult` 0.32 → 0.4 (20× base), `frenzy_lite_invest_mult` stays 1.0. Evidence so far: LITE-alone
      year book 6× $9,236 (DD −48 %) → 8× $10,757 (−59 %) → 10× $11,142 (−68 %) — 8× ≈ the growth optimum; B19 +$100 → +$134; master B18
      +$124 → ≈ +$165. Re-read on the extended batch in all three blocks (LITE avg % still > 0? worst day / concurrent LITE stops at 8×) and
      bring the change to the operator; Pattern W (WR ≥ 70 %) cannot pass for LITE → it ships as a declared operator override with a
      pre-committed revert gate (first 20 LITE fills at 8× average < 0 or a LITE day worse than −25 % of the book → back to 6×).
- [ ] **MOMENTUM LONG invest down to 1×** (operator: frequency used to need the bigger ticket; FRENZY now supplies volume). ML today:
      base invest 1.0 (lev 20) · UNMATCHED LONG cell inv 1.5 · BTC RSI×ADX long cells 60-65/28-30 inv 2.0 and 60-65/22-25 inv 2.0 × lev
      1.5 · long_unmatched_quiet 1.5 (no-op, take-the-max) · caps 2.5 invest / 2.0 lev (re-read trading_config.json at review time). Per
      cell: its promotion / revert history (cell registry) and its multiplier-cell verdict (★ WORKING / ⚠ DRAG / ✗ HARMFUL on ≥ 5 fresh
      fires) — a WORKING cell is not cut to 1× without evidence. $ and drawdown before → after, and the freed margin / slots for the other
      sleeves. Only after §4's filter work; a size cut is never the headline fix for ML's profitability (memory feedback_filters_not_sizing)
      — it is judged per cell on the freed margin / slots and the concurrency run.

### FRENZY TP per sleeve (DECISION_LOG 284) — read at B21
- LITE on its own +3, LONG / WIDE on +1.5. 🔒 LITE TP gate: first 20 post-284 LITE fills — +1.5 CF avg > actual +3 avg → LITE back to +1.5 (decided once). Per sleeve, three blocks (B21 · master per batch · year): N · WR · avg % · $ at +1.5 vs +3 (first-
  touch on the recorded peak for ≤ +3; walked ticks for the year). Track LITE fills whose peak sat in [+1.5, +3) and then stopped (BAT 10-12
  type) — if they become common, LITE's +3 is wrong; if LONG / WIDE winners keep running clean to +3, theirs is.

## 🧪 TWO-YEAR WINNERS vs LOSERS (operator 2026-10-12 — runs when yr6a 2025 finishes, ETA 2026-10-14 00:00 UTC)
- Wait for the 2-year analysis before further sizing / exit changes. The LONG / WIDE 2× / 1× proposal was EXECUTED early by the operator
  (DECISION_LOG 286, 2026-10-13) after the yr6 2026 re-price (reports/ENGINE_REPLAY_YR6_TODAY.txt: LONG / WIDE 10× → FRENZY book $508;
  2× / 1× ≈ $20.8k, variants section) — the 2-year read now checks 2× / 1× holds in 2025 too.
- Regimes (operator-defined, MACRO): **2025 = BULL · 2026-H1 (Jan 4 → Jun 30) = BEAR · 2026-H2 (Jul 1 → Oct 11) = BULL again.**
- Per sleeve: N · WR · avg % · day-CI · $ per regime and per month (2025 / 2026 / combined), all re-priced to TODAY's config
  (scripts/yr6_reprice_today.py logic: FRENZY TP first-touch, today's lev).
- Winners vs losers, per sleeve × regime: every MACRO variable (BTC multi-TF slope / RSI / ADX / trend gap / breadth / eff72 / gvol /
  dominance-type stamps) and every PAIR variable (entry_* stamps: RSI, ADX, DI, EMA gaps, ATR, volume, vol ratio, range position, age,
  mcap / turnover) — sign granularity first, then buckets (sweep_separators.py), exhaustive 2D with shuffled null, per-pair and per-window
  concentration, day units for macro vars. DISCOVER in one regime → CONFIRM out-of-sample in the other same-direction regime
  (bull 2025 ↔ bull 2026-H2) and check the bear H1 separately. Locked expectancy bar + 30–50 % haircut; list what could not be tested.
- Questions to answer: does a sleeve only work in one regime (regime switch, not a filter)? which per-pair variables separate within
  a regime? LONG / WIDE size; momentum long; flip short; why the FULL stack ruins in every config (non-FRENZY sleeves sharing the book).

### ⚡ SURGE_LONG size + EXIT GRID (DECISION_LOG 396, operator 2026-10-27) — read at every batch review
- **Size:** scout ⚡📏 SURGE_SIZE (scout_revert_gates) — before / after the 20× → 8× re-size: N · WR · avg % · notional ÷ account · $ per 1 %
  · Σ $ as traded vs at today's size + DCR before → after. Back toward 1× only via the SURGE_BRACKET Pattern W bar (operator call).
- **Exit grid (operator: "its current logic, vs other alternatives of fix TP? or … frenzy willy exit?"):** today's Bull-Run 1 × ATR trail
  without the +0.2 % lock / ladder vs WITH lock + ladder (the DL 203 re-walk) · 2 × ATR trail · fixed TP +1 / +2 / +3 / +5 % × SL −1.2 / −2 %
  · FRENZY_WILLY V2b exit · max hold 60 / 120 min · 0.5 × ATR trail · trail armed at +0.5 % (10-27 BTW / EVAA: peaks +0.90 / +1.32 %, both
  stopped −1.20 % — on a 2.7 % ATR coin the 1 × ATR trail protects nothing below ≈ +1.5 %). Each fill re-walked (ticks where cached, else 1m); the live-exit re-walk must reproduce the
  booked exits first; stop-width variants on the LIVE-STOPPED cohort only. Three blocks (batch · master per batch · two-year replay), each
  with N · WR · avg % · Σ $ · hold HH:MM · DCR before → after; decided at N ≥ 15 filled triggers (the 202 review), 30–50 % in-sample haircut.

- **Exit grid status (DECISION_LOG 397, 10-27):** backtest done — 556 tick-walked two-year fills, NO variant passed the frozen gate
  (reports/SURGE_EXIT_GRID_PREREG.txt); today's exit kept. At the review: re-run `venv/bin/python scripts/study_surge_exit_grid.py
  --reuse` (backtest reused, real fills re-read from every export, frozen variants / gate) → the real-fill table is the forward read;
  it overrides the backtest only at N ≥ 15 real fills (master over backtest), else a caveat.
- **SURGE ENTRY / REGIME W/L (DECISION_LOG 397 follow-up, the real lever):** 44 % of backtest fills never reach +1 % and lose ≈ −1.4 %
  under every exit; the sleeve is ≈ break-even over two years (+0.05 %/fill) and pays only in 2026-H2 (+0.71 vs −0.21 / −0.20). Read:
  fills that reached +1 % vs not — every entry_* stamp + BTC macro + trigger variables (BTC 30-min move, bar volume ×, market volume,
  breadth, ADX), coverage table first (scout_stamp_coverage ✅ for SURGE_LONG), TRIGGER units (one trigger = one observation), per-period
  (2025 · 26-H1 · 26-H2) consistency, cohort = every real fill (+ the yr6 replay fills as the cross-check). scripts/sweep_separators.py
  SURGE_LONG runs on real fills since DL 398 (5 today — below its 6-fill floor) before any "no separator" / switch-off claim
  (sleeve-kill checklist ①–④).

### 🛡 SURGE_LONG EMA-gap filter (DECISION_LOG 287) — read at every batch review
- Count `SURGE_LONG_EMA_GAP` blocks (and `_FAILOPEN`) from the engine counters / `[SURGE_LONG_EMA_GAP]` log; re-price each blocked candidate
  from its logged px (ticks first, SURGE_LONG exit). 🔒 REVERT → off if ≥ 10 blocked over ≥ 5 windows show WR ≥ 31.5 % ∧ avg > 0.
- Three blocks: ① batch SURGE_LONG kept vs blocked · ② master per batch (no SURGE_LONG rows yet) · ③ two-year replay (gap<0 zone per regime).


### 🪶 FRENZY LITE — winners vs losers record (2026-10-13/14, operator) — re-check at the next batch, three blocks
- **Durations (yr6 2026, 624 fills):** winners median 38 min / losers 51 min (master: 48 / 61) — no time separation → **no time rule**:
  late TP / close-at-X grid (scripts/study_lite_late_tp.py → reports/LITE_LATE_TP.txt) best +1.5 after 60 min Δ +0.036 (P 0.75); master
  every variant ≤ today (+$318; +1.5@30 −$310). Keep +3 / −3 / 12 h.
- **Late-in-run / falling ADX / SKL signature** (scripts/study_yr6_lite_late_adx.py → reports/YR6_LITE_LATE_ADX.txt): 2025-only effects,
  reverse in 2026; master real fills opposite (falling-ADX LITE 73 % / 62 % WR) → refuted.
- **Frenzy strength:** master winners had stronger frenzies (above-VWAP share 82 % vs 50 %, run 25 % vs 15 %, vol 59× vs 15×, ATR 2 vs 1);
  backtest: only `entry_frenzy_above_share` low is worse in BOTH bulls (2025 −0.28, H2 −0.16 / bottom tercile −0.42) and reverses in the
  H1 bear. Candidate observe line **LITE_WEAK_HOLD** (above_share ≤ 43.91, two-year bottom tercile) — NOT registered yet (operator to
  decide): master before 18 · +$312 → after 14 · +$759 (blocks HEMI +3, C98 / ZK / SKL B19 −3; B21: 0 blocked).
- **2D in all three regimes** (scripts/study_lite_2d_allregimes.py → reports/LITE_2D_ALLREGIMES.txt): 64 columns, 8,064 quadrant zones;
  1,010 negative in all 3 regimes vs shuffled null median 988 (P 0.46), best weakest gap −0.59 vs null −0.54 (P 0.31) → **no 2D
  separator beyond chance**; top zones contradict each other on master fills.
- **Conclusion at registration:** LITE has no reliable entry filter; its edge is regime / tape (2025 −0.15 vs 2026 +0.23 / +0.14 %/fill).
  At the batch: re-run the four scripts above with the new LITE fills, read Scout LITE_BTC1H_FALLING, and report LITE per batch (master
  + current) before / after for LITE_WEAK_HOLD and the two top 2D zones (BTC off24h ≤ −0.83 ∧ pair 24h vol ≤ $78M · ADXΔ ≤ −0.25 ∧ BTC
  off24h ≤ −0.83) as context only.

### 🧱⚖️ DECISION_LOG 289 gates (2026-10-14) — read at every batch review from the 289 deploy on
- **FRENZY LONG / WIDE blocker size (invest 0.2 · 1×):** tally LITE fills opened after the deploy. At 20: LITE avg %/fill vs the pre-change
  +0.33 %/fill (18 fills = 16 master-kept at stack pct + the 2 B21 fills LUMIA / SKL as traded) — below it by more than LITE's own
  day-bootstrap noise (one-sided 90 %) → REVIEW FLAG only. REVERT LONG lev 0.1 (2×) / WIDE 0.05 (1×) and both invest 1.0 only if a
  FRENZY_LONG / WIDE setup was refused / skipped for SIZE (the blocker failed to open — check engine counters / logs). Also list every LITE
  fill on a coin a LONG / WIDE held in the prior 12 h (the block's failure mode). Three blocks (batch · master per batch · backtest). Separately: are LONG / WIDE fills
  opening at the expected ~0.2 × slot (or the $100 floor below ≈ $2,050 equity)? A `[FRENZY_LONG]` refusal for size = bug.
- **MOMENTUM LONG at 1× (`momentum_long_lev_mult` 0.05):** count fills since the deploy. At 30: avg % with a day-bootstrap 90 % CI; if the
  CI is < 0 and no ML observe line (TREND_ALIGNED / PAIR_1H_DOWNTREND, BTC-CHOP, BURST) has reached its
  candidate bar → momentum longs OFF (sleeve-kill ①–④ already run, DL 289); a line passes → arm it and restore 0.5 (10×). Compare in % only
  ($ is 1/10 of the pre-289 fills).

### ⛔ DECISION_LOG 291 gate (2026-10-14) — FRENZY_WIDE OFF, read at every batch review from the 291 deploy on
- **Re-enable WIDE if** (pre-committed): at N ≥ 15 LITE / SURGE fills on coins where WIDE would have fired, over ≥ 8 windows, their
  average ≤ −1.0 %/fill. Cohort source = the engine's `[FRENZY_WIDE_OFF]` log lines / `FRENZY_WIDE_OFF` counter (pair · bar UTC · signal
  px · live px · ATR · catch-up flag): a LITE / SURGE fill counts when it opened on that coin while the would-be WIDE position could still
  have been open (≤ frenzy_max_hold_minutes 720 after the signal bar, and before the TP / stop the WIDE fill would have hit — price it on
  ticks; when in doubt report both the 12 h window and the priced-exit window). The log is the SETUP cohort (slots, day cap, choppy /
  hold-green, dislocation not applied) = an upper bound on WIDE fills; cross-check with the replay at the review. Three blocks (batch ·
  master per batch · backtest). The DL 289 LONG / WIDE blocker-size gate now applies to LONG only.
- DL 291 gate reading notes (deep review): count `[FRENZY_WIDE_OFF]` log lines deduped by (pair, signal bar) — a restart inside the same 5m bar can log a setup twice; read the ALL column (in a BEARISH regime the counter lands in the SUPP bucket, so the dashboard 'Real' column undercounts); the catch-up shadow only runs while FRENZY LONG is on.


## 👁 ML_MARKET_TURN (DECISION_LOG 299) — run at every batch review
Extend the impulse grids to the batch end (scripts/study_ml_impulse_fetch.py + study_ml_impulse_features.py), then `venv/bin/python scripts/scout_ml_turn.py`; report TURN_UP / TURN_DN / OTHER tallies (fills ≥ 2026-10-16 only, day units) vs the frozen gate in CURRENT_STATE.

## 👁 LITE_WEAKBTC_BUYBLIP / Z3 (DECISION_LOG 300) — run at every batch review
Extend the impulse grid, then `venv/bin/python scripts/scout_lite_z3.py`; descriptive only (DEMOTED by review): show ZONE vs REST inside the LITE_BTC1H_FALLING read — no gate.

### 🎯 LITE C REVERTED 2026-10-30 (DECISION_LOG 420) — 🔴 READ AT EVERY BATCH REVIEW, UNPROMPTED
`venv/bin/python scripts/scout_lite_c_revert_watch.py` — was going back to +3 % right? LITE and RETRY apart: every fill the old rule would have put on +2, booked vs a +2 shadow, WR · avg · daily compound both ways, Σ Δ (+1 went on to +3 · −5 reached +2 then stopped). 🔒 FROZEN at 20 outside fills on ≥ 8 days, once per sleeve: Σ Δ ≤ 0 → RE-ARM CANDIDATE (operator) · Σ Δ > 0 ∧ no day / pair ≥ 50 % of the positive Δ → REVERT CONFIRMED · else KEEP OBSERVING. Report the tally even before the read (N, Σ Δ, how many stopped after +2), with master and backtest beside it.
**At this review also:** ① LITE / RETRY reads split at the revert (DL 420 commit + 10 min): before = +2 / +3 mix, after = +3 only; never pool them. ② Before archiving the batch run `scripts/build_lite_c_revert_cf.py` so its +2 closes are re-priced at +3, then rebuild the master. ③ Lines re-based: RETRY_BTC1H counts only from DL 420, breakeven 50 %; FRENZY_V2B_SHADOW's TODAY baseline is +3. `scout_lite_c.py` is resolved (STALE) and `scout_lite_green_retry.py` still prices +2 (STALE): don't read their verdicts. ④ LITE_LATE_BTCFALL fallback breakeven is now 50 %, pinned to +3; LITE_OFF30H3, LITE_Z3 and STRETCH_REENTRY compute theirs from fills, so re-check them on +3 fills before reading a verdict.

### 👁 LITE_OB_THIN (DECISION_LOG 302, long shot)
`venv/bin/python scripts/scout_lite_ob_thin.py` — needs the Decisions exports covering the batch (BOOK rows; each export carries only 3 days — check there is no gap). Report THIN vs not: N, DIED / RAN, precision vs the 38 % bar, gap + P, verdict.

### 🔁 ~~ML ADX-falling + BTC24H_DOWN formal re-read (DECISION_LOG 304)~~ — RETIRED 2026-11-06 (DECISION_LOG 481), nothing to read.

### 👁 LONG_STOP4 + LITE_GREEN_RETRY (DECISION_LOG 315)
`venv/bin/python scripts/scout_long_stop4.py` — FRENZY_LONG fills ≥ 2026-10-19 17:00: −3 vs −4 walker per fill, live-stopped / saved / deeper,
mean Δ + day-bootstrap P, integrity (Δ = 0 on non-stopped fills; violations listed), reverse-parity list, frozen verdict (READ at 15 stops on 8 days).
`venv/bin/python scripts/scout_lite_green_retry.py` — needs the Decisions exports covering the batch (3 days each — check for gaps): GREEN_BAR
refusals → next red bar shadow fills / no-fill reasons / replica mismatches, mean vs the same-period live LITE mean, frozen verdict (READ at 20 on 10 days).
Both are tick-first: re-run once the batch's aggTrades archives are published (≥ 6 h after each UTC day) so 1m-provisional rows upgrade.

### 👁 WILLY_MKTDIP (DECISION_LOG 305) + WILLY tracker comparator (DECISION_LOG 304) + WILLY_AVGDOWN (DECISION_LOG 313)
`venv/bin/python scripts/scout_willy_mktdip.py` (zone vs rest +2 rates, verdict) and `scripts/scout_willy_timecap.py` (post-297 fills now vs the LIVE exit incl. the late TP; check the split line). Also verify the first post-296 WILLY win booked ≈ +1.25 as a MAKER resting fill (pre-296 wins booked +1.08–1.18 by taker). Run `venv/bin/python scripts/scout_willy_avgdown.py` (averaging-down shadow: adds / add-leg Σ$ / worst % acct / parity flags, frozen verdict).

### 🔂 MOMENTUM LONG EXIT — operator 2026-11-15 (live): "the momentum longs new exit, i think is costing us money"
Review the ML SECOND CHANCE exit (DL 532, armed 11-11) on every ML fill since its deploy (B26 paper + B27 live): per fill, the booked SC exit vs the
shadow of the exit it replaced (`sc_base_pnl` = what RUNNER_TRAIL / HARD_TP_LADDER would have booked; `sc_armed_at`, `sc_high_pct`), Σ Δ, WR, one-size DCR
before → after, LOO, per-day; plus its pre-committed revert gate (scripts/scout_* for DL 532). Path decomposition (path_labels) first, ENTRY × EXIT joint
check, master over backtest. Also the 3 live ML longs of 11-15 13:23 (AVAX / INJ / ARB).

### 🟥👁 DIST_BIG_RED watch (DECISION_LOG 639, registered 2026-11-24) — read at every batch review
Split the real DIST fills opened ≥ 2026-11-24 18:00 UTC by `entry_dist_bar_ret_pct` into 3 frozen buckets — VERY BIG ≤ −7.1 · BIG −7.1 … −3.0 ·
SMALL > −3.0 — N · WR · avg % · $ (one size) · path groups (`scripts/path_labels.py`). Frozen reads at ≥ 30 forward fills on ≥ 10 days and again at
60 (then retire): SMALL clears the EXPECTANCY bar on its own (N ≥ 15, breakeven WR 35.6 % frozen) → filter candidate (operator decides); VERY BIG
feeds the DIST size read only. Backtest: VERY BIG +1.75 vs rest +0.68 (7/7 halves); −3 % is not a natural break. The 11-18 → 11-24 batch is in-sample.

### 🎯⚖️ DIST / EXH / FLATBASE TAKE PROFIT vs SIZE — operator 2026-11-20: "i have my doubts with this, what is safer" → DEEP REVIEW at this batch
Context (2026-11-20, nothing shipped): reports/TP_GRID_2026-11-20_{DIST,EXH,FB}.md (DECISION_LOG 603). DIST backtest 1,547 fills at ONE size
0.61 × equity: TP 10 (today) earns the most (+0.93 %/fill, DCR +0.59) but has the deepest drawdown (−55 %); TP 4–9 raise WR (43 → 60 %) and
lower drawdown but earn less. RISK-MATCHED (`venv/bin/python scripts/TP_GRID_2026-11-20_DIST_risk.py`, size per TP for a −30 % max drawdown):
ALL 2023–26 TP 5 +0.37 · 6 +0.36 · 8 +0.34 · 9 +0.37 vs 10 +0.31 %/day; HOLDOUT TP 5 +0.80 · 8 +0.57 vs 10 +0.46; 10-day-block bootstrap
P(better than TP 10) ALL 0.35–0.52 (coin flip) · HOLDOUT 0.75–0.81 (range includes 0). Read at this batch, ONE sleeve at a time:
① DIST, EXH, FLATBASE: TP (and FB SL) grid at EQUAL drawdown, not equal size — real fills (master + batch, re-walked) → backtest per block,
  bootstrap P(better) per TP, worst day, Kelly; the size each TP needs for −20 / −30 % worst drawdown (incl. the Frenzy-cluster caveat).
② The joint decision: TP level × ticket size (DIST is 0.61 × equity, 3–6× its Kelly range; size is on the pre-live list) — recommend ONE pair
  per sleeve with a frozen revert gate; never a lower TP at today's size as the "safe" answer without the risk-matched read.
③ DIST TP 5 / 8 vs 10 observe line → REGISTERED as DIST_TP_SHADOW (DECISION_LOG 605, scripts/scout_dist_tp_shadow.py; frozen read at 30 fills / 10 days + risk read).
Results in hand (2026-11-20; risk-matched scripts scripts/TP_GRID_2026-11-20_{DIST,EXH,FB}_risk.py → *_data/risk_matched*.csv):
- EXH (reports/TP_GRID_2026-11-20_EXH.md, 4,307 fills): same size TP 10 +0.62 · DCR 0.97 · maxDD −72 · worst day −40 vs TP 8 +0.59 · 0.98 · −56 · −27
  (Δ −0.03, CI −0.11…+0.04); equal −30 % DD: TP 8 +0.53 vs 10 +0.38 %/day ALL (P better 0.82), HOLDOUT 0.97 vs 0.66 (0.86); TP ≤ 6 worse
  beyond luck; TP 7 equal-DD ALL +0.48 (P 0.75) · HOLDOUT +1.15 (P 0.91), same size Δ −0.06 (CI −0.16…+0.03) — 7 vs 8 a tie.
  ⚠ the drawdown gap rests on two stop-cluster days. Lead: TP 7–8 (with size; operator: "EXH could even be 7 %"), not proven.
- FB (reports/TP_GRID_2026-11-20_FB.md, 27 real · 545 backtest): stop +10 optimal (tighter refuted both ways); TP −6 / +10 Δ +0.24 (CI +0.03…+0.44),
  equal-DD P better 0.80 ALL / 0.72 HOLDOUT, fails pick-the-best (p 0.32); +12-stop cells top the equal-DD read (−6/+12 P 0.96) but are NOT ROBUST
  (per-trade edge negative without the best 5 %, flat on DESIGN). FB_TP6_SHADOW REGISTERED (DECISION_LOG 604, scout_flatbase_confirm_watch.py).
- Before using any Kelly number: fix ONE Kelly definition (DIST_WL haircut Kelly 0.10–0.20 vs DL 586 1.15 / 0.71 / 0.43 notional vs EXH Wilson-floor ≈ 0.06 disagree).
- FB real fills: 14 of the 27 are modelled confirm entries (B24 / B25), not real — the stop refutation's KAT / PARTI are modelled; only REAL rows test parity.
- Every equal-drawdown read assumes no shared-book slot cap (the cluster days are partly unreachable live) — re-read with the 4-slot cap.

### 🩺 WILLY "turnover unreadable" refusals (DECISION_LOG 628, 2026-11-22)
grep the live log for `[FRENZY_WILLY] … turnover unreadable` (decisions gate FRENZY_WILLY_TURNOVER_UNREAD): per refusal, did the same episode later read R and open / block? A refusal that never re-reads = a lost WILLY / HT entry → price it with scripts/scout_blocked_filters.py's walker and fix the mcap / 24 h volume source if it recurs (11-21 05:20 ELSA · 11-22 09:00 ELSA = LOST, never re-read — sensitivity +1.25 as WILLY / +6.00 as HT · 11-22 11:15 BULLA harmless).
🩺 DL 629 (2026-11-23): the TIMING cause is fixed (bounded 4 s wait on the one-pair cap fetch at the red bar — 16 of 29 refusals 10-23 → 11-22, each judged 1–4 bars late, none lost). Still open (operator): the 13 refusals on coins with NO cap at the Binance source (BIRB ×4, LYN ×2, ELSA ×2, EDGE, MAGMA, DODOX, SPACE, PHAROS — all expired) — options keep refusing / treat as HT / non-Binance cap source; price the 13 as WILLY and as HT first. From 629 every UNREAD reason carries the wait outcome (waited X s / pass budget spent / no fetch in flight / volume unreadable): an UNREAD on a coin the source DOES cover after a FULL wait = slow endpoint; repeated = raise the wait or retry the fetch; "no fetch in flight" on a covered coin = the arm fetch failed inside its 10-min dedupe.

### 🚫🔭 EXH_NO_SPOT forward watch (DECISION_LOG 630) — read at every EXH step
scripts/scout_exh_nospot_630.py (also in the 4-h opportunity scout): N priced · WR · mean (funding in) vs the kept EXH fills; the frozen gate (30 on ≥ 10 days, 80 % lower bound > 0 → REOPEN the no-spot study). Check NO_ENTRY count (a run missed the 2-day aggTrades window → the scout cadence failed). Route B squeeze read for no-spot coins at the weekly scan (~12-10).
