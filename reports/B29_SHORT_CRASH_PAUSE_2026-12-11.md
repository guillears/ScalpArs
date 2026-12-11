# B29 — PAUSE FLATBASE_SHORT + DISTRIBUTION_SHORT in the BTC bear-crash state: before → after (2026-12-11, research only, NO bot / config change)

**Question (operator 12-11, "yes run the before and after for both").** Candidate, definition FIXED: no new Flatbase / DIST entry while BTC's last closed daily bar has 1d EMA50 < EMA200 AND its close is ≤ −20 % below the 30-day high; trade normally otherwise. −15 / −25 % = sensitivity only.

**Engine reads used (imported unchanged):** trend = `services/market_crash.py` leg ③ (`_ema`, closed 1d bars, the engine's 400-bar fetch); drawdown = `services/distribution.btc_dd30` (the DL 651 read, 30 contiguous closed days). The state is set at 00:00 UTC and held all day. If a read is missing, the bot trades (fail-open). Check against both studies' stamped columns: **0 paused-state disagreements** (FB 1,172 rows, DIST 4,963). There are 19 / 62 trend-sign differences. They come from the different EMA seed length near the Apr-2025 and Sep-2026 crossovers, all at dd30 > −9 %, so they never touch the switch.

## Prior-study check
| DL | date | what was tested | verdict | still holds? |
|---|---|---|---|---|
| 652 | 11-27 | FB_CRASH: block Flatbase when BTC ≤ −20 % below its 30 d high (any trend) | operator REJECTED: "filters too many winners" (backtest DCR 0.38 → 0.31, DD −41 → −48) | **Yes.** Before this batch the paused FB cohort is 46 · 78 % · +1.53, above the kept +1.06. The pause would have cut 36 winners. Adding the bear leg spares only 7 bull ∧ crash fills. |
| 704 | 12-10 | Flatbase × the DL 693 5-condition MARKET_CRASH | no change (R1 / R2 null) | not re-run |
| 651 | 11-27 | DIST_CRASH_FUNDING (crash ∧ funding ≥ +0.005 %) | ARMED | kept. This study's DIST rows are already net of it |
| 693 | 12-09 | MARKET_CRASH long guard; DIST version (crash × funding) | longs armed; DIST "not supported (CI −0.65 … +0.16)" | not re-run |
| 713 | 12-10 | DIST crash-funding by funding interval | keep DL 651 as is | — |

**New:** (a) the trend ∧ crash cell, (b) the backtests extended through 12-11 with live = backtest parity, (c) the whole-book effect.

## Verdict: OBSERVE, not a ship candidate
- **Expectancy bar (paused cohort, all backtest): fails on 3 of 4 legs for both sleeves.**
  - FB: WR 73 % vs breakeven 67 % · avg +0.66, episode-clustered 95 % CI −0.74 … +1.98 · 5 episodes with fills (< 8), and the current one carries 100 % of the loss · N 67.
  - DIST: WR 40 % vs breakeven 35 % · avg +0.17, CI −0.97 … +1.78 · 6 episodes (< 8) · N 53.
- **Breakeven-removal case: not met.**
  - Before this batch (entries < 11-18), the pause lowers DCR: FB +0.170 → +0.151 %/day, DIST +0.599 → +0.593. Max DD and worst day are unchanged or worse.
  - In the half-years where it blocked fills, it was better on DCR in only FB 1 of 3 and DIST 2 of 3. It was better on DD / worst day in FB 1 of 3 and DIST 0 of 3. Every FB improvement is the 2026-H2 = this batch.
- **Window units.** The switch was ON 77 of 1,261 days (6.1 %) in 7 episodes, all since 2025-11. It was ON on 0 days of B1–B27 and on 3 BASE days, before either sleeve existed. This batch was ON on 23 of 24 days, which is ONE episode.
- **In-sample.** The cell was read after this batch. The book gain (+6.75 → +7.03 %/day, DD −11.1 → −7.4 %) comes entirely from this one episode. After a 30–50 % haircut it is +0.14 … +0.20 %/day, and outside the batch the sign is negative.
- **DL 652's reason still holds.** The pre-batch cell is FB's best (+1.53). The cell's whole decline from +1.83 to +0.66 is this one batch.
- **Concentration.** HT is 59 % of the book's Σ before and 58 % after. The pause does not diversify the book; it shrinks it to 4 sleeves.

**Proposed observe line (alert-only, frozen definition).** Tag every FB / DIST fill that enters in the state; it trades normally. Read it at each batch review in EPISODE units (one paused run = 1 observation, gaps ≤ 3 days merged):
- **CANDIDATE** (take to the operator as a removal case): after ≥ 3 NEW paused episodes with ≥ 15 fills per sleeve, the pooled in-state avg is < 0, AND ≥ 2 of 3 episodes are negative, AND the one-size DCR with the pause beats DCR without it on those episodes after a 50 % haircut.
- **RETIRE**: the pooled in-state avg ≥ the sleeve's kept-outside avg (FB +1.06 · DIST +0.97).

**If the operator ships it anyway (declared override).** Shadow-price the paused signals. If the first 15 shadow fills per sleeve (≥ 2 episodes) average ≥ that sleeve's kept-outside avg, alert to revert. Expect about 1–2 episodes a year at the 2025–26 rate, so a ruling takes about 1.5–3 years.

**Caveats.**
- The FB backtest is a Flatbase-only 4-slot book. Paused days free slots, which is not modelled (minor: the pause starts and ends at day boundaries).
- DIST master per batch is not re-read, because the switch is OFF on all master days (after = before).
- The book uses the per-sleeve today's-stack set (B28 today_stack minus blk, DL 693 / 694, the FB HH re-admits, and the export through 12-11 14:12) and reproduces the counts HT 22 · EXH 49 · WILLY 4 · ENCORE 2 · DIST 17 · FB 20. Book DCR is +6.75 vs +6.84 in today's table (HT +4.05 identical); the small Δ is close-day timing.

---
**State check vs the studies' stamped columns:** FB backtest: trend mismatches vs stamped `bull1d` 19 / 1172, dd30 mismatches (> 0.01 pt) 0 / 1172 · DIST backtest: trend mismatches vs stamped `bull` 62 / 4963, dd30 mismatches (> 0.01 pt) 0 / 4963

## ① FLATBASE_SHORT — backtest TODAY stack (HH off, NEAR_BASE, FUNDING_ABOVE_BASE, confirm close; net TP / stop +10 / real funding)

| block | days | BEFORE N · WR · avg | Σ % | DCR %/day | max DD | worst day | AFTER N · WR · avg | Σ % | DCR %/day | max DD | worst day | paused days | days a fill was blocked | paused cohort N · WR · avg | 90 % day CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2024-H1 | 7 | 2 · 100% · +2.61 | +5.2 | +0.181 | 0.0 % | 0.0 % | 2 · 100% · +2.61 | +5.2 | +0.181 | 0.0 % | 0.0 % | 0 | 0 | 0 | – |
| 2024-H2 | 184 | 39 · 72% · +0.53 | +20.7 | +0.024 | -8.9 % | -5.2 % | 39 · 72% · +0.53 | +20.7 | +0.024 | -8.9 % | -5.2 % | 0 | 0 | 0 | – |
| 2025-H1 | 181 | 63 · 75% · +1.17 | +73.8 | +0.095 | -7.8 % | -2.9 % | 63 · 75% · +1.17 | +73.8 | +0.095 | -7.8 % | -2.9 % | 0 | 0 | 0 | – |
| 2025-H2 | 184 | 147 · 69% · +0.48 | +70.1 | +0.081 | -13.1 % | -5.2 % | 137 · 69% · +0.37 | +51.1 | +0.057 | -13.1 % | -5.2 % | 11 | 4 | 10 · 80% · +1.90 | -2.64 … +4.93 |
| 2026-H1 | 181 | 202 · 72% · +0.69 | +140.3 | +0.173 | -14.0 % | -5.3 % | 166 · 71% · +0.54 | +89.0 | +0.105 | -14.1 % | -5.3 % | 41 | 20 | 36 · 78% · +1.43 | -0.25 … +3.04 |
| 2026-H2 | 164 | 157 · 81% · +1.98 | +310.1 | +0.447 | -12.0 % | -5.6 % | 136 · 84% · +2.47 | +336.3 | +0.489 | -10.9 % | -3.8 % | 24 | 13 | 21 · 62% · -1.25 | -3.87 … +1.41 |
| DESIGN 2024-11-15 → 2026-11-13 | 727 | 551 · 74% · +1.10 | +605.1 | +0.192 | -15.9 % | -5.3 % | 505 · 74% · +1.06 | +534.7 | +0.169 | -16.0 % | -5.3 % | 53 | 24 | 46 · 78% · +1.53 | -0.18 … +3.11 |
| HOLDOUT H-2024 (< 2024-11-15) | 140 | 35 · 74% · +0.76 | +26.6 | +0.042 | -8.9 % | -5.2 % | 35 · 74% · +0.76 | +26.6 | +0.042 | -8.9 % | -5.2 % | 0 | 0 | 0 | – |
| HOLDOUT H-FWD (≥ 2026-11-13 14:20) | 28 | 24 · 67% · -0.48 | -11.4 | -0.118 | -12.0 % | -5.6 % | 3 · 100% · +4.93 | +14.8 | +0.128 | 0.0 % | 0.0 % | 23 | 13 | 21 · 62% · -1.25 | -3.97 … +1.39 |
| PRE-READ entries < 2026-11-18 | 877 | 589 · 75% · +1.10 | +646.5 | +0.170 | -15.9 % | -5.3 % | 543 · 74% · +1.06 | +576.1 | +0.151 | -16.0 % | -5.3 % | 53 | 24 | 46 · 78% · +1.53 | -0.15 … +3.09 |
| THIS BATCH's days 11-18 → 12-11 (backtest) | 24 | 21 · 62% · -1.25 | -26.2 | -0.287 | -12.0 % | -5.6 % | 0 | +0.0 | +0.000 | 0.0 % | 0.0 % | 23 | 13 | 21 · 62% · -1.25 | -3.97 … +1.35 |
| ALL | 901 | 610 · 74% · +1.02 | +620.2 | +0.158 | -15.9 % | -5.6 % | 543 · 74% · +1.06 | +576.1 | +0.147 | -16.0 % | -5.3 % | 76 | 37 | 67 · 73% · +0.66 | -0.77 … +2.04 |

Half-years where the pause blocked ≥ 1 fill: 3 of 6 · after better on DCR in 1, on max DD in 1, on worst day in 1 (of 3).

Sensitivity (NOT for picking — the −20 % definition is fixed): ALL block
| crash cut | paused cohort | 90 % day CI | DCR before → after | max DD before → after |
|---|---|---|---|---|
| ≤ -15 % | 92 · 73% · +0.65 | -0.68 … +1.87 | +0.158 → +0.144 | -15.9 → -15.1 % |
| ≤ -20 % | 67 · 73% · +0.66 | -0.82 … +2.02 | +0.158 → +0.147 | -15.9 → -16.0 % |
| ≤ -25 % | 48 · 69% · -0.04 | -1.67 … +1.52 | +0.158 → +0.159 | -15.9 → -15.9 % |

**Expectancy bar on the paused cohort (ALL):** N 67 · WR 73% vs breakeven 67% (all kept fills) · avg +0.66 · episode-clustered 95 % CI -0.74 … +1.98 (90 % -0.60 … +1.78) · episodes with fills 5 of 7 paused episodes (raw runs 8; merged over gaps ≤ 3 days) · positive episodes 4 of 5 · largest single-episode share of the cohort's gross episode loss 100 % · kept-outside avg +1.06

Paused episodes with fills (merged):

| episode | days paused | fills | WR | avg | Σ % |
|---|---|---|---|---|---|
| 2025-11-18 → 2025-11-27 | 10 | 10 | 80% | +1.90 | +19.0 |
| 2026-02-02 → 2026-03-02 | 28 | 28 | 79% | +1.43 | +40.0 |
| 2026-06-04 → 2026-06-14 | 11 | 6 | 67% | +0.25 | +1.5 |
| 2026-06-25 → 2026-06-26 | 2 | 2 | 100% | +4.94 | +9.9 |
| 2026-11-19 → 2026-12-11 | 23 | 21 | 62% | -1.25 | -26.2 |

Cross-check RULE545 stack (the 545's filters, HH refused; today's pricer `net`): paused 58 · 74% · +0.79 · 90 % day CI -0.85 … +2.29 · rest 504 · 75% · +1.21

## ① DISTRIBUTION_SHORT — backtest kept (RSI1h ≥ 74.07 + DL 651; Exit B)

| block | days | BEFORE N · WR · avg | Σ % | DCR %/day | max DD | worst day | AFTER N · WR · avg | Σ % | DCR %/day | max DD | worst day | paused days | days a fill was blocked | paused cohort N · WR · avg | 90 % day CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023-H2 | 184 | 109 · 52% · +2.48 | +270.5 | +0.844 | -21.0 % | -7.4 % | 109 · 52% · +2.48 | +270.5 | +0.844 | -21.0 % | -7.4 % | 0 | 0 | 0 | – |
| 2024-H1 | 182 | 151 · 39% · +0.46 | +69.6 | +0.170 | -38.2 % | -14.0 % | 151 · 39% · +0.46 | +69.6 | +0.170 | -38.2 % | -14.0 % | 0 | 0 | 0 | – |
| 2024-H2 | 184 | 142 · 37% · +0.69 | +98.1 | +0.258 | -22.7 % | -16.3 % | 142 · 37% · +0.69 | +98.1 | +0.258 | -22.7 % | -16.3 % | 0 | 0 | 0 | – |
| 2025-H1 | 182 | 175 · 41% · +0.79 | +138.6 | +0.379 | -30.9 % | -19.2 % | 175 · 41% · +0.79 | +138.6 | +0.379 | -30.9 % | -19.2 % | 0 | 0 | 0 | – |
| 2025-H2 | 185 | 438 · 41% · +0.70 | +308.2 | +0.778 | -58.8 % | -21.5 % | 423 · 41% · +0.74 | +313.5 | +0.802 | -58.8 % | -21.5 % | 11 | 7 | 15 · 33% · -0.35 | -3.64 … +2.40 |
| 2026-H1 | 181 | 272 · 42% · +0.71 | +192.3 | +0.512 | -36.1 % | -21.8 % | 250 · 41% · +0.65 | +163.6 | +0.426 | -36.1 % | -21.8 % | 41 | 15 | 22 · 50% · +1.30 | -1.68 … +4.01 |
| 2026-H2 | 164 | 246 · 47% · +1.52 | +373.2 | +1.229 | -25.5 % | -14.4 % | 230 · 48% · +1.69 | +387.7 | +1.291 | -25.5 % | -14.4 % | 24 | 13 | 16 · 31% · -0.91 | -3.66 … +1.86 |
| DESIGN < 2025-07 | 731 | 577 · 42% · +1.00 | +576.8 | +0.416 | -38.2 % | -19.2 % | 577 · 42% · +1.00 | +576.8 | +0.416 | -38.2 % | -19.2 % | 0 | 0 | 0 | – |
| HOLDOUT ≥ 2025-07 | 529 | 956 · 43% · +0.91 | +873.8 | +0.828 | -58.8 % | -21.8 % | 903 · 43% · +0.96 | +864.9 | +0.826 | -58.8 % | -21.8 % | 76 | 35 | 53 · 40% · +0.17 | -1.56 … +1.82 |
| PRE-READ entries < 2026-11-18 | 1236 | 1517 · 42% · +0.96 | +1449.1 | +0.599 | -58.8 % | -21.8 % | 1479 · 42% · +0.97 | +1432.0 | +0.593 | -58.8 % | -21.8 % | 53 | 23 | 38 · 42% · +0.45 | -1.75 … +2.47 |
| THIS BATCH's days 11-18 → 12-11 (backtest) | 24 | 16 · 38% · +0.09 | +1.5 | -0.018 | -15.1 % | -6.7 % | 1 · 100% · +9.66 | +9.7 | +0.239 | 0.0 % | 0.0 % | 23 | 12 | 15 · 33% · -0.55 | -3.39 … +2.12 |
| ALL | 1260 | 1533 · 42% · +0.95 | +1450.5 | +0.587 | -58.8 % | -21.8 % | 1480 · 42% · +0.97 | +1441.7 | +0.586 | -58.8 % | -21.8 % | 76 | 35 | 53 · 40% · +0.17 | -1.62 … +1.82 |

Half-years where the pause blocked ≥ 1 fill: 3 of 7 · after better on DCR in 2, on max DD in 0, on worst day in 0 (of 3).

Sensitivity (NOT for picking — the −20 % definition is fixed): ALL block
| crash cut | paused cohort | 90 % day CI | DCR before → after | max DD before → after |
|---|---|---|---|---|
| ≤ -15 % | 97 · 43% · +0.85 | -0.50 … +2.14 | +0.587 → +0.555 | -58.8 → -58.8 % |
| ≤ -20 % | 53 · 40% · +0.17 | -1.59 … +1.87 | +0.587 → +0.586 | -58.8 → -58.8 % |
| ≤ -25 % | 33 · 36% · -0.51 | -2.50 … +1.31 | +0.587 → +0.597 | -58.8 → -58.8 % |

**Expectancy bar on the paused cohort (ALL):** N 53 · WR 40% vs breakeven 35% (all kept fills) · avg +0.17 · episode-clustered 95 % CI -0.97 … +1.78 (90 % -0.73 … +1.38) · episodes with fills 6 of 7 paused episodes (raw runs 8; merged over gaps ≤ 3 days) · positive episodes 3 of 6 · largest single-episode share of the cohort's gross episode loss 38 % · kept-outside avg +0.97

Paused episodes with fills (merged):

| episode | days paused | fills | WR | avg | Σ % |
|---|---|---|---|---|---|
| 2025-11-18 → 2025-11-27 | 10 | 13 | 38% | +0.13 | +1.7 |
| 2025-12-02 → 2025-12-02 | 1 | 2 | 0% | -3.53 | -7.1 |
| 2026-02-02 → 2026-03-02 | 28 | 18 | 44% | +0.25 | +4.6 |
| 2026-06-04 → 2026-06-14 | 11 | 4 | 75% | +6.03 | +24.1 |
| 2026-07-01 → 2026-07-01 | 1 | 1 | 0% | -6.30 | -6.3 |
| 2026-11-19 → 2026-12-11 | 23 | 15 | 33% | -0.55 | -8.2 |

## ③ The switch's behaviour (2023-07-01 → 2026-12-11)

ON 77 of 1261 days (6.1%) · 8 raw runs / 7 episodes (gaps ≤ 3 days merged):

| episode | ON days | BTC dd30 at start | min dd30 |
|---|---|---|---|
| 2025-11-18 → 2025-11-27 | 10 | -20.8 % | -27.2 % |
| 2025-12-02 → 2025-12-02 | 1 | -22.5 % | -22.5 % |
| 2026-02-02 → 2026-03-02 | 28 | -21.4 % | -35.8 % |
| 2026-06-04 → 2026-06-14 | 11 | -22.6 % | -26.2 % |
| 2026-06-25 → 2026-06-26 | 2 | -21.8 % | -21.8 % |
| 2026-07-01 → 2026-07-01 | 1 | -20.9 % | -20.9 % |
| 2026-11-19 → 2026-12-12 | 24 | -25.7 % | -43.8 % |

Master batches (MASTER_POOL_stacked era span, entry days) — days the switch is ON:

| era | span | days | ON days |
|---|---|---|---|
| B1 | 2026-07-11 → 2026-07-31 | 21 | 0 |
| B10 | 2026-09-20 → 2026-09-21 | 2 | 0 |
| B11 | 2026-09-21 → 2026-09-21 | 1 | 0 |
| B12 | 2026-09-21 → 2026-09-25 | 5 | 0 |
| B13 | 2026-09-26 → 2026-09-27 | 2 | 0 |
| B14 | 2026-09-28 → 2026-09-29 | 2 | 0 |
| B15 | 2026-09-30 → 2026-10-01 | 2 | 0 |
| B16 | 2026-10-02 → 2026-10-03 | 2 | 0 |
| B17 | 2026-10-03 → 2026-10-06 | 4 | 0 |
| B18 | 2026-10-06 → 2026-10-08 | 3 | 0 |
| B19 | 2026-10-08 → 2026-10-12 | 5 | 0 |
| B2 | 2026-07-31 → 2026-08-10 | 11 | 0 |
| B20 | 2026-10-12 → 2026-10-12 | 1 | 0 |
| B21 | 2026-10-13 → 2026-10-14 | 2 | 0 |
| B22 | 2026-10-14 → 2026-10-16 | 3 | 0 |
| B23 | 2026-10-16 → 2026-10-20 | 5 | 0 |
| B24 | 2026-10-23 → 2026-10-23 | 1 | 0 |
| B25 | 2026-10-23 → 2026-11-11 | 20 | 0 |
| B26 | 2026-11-11 → 2026-11-14 | 4 | 0 |
| B27 | 2026-11-15 → 2026-11-17 | 3 | 0 |
| B3 | 2026-08-11 → 2026-08-24 | 14 | 0 |
| B4 | 2026-08-24 → 2026-08-25 | 2 | 0 |
| B5 | 2026-08-26 → 2026-08-27 | 2 | 0 |
| B6 | 2026-09-11 → 2026-09-14 | 4 | 0 |
| B7 | 2026-09-14 → 2026-09-15 | 2 | 0 |
| B8 | 2026-09-16 → 2026-09-18 | 3 | 0 |
| B9 | 2026-09-18 → 2026-09-19 | 2 | 0 |
| BASE | 2026-06-17 → 2026-07-10 | 24 | 3 |
| B28+B29 (this batch) | 2026-11-18 → 2026-12-11 | 24 | 23 |

## ② Real fills (today's stack)

| block | days | BEFORE N · WR · avg | Σ % | DCR %/day | max DD | worst day | AFTER N · WR · avg | Σ % | DCR %/day | max DD | worst day | paused days | days a fill was blocked | paused cohort N · WR · avg | 90 % day CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FB master B24 | 1 | 1 · 100% · +4.94 | +4.9 | +1.204 | 0.0 % | 0.0 % | 1 · 100% · +4.94 | +4.9 | +1.204 | 0.0 % | 0.0 % | 0 | 0 | 0 | – |
| FB master B25 | 18 | 15 · 100% · +4.95 | +74.2 | +0.998 | 0.0 % | 0.0 % | 15 · 100% · +4.95 | +74.2 | +0.998 | 0.0 % | 0.0 % | 0 | 0 | 0 | – |
| FB master B26 | 2 | 2 · 50% · -2.57 | -5.1 | -0.643 | -2.5 % | -2.5 % | 2 · 50% · -2.57 | -5.1 | -0.643 | -2.5 % | -2.5 % | 0 | 0 | 0 | – |
| FB master B27 | 1 | 2 · 100% · +4.95 | +9.9 | +2.415 | 0.0 % | 0.0 % | 2 · 100% · +4.95 | +9.9 | +2.415 | 0.0 % | 0.0 % | 0 | 0 | 0 | – |
| FB master all (DCR over its span) | 25 | 20 · 95% · +4.20 | +83.9 | +0.808 | -2.5 % | -2.5 % | 20 · 95% · +4.20 | +83.9 | +0.808 | -2.5 % | -2.5 % | 0 | 0 | 0 | – |
| FB this batch 11-18 → 12-11 | 24 | 20 · 65% · -0.69 | -13.8 | -0.159 | -8.2 % | -5.6 % | 0 | +0.0 | +0.000 | 0.0 % | 0.0 % | 23 | 13 | 20 · 65% · -0.69 | -3.06 … +1.78 |
| DIST this batch 11-18 → 12-11 | 24 | 17 · 35% · -0.02 | -0.3 | -0.078 | -13.8 % | -7.6 % | 0 | +0.0 | +0.000 | 0.0 % | 0.0 % | 23 | 14 | 17 · 35% · -0.02 | -2.81 … +3.16 |

DIST master per batch is not re-read: the switch is OFF on every master day (③), so master DIST after = before.

## ② Whole book, this batch 11-18 → 12-11 (24 days; one size; HT 0.75 × 8×, Flatbase 0.2 × 5×, others × 5×)

| sleeve | N before → after | Σ acct % before → after | sleeve-alone DCR before → after | share of the book's Σ before → after |
|---|---|---|---|---|
| FRENZY_WILLY_HT | 22 → 22 | +104.1 → +104.1 | +4.05 → +4.05 | 59% → 58% |
| EXHAUSTION_SHORT | 49 → 49 | +40.1 → +40.1 | +1.58 → +1.58 | 23% → 22% |
| FRENZY_WILLY | 4 → 4 | +21.4 → +21.4 | +0.83 → +0.83 | 12% → 12% |
| ENCORE_LONG | 2 → 2 | +14.8 → +14.8 | +0.55 → +0.55 | 8% → 8% |
| DISTRIBUTION_SHORT | 17 → 0 | -0.2 → +0.0 | -0.08 → +0.00 | -0% → 0% |
| FLATBASE_SHORT | 20 → 0 | -3.4 → +0.0 | -0.16 → +0.00 | -2% → 0% |
| **BOOK** | 114 → 77 | +176.8 → +180.3 | **DCR +6.75 → +7.03 %/day · max DD -11.1 → -7.4 % · worst day -11.1 → -7.4 %** | |

FB + DIST together: before 37 · 51% · -0.38 · Σ acct -3.5 % · DCR -0.24 %/day · DD -17.9 % → after 0 (paused 37 fills, 18 entry days, 23 of 24 days ON)

