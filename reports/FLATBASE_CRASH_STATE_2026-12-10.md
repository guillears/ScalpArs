# FLATBASE × MARKET_CRASH state (DL 693) + path decomposition of the 38 real fills — 2026-12-10

Research only, no bot / config change. PREREG (written before any result): `reports/FLATBASE_CRASH_STATE_2026-12-10_PREREG.md`.
Script: `scripts/FLATBASE_CRASH_STATE_2026-12-10.py` (tables also in `reports/FLATBASE_CRASH_STATE_2026-12-10_data/tables.txt`, per-fill data `cohort_real.csv` / `cohort_bt.csv`).

## Question
Does Flatbase lose when the market is in the DL 693 crash state (crowded shorts → a pump on a dead coin is real buying that does not fade)?
Two pre-registered reads: **R1** crash ON at entry · **R2** crash ON in any of the 24 h before entry. Plus: where B28's Flatbase loss sits on the price path.

**Prior (one line):** DL 652 / 671 found the single-variable "BTC ≤ −20 % off its 30-day high" zone GOOD for Flatbase in the backtest (FB_CRASH rejected: it cuts winners); DL 692 found no W/L separator in 80 variables. The 5-condition state was never read on Flatbase.

## Method
- Cohorts on today's stack, reproduced first: **master 20 · 95 % · +4.20 %/fill** (17 kept + DL 692's 3 higher-high re-admits ARK / LIGHT / BARD at the SL-grid values +4.94 / +4.94 / −10.09) · **B28 18 · 61 % · −1.32** (15 kept, re-walked net + ZKC / FLOCK / STABLE skips re-walked here as shadows from the 5m open: +4.93 / +4.95 / +4.93, matching DL 692's assumed Σ +14.8) · **backtest 545 · 76 % · +1.13** (base.csv, price TP +5 / stop +10 / 72 h era; DL 685: today's exit ≈ +1.15).
- Crash state = the `services/market_crash.py` rule on closed 1h bars, recomputed on BTC / ETH 1h from 2024-01 (warm-up for the backtest); parity vs `crash_multi_state.pkl` 16,645 h, **0 mismatches**. ON 1.3 % of hours, 34 episodes (gaps ≤ 6 h merged), all from 2025-H2 on.
- Window units: crash fills clustered by episode, others by UTC day. Episode bootstrap 10,000; shuffled-label null 10,000 over clusters, one-sided (crash worse), ×2 family.
- Breakeven WR on the 38 real fills: avg win +4.94 / avg loss −11.02 → **69.0 %** (backtest 67.9 %).
- Before → after at one size 0.2 (X = 0.24375 of the account per fill), DCR-cal over every calendar day of each block, closes on the re-walked close day.

## Results — the crash reads (aggregates)

| read | source | crash: N · WR · avg % · Σ | episodes (+) | not crash: N · WR · avg % · Σ | crash avg 90 % CI | crash − rest 90 % CI | null p (×2 family) |
|---|---|---|---|---|---|---|---|
| R1 | master | 0 | 0 | 20 · 95 % · +4.20 · +83.9 | – | – | – |
| R1 | B28 | 4 · 75 % · +0.75 · +3.0 | 3 (2) | 14 · 57 % · −1.91 · −26.7 | −6.22 … +4.94 | −6.26 … +8.52 | 0.76 (1.00) |
| R1 | real 38 | 4 · 75 % · +0.75 · +3.0 | 3 (2) | 34 · 79 % · +1.68 · +57.2 | −6.22 … +4.94 | −9.20 … +4.28 | 0.37 (0.73) |
| R1 | backtest | 6 · 83 % · +2.41 · +14.4 | 4 (3) | 539 · 76 % · +1.12 · +603.6 | +1.14 … +4.94 | −0.48 … +4.10 | 0.68 (1.00) |
| R2 | master | 0 | 0 | 20 · 95 % · +4.20 · +83.9 | – | – | – |
| R2 | B28 / real 38 | same 4 fills as R1 | 3 (2) | as R1 | as R1 | ≈ as R1 | 0.75 / 0.37 |
| R2 | backtest | 18 · 67 % · −0.45 · −8.1 | 12 (7) | 527 · 76 % · +1.19 · +626.2 | −3.89 … +2.05 | −5.16 … +0.89 | 0.14 (0.29) |

- The 4 B28 crash fills are 2 real fills (BILL +4.93, KERNEL −11.81) and 2 shadow skips (FLOCK, STABLE, both TP). Real fills only: 2 · 50 % · −3.44. KERNEL is 100 % of the crash-cohort loss.
- **6 of B28's 7 losers were NOT in a crash state (R1 or R2).** B28's bad stretch was "BTC far under its 30-day high" (all 18 B28 fills sit at −25 … −35 %), not the 5-condition crash.
- Backtest per half-year: R2 crash 2025-H2 7 · +0.08 (rest +0.48), 2026-H1 11 · −0.79 (rest +0.73); no crash fills in other half-years. R1 crash is better than the rest in both.

**Locked expectancy bar on the blocked cohort** (① WR < BE · ② avg < 0 at 95 % · ③ ≥ 8 windows, none ≥ 50 % of the loss · ④ N ≥ 15):

| read | source | N | WR | avg % | windows | ① | ② | ③ | ④ | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | real 38 | 4 | 75 % | +0.75 | 3 | ✗ | ✗ | ✗ | ✗ | fail |
| R1 | backtest | 6 | 83 % | +2.41 | 4 | ✗ | ✗ | ✗ | ✗ | fail |
| R2 | real 38 | 4 | 75 % | +0.75 | 3 | ✗ | ✗ | ✗ | ✗ | fail |
| R2 | backtest | 18 | 67 % | −0.45 | 12 | ✓ | ✗ | ✓ | ✓ | fail (CI −3.89 … +2.05) |

## Before → after (block the read; one size 0.2; N · avg % · DCR %/day · max DD % · worst day %) — ⚠ B28 in-sample (30–50 % haircut)

| block | days | before | after R1 | after R2 | after FB_CRASH (rejected, DL 652) |
|---|---|---|---|---|---|
| master B24 | 1 | 1 · +4.94 · 0.000 · 0.0 · 0.0 | unchanged | unchanged | unchanged |
| master B25 | 20 | 15 · +4.95 · +0.898 · 0.0 · 0.0 | unchanged | unchanged | unchanged |
| master B26 | 4 | 2 · −2.57 · −0.322 · −2.5 · −2.5 | unchanged | unchanged | unchanged |
| master B27 | 3 | 2 · +4.95 · +0.799 · 0.0 · 0.0 | unchanged | unchanged | 0 (2 winners cut) |
| B28 | 22 | 18 · −1.32 · −0.282 · −8.2 · −5.6 | 14 · −1.91 · −0.312 · −6.7 · −5.6 | same as R1 | 0 (all 18 cut, 11 W) |
| backtest | 877 | 545 · +1.13 · +0.163 · −18.0 · −5.5 | 539 · +1.12 · +0.159 · −18.0 · −5.5 | 527 · +1.19 · +0.166 · −15.2 · −5.5 | 499 · +1.03 · +0.135 · −21.4 · −5.5 |

**Winners cut** — R1: real 3 of 4 · backtest 5 of 6 · R2: real 3 of 4 · backtest 12 of 18 · FB_CRASH: master 2 of 2, B28 11 of 18, backtest 39 of 46 (Σ +102.6). Both crash reads cut far fewer winners than FB_CRASH, because they fire far less often, not because they pick losers.

**Leave-one-out:** B28 / real R1 = R2: Δ −3.00 pts; without FLOCK (a shadow TP) +1.95 ⚠ one fill carries the sign · backtest R1 Δ −14.44, without the biggest −9.50 (blocking hurts either way) · backtest R2 Δ +8.09, without LRC 12-12 (−13.88 stop) −5.79 ⚠ the whole backtest R2 gain is one fill.

## Results — path decomposition of the 38 real fills (today's exit; 1m; WORKED = +1 % before −9.9 % within 24 h; acct % at one size 0.2)

| group | master N · acct % | B28 N · acct % |
|---|---|---|
| NEVER_WORKED | 1 · −2.46 | 1 · −2.55 |
| STOPPED_RECOVERED | 0 | 1 · −2.88 |
| GAVE_BACK | 0 | 5 · −13.59 |
| LEFT_ON_TABLE | 0 | 2 · +2.42 |
| CAPTURED | 19 · +22.91 | 9 · +10.82 |

REACH (best gross move our way before the +10 % stop, whole 72 h path, 5m):

| source | winners: N · median [range] | losers: N · median [range] | losers reaching ≥ +1 / ≥ +2.5 / ≥ +4 % |
|---|---|---|---|
| master | 19 · +11.9 [+3.5 … +23.1] | 1 · −0.3 | 0 / 0 / 0 |
| B28 | 11 · +16.0 [+5.6 … +41.1] | 7 · +2.3 [+0.4 … +4.7] | 5 / 2 / 1 |

**Entry or exit?** The mechanical DL 406 pointer says EXIT first for B28 (GAVE_BACK −13.6 vs entry-side −5.4 acct %): 5 of 7 losers touched +1 % before stopping. But their reach is small (median +2.3 %, one above +4 %), so no exit under the +5 TP saves them unless the TP drops to ≈ +2 %, and DL 679 / the TP grid already refuted tighter exits on the backtest. In plain words: the losers barely moved our way, then drifted to the stop (as Route B 12-09 saw). That is a weak entry that a +1 % threshold labels "worked". Master winners vs B28 winners look alike (reach +12 / +16); the difference is the 7 B28 losers, not weaker winners.

## Route B (task 3)
Not available. B28's Flatbase fills that are not in the 12-09 Route B report are PIPPIN 11-19 04:00 and MMT 11-19 08:00, both opened before recording began (first recorded minute 11-19 23:23). The data does not exist. The other 13 kept fills are already in the 12-09 report (it also has PHAROS, which DL 601 drops). The 3 higher-high skips are shadows, not fills (ZKC also predates recording).

## Blind spots
- The crash rule leaves out breadth, liquidations and OI (those are live-only). The crash state is ON 1.3 % of hours, so real crash fills are 4 (2 of them shadows) in 3 episodes. The real fills cannot judge this.
- The master today's-stack entries are the modelled confirm entries (FLATBASE_ENTRY_TIMING sim). LIGHT 10-24 has no modelled entry on file, so its path is read on the real fill, which stopped (walk −10.2 vs cohort +4.94). This is the 1 / 38 sign mismatch.
- The backtest runs on the price-TP exit era. Its crash fills all date from 2025-H2 onward (no crash episode earlier), so it carries no 2024 bear-market information.
- Not shown: account-path ("as traded") DCR. The master rows are modelled entries with no as-traded twin, and B28's as-traded path is in the 12-09 review.
- Path labels were computed without the shared `.path_labels_cache.json`. Its key has no entry price, and it returned a stale MEME 12-02 entry, so it was bypassed. Only the 1m fetch used it (3 requests, weight 15).

## Parity problems found
1. **`scripts/BATCH28_TODAY_STACK_2026-12-09.py` Flatbase close time:** `cl = te + NTP_PSL_hold × 60 000`, but the hold is in HOURS. All 15 B28 FB closes sit minutes after entry in `today_stack.csv`. The net % is right. The FB daily-path figures in the B28 review move slightly when corrected: DCR −0.27 → −0.28 %/day, max DD −8.1 → −8.2 %, worst day −3.2 → −5.6 %. Any other script that reads the FB `cl` column inherits the error.
2. `scripts/path_labels.py` cache key has no entry price → it can serve facts from a different entry or close convention (MEME 12-02 showed reach 0.10 / NEVER from cache vs 3.77 / WORKED recomputed).
3. LIGHT 10-24 (above).

## Meaning
The theory does not hold on this data. The DL 693 crash state almost never coincides with a Flatbase entry. Where it does, real fills won 3 of 4 and the backtest R1 cohort won 5 of 6. B28's losses came in a long "BTC far below its high" stretch, not in crash hours, and 6 of 7 losers were outside the state. Only the backtest R2 read leans the predicted way (−0.45 vs +1.19). It fails confidence (CI −3.89 … +2.05, null p 0.29 after the family correction), its gain is one fill (LRC), and the real fills point the other way.

## Verdict
**No change. Nothing passes the locked bar** (R1 fails all four legs; R2 fails confidence on the backtest and every leg on real fills). R1 goes the opposite way from the prediction in both sources, so it is closed. **R2 observe line: not recommended.** The backtest produced 18 such fills in 12 episodes over 2.4 years, so a forward bar (N ≥ 15 on ≥ 8 episodes) would take years. If the operator wants it anyway, the frozen form is exactly R2 (DL 693 state ON in any of the 24 closed 1h bars before entry), judged on the locked expectancy bar with no re-fit. FB_CRASH stays rejected: it cuts 39 of 46 backtest winners, and all 18 B28 fills sit inside it. For Flatbase, the open problem is still the entry (losers reach a median +2.3 % and never near the TP), not the market-crash state.
