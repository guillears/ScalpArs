# EXHAUSTION EXPAND: more trades per day from the exhaustion short? (2026-11-18)

**Pre-registered:** `EXHAUSTION_EXPAND_2026-11-18_PREREG.md`, frozen 03:52 UTC before any result. A plumbing run used the seen blocks only. HOLDOUT-D (2023-H2) was read once, in the final run at 04:19 UTC.

The realisability check (section 0) was added afterwards at the coordinator's request. It is not part of the prereg.

Research only. Nothing in the bot changed and nothing was committed.

## 0. FIRST: is EXHAUSTION_SHORT realisable on the live flag? (coordinator check, added after the final run)

The shared episode lists (`episodes.pkl`, `episodes_meta.csv`) keep only spikes that were **verified AND later shortlisted** (`ever_seen`). Per episode I rebuilt from the stored segment arrays (`scripts/exh_expand_realis.py` → `data/ep_timing.csv`, 9,701 episodes):
- **State-ON time:** the first bar with 12 closes ≥ VWAP, volume ≥ 100× and ≥ 2 h. This is the coordinator's "flag-on" definition.
- **First shortlist time:** the first `seen` bar.
- **Flag-end time** (`off`).

Two definitions of "flag ON" matter here:
- **The engine's flag:** `services/frenzy.py::frenzy_flagged` = *verified ∧ ≤ 96 h since the spike*. It is known in real time from the spike bar onward.
- **The coordinator's "12 closes ≥ VWAP ∧ 100× ∧ 2 h":** this is the **state-ON condition**, the FRENZY *long* entry trigger. It is not the flag itself.

I report both.

**(1) Timing of the REF (R4 × capped exit EA) trades, 4,205 trades incl. HOLDOUT-D:**

| | share of trades | avg net of that slice |
|---|---|---|
| entered before the first shortlist | **1.7 %** | −0.48 % |
| entered after the live flag had ended (> off) | 2.8 % | +0.15 % |
| entered before state-ON | **70.3 %** (56 % in episodes whose state never turns on) | +0.38 % (vs +0.56 % after) |
| median entry | 3.1 h after the spike | shortlist median: at the spike (0 h) |

**(2) R4 restricted to what the live engine can know**

Entry ≥ first shortlist and ≤ flag end. The flag itself is real-time. Avg net %/trade at modelled slippage:

| version | /day | WR | avg | **D (clean)** | 23-H2 · 24-H1 · 24-H2 · 25-H1 · 25-H2 · 26-H1 · 26-H2 | best-5 % out | @0.20 flat |
|---|---|---|---|---|---|---|---|
| R4 as studied (list as is) | 3.40 | 51.8 % | +0.43 | +0.51 (310) | +0.51 · +0.48 · +0.39 · +0.22 · +0.49 · +0.11 · +0.85 | +0.19 | +0.14 |
| **(2) realisable: shortlisted, flag live** | **3.25** | 52.5 % | **+0.46** | **+0.59** | +0.59 · +0.47 · +0.46 · +0.21 · +0.55 · +0.13 · +0.84 | +0.22 | +0.16 |
| (2-literal) entry ≥ state-ON | 1.01 | 56.3 % | +0.55 | +0.94 | +0.94 · **−0.05** · +0.72 · +0.61 · +0.51 · +0.15 · +1.09 | +0.32 | +0.26 |
| (2-literal) ≥ state-ON ∧ shortlisted | 1.01 | 56.2 % | +0.54 | +0.87 | +0.87 · **−0.11** · +0.72 · +0.61 · +0.51 · +0.15 · +1.09 | +0.31 | +0.25 |
| **(3) ALL bar-rule spikes, no later selection** (9,959 spikes, 645 pairs; window spike → +72 h) | 3.34 | 51.8 % | +0.43 | +0.50 | +0.50 · +0.50 · +0.40 · +0.09 · +0.49 · +0.15 · +0.82 | +0.19 | +0.13 |

**Reading:**
- **R4 does NOT collapse** under the engine's real-time flag. Only 1.7 % of trades used the future shortlist, and they were losers (−0.48). Removing them and the after-flag trades *raises* the average (+0.46; D +0.59).
- **On ALL spikes, with no later-flag selection at all, R4 is unchanged** (+0.43, every half-year > 0). The survivorship in the list does not create the edge.
- **If the build gates on state-ON** (`in_state`, the long-side "FRENZY ON"), R4 keeps a higher average (+0.55) but **loses 70 % of its trades (1.0/day)** and turns 2024-H1 negative.
  - So the build must gate on `frenzy_flagged`, plus the short shortlist, NOT on `in_state`.
  - **Coordinator / builder: please confirm which gate the paper build uses.**

**(4) The same rule applied to the expansion families:** the ranking does not change. Full grids are in `_cells_realis_sl.csv`, `_cells_realis_state.csv`, `_cells_realis_state_sl.csv` and `_cells_allspikes.csv`.
- **Realisable (2):**
  - X1 7.7/day, +0.25, D +0.48, every half > 0, but best-5 % out −0.00 and @0.20 −0.05.
  - X3d +0.30, but 24-H2 / 25-H1 < 0.
  - X2 / X3a / X3c ≈ 0.
  - X4 unchanged (−0.10).
- **All spikes (3):**
  - X1 7.7/day, +0.24, D +0.45, every half > 0, best-5 % out −0.01, @0.20 −0.06.
- **Under state-ON only,** X1 passes 7 of 8 items (+0.31, 2.2/day) and fails only the family-wise null (p 0.64). That is a post-hoc slice, not a pass.
- **Nothing passes the full bar** under any realisability version.

## Question
EXHAUSTION_SHORT trades 3.4–3.7 times a day. Can we get many more trades per day from the same edge and keep a good win rate?

## Answer in plain English
1. **No expansion passes the pre-registered bar. The highest frequency at the bar is still EXHAUSTION_SHORT itself, ≈ 3.3–3.4 trades a day.**
2. **The clean holdout is good news for the existing rule.**
   - REF (EXHAUSTION_SHORT, exit EA) on never-seen 2023-H2: **+0.51 %/trade (310 trades)**.
   - Every one of 7 half-years is > 0, best-5 %-removed is +0.19, and it is still +0.14 at 0.20 % slippage.
   - It fails only items 5–6: it does **not** beat random entries in the same episode that pass the same filters (random +0.44 vs real +0.43).
   - **Meaning:** the money comes from the state (volume still high and spot share falling, inside a Frenzy episode), not from the RSI-cross moment.
3. **The obvious way to double the frequency, dropping the spot filter (X1),** gives 8.2/day with every half-year > 0 (D +0.40). But:
   - the average halves (+0.22 vs +0.43);
   - it fails best-5 %-removed (−0.04) and the Kelly floor (−0.001);
   - it is **negative at 0.20 % slippage** (−0.09);
   - the trades the spot filter blocks earn ≈ 0 in DESIGN.

   **The spot filter is doing real work in 2025–26** (DESIGN +0.09 without it vs +0.29 with it), even though it looked inverted in 2024-H1.
4. **Faster or alternative triggers add frequency but not edge:**
   - X2 5m RSI: 13/day, +0.03.
   - X3a BBRE: 11/day, +0.03.
   - X3c Stoch: 10/day, +0.04.
   - All three are ≈ 0 net and negative at 0.10 % slippage. X2 and X3c beat random only because random entries in those pools are negative.
   - **X3d (1h RSI cross)** is the best-quality expansion (+0.27, D +0.51) but adds only 2.1/day and has two negative half-years.
   - **X3b (volume-spike red candle)** has D +0.51 but loses to random by −0.21.
5. **The wider universe (X4)** loses in every block: −0.10 %/trade, D −0.17. Exhaustion shorts after a big move on non-Frenzy coins do not work.
6. **vol_decay curve (X5, descriptive):** lowering the cut buys trades at a steep price.
   - 0.75 → 6.8/day at +0.21.
   - 0.6366 → 8.2/day at +0.22.
   - 0.50 → 10.2/day at +0.17.
   - 0.40 → 11.9/day at +0.13 (all without the spot filter).

   Every step down is still > 0 in all halves at 0.40–0.50, but none survives 0.20 % slippage or best-5 %-removed.

## Method
- **HOLDOUT-D:**
  - 5m klines for 2023-05 → 10 for every USDT perp in the data.binance.vision listing (916 symbols, delisted coins included; 2023-11+ from the SPOT_SHARE_DEEP cache).
  - The validated walk (`study_frenzy_swing_short_walk.walk`, unchanged, T0 2023-05-01) gave **643 episodes on 181 pairs** (225 pairs had data).
  - Spot 15m and funding came from data.binance.vision.
  - **API weight used: 0.**
- **One build for every block** (`exh_expand_build.py`): continuous 5m per pair (D ∪ C ∪ U1 episodes).
  - Every eligible 5m bar with vol_decay ≥ 0.40.
  - Every non-Frenzy 15m mover bar with vd24 ≥ 0.6366.
  - Catalog signal definitions, ATR15 of the last closed 15m bar, Q5, spot_share_chg, and the 4 exits (TP maker ≥ 1 tick through, gap-aware stops, 24 h).
  - Lag-safe: every input closes ≤ the signal close; entry is the next 5m open.
- **Validation:**
  - On HUMA and ARKM the bar-level vd, spot_share_chg, RSI bit and ATR are identical to the SPOT_SHARE_DEEP bars (max diff 0).
  - REF on C + A + DESIGN + B reproduces the frozen rule: **N 3,895 vs 3,862 (+0.9 %), avg +0.427 vs +0.431**, and per block C +0.42 / A +0.45 / DESIGN +0.29 / B +0.85 vs +0.42 / +0.45 / +0.30 / +0.86.
- **Costs:** slippage max(0, −0.042 + 0.276·√(500 ÷ Q5)) on taker legs, fees 0.05 / 0.05 / maker 0.02, real funding (3,086 extra pair-months fetched for X4), flat 0.10 / 0.20 variants. One position per pair per cell.
- **Random entries:** 20 per trade from the same pair-episode (X4: same move segment) on bars passing the **same filters incl. the vd threshold and spot filter**, with the same exit and costs. p comes from 2,000 matched resamples; the family-wise test is a max-T over all 44 cells.
  - This is stricter than SPOT_SHARE_DEEP, whose random pool did not apply the vd cut. That is why REF beat random there (+1.33) and not here.
- **Kelly after daily clustering:** Wilson floor on n = distinct entry days, bet-form f, size ÷ p90 entries per day, ¼ of that.

## Per-period results (EA exit; avg net %/trade at modelled slippage; D = clean)

| family | /day | WR / BE | **D** | C | A | DESIGN | B | worst half | best-5 % out | @0.20 | items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **REF** (EXHAUSTION_SHORT) | 3.4 | 51.8 / 47.0 | **+0.51** | +0.42 | +0.45 | +0.29 | +0.85 | +0.11 | +0.19 | +0.14 | 6/8 (fails random, fw) |
| X1 no spot | 8.2 | 49.4 / 47.0 | **+0.40** | +0.50 | +0.34 | +0.09 | +0.34 | +0.07 | −0.04 | −0.09 | 4/8 |
| X2 5m RSI | 13.2 | 46.1 / 45.8 | +0.13 | +0.22 | +0.16 | −0.09 | +0.19 | −0.22 | −0.23 | −0.28 | 3/8 |
| X3a BBRE | 11.1 | 46.7 / 46.4 | +0.08 | +0.19 | +0.06 | −0.09 | +0.28 | −0.10 | −0.23 | −0.28 | 1/8 |
| X3b VSW red | 3.0 | 48.4 / 46.1 | +0.51 | +0.42 | +0.20 | +0.13 | +0.26 | −0.04 | −0.04 | −0.10 | 2/8 |
| X3c Stoch | 9.9 | 46.7 / 46.3 | +0.05 | +0.04 | +0.14 | −0.05 | +0.27 | −0.07 | −0.22 | −0.27 | 3/8 |
| X3d 1h RSI | 2.1 | 51.4 / 48.6 | +0.51 | +0.69 | +0.04 | +0.22 | +0.27 | −0.09 | +0.02 | −0.03 | 4/8 |
| X4 non-Frenzy movers | 9.1 | 40.8 / 42.0 | **−0.17** | −0.08 | −0.02 | −0.11 | −0.16 | −0.17 | −0.37 | −0.42 | 0/8 |

- **Other exits (X6):** EB (TP cap 3 %), EC (3/3) and ED (5/5) never rescue a family.
  - EC kills every family: REF +0.12, X1 +0.03.
  - ED ≈ EA.
  - EB lifts the win rate to 58–64 % but the average halves.
- **Full 44-cell tables:** T1 – T1c below and `EXHAUSTION_EXPAND_2026-11-18_cells.csv`.

## The FREQUENCY answer
- **Pre-registered combination:** no X1–X4 cell passes, so the greedy set is **empty**. The frequency at the bar stays **REF ≈ 3.4/day** (3.25/day on the realisable flag).
- **REF sized at the pre-registered ¼ Kelly after DAILY clustering:**
  - Full-Kelly f = +0.042 at a 49.2 % WR floor on 1,012 entry days; the p90 is 8 entries a day.
  - Size **0.031× ($31 per trade on $1,000)**.
  - 2023-07 → 2026-11: **+0.045 %/day**, worst day −1.07 %, worst week −2.87 %, max DD −5.9 %, $1,000 → $1,751.
  - Overlap with Flatbase: 0 trades.
  - This sizing is far more conservative than SPOT_SHARE_DEEP's $190, which divided by the p90 *hourly* cluster and used n = trades.
- **Post-hoc unions (descriptive only, NOT a pass), at REF's per-trade size so the dollars per trade are equal:**

  | union | /day | avg | D | every half > 0 | %/day at $31 | max DD | own Kelly |
  |---|---|---|---|---|---|---|---|
  | REF alone | 3.4 | +0.43 | +0.51 | ✓ | +0.045 | −5.9 % | +0.042 |
  | X1 (= REF + no-spot + spot-blocked) | 8.2 | +0.22 | +0.40 | ✓ | +0.053 | −6.9 % | −0.001 → size 0 |
  | REF + X3d | 5.1 | +0.36 | +0.50 | ✓ | +0.058 | −5.5 % | +0.028 |
  | REF + X3b + X3d | 7.5 | +0.28 | +0.43 | ✓ (25-H1 +0.06, 26-H1 +0.04) | +0.064 | −9.0 % | +0.012 |

  - **The most promising frequency add-on is REF + X3d (1h RSI cross):** +50 % trades, average still +0.36, D +0.50. But X3d alone fails 4 items and this union was picked after reading D.
  - **Overlap with EXHAUSTION_SHORT:** the X1 union contains every REF trade by construction (REF ⊂ X1). REF + X3d: 4,469 of 6,364 trades sit within ±1 h of a REF trade on the same pair (the pair-busy rule removes duplicates). Flatbase overlap is 0–1 trades.

## Charts
- `EXHAUSTION_EXPAND_2026-11-18_frontier.png`:
  - **Left:** trades/day vs HOLDOUT-D edge for all 32 non-descriptive cells.
  - **Right:** the X5 vol_decay curve.
- `EXHAUSTION_EXPAND_2026-11-18_events.png`: REF + the 3 best D cells (X3d-ED, X3b-EA, X3d-EA), real vs matched random.
  - **REF's random-in-same-state entries drift as well as or better than the RSI-timed ones** (+24 h: real +1.46 vs random +1.91).
  - X3d / X3b enter after a sharp drop (−1 h −10.9 %), which is a different, later entry.

## HUMA / BLESS 2026-11-15 → 17
- **REF-EA:** HUMA 11-16 17:30 SL −5.28. That is its only trade (BLESS has no spot market, so it is unscored).
- **X1-EA:** BLESS 09:45 SL −5.10, HUMA 17:30 SL −5.28, BLESS 17:45 SL −5.10. Total **−15.5 %**.
- **X3b-EA:** BLESS 09:45 SL −5.10, BLESS 11-17 03:45 TP +4.93.
- X3d: no trades.
- Dropping the spot filter would have added two more full stops on BLESS.

## What it means
- The exhaustion edge is a **state edge**: inside a Frenzy episode, while the 1h volume is still ≥ 64 % of its peak and spot's share of volume is falling, shorts make money with a 5 % / 5 % capped exit. The RSI cross mainly rations entries (one position per pair).
- Faster triggers (5m, Stoch, BBRE) only fire more often inside the same state and add trades worth ≈ 0. Looser states (no spot filter, lower vd) add trades worth about half as much. The edge is not in more signals; it is in the state.
- More frequency at the bar therefore needs more **states** (more Frenzy coins / episodes), not more triggers. The wider mover universe (X4) shows that the state does not transfer to non-Frenzy coins.

## Caveats
1. Every pass item is computed at the modelled slippage, which is ≈ 0 at $500. Live Frenzy fills had a median of +0.06 %.
2. **The random-entry test is stricter than before** (same vd + spot filter). REF failing it is a reinterpretation, not a refutation: the state is the edge.
3. **X4 funding:** 3,086 pair-months were fetched. The all-spikes rebuild uses the funding penalty for pair-months that were not fetched (conservative).
4. **The unions and the "best 3" were picked after D was read.** Apply the 30–50 % haircut. Only REF's numbers are pre-registered and clean.
5. **Kelly after daily clustering is very conservative** (n = days, ÷ p90 per day), hence $31 per trade.
6. **Realisability:** the build MUST gate on `frenzy_flagged` (verified ∧ ≤ 96 h) plus the short shortlist, NOT on state-ON. Otherwise frequency falls to ~1/day.

## Verdict
- **No expansion is buildable:** X1 / X2 / X3a–d / X4 are **NOT PROVEN**. X4 is refuted, and X2 / X3a / X3c are ≈ zero-edge.
- **EXHAUSTION_SHORT itself:** HOLDOUT-D (clean) +0.51, realisable on the live flag (+0.46 at 3.25/day), robust to all-spike selection. **Keep it on paper as is.**

## Next step
1. Confirm the paper build gates on `frenzy_flagged` + shortlist (not `in_state`). A realisability unit test for that should go into the builder's tests (another agent owns `tests/`).
2. Pre-register **REF + X3d (1h RSI cross)** as an OBSERVE line on paper. It is the one expansion that keeps the average (+0.36) at +50 % trades. Freeze its revert gate before data arrives.
3. Pre-register a **"state-only" short:** enter on the first 15m close of each episode where vd ≥ 0.6366 ∧ spot share falling, with no trigger. Random entries in that state matched REF in this study, so a state entry may be as good and more frequent per episode (multiple positions per pair would need a sizing study).

## Files
- **Report:** `reports/EXHAUSTION_EXPAND_2026-11-18.md`, `_PREREG.md`, `_cells.csv` (+ `_cells_realis_{sl,state,state_sl}.csv`, `_cells_allspikes.csv`, `_cells_plumbing.csv`), `_events.png`, `_frontier.png`, `_tables.md`.
- **Scripts:** `scripts/exh_expand_data.py`, `_build.py`, `_eval.py`, `_combo.py`, `_event.py`, `_report.py`, `_realis.py`, `_realis_share.py`.
- **Data:** `reports/EXHAUSTION_EXPAND_data/` (episodesD.pkl, episodes_meta_D.csv, ep_timing.csv, allspk_meta.csv, rows/, all.pkl, eval*.pkl, combo.pkl, event.pkl).

---

# Tables
## T1. Every cell — avg net %/trade at modelled slippage ($500), per block (HOLDOUT-D = the clean test)

| cell | N | /day | WR | BE WR | avg win / loss | **D (clean)** N · avg | C | A | DESIGN | B | pooled | flat 0.10 / 0.20 | best-5 % out | random diff (p) | p_fw | Kelly f | items | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| X1|EA | 10,094 | 8.2 | 49.4 | 47.0 | +4.81 / −4.26 | **634 · +0.40** | +0.50 | +0.34 | +0.09 | +0.34 | +0.21 | +0.06 / -0.09 | -0.04 | +0.10 (0.004) | 0.194 | -0.001 | 4/8 | fail |
| X1|EB | 10,143 | 8.2 | 61.2 | 59.3 | +2.89 / −4.22 | **638 · +0.28** | +0.35 | +0.19 | +0.05 | +0.20 | +0.14 | -0.00 / -0.14 | -0.01 | +0.06 (0.019) | 0.653 | -0.012 | 4/8 | fail |
| X1|EC | 10,252 | 8.3 | 52.2 | 51.8 | +2.90 / −3.11 | **641 · +0.25** | +0.26 | +0.03 | -0.02 | -0.04 | +0.03 | -0.12 / -0.27 | -0.13 | +0.02 (0.259) | 1.000 | -0.041 | 1/8 | fail |
| X1|ED | 9,912 | 8.0 | 53.5 | 51.5 | +4.79 / −5.09 | **621 · +0.32** | +0.39 | +0.42 | +0.06 | +0.36 | +0.19 | +0.05 / -0.10 | -0.06 | +0.04 (0.160) | 0.999 | -0.009 | 2/8 | fail |
| X2|EA | 16,353 | 13.2 | 46.1 | 45.8 | +4.81 / −4.06 | **1175 · +0.13** | +0.22 | +0.16 | -0.09 | +0.18 | +0.03 | -0.13 / -0.28 | -0.23 | +0.15 (0.000) | 0.000 | -0.038 | 3/8 | fail |
| X2|EB | 16,480 | 13.3 | 57.6 | 58.2 | +2.89 / −4.02 | **1179 · +0.06** | +0.06 | +0.03 | -0.13 | +0.12 | -0.04 | -0.18 / -0.33 | -0.20 | +0.08 (0.000) | 0.025 | -0.071 | 3/8 | fail |
| X2|EC | 17,127 | 13.9 | 50.5 | 51.8 | +2.90 / −3.12 | **1197 · -0.00** | +0.04 | +0.02 | -0.15 | +0.01 | -0.08 | -0.23 / -0.38 | -0.24 | +0.07 (0.001) | 0.013 | -0.076 | 2/8 | fail |
| X2|ED | 15,482 | 12.5 | 51.6 | 51.5 | +4.82 / −5.12 | **1055 · +0.13** | +0.15 | +0.17 | -0.12 | +0.19 | +0.00 | -0.15 / -0.30 | -0.26 | +0.13 (0.000) | 0.003 | -0.049 | 3/8 | fail |
| X3a|EA | 13,721 | 11.1 | 46.7 | 46.4 | +4.81 / −4.16 | **987 · +0.08** | +0.19 | +0.06 | -0.08 | +0.28 | +0.03 | -0.12 / -0.28 | -0.23 | +0.03 (0.157) | 0.999 | -0.038 | 1/8 | fail |
| X3a|EB | 13,744 | 11.1 | 58.3 | 58.6 | +2.89 / −4.11 | **990 · +0.01** | +0.08 | -0.02 | -0.11 | +0.16 | -0.03 | -0.17 / -0.31 | -0.18 | -0.01 (0.660) | 1.000 | -0.066 | 1/8 | fail |
| X3a|EC | 13,813 | 11.2 | 50.8 | 51.8 | +2.90 / −3.11 | **988 · -0.01** | +0.09 | -0.05 | -0.11 | +0.00 | -0.06 | -0.21 / -0.35 | -0.21 | -0.02 (0.840) | 1.000 | -0.069 | 0/8 | fail |
| X3a|ED | 13,399 | 10.8 | 51.8 | 51.5 | +4.79 / −5.09 | **944 · +0.12** | +0.16 | +0.12 | -0.10 | +0.29 | +0.03 | -0.12 / -0.27 | -0.23 | +0.02 (0.302) | 1.000 | -0.044 | 1/8 | fail |
| X3b|EA | 3,760 | 3.0 | 48.4 | 46.1 | +4.83 / −4.13 | **277 · +0.51** | +0.42 | +0.20 | +0.13 | +0.26 | +0.21 | +0.05 / -0.10 | -0.04 | -0.21 (1.000) | 1.000 | -0.005 | 2/8 | fail |
| X3b|EB | 3,802 | 3.1 | 59.7 | 58.5 | +2.91 / −4.11 | **287 · +0.33** | +0.38 | +0.14 | -0.02 | +0.18 | +0.08 | -0.06 / -0.20 | -0.07 | -0.16 (0.999) | 1.000 | -0.033 | 1/8 | fail |
| X3b|EC | 3,803 | 3.1 | 51.7 | 51.6 | +2.91 / −3.10 | **286 · +0.01** | +0.31 | +0.20 | -0.07 | +0.05 | +0.01 | -0.14 / -0.29 | -0.14 | -0.12 (0.998) | 1.000 | -0.049 | 1/8 | fail |
| X3b|ED | 3,747 | 3.0 | 53.2 | 51.3 | +4.82 / −5.06 | **275 · +0.26** | +0.41 | +0.47 | +0.10 | +0.20 | +0.19 | +0.04 / -0.11 | -0.06 | -0.34 (1.000) | 1.000 | -0.014 | 2/8 | fail |
| X3c|EA | 12,224 | 9.9 | 46.7 | 46.3 | +4.83 / −4.16 | **847 · +0.05** | +0.04 | +0.14 | -0.05 | +0.27 | +0.04 | -0.11 / -0.27 | -0.22 | +0.18 (0.000) | 0.000 | -0.036 | 3/8 | fail |
| X3c|EB | 12,323 | 10.0 | 58.7 | 58.6 | +2.90 / −4.11 | **854 · -0.03** | -0.07 | -0.05 | -0.03 | +0.20 | +0.00 | -0.14 / -0.28 | -0.15 | +0.12 (0.000) | 0.001 | -0.057 | 2/8 | fail |
| X3c|EC | 12,398 | 10.0 | 51.0 | 51.7 | +2.90 / −3.11 | **853 · -0.07** | -0.03 | -0.07 | -0.08 | +0.08 | -0.04 | -0.19 / -0.34 | -0.20 | +0.10 (0.000) | 0.001 | -0.065 | 2/8 | fail |
| X3c|ED | 11,886 | 9.6 | 51.6 | 51.5 | +4.81 / −5.11 | **806 · +0.03** | -0.10 | +0.10 | -0.07 | +0.30 | +0.01 | -0.14 / -0.29 | -0.25 | +0.16 (0.000) | 0.001 | -0.047 | 3/8 | fail |
| X3d|EA | 2,589 | 2.1 | 51.4 | 48.6 | +4.85 / −4.58 | **159 · +0.51** | +0.68 | +0.04 | +0.22 | +0.27 | +0.27 | +0.12 / -0.03 | +0.02 | +0.11 (0.057) | 0.942 | +0.002 | 4/8 | fail |
| X3d|EB | 2,589 | 2.1 | 63.7 | 61.0 | +2.92 / −4.57 | **159 · +0.39** | +0.25 | +0.09 | +0.17 | +0.25 | +0.20 | +0.07 / -0.07 | +0.06 | +0.12 (0.019) | 0.579 | +0.000 | 5/8 | fail |
| X3d|EC | 2,589 | 2.1 | 53.5 | 51.5 | +2.92 / −3.10 | **159 · +0.34** | +0.10 | +0.27 | +0.13 | +0.01 | +0.12 | -0.02 / -0.17 | -0.03 | +0.13 (0.003) | 0.122 | -0.014 | 3/8 | fail |
| X3d|ED | 2,584 | 2.1 | 53.6 | 51.1 | +4.83 / −5.05 | **159 · +0.57** | +0.62 | -0.03 | +0.21 | +0.23 | +0.25 | +0.10 / -0.04 | +0.00 | +0.05 (0.270) | 1.000 | -0.004 | 3/8 | fail |
| X4|EA | 11,226 | 9.1 | 40.8 | 42.0 | +4.76 / −3.45 | **860 · -0.17** | -0.08 | -0.02 | -0.11 | -0.16 | -0.10 | -0.26 / -0.42 | -0.37 | +0.02 (0.252) | 1.000 | -0.061 | 0/8 | fail |
| X4|EB | 11,253 | 9.1 | 52.4 | 53.8 | +2.92 / −3.40 | **862 · -0.23** | -0.00 | +0.01 | -0.09 | -0.28 | -0.09 | -0.23 / -0.38 | -0.25 | -0.03 (0.820) | 1.000 | -0.082 | 0/8 | fail |
| X4|EC | 11,226 | 9.1 | 49.3 | 51.5 | +2.92 / −3.10 | **852 · -0.32** | +0.03 | -0.03 | -0.14 | -0.38 | -0.14 | -0.29 / -0.44 | -0.30 | -0.06 (0.992) | 1.000 | -0.097 | 0/8 | fail |
| X4|ED | 10,570 | 8.6 | 50.1 | 51.3 | +4.74 / −5.00 | **789 · -0.07** | -0.08 | -0.01 | -0.16 | -0.14 | -0.12 | -0.27 / -0.42 | -0.39 | +0.01 (0.400) | 1.000 | -0.075 | 0/8 | fail |
| REF|EA | 4,205 | 3.4 | 51.8 | 47.0 | +4.77 / −4.23 | **310 · +0.51** | +0.42 | +0.45 | +0.29 | +0.85 | +0.43 | +0.28 / +0.14 | +0.19 | -0.01 (0.530) | 1.000 | +0.042 | 6/8 | fail |
| REF|EB | 4,225 | 3.4 | 63.1 | 59.3 | +2.87 / −4.18 | **312 · +0.27** | +0.21 | +0.20 | +0.21 | +0.54 | +0.27 | +0.13 / -0.01 | +0.13 | -0.04 (0.816) | 1.000 | +0.031 | 5/8 | fail |
| REF|EC | 4,271 | 3.5 | 54.0 | 52.0 | +2.89 / −3.12 | **314 · +0.22** | +0.17 | +0.07 | +0.07 | +0.24 | +0.12 | -0.02 / -0.17 | -0.03 | -0.06 (0.920) | 1.000 | -0.012 | 2/8 | fail |
| REF|ED | 4,131 | 3.3 | 56.4 | 51.8 | +4.75 / −5.11 | **304 · +0.41** | +0.28 | +0.63 | +0.31 | +0.87 | +0.45 | +0.30 / +0.16 | +0.21 | -0.03 (0.705) | 1.000 | +0.041 | 6/8 | fail |
| X5-0.40|EA | 14,695 | 11.9 | 48.0 | 46.5 | +4.79 / −4.16 | **1061 · +0.19** | +0.26 | +0.20 | +0.06 | +0.22 | +0.13 | -0.02 / -0.17 | -0.12 | +0.12 (0.000) | 0.011 | -0.017 | 5/8 | fail |
| X5-0.40|EB | 14,797 | 12.0 | 60.0 | 58.8 | +2.89 / −4.12 | **1064 · +0.13** | +0.18 | +0.16 | +0.05 | +0.09 | +0.09 | -0.05 / -0.19 | -0.07 | +0.11 (0.000) | 0.001 | -0.028 | 5/8 | fail |
| X5-0.40|EC | 15,063 | 12.2 | 52.1 | 51.8 | +2.89 / −3.11 | **1070 · +0.07** | +0.14 | +0.06 | +0.01 | -0.08 | +0.02 | -0.13 / -0.28 | -0.14 | +0.07 (0.002) | 0.054 | -0.043 | 2/8 | fail |
| X5-0.40|ED | 14,183 | 11.5 | 53.0 | 51.6 | +4.77 / −5.09 | **990 · +0.11** | +0.27 | +0.24 | +0.06 | +0.26 | +0.14 | -0.01 / -0.16 | -0.12 | +0.11 (0.002) | 0.059 | -0.021 | 4/8 | fail |
| X5-0.50|EA | 12,609 | 10.2 | 48.7 | 46.8 | +4.80 / −4.22 | **857 · +0.28** | +0.39 | +0.29 | +0.08 | +0.22 | +0.17 | +0.02 / -0.14 | -0.09 | +0.12 (0.001) | 0.011 | -0.010 | 5/8 | fail |
| X5-0.50|EB | 12,681 | 10.3 | 60.7 | 59.1 | +2.89 / −4.18 | **861 · +0.20** | +0.29 | +0.19 | +0.06 | +0.08 | +0.11 | -0.03 / -0.17 | -0.04 | +0.09 (0.001) | 0.028 | -0.020 | 5/8 | fail |
| X5-0.50|EC | 12,873 | 10.4 | 52.3 | 51.8 | +2.90 / −3.11 | **864 · +0.18** | +0.19 | +0.10 | +0.00 | -0.08 | +0.03 | -0.12 / -0.27 | -0.12 | +0.07 (0.002) | 0.077 | -0.040 | 2/8 | fail |
| X5-0.50|ED | 12,270 | 9.9 | 53.1 | 51.6 | +4.78 / −5.10 | **819 · +0.16** | +0.33 | +0.32 | +0.06 | +0.24 | +0.15 | +0.00 / -0.15 | -0.10 | +0.08 (0.019) | 0.587 | -0.018 | 3/8 | fail |
| X5-0.75|EA | 8,352 | 6.8 | 49.4 | 47.0 | +4.81 / −4.27 | **511 · +0.41** | +0.47 | +0.33 | +0.11 | +0.30 | +0.21 | +0.06 / -0.09 | -0.04 | -0.01 (0.561) | 1.000 | -0.002 | 3/8 | fail |
| X5-0.75|EB | 8,387 | 6.8 | 61.2 | 59.4 | +2.89 / −4.23 | **515 · +0.23** | +0.32 | +0.16 | +0.07 | +0.18 | +0.13 | -0.01 / -0.15 | -0.02 | +0.00 (0.440) | 1.000 | -0.015 | 3/8 | fail |
| X5-0.75|EC | 8,449 | 6.8 | 52.0 | 51.8 | +2.90 / −3.11 | **518 · +0.17** | +0.26 | +0.01 | -0.02 | -0.07 | +0.02 | -0.13 / -0.28 | -0.14 | -0.06 (0.969) | 1.000 | -0.045 | 1/8 | fail |
| X5-0.75|ED | 8,252 | 6.7 | 53.6 | 51.5 | +4.79 / −5.09 | **505 · +0.35** | +0.40 | +0.35 | +0.10 | +0.30 | +0.20 | +0.06 / -0.09 | -0.05 | -0.05 (0.870) | 1.000 | -0.008 | 3/8 | fail |

### T1b. Half-years (avg net, modelled slippage; N in brackets)

| cell | 23-H2 | 24-H1 | 24-H2 | 25-H1 | 25-H2 | 26-H1 | 26-H2 |
|---|---|---|---|---|---|---|---|
| X1|EA | +0.40 (634) | +0.52 (1038) | +0.31 (931) | +0.07 (1052) | +0.09 (2433) | +0.09 (2256) | +0.34 (1750) |
| X1|EB | +0.28 (638) | +0.37 (1040) | +0.17 (931) | +0.11 (1053) | +0.02 (2445) | +0.06 (2271) | +0.20 (1765) |
| X1|EC | +0.25 (641) | +0.28 (1055) | -0.01 (937) | +0.05 (1061) | -0.06 (2468) | +0.00 (2297) | -0.04 (1793) |
| X1|ED | +0.32 (621) | +0.42 (1007) | +0.38 (904) | -0.03 (1027) | +0.04 (2405) | +0.12 (2217) | +0.36 (1731) |
| X2|EA | +0.13 (1175) | +0.23 (1775) | +0.14 (1529) | -0.04 (1853) | +0.01 (3870) | -0.22 (3498) | +0.18 (2653) |
| X2|EB | +0.06 (1179) | +0.05 (1777) | +0.04 (1537) | -0.09 (1867) | -0.10 (3906) | -0.18 (3531) | +0.12 (2683) |
| X2|EC | -0.00 (1197) | +0.04 (1824) | +0.01 (1570) | -0.12 (1947) | -0.10 (4062) | -0.22 (3727) | +0.01 (2800) |
| X2|ED | +0.13 (1055) | +0.19 (1633) | +0.12 (1387) | -0.06 (1738) | +0.00 (3734) | -0.28 (3365) | +0.19 (2570) |
| X3a|EA | +0.08 (987) | +0.21 (1522) | +0.04 (1302) | -0.06 (1605) | -0.10 (3239) | -0.08 (2861) | +0.28 (2205) |
| X3a|EB | +0.01 (990) | +0.10 (1523) | -0.06 (1307) | -0.06 (1608) | -0.14 (3242) | -0.10 (2866) | +0.16 (2208) |
| X3a|EC | -0.01 (988) | +0.12 (1528) | -0.10 (1310) | -0.06 (1613) | -0.17 (3255) | -0.07 (2885) | +0.00 (2234) |
| X3a|ED | +0.12 (944) | +0.21 (1486) | +0.05 (1244) | -0.10 (1558) | -0.09 (3195) | -0.11 (2788) | +0.29 (2184) |
| X3b|EA | +0.51 (277) | +0.43 (353) | +0.16 (297) | -0.01 (457) | +0.33 (987) | -0.04 (803) | +0.26 (586) |
| X3b|EB | +0.33 (287) | +0.39 (358) | +0.10 (304) | -0.04 (464) | +0.15 (996) | -0.23 (806) | +0.18 (587) |
| X3b|EC | +0.01 (286) | +0.34 (358) | +0.15 (304) | +0.04 (464) | +0.02 (996) | -0.25 (807) | +0.05 (588) |
| X3b|ED | +0.26 (275) | +0.48 (350) | +0.39 (296) | -0.03 (455) | +0.28 (986) | -0.03 (801) | +0.20 (584) |
| X3c|EA | +0.05 (847) | +0.08 (1388) | +0.10 (1166) | -0.02 (1306) | -0.07 (2797) | -0.04 (2647) | +0.27 (2073) |
| X3c|EB | -0.03 (854) | -0.06 (1397) | -0.06 (1173) | +0.05 (1311) | -0.08 (2816) | -0.03 (2676) | +0.20 (2096) |
| X3c|EC | -0.07 (853) | -0.00 (1403) | -0.10 (1173) | -0.07 (1319) | -0.15 (2830) | -0.01 (2701) | +0.08 (2119) |
| X3c|ED | +0.03 (806) | -0.02 (1333) | +0.02 (1103) | -0.11 (1265) | -0.07 (2743) | -0.05 (2595) | +0.30 (2041) |
| X3d|EA | +0.51 (159) | +0.72 (225) | -0.09 (180) | -0.01 (215) | +0.39 (625) | +0.12 (592) | +0.27 (593) |
| X3d|EB | +0.39 (159) | +0.31 (225) | -0.01 (180) | -0.27 (215) | +0.31 (625) | +0.18 (592) | +0.25 (593) |
| X3d|EC | +0.34 (159) | +0.23 (225) | +0.13 (180) | -0.14 (215) | +0.22 (625) | +0.13 (592) | +0.01 (593) |
| X3d|ED | +0.57 (159) | +0.70 (225) | -0.21 (179) | +0.08 (214) | +0.35 (624) | +0.13 (591) | +0.23 (592) |
| X4|EA | -0.17 (860) | -0.10 (1505) | +0.00 (1733) | -0.14 (2296) | -0.12 (2382) | -0.03 (1541) | -0.16 (909) |
| X4|EB | -0.23 (862) | -0.03 (1505) | +0.04 (1735) | -0.13 (2301) | -0.11 (2390) | +0.00 (1547) | -0.28 (913) |
| X4|EC | -0.32 (852) | -0.01 (1482) | -0.01 (1727) | -0.18 (2288) | -0.13 (2400) | -0.11 (1566) | -0.38 (911) |
| X4|ED | -0.07 (789) | -0.10 (1376) | +0.01 (1627) | -0.25 (2157) | -0.17 (2310) | -0.01 (1460) | -0.14 (851) |
| REF|EA | +0.51 (310) | +0.48 (483) | +0.39 (477) | +0.22 (456) | +0.49 (923) | +0.11 (863) | +0.85 (693) |
| REF|EB | +0.27 (312) | +0.26 (483) | +0.15 (477) | +0.23 (456) | +0.34 (928) | +0.06 (870) | +0.54 (699) |
| REF|EC | +0.22 (314) | +0.22 (490) | +0.01 (478) | +0.14 (461) | +0.13 (942) | -0.02 (876) | +0.24 (710) |
| REF|ED | +0.41 (304) | +0.37 (472) | +0.56 (471) | +0.13 (449) | +0.46 (908) | +0.26 (844) | +0.87 (683) |
| X5-0.40|EA | +0.19 (1061) | +0.28 (1633) | +0.17 (1376) | +0.07 (1669) | +0.04 (3396) | +0.08 (3198) | +0.22 (2362) |
| X5-0.40|EB | +0.13 (1064) | +0.20 (1636) | +0.14 (1383) | +0.10 (1675) | +0.01 (3417) | +0.06 (3234) | +0.09 (2388) |
| X5-0.40|EC | +0.07 (1070) | +0.15 (1678) | +0.05 (1392) | +0.06 (1709) | -0.03 (3474) | +0.02 (3297) | -0.08 (2443) |
| X5-0.40|ED | +0.11 (990) | +0.30 (1553) | +0.19 (1296) | +0.06 (1601) | +0.02 (3319) | +0.11 (3109) | +0.26 (2315) |
| X5-0.50|EA | +0.28 (857) | +0.40 (1330) | +0.27 (1188) | +0.09 (1396) | +0.08 (2964) | +0.07 (2785) | +0.22 (2089) |
| X5-0.50|EB | +0.20 (861) | +0.30 (1333) | +0.18 (1192) | +0.13 (1398) | +0.03 (2981) | +0.05 (2810) | +0.08 (2106) |
| X5-0.50|EC | +0.18 (864) | +0.21 (1363) | +0.07 (1198) | +0.06 (1420) | -0.03 (3022) | +0.02 (2854) | -0.08 (2152) |
| X5-0.50|ED | +0.16 (819) | +0.36 (1285) | +0.28 (1131) | -0.00 (1352) | +0.07 (2910) | +0.09 (2719) | +0.24 (2054) |
| X5-0.75|EA | +0.41 (511) | +0.50 (841) | +0.29 (755) | +0.09 (869) | +0.10 (2076) | +0.12 (1854) | +0.30 (1446) |
| X5-0.75|EB | +0.23 (515) | +0.33 (843) | +0.14 (755) | +0.17 (870) | +0.05 (2084) | +0.04 (1864) | +0.18 (1456) |
| X5-0.75|EC | +0.17 (518) | +0.27 (849) | -0.02 (757) | +0.10 (875) | -0.05 (2099) | -0.04 (1880) | -0.07 (1471) |
| X5-0.75|ED | +0.35 (505) | +0.44 (825) | +0.31 (745) | +0.01 (853) | +0.08 (2061) | +0.16 (1831) | +0.30 (1432) |

### T1c. The 8-item bar grid (✓ / ✗) + concentration detail

| cell | 1 D>0 | 2 halves | 3 best-5 % | 4 conc | 5 random | 6 family-wise | 7 Kelly | 8 @0.20 | top pair (share) | top day share | WR floor (days n) | p90 entries/day |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| X1|EA | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ARPAUSDT (5.3 %) | 3.6 % | 46.9 % (1152) | 17 |
| X1|EB | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ARPAUSDT (4.4 %) | 4.3 % | 58.9 % (1152) | 18 |
| X1|EC | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | TUSDT (19.9 %) | 13.3 % | 49.8 % (1152) | 18 |
| X1|ED | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ARPAUSDT (6.8 %) | 4.3 % | 51.1 % (1152) | 17 |
| X2|EA | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ARPAUSDT (16.6 %) | 17.6 % | 43.7 % (1188) | 27 |
| X2|EB | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | HEMIUSDT ( %) |  % | 55.2 % (1188) | 27 |
| X2|EC | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | FORMUSDT ( %) |  % | 48.1 % (1187) | 28 |
| X2|ED | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ARKMUSDT (225.2 %) | 213.2 % | 49.2 % (1187) | 25 |
| X3a|EA | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ARPAUSDT (24.6 %) | 15.8 % | 44.3 % (1192) | 22 |
| X3a|EB | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ARPAUSDT ( %) |  % | 55.9 % (1192) | 22 |
| X3a|EC | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ARPAUSDT ( %) |  % | 48.4 % (1192) | 22 |
| X3a|ED | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ARPAUSDT (29.5 %) | 20.5 % | 49.4 % (1192) | 22 |
| X3b|EA | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | FOLKSUSDT (7.1 %) | 4.0 % | 45.8 % (1019) | 7 |
| X3b|EB | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | UAIUSDT (11.0 %) | 6.8 % | 57.2 % (1019) | 7 |
| X3b|EC | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | DARUSDT (66.9 %) | 46.0 % | 49.2 % (1019) | 7 |
| X3b|ED | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | TRBUSDT (7.9 %) | 4.2 % | 50.6 % (1019) | 7 |
| X3c|EA | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ARPAUSDT (20.1 %) | 11.7 % | 44.3 % (1167) | 20 |
| X3c|EB | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ARPAUSDT (364.1 %) | 293.3 % | 56.3 % (1167) | 21 |
| X3c|EC | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ARPAUSDT ( %) |  % | 48.6 % (1167) | 21 |
| X3c|ED | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ARPAUSDT (63.3 %) | 36.3 % | 49.2 % (1167) | 20 |
| X3d|EA | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | GPSUSDT (5.0 %) | 4.5 % | 48.7 % (892) | 6 |
| X3d|EB | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | GPSUSDT (5.6 %) | 3.9 % | 61.0 % (892) | 6 |
| X3d|EC | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | PORT3USDT (6.4 %) | 6.4 % | 50.8 % (892) | 6 |
| X3d|ED | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | BANANAS31USDT (5.3 %) | 4.5 % | 50.9 % (892) | 6 |
| X4|EA | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | PIEVERSEUSDT ( %) |  % | 38.5 % (1149) | 20 |
| X4|EB | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | 1000SATSUSDT ( %) |  % | 50.0 % (1149) | 20 |
| X4|EC | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | 1000SATSUSDT ( %) |  % | 46.8 % (1149) | 20 |
| X4|ED | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | PIEVERSEUSDT ( %) |  % | 47.7 % (1149) | 19 |
| REF|EA | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ARPAUSDT (3.5 %) | 2.4 % | 49.2 % (1012) | 8 |
| REF|EB | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | BROCCOLI714USDT (3.0 %) | 3.2 % | 60.5 % (1012) | 9 |
| REF|EC | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | TUSDT (6.4 %) | 5.0 % | 51.4 % (1012) | 9 |
| REF|ED | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ARPAUSDT (4.2 %) | 2.7 % | 53.8 % (1012) | 8 |
| X5-0.40|EA | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ARPAUSDT (7.1 %) | 4.1 % | 45.6 % (1193) | 24 |
| X5-0.40|EB | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | TUSDT (6.0 %) | 5.0 % | 57.6 % (1193) | 24 |
| X5-0.40|EC | ✓ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | TUSDT (29.5 %) | 15.2 % | 49.8 % (1193) | 24 |
| X5-0.40|ED | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ARPAUSDT (7.8 %) | 4.8 % | 50.6 % (1191) | 23 |
| X5-0.50|EA | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ARPAUSDT (6.3 %) | 3.8 % | 46.3 % (1179) | 21 |
| X5-0.50|EB | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ARPAUSDT (5.5 %) | 4.4 % | 58.3 % (1179) | 21 |
| X5-0.50|EC | ✓ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | TUSDT (20.2 %) | 10.6 % | 49.9 % (1179) | 22 |
| X5-0.50|ED | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ARPAUSDT (7.9 %) | 5.3 % | 50.7 % (1178) | 21 |
| X5-0.75|EA | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ARPAUSDT (5.6 %) | 3.8 % | 46.9 % (1123) | 15 |
| X5-0.75|EB | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ARPAUSDT (4.9 %) | 4.9 % | 58.8 % (1123) | 15 |
| X5-0.75|EC | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ARPAUSDT (38.6 %) | 28.4 % | 49.6 % (1123) | 15 |
| X5-0.75|ED | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ARPAUSDT (7.0 %) | 4.4 % | 51.1 % (1123) | 15 |

## T2. The frequency answer and sizing (¼ Kelly after DAILY clustering, one size, every calendar day 2023-07-01 → 2026-11-17, on $1,000)

Greedy log (cell, kept?, merged trades/day, merged avg): []

**REF-EA (reference)** — cells REF|EA: N 4,205 · 3.40/day · WR 51.8 % (BE 47.0 %, floor on days 49.2 %) · avg win +4.77 / loss −4.23 · avg +0.433 · D +0.51 · Kelly f +0.042 · p90 entries/day 8 · ¼-Kelly size **0.031× ($31)** · overlap with REF-EA 4,205 / 4,205 · with Flatbase 0

| period | days | %/day compound | worst day | worst week | max DD | $1,000 → |
|---|---|---|---|---|---|---|
| 23-H2 | 184 | +0.027 | -0.55 % | -0.45 % | -0.65 % | $1,050 |
| 24-H1 | 182 | +0.039 | -0.80 % | -1.93 % | -2.10 % | $1,074 |
| 24-H2 | 184 | +0.031 | -0.89 % | -0.87 % | -0.99 % | $1,059 |
| 25-H1 | 181 | +0.017 | -0.63 % | -2.17 % | -2.59 % | $1,032 |
| 25-H2 | 184 | +0.076 | -1.02 % | -1.70 % | -2.60 % | $1,150 |
| 26-H1 | 181 | +0.016 | -1.07 % | -2.87 % | -5.88 % | $1,030 |
| 26-H2 | 140 | +0.130 | -0.64 % | -0.83 % | -1.39 % | $1,199 |
| all | 1236 | +0.045 | -1.07 % | -2.87 % | -5.88 % | $1,751 |

**DESCRIPTIVE union 1 (post-hoc, not a pass)** — cells X1|EA: N 10,094 · 8.17/day · WR 49.4 % (BE 47.0 %, floor on days 46.9 %) · avg win +4.81 / loss −4.26 · avg +0.215 · D +0.40 · Kelly f -0.001 · p90 entries/day 17 · ¼-Kelly size **0.000× ($0)** · overlap with REF-EA 4,287 / 10,094 · with Flatbase 0

| period | days | %/day compound | worst day | worst week | max DD | $1,000 → |
|---|---|---|---|---|---|---|
| 23-H2 | 184 | +0.000 | +0.00 % | +0.00 % | +0.00 % | $1,000 |
| 24-H1 | 182 | +0.000 | +0.00 % | +0.00 % | +0.00 % | $1,000 |
| 24-H2 | 184 | +0.000 | +0.00 % | +0.00 % | +0.00 % | $1,000 |
| 25-H1 | 181 | +0.000 | +0.00 % | +0.00 % | +0.00 % | $1,000 |
| 25-H2 | 184 | +0.000 | +0.00 % | +0.00 % | +0.00 % | $1,000 |
| 26-H1 | 181 | +0.000 | +0.00 % | +0.00 % | +0.00 % | $1,000 |
| 26-H2 | 140 | +0.000 | +0.00 % | +0.00 % | +0.00 % | $1,000 |
| all | 1236 | +0.000 | +0.00 % | +0.00 % | +0.00 % | $1,000 |

**DESCRIPTIVE union 2 (post-hoc, not a pass)** — cells REF|EA,X3d|EA: N 6,364 · 5.15/day · WR 51.6 % (BE 47.7 %, floor on days 49.1 %) · avg win +4.80 / loss −4.37 · avg +0.364 · D +0.50 · Kelly f +0.028 · p90 entries/day 12 · ¼-Kelly size **0.013× ($13)** · overlap with REF-EA 4,469 / 6,364 · with Flatbase 0

| period | days | %/day compound | worst day | worst week | max DD | $1,000 → |
|---|---|---|---|---|---|---|
| 23-H2 | 184 | +0.015 | -0.22 % | -0.35 % | -0.55 % | $1,028 |
| 24-H1 | 182 | +0.027 | -0.28 % | -0.69 % | -0.92 % | $1,050 |
| 24-H2 | 184 | +0.013 | -0.57 % | -0.62 % | -0.87 % | $1,024 |
| 25-H1 | 181 | +0.008 | -0.34 % | -1.09 % | -2.09 % | $1,014 |
| 25-H2 | 184 | +0.050 | -0.51 % | -0.83 % | -1.41 % | $1,096 |
| 26-H1 | 181 | +0.012 | -0.63 % | -1.38 % | -2.41 % | $1,022 |
| 26-H2 | 140 | +0.059 | -0.33 % | -0.53 % | -0.55 % | $1,086 |
| all | 1236 | +0.025 | -0.63 % | -1.38 % | -2.41 % | $1,363 |

**DESCRIPTIVE union 3 (post-hoc, not a pass)** — cells REF|EA,X3b|EA,X3d|EA: N 9,257 · 7.49/day · WR 50.2 % (BE 47.2 %, floor on days 47.8 %) · avg win +4.82 / loss −4.30 · avg +0.279 · D +0.43 · Kelly f +0.012 · p90 entries/day 16 · ¼-Kelly size **0.004× ($4)** · overlap with REF-EA 4,750 / 9,257 · with Flatbase 1

| period | days | %/day compound | worst day | worst week | max DD | $1,000 → |
|---|---|---|---|---|---|---|
| 23-H2 | 184 | +0.006 | -0.10 % | -0.14 % | -0.21 % | $1,012 |
| 24-H1 | 182 | +0.010 | -0.13 % | -0.18 % | -0.27 % | $1,019 |
| 24-H2 | 184 | +0.006 | -0.22 % | -0.14 % | -0.29 % | $1,011 |
| 25-H1 | 181 | +0.001 | -0.17 % | -0.49 % | -0.76 % | $1,002 |
| 25-H2 | 184 | +0.019 | -0.20 % | -0.30 % | -0.38 % | $1,035 |
| 26-H1 | 181 | +0.002 | -0.27 % | -0.50 % | -1.30 % | $1,004 |
| 26-H2 | 140 | +0.022 | -0.22 % | -0.33 % | -0.33 % | $1,032 |
| all | 1236 | +0.009 | -0.27 % | -0.50 % | -1.30 % | $1,120 |

*DESCRIPTIVE union 1 (post-hoc, not a pass) at REF's ¼-Kelly size (same $ per trade):* all-period +0.053 %/day · worst day -1.62 % · max DD -6.94 % · 23-H2 +0.043 · 24-H1 +0.091 · 24-H2 +0.048 · 25-H1 +0.014 · 25-H2 +0.032 · 26-H1 +0.035 · 26-H2 +0.129

*DESCRIPTIVE union 2 (post-hoc, not a pass) at REF's ¼-Kelly size (same $ per trade):* all-period +0.058 %/day · worst day -1.46 % · max DD -5.53 % · 23-H2 +0.035 · 24-H1 +0.061 · 24-H2 +0.029 · 25-H1 +0.018 · 25-H2 +0.114 · 26-H1 +0.027 · 26-H2 +0.135

*DESCRIPTIVE union 3 (post-hoc, not a pass) at REF's ¼-Kelly size (same $ per trade):* all-period +0.064 %/day · worst day -1.88 % · max DD -9.00 % · 23-H2 +0.045 · 24-H1 +0.071 · 24-H2 +0.042 · 25-H1 +0.009 · 25-H2 +0.131 · 26-H1 +0.013 · 26-H2 +0.158


## T3. Event studies (mean gross short P&L vs entry open, %, all blocks)

| cell | group | −2 h | −1 h | +1 h | +4 h | +12 h | +24 h |
|---|---|---|---|---|---|---|---|
| REF|EA | real | +5.89 | +0.61 | +0.28 | +0.55 | +0.96 | +1.46 |
| REF|EA | random (same episode, same filter) | +6.44 | +1.62 | +0.64 | +1.19 | +1.43 | +1.91 |
| X3d|ED | real | -4.74 | -10.87 | +0.28 | +0.38 | +0.37 | +0.98 |
| X3d|ED | random (same episode, same filter) | +3.55 | -1.45 | +0.91 | +1.60 | +2.37 | +2.61 |
| X3b|EA | real | +2.70 | +0.22 | +0.32 | +0.56 | +0.83 | +1.67 |
| X3b|EA | random (same episode, same filter) | +4.74 | +0.53 | +1.35 | +2.04 | +3.15 | +4.47 |
| X3d|EA | real | -4.74 | -10.85 | +0.28 | +0.38 | +0.37 | +0.99 |
| X3d|EA | random (same episode, same filter) | +3.99 | -0.78 | +1.41 | +1.88 | +2.33 | +2.20 |

![events](EXHAUSTION_EXPAND_2026-11-18_events.png)

## T4. HUMA / BLESS 2026-11-15 → 17 (net %, modelled slippage)

| cell | pair | entry (UTC) | exit | gross | net |
|---|---|---|---|---|---|
| REF|EA | HUMAUSDT | 2026-11-16 17:30 | SL | -5.00 | -5.28 |
| X3b|EA | BLESSUSDT | 2026-11-16 09:45 | SL | -5.00 | -5.10 |
| X3b|EA | BLESSUSDT | 2026-11-17 03:45 | TP | +5.00 | +4.93 |

Sum per cell: REF|EA -5.28 (1) · X3b|EA -0.17 (2)
