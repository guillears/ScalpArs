# SHORT_ENCORE 2 — re-short after an EXH / DIST take profit: new exit, and what separates a collapse from a bounce (pre-registered 2026-12-29)
Study record. Written before any outcome was computed. Trigger case: BANK 12-29 (EXH +5.94 %, then a further fall of about 28 %) — it is the motive, never evidence.

## Prior work (not repeated)
- DL 762 (12-14): same trigger, ENCORE's old exit (10 % stop, 5 × ATR trail): EXH 581 · −0.16, DIST 320 · −1.58 → FAIL. Re-open condition: a new trigger-time separator. DL 866: trails on the parent trade 0 / 45. DL 636 / 645 / 647 / 731: holding past the target refuted.
- NEW here: ① ENCORE's hourly-EMA exit (DL 848) mirrored ② separators at the moment of the re-short ③ today's EXH / DIST filters and targets (DL 865, 868, 849, 835).

## Theory
A pumped coin that has already paid a short is being distributed. It keeps falling when (a) holders are still trapped: open interest is still high and the crowd is still buying the dip; (b) the hourly trend is broken: price under its EMAs, not a dip inside an uptrend; (c) there is room: most of the pump is still in the price; (d) the fall is orderly, not a vertical flush that ends in a bounce; (e) shorts are not crowded: funding is not deeply negative; (f) the market does not lift it: BTC not rising. A bounce is the opposite of each.

## Setup and trigger (fixed)
Every EXH / DIST trade kept by today's rules that closed at its target, 2023-07 → 2026-11. Trigger: first 5m close at least 4 points beyond the target (EXH 10 %, DIST 14 % or 9 % under the entry), within 24 h of the target. Short at the next 5m open. 24 h volume ≥ $20M. One per coin at a time.

## Exits (3)
- X1: 10 % stop · 5 × ATR(1h) trail · market sale when an hourly candle closes above its EMA20 and above our price · 5 days (ENCORE today, mirrored)
- X2: X1 with a 3 × ATR trail
- X3: 6 % stop · 10 % target · 24 h (DIST's exit)
Costs: 0.05 % fee and 0.10 % slip a side on market orders, 0.02 % maker on X3's target, funding −0.05 % per 8 h where not known. Walk on 5m bars, worst order inside a bar.

## Separators (10, direction fixed by the theory; cut = the zero / round value, no fitting)
S1 price under EMA20(1h) and EMA50(1h) · S2 EMA20(1h) < EMA50(1h) · S3 room: at least half of the 7-day range still under the price · S4 not a flush: the fall from the parent's entry took ≥ 4 h · S5 OI change since the parent's entry ≥ −10 % (holders still in) · S6 crowd long ratio higher than at the parent's entry · S7 top-trader position ratio lower than at the parent's entry · S8 BTC ≤ 0 % over 4 h · S9 24 h change of the coin still positive (pump not finished unwinding) · S10 volume of the last hour below the last 24 h hourly mean (no panic)
Then an exhaustive 1D and 2D scan of the same variables at their terciles, against the same scan on shuffled day blocks.

## Pass (all)
≥ 30 trades and ≥ 20 days · average > 0 with day-bootstrap P ≥ 0.95 · positive in 2023-25 AND 2025-26 · positive without its best 3 · beats the scan's luck level (p ≤ 0.10) · whole account (0.5 × 5×, 4 slots) better in both periods without a deeper max drawdown by more than 3 points · B28 and live not contradicting. "Breakeven" is a fail. A pass → confirm on 1m paths before any proposal.

## Addendum 1 — operator ask: BTC variables + every pair (written before the wide scan's follow-up)
86 BTC / market and 81 coin variables, terciles, alone and every pair, max-stat null over shuffled days. Follow-up on UNSEEN trades (EXH winners 2020 → 2023-06, never used in this study), frozen here before computing: U = up-volume share of the coin on 1h (`upv_1h`) ≥ 0.57 (neighbours 0.50 / 0.55 / 0.60 / 0.65) · V = OI down ≥ 8 % and fall < 3 h (OI may be missing before 2021-12) · W = EMA20–EMA50 (1h) gap < 0.5 %. Pass = average > 0 on X1 or X3 on the unseen trades and in both later periods.

## Addendum 2 — operator's big-picture hypothesis (BANK 15m chart; BANK is in-sample), frozen before computing
"A flat coin that pumped and has now paid one short is ready to collapse, and the fall goes back towards the base." New: Flatbase (DL 348, off) enters on a clock after the spike, never after an EXH / DIST that already paid.
- FLAT at the re-short: 5m closes from 10 to 4 days before it have max / min − 1 ≤ 25 % (neighbours 15 %, 44 % = Flatbase's) AND the price is ≥ 30 % above their median (neighbours 20 %, 50 %). Missing history = not flat.
- Entry: P0 = the 5m open after the target was hit · P4 = the +4-point confirmation (as above).
- Exits: X1 · X3 · X4 = 10 % stop, target half-way back to the base, 5 days · X5 = Flatbase's (+8 / −15 / 72 h).
- Also: today's EXH / DIST trades themselves, FLAT at entry vs the rest (all trades, winners and losers).
- Periods: unseen 2020 → 2023-06 (EXH), 2023-24, 2025-26, B28, live. Same pass bars; 2 entries × 4 exits = 8 cells for the main FLAT definition.

## Addendum 3 — operator: "test different exits for the encore short" (frozen before computing)
Same re-shorts (P0, P4), all and FLAT. 112 exits: stop 4 / 6 / 8 / 10 × target none / 5 / 8 / 10 / 15 / 20 / half-way to base × 24 / 72 / 120 h (84) · trailing 3 / 5 / 8 points armed at 0 / 5 / 10 % with stop 6 / 10 (18) · EMA closes with stop 6 / 10: 1h EMA20 losing, 1h EMA50 losing, 1h EMA20 once +5 %, 15m EMA20 once +5 %, 15m EMA50 once +5 % (10), all 120 h. Read as a family: share of exits positive per period; the exit picked on one period is judged on the other; no single best cell is quoted without that.

## Addendum 4 — 1m confirmation (operator: "yes, run the minute-by-minute check on the 67 trades"; frozen before computing)
Cell: EXH + base ≤ 25 % / ≥ 30 % above + BTC ≤ 0 % over 4 h + the +4 confirmation. Main exit: 10 % target (resting limit, needs 0.05 % through), 10 % stop, 5 days. Second: target half-way to the base. 1m bars, stop first inside a bar, entry at the 1m open of the decision minute (also 1 and 3 minutes later), 0.10 % slip a side (also 0.30 %), real funding where archived.
Pass (main exit): average within 0.5 points of the 5m read, day-bootstrap ≥ 0.95, positive in 2023-24 and 2025-26, still ≥ +1.5 % with 3 min delay and 0.30 % slip, whole account 2025-26 better and 2023-25 not worse (%/day), drawdown not deeper by > 3 points. Neighbours (target 8 / 12 / 15, stop 8 / 12) shown, not chosen from.

## Addendum 5 — operator: "maybe 10 to 4 days is not enough … test different ideas" (frozen before computing)
Cohort: EXH re-shorts (P4) with BTC ≤ 0 % over 4 h; exit fixed (target 10, stop 10, 5 days). Only the definition of the base changes:
- A fixed windows: start 14 / 10 / 7 / 5 days, end 4 / 3 / 2 days before; max / min ≤ 25 %.
- B same windows, wick-proof: 95th / 5th percentile of the closes ≤ 15 % / 25 %.
- C pump-anchored: the pump starts at the last hour before the 4-day high whose close is ≤ low + 20 % of (high − low), low = 10-day low before the high; base = the 2 / 3 / 5 / 7 days ending there; max / min ≤ 15 / 25 / 44 %. Lengths counted back from the pump, not from the re-short.
- D quiet volume: 24 h volume at the re-short ≥ 5 × / 10 × the base's daily volume, with and without C.
All need price ≥ 30 % above the base median. Read: the family's average by period, the trades each definition ADDS to today's 10→4 rule (they must earn on their own), contrast with the trades it leaves out, max-stat luck over all definitions. A replacement needs ≥ 67 trades, the added trades > 0 in 2023-24 and 2025-26, and no worse average per period. BANK is in-sample.

## Addendum 6 — operator: "why 10 % below, why not 5 %" (frozen before computing)
Final rule (EXH, base flat by either measure, BTC ≤ 0 % over 4 h, target 10 / stop 10 / 5 days), only the confirmation changes: 0 (at once after the target) / 1 / 2 / 3 / 4 / 5 / 6 / 8 points beyond the 6 % target, 5m close, within 24 h; for 2 and 4 also within 4 / 12 h. All conditions read at each level's own trigger. Keep +4 unless another level is better in 2023-24 AND 2025-26 and its neighbours agree; the account decides ties.
