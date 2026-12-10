# DIST_CRASH_FUNDING: does adjusting the funding cut for the funding interval help? (2026-12-10)

Research only. No change to the bot, config or engine. Script: `scripts/DIST_CRASH_FUNDING_INTERVAL_2026-12-10.py`. Console:
`reports/DIST_CRASH_FUNDING_INTERVAL_2026-12-10_console.txt`. Data: `reports/DIST_CRASH_FUNDING_INTERVAL_2026-12-10_data/`.
Pre-registration, written before any result was read: `reports/DIST_CRASH_FUNDING_INTERVAL_2026-12-10_PREREG.md`.

## Question
DL 651 blocks a DIST short when the market is in a crash (BTC's prior daily close is 20 % or more below its 30-day high) and the coin's
funding is at least +0.005 % per period. Funding periods differ by coin: 8 h, 4 h or 1 h. So the same +0.005 % cut is half the neutral
rate on an 8 h coin, exactly neutral on a 4 h coin, and 4 times neutral on a 1 h coin. The question: would a cut adjusted for the interval
separate winners from losers better? The trigger was SHELL: a 4 h coin at +0.0046 %, kept by the rule, then stopped at −6.01 %.

## Prior studies
- **DL 651:** the crash × funding filter was armed after passing the locked loss bar on the backtest: blocked 43 · 23 % · −2.01 %/fill, luck p 0.026.
  The first live batch agreed (4 of 4 blocked trades were losers).
- **DL 616:** in all markets, funding-based entry skips, funding budgets, time stops and net TP/SL were all refuted. None of it tested funding
  inside the crash zone, and none of it adjusted for the interval.
- **New in this study:** adjusting the cut for the interval. Nothing else is re-tested.

## Funding interval facts
- Binance funding = premium + clamp(interest − premium, ±0.05 %), with interest pro-rated by interval. I checked this against 24,885 cached
  settlements. The most common rate is +0.0100 % on 8 h coins (2,325 of 6,152), +0.0050 % on 4 h coins (10,065 of 17,507) and +0.00125 % on
  1 h coins. So the neutral base = 0.01 % × interval ÷ 8.
- Because the base scales in a straight line with the interval, the two proposed rules are the same rule. R2 (funding per 8 h ≥ +0.01 %)
  is identical to R1 (funding − base ≥ 0). They are reported once, as "R1 = R2".
- **Interval at the time of each trade:** taken from the spacing of the last two funding settlements before entry in Binance's fundingRate
  history. Binance's `fundingInfo` endpoint only shows the current interval.
  - Backtest: all 88 crash-zone fills used this at-the-time history, from the DIST_WL builder's own funding source. Its last settled rate
    matches `fund_last` on 88 of 88.
  - Real trades: all 23 used fresh fundingRate history.
- **Interval mix:**
  - All 1,536 kept backtest fills: 4 h 1,102 · 8 h 412 · 1 h 21 · 2 h 1.
  - The 88 crash-zone fills: 4 h 81 · 8 h 7 · 1 h 0.
  - The 23 real decisions: 4 h 21 · 8 h 2.
- **Why the interval barely matters here:** in the crash zone, funding is almost never in the range where the two rules disagree. That
  range is 8 h coins between +0.005 and +0.01 %, or 1 h coins between +0.00125 and +0.005 %. On 8 h coins, 2 fills sat exactly at the base
  and 5 were below +0.005 %. There were no 1 h coins in the zone.

## Results (crash zone only; N · WR · avg % per fill · Σ %)

| | R0 today (≥ +0.005 %) | R1 = R2 (funding − base ≥ 0) |
|---|---|---|
| Backtest blocked | 43 · 23 % · −2.01 · Σ −86.3 | **identical** |
| Backtest kept | 45 · 44 % · +0.94 · Σ +42.4 | identical |
| Locked loss bar on the blocked set | PASS: WR 23 % < 35.6 % · episode CI [−4.67, −0.83] · 9 episodes / 30 days · top episode 34 % / top pair 6 % of the loss · N 43 | identical |
| DESIGN / HOLDOUT blocked | 1 · −2.30 / 42 · −2.00 | identical |
| Leave one episode out (blocked mean) | −2.91 … −1.45 | identical |
| Sleeve at one size: DCR · max DD | full +0.562 → +0.609 %/day · −61.9 → −56.9 % · HOLDOUT +0.770 → +0.882 | identical |
| Real blocked (19 B27 + B28 fills + 4 post-arm blocked signals, priced) | 8 · 25 % · −1.87 · Σ −14.9 | identical |
| Real kept | 15 · 40 % · +0.68 · Σ +10.2 | identical |
| Real at one size: DCR · max DD · worst day | −0.236 → +0.227 %/day · −16.2 → −12.8 % · −9.0 → −7.6 % | identical |

- **Fills that change bucket between R0 and R1:**
  - Backtest crash zone: **0 of 88**.
  - Real: **0 of 23**.
  - Outside the zone the rule does not apply. If it did, 25 of 1,536 backtest fills would change bucket.
- **Luck test:** the 2,000-shuffle null across both rules gives a family-wise p of 0.028. It is the same signal as DL 651, counted twice.
- **Gain over today:** Δ = 0, so there is nothing to haircut.

## SHELL (the trigger, not counted as evidence)
SHELL's funding was +0.0046 % on a 4 h coin. The base is +0.0050 %, so the premium part was −0.0004 % (per 8 h: +0.0092 % < +0.01 %).
BTC was −33.2 % below its 30-day high on this study's prior-close definition; the trigger note quoted −36.6 % on a different reference.
SHELL is **kept under R0, R1 and R2.** The normalisation does not catch it: SHELL was slightly *below* neutral on its own interval.

**Descriptive only, not pre-registered.** This is the refit that SHELL invites, so it cannot be used to ship. Backtest crash-zone fills by
funding versus their own base:

| Funding vs base | N · episodes · WR · avg % |
|---|---|
| Negative (squeeze) | 36 · 10 · 44 % · +0.87 |
| 0 to just below base (SHELL-like) | 9 · 5 · 44 % · **+1.21** |
| Exactly at base | 23 · 8 · 17 % · −2.54 |
| Above base | 20 · 6 · 30 % · −1.39 |

The one real SHELL-like trade, ROBO, made +9.94 %. Lowering the cut to catch SHELL would block a band that won in the backtest. That is
the "refit around the trade that broke it" case the rules forbid. No observe line is opened for it.

## Verdict: keep R0 (no change)
- R1 and R2 are the same rule, and on every fill in the crash zone they block exactly the same trades as today's cut: 0 changed in the
  backtest, 0 in real trades.
- The pre-registered switch condition requires at least 15 changed fills and a held-out win. It cannot be met: there is nothing to tell
  them apart.
- No observe line is needed (deviation from the PREREG's frozen rule "changed set < 15 → keep R0 + an R1 observe line": R1 blocks exactly the same trades as R0 on all 88 + 23 fills, so the line could never fire; the re-open trigger below replaces it). A tracker would only fire on a crash-zone 8 h coin with funding between +0.005 and +0.01 %, or a 1 h coin
  with funding between +0.00125 and +0.005 %. Neither appeared in 88 + 23 fills.
- **Re-open trigger:** if 1 h coins start appearing in DIST crash-zone fills, recount the changed bucket.

## Caveats
- The backtest uses the last **settled** rate; live uses premiumIndex `lastFundingRate`, the predicted rate. A value close to a cut
  (SHELL +0.0046 %) can sit on either side depending on which source is read.
- The 4 post-arm blocked signals are priced with Exit B at 0 slip. The 19 real fills are as traded.
- The crash zone has only 9 blocked episodes in the backtest. Window units are thin, as in DL 651.
- The task's "1,484 fills" does not match: the DL 651 loader gives 1,536 kept fills, and that is the cohort used here.
