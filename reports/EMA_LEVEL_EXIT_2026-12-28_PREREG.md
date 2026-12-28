# HT and EXH: sell when the price crosses back over a moving average or a price level — pre-registration, 2026-12-28
Written before any result. The two trades that prompted it were seen: BANK HT (best +5.1 %, stopped) and HOLO EXH (best +4.6 %, stopped); they are no evidence for it.
Prior: STATE_EXIT 2026-11-21 (5m EMA5 vs EMA8 / EMA20 crosses after +2 %, old exits and old filters: nothing) · DL 668 (EMA closes only AFTER the +6 target) · DL 716, 753, 768, 772, 790, 791 (order flow, RSI, VWAP, one-minute shock, buyer pause, time, trails: nothing).
New: today's exits and filters; price CLOSES over EMA20 / 50 and over a recent high / low before the target; armed only while losing (the ENCORE rule, DL 848) or after the trade was well up.
Theory for: both trades bet on a direction; once price is back on the wrong side of its own average after nearly reaching the target, the push is over. Against: these coins cross their averages all the time, and the target is only 6 % away.
Lines (9, always "against the trade", on closed candles): 1m EMA20 · 5m EMA9 / 20 / 50 · 15m EMA20 · 1h EMA20 · 5m EMA9 vs EMA20 cross · 5m close beyond the extreme of the previous 1 h / 4 h.
Armed (4): LOSING (close worse than entry) · BEST3 (best so far ≥ +3 %) · BEST4 (≥ +4 %) · HALF (best ≥ +3 % and at least half of it given back).
36 cells per sleeve. Primary: 5m EMA20 × LOSING and 5m EMA20 × BEST4. Sale at the open of the next minute, 0.10 % slip + taker fee; target and stop keep priority inside every minute.
Pass, all of: Δ per trade > 0 in 2025 and in 2026 (EXH also before 2025) · family-wise p ≤ 0.10 over the sleeve's 36 cells (day-clustered sign-flip) · > 0 without the best 3 improvements · Δ ≥ 0 on real trades without BANK and HOLO · whole account 2025-26 not worse in %/day.

## Addendum (after the 72 cells above were read and all failed; before any number below)
Flaw found: EXH often enters while price is still above its averages, so "wrong side" is true from the first candle. ① CROSS-BACK version: the same cells, but the line only counts once a closed candle after entry has been on the right side of it. Same pass rule.
② At the first cross-back after a best of ≥ +3 % (5m EMA20, and any-of-lines for HT because HT has few), which variable separates trades that still reach the target from trades that go to the stop? Outcome = value of selling there (new result minus today's). Variables at that minute, from the coin's own 1m candles: profit now, best so far, share given back, minutes since entry / since best, distance to 5m EMA20 / EMA50, 15m EMA20, 1h EMA20, 5m RSI(14), 5m ATR %, taker-buy share 5 / 15 / 60 min, volume last 15 min vs previous 2 h, return 15 / 60 min, coin 24 h range, BTC return since entry and 60 min. 1D (each tercile) and 2D (each pair of halves). EXH: choose on 2025-26, confirm on before 2025; HT: 2025 vs 2026. Luck: day-clustered family-wise null, one-sided for "selling is better". Real trades reported.
Not testable here: order book, open interest, liquidations (Route B covers only five weeks; DL 716 / 746 were null).

## Addendum 2 (operator, 12-28: "it started going sideways for several hours after almost reaching the TP level! then the result is a coin flip!"; before any number)
Prior: stall exit "+7 %, 4 h without a new low" at the old target 10 (EXH_THEORY_EXIT 11-21: −0.13) · lower target after X hours (DL 790: 0 of 24). New: at today's target 6, only after nearly reaching it, with a sideways condition.
State: best ≥ +3 / +4 / +4.5 %, then no new best for 1 / 2 / 3 / 4 / 6 h; shape = any, or SIDEWAYS (high-low range of those hours ≤ 3 %). Action: SELL at market (0.10 slip + taker), or BE = stop moved to the entry price (a trade already below entry is sold at once). 60 cells per sleeve; same pass rule.
Coin-flip check: share that still reach the target from that state against the share needed to break even versus selling there.

## Addendum 3 (operator, 12-28: "Deep dive on the Sideways hint … check the P&L level at the 4H sideways … maybe even at profit"; before any number)
State: best ≥ +3 / +4 %, no new best for h hours (EXH 2 / 3 / 4 / 6; HT 0.5 / 1 / 2 / 4), shape any or range of those hours ≤ 3 %. 16 states per sleeve.
Actions (10): sell at market · sell only if the profit there is ≥ +1 / +2 / +3 % · stop moved up to entry / +1 / +2 % (only when price is above that level; otherwise nothing) · target lowered to +3 / +4 % / the best so far (resting order; sold at once if already there). Costs as before; stop first inside a minute.
Primary: EXH best ≥ +4, 4 h, range ≤ 3 %: sell only if ≥ +2 %. HT best ≥ +4, 1 h, range ≤ 3 %: stop to entry (the earlier lead).
Description first: at that moment, P&L bands (< 0, 0-1, 1-2, 2-3, 3-4, ≥ 4) against the share reaching the target and the result of waiting; neighbours: range ≤ 2 / 4 / 5 %. Same pass rule, 160 cells per sleeve, EXH also needs before-2025 > 0.

## Post-hoc check (seen in addendum 3's bands, so not independent evidence): sell at the stall only when the profit there is BELOW +2 / +1 / 0 %; luck counted over all 208 cells per sleeve.

## Addendum 4 (operator: "why up 2% or more and not just UP ? or combined with the set TP at entry + fees if it peaked +4% ?"; before any number)
Entry + fees = price +0.2 % (round-trip taker + 0.10 slip ≈ zero net). After best ≥ +4 % and the stall (EXH 2 / 3 / 4 / 6 h, HT 0.5 / 1 / 2 / 4 h; range ≤ 3 % or any):
UP = sell if price is ≥ +0.2 %, else keep today's exit · UPTP = sell if ≥ +0.2 %, else target lowered to entry + fees · BEF = no sale at the stall; exit at entry + fees whichever side price is on (stop if above, target if below).
PEAK = no stall needed: from the minute after the first touch of +3 / +4 / +5 %, stop at entry + fees. Primary: EXH 4 h, ≤ 3 %, UP and UPTP, and PEAK +4. Same pass rule. 27 cells per sleeve.

## Addendum 5 (operator: "if the trade reaches X% below the TP target, in Y time. Then set the floor exit at 0.2% … Maybe X is 1% ?"; before any number)
Prior: the same floor with no time limit from +3 / +4 / +5 % on HT / EXH (addendum 4: fails on EXH) · ENCORE earlier lock +3 / 5 / 7 → 0 (DL 776: fail) · DIST early trail / locks at the old exits (DL 645, exits of 11-18: fail). New: the time condition, the distance measured from each trade's own target, DIST on today's exit.
Rule: price comes within X of the trade's own target (X = 0.5 / 1 / 1.5 / 2 points), within Y of entry (0.5 / 1 / 2 / 4 / 8 h, or any time) or only after Y (1 / 2 / 4 h); from the next minute the stop sits at +0.2 % (zero net after costs). Same costs. Sleeves with a fixed target: HT 6, EXH 6, DIST 10 or 5 % above the 24 h low. WILLY (target ≈ +1.25) and ENCORE (no target): not applicable.
Primary: X = 1, within 1 h (fast) and after 1 h (slow). 36 cells per sleeve; same pass rule.

## Addendum 6 (before any number below): confirmation of the one HT cell that passed (first touch of +4 % at least 1 h after entry → stop at +0.2 %)
Independent set: HT signals refused by the live filters (one per coin per 24 h), never used here. The rule must also gain there (mean change of the affected trades > 0, day-clustered P ≥ 0.90). Also: neighbours (arm +3 / +3.5 / +4 / +4.5 / +5 × after 0.5 / 0.75 / 1 / 1.5 / 2 h), slip 0.30 and 0.50 on the floor sale, floor at 0 / +0.2 / +0.5 / +1.

## Addendum 7 (operator: "why fix 0.2% ? why not a trailing idea ? … There must be something to protect those trades"; written before any number below)
Prior: WILLY / momentum trails on EXH and DIST (2026-12-19) much worse; profit locks at 0 / +1 / +2 after a stall: no pass. New: a trail that only starts near the target on today's exits; the sideways table's own split; the sideways range as the stop.
- TRAIL a|g: starts when best profit reaches 50 / 67 / 83 % of the trade's own target (= +3 / +4 / +5 on HT / EXH); stop = best − g (1 / 1.5 / 2 / 3 points, or half of the best); the target stays. HT, EXH, DIST.
- STALL h|r (best ≥ 67 % of target, no new best for h = 1 / 2 / 3 / 4 / 6 hours, range any or ≤ 3 %): B4 = sell if the profit is below +4 (HT / EXH; below 67 % of target on DIST) · BOX = keep, stop at the worst price of those h hours · TR1 = keep, trail 1 point under the best profit since the stall point.
- Fill inside a minute: the main result assumes the worst order (new best first, then the pull-back in the same minute); the kind order is shown beside. Slip 0.10 + taker as before.
Pass: every period > 0, still > 0 without its 3 best, family luck < 0.10, real trades ≥ 0, whole account not worse, AND the change is > 0 on the signals never used here (EXH 1,073 refused 2020-07 → 2025-01; HT 807).
45 cells per sleeve.
