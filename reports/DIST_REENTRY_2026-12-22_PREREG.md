# DIST exits WITH re-entries — PRE-REGISTRATION (2026-12-22, before any outcome of this run)

**Ask (operator, 12-22):** DIST opens 2 consecutive orders per trade since the new exit; "i dont get if you modeled correctly this new exit. Or we should go back to a Fix tp and SL. Maybe same as EXH".

**Prior:** DL 603 (TP 5 / 8 / 10), DIST_FIXED_TP 12-19 (TP 1–4), DL 752 (TP 7), DL 791 / 792 (trail), DL 806 (trail vs Exit B). ALL used the signals left after one-position-per-coin UNDER EXIT B: a trail that sells in minutes frees the coin, and the next signals it then takes were never priced. **New here:** each exit runs on the FULL signal list and frees the coin at its OWN exit time; + TP 6 (EXH's live exit).

**Known before the run (disclosed):** 4 live trail fills (KAT ×2, MIRA ×2: +0.08 / +0.06 / +0.06 / −0.02).

**Cohort:** DIST_VSW45 pool, volume ≥ 5 ×, today's DIST stack; signals not only fills. 1m walks, entry = the bar open at the signal close, cost_dist.
**Exits:** B10 = min(20×ATR, 10) · E7 = min(20×ATR, 7) · E6 = min(20×ATR, 6) (EXH today) · TRAIL = live DL 792. Own stop min(1.5×ATR, 6), 24 h, same for all.
**Reads:** fills, re-entries (entry while Exit B still holds the coin), WR, avg, sum; %/day, max DD, worst day by close day at 0.5×5× and 0.75×8×; %/day at the size where worst day = −20 % (equal risk); half-years; trail avg on first entries vs re-entries. Check: TRAIL without re-entries must reproduce the DL 792 number (≈ +0.47).
**Batch:** real fills + signals rebuilt from exchange klines / top-trader ratio on the coins each exit would have freed; same reads.

**Rule:** a fixed exit is a ROLLBACK CANDIDATE if, with re-entries, it beats the trail in the backtest on (1) avg % per fill, (2) %/day at equal worst day, (3) ≥ 4 of 7 half-years on (2)'s measure. Between fixed TPs the backtest %/day at equal worst day picks. The batch is shown beside. Operator decides.

## Addendum 1 (after the first run; model check, disclosed as post-hoc)
Live KAT armed AND sold inside one minute; the 1m replica only arms on earlier bars. TRAIL2 = same trail, plus: when a bar's own low arms / lifts the line and that bar CLOSES at or above it, sell in that bar (low is before the close: certain, not a guess); every trail exit books the line − 0.08 (the 4 live fills' mean gap to the line). Checked on real ticks for the batch fills with cached ticks. Same reads, same rule applied to TRAIL2.

## Addendum 2 (post-hoc model check)
Real ticks (scripts/DIST_TICK_CHECK_2026-12-22.py) contradict the 1m replica. TRAIL3 = as TRAIL2 but a bar whose own low arms / lifts the line sells if that bar's HIGH reaches the line (pessimistic order: low, then high). Read beside TRAIL2 as the lower bound; the model closer to the ticks on the batch fills is the one quoted.
