# HT — sell on a buyer pause near the TP, only in coins whose longs are crowded (PRE-REGISTRATION, 2026-12-16)

Written and frozen BEFORE any outcome is computed. Research only; no bot / config change.

**Question (operator, after the OUSDT HT forensic — peak +4.8 % at 13:48 UTC, buyers vanished at 13:49 (taker-buy share 71 % → 47 %), long
flush to the stop at 13:55 while funding had climbed from 0.005 % to 0.050 % per 4 h over two days):** "check what indicated in the
transaction an EARLY EXIT trigger" → "yes pre-register and run it, theory first".

**Prior (disclosed):** DL 626 / 716 tested a taker-fade exit (Route B, after ½ TP) on HT — it cut winners; DL 768 (one-minute shock) FAIL;
DL 580 CROWDED_LONGS is an ENTRY watch line. **New:** the buyer pause is read only where longs are crowded (funding high and rising) —
the interaction has never been tested as an exit.

## Theory
Near the TP an HT trade sits on a fresh burst of buying. When the burst pauses, two things can follow: in a coin whose longs are NOT crowded,
the pause is a breather and the push resumes (why taker fade alone cut winners); in a coin where longs have been paying high and rising
funding for hours, every late buyer is a leveraged long with little cushion — a pause lets holders sell into them, their stops fire and the
flush feeds itself (OUSDT: open interest −6.8 % in 5 minutes, index = futures, BTC flat). So the same pause should predict the stop in a
crowded coin and not in a calm one.

## Rule (frozen; one primary, no grid)
- **Armed:** the trade's 1m high has reached ≥ +3 % over the entry price (½ of the +6 TP, the DL 626 arming).
- **Buyer pause:** after arming, a 1m bar whose taker-buy share (taker-buy quote ÷ quote volume) is ≤ 0.50, immediately after a 1m bar
  with share ≥ 0.60 (a burst, then a pause). Bars with zero volume are skipped.
- **Crowded (known at that minute):** the coin's last SETTLED funding rate before the bar, per hour of its own interval (rate ÷ hours since
  the previous settlement), ≥ 0.005 %/h (= 0.04 % per 8 h, 4 × the base rate) ∧ the last settled rate > the one before it.
- **Exit:** at the close of the pause bar, market (taker fee, 0.10 % slippage, funding to that bar); stop-first / TP-first inside a bar as
  today; the rule acts only strictly before today's exit bar (Δ = 0 where it does not fire).
- **Variants shown, not decided:** the same pause WITHOUT the crowding condition (the earlier taker-fade family) and the pause in
  NOT-crowded coins only — the theory predicts saves in the crowded group and cuts in the calm group.

## Data
Backtest: the 363 G-generator HT fills (DL 755), local 1m cache with taker-buy volume (re-fetched after the DL 768 cache fix), funding
settlements from the local funding files; walker as DL 768 (parity first). DESIGN 2025 · HOLDOUT 2026. Real: the 38 HT fills of DL 768
(in-sample — OUSDT motivated the rule), shown, never deciding.

## Reads and pass (primary = crowded pause)
fires · saved (today STOP) vs cut (today TP) vs TIME · mean Δ per fill (all fills) · day-block 95 % CI · DESIGN / HOLDOUT with fire counts ·
leave-best-day-out · one-size DCR / max DD / worst day (HT X 1.4625) · **luck test:** the crowded flag permuted across the fills where the
pause fires (2,000 draws, keeps the count) — the observed Δ must beat the 95th percentile (does crowding, not the pause, carry it?).
**PASS = all:** CI lower bound > 0 · Δ > 0 in DESIGN and HOLDOUT with ≥ 5 fires each · luck test passed · Δ > 0 without the best day · DCR
up with max DD not worse. Pass → an OBSERVE line on live HT fills (shadow-priced), arming only by the operator. Else FAIL; no re-fit.
