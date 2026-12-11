# B29 FB + DIST × Route B — PRE-REGISTRATION (written 2026-12-11 BEFORE any Route B value was joined to an outcome)

Frozen here: the mechanisms, the variable for each, the windows, the cut and the predicted sign. Nothing below is re-fit after the run.
Windows are the closed minutes strictly BEFORE the entry minute: [e0 − W, e0), W ∈ {5, 15, 60}. Book / mark reads = the last minute
before e0 (forward-fill ≤ 2 min). OI (recorder or REST 5m openInterestHist with the +10 min availability lag of DL 612). Entry time = the
cohort's `te` (FB master = the modelled confirm entry on today's stack; every other row = the real fill).

Targets, in this order: ① the path ENTRY label (WORKED = +1 % before the stop) — only screened if ≥ 5 NEVER fills are covered, else stated ·
② REACH (rank of the best move our way before the stop, exit-independent) · ③ booked W (net > 0 on today's exit).

## FLATBASE_SHORT — a pumped coin, flat base, first 4 h close back below the spike VWAP; we bet the base gives way

| # | mechanism | variable | window | cut ("good" side) | predicted |
|---|---|---|---|---|---|
| F1 | real break = aggressive sellers | taker sell share = sell$ ÷ (buy$ + sell$) | 15 (5, 60 shown) | > 0.5 | good side reaches further / wins more |
| F2 | real break comes on volume, a thin break fails | flow surge = traded $/min last 15 ÷ $/min last 60 | 15 vs 60 | > 1.0 | surge → wins |
| F3 | new shorts pile in at the break (conviction) | OI % change | 60 | > 0 | OI up → wins (squeeze risk is the counter-theory; read two-sided) |
| F4 | long liquidations at the break = forced sellers | long liquidation $ | 60 | > 0 | longs flushed → wins |
| F5 | buyers absorb at the base | book imbalance imb_05 = (bid − ask) ÷ (bid + ask), ±0.5 % | last minute | ≤ 0 (ask-heavy) | bid-heavy → losers |
| F6 | crowded shorts get squeezed | funding at entry (recorder mark stream) | last minute | ≥ 0 | negative funding → losers |
| F7 | crowding by top traders | top_ls_pos (long ÷ short, top traders' positions) | last read | > 1 (longs still in) | longs still in → wins (fuel to sell) |
| F8 | premium = longs pay to stay in | basis = (mark − index) ÷ index % | last minute | > 0 | premium → wins |

## DISTRIBUTION_SHORT — a FRENZY coin, a high-volume red 15m candle while top traders cut longs; we bet the pump is being sold

| # | mechanism | variable | window | cut ("good" side) | predicted |
|---|---|---|---|---|---|
| D1 | sellers distributing = taker sell imbalance | taker sell share | 15 (the signal bar; 5, 60 shown) | > 0.5 | sell-heavy → wins |
| D2 | distribution = longs leave, OI flat / falling | OI % change | 60 | ≤ 0 | OI falling → wins |
| D3 | squeeze fuel = shorts piling in under negative funding | OI up ∧ funding < 0 | 60 / last | the pair is the BAD side | squeeze set → losers |
| D4 | squeeze already firing | short liquidation $ | 60 | = 0 (good) | short liqs → losers |
| D5 | long capitulation | long liquidation $ | 60 | > 0 | long liqs → wins |
| D6 | buyers absorbing the red bar | imb_05 | last minute | ≤ 0 | bid-heavy → losers |
| D7 | crowded shorts | funding at entry | last minute | ≥ 0 | negative → losers (DL 627 leaned the OTHER way — read two-sided) |
| D8 | the red bar on volume | flow surge 15 ÷ 60 | 15 vs 60 | > 1.0 | surge → wins |

## Tests and gates (frozen)
- Pre-registered tests: the cut above, good vs bad side, Δ in REACH rank and in W; one-sided permutation p (5,000 shuffles) in the
  predicted direction; Holm over the sleeve's pre-registered family. A variable is only read on the fills it scores (never zone-vs-rest when unscored).
- Exploratory: 1D (sign / median / terciles) + exhaustive 2D (median quadrants; Route B × Route B and Route B × every entry_* stamp with
  ≥ 80 % coverage on the covered fills), ≥ 4 fills in the cell and the rest, family p = shuffled-label null of the max |Δ| over ALL cells.
- Any survivor → the locked expectancy bar (WR below breakeven · mean < 0 at 95 % by a UTC-day bootstrap · ≥ 8 windows, none ≥ 50 % of
  the loss · N ≥ 15), LOO, 30–50 % haircut. Below the bar = observe candidate or nothing.
- FB master (before the recorder): kline taker-buy volume (1m, data.binance.vision) gives the F1 / F2 proxies on ALL 40; REST OI
  (≤ 30 days back) gives F3 on the master fills after 11-11; stamped proxies are listed, not invented.
