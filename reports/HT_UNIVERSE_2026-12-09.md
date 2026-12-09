# HT universe check — does the live coin list explain the backtest gap? (2026-12-09)

Research only. No bot change. Scripts: `scripts/HT_UNIVERSE_2026-12-09_fetch.py` (data) · `scripts/HT_UNIVERSE_2026-12-09.py` (study).
Output: `reports/HT_UNIVERSE_2026-12-09_results.csv`, `_alpha.csv`, `_signals.csv` (every backtest signal with its reach flags), full printout in `reports/HT_UNIVERSE_2026-12-09_data/run_output.txt`.

## Question
The WILLY_HT backtest (1,142 HT signals, 2025-01 → 2026-11-17, already priced at today's exit) trades coins the live bot may never read.
In the live weeks (10-23 → 11-17) its kept trades the live bot also took were 11 · 73 % · +3.39; the ones it never took were 19 · 32 % · −0.85.
If we keep only signals on coins the live FRENZY read list would have held, what is HT's 2-year result?

## The live rule (read from `services/trading_engine.py` and `services/binance_service.py`)
Every 5-minute pass (a few seconds after each 5m close):
- **Universe** — every USDT perpetual with a ticker; only `underlyingType == COIN` (unknown kept); listed ≥ 90 days (`new_listing_filter_days`);
  not in `pair_blacklist` + `no_trade_pairs` + `frenzy_pair_blacklist`; ASCII names.
- **Ticker numbers** — Binance's rolling 24 h ticker through ccxt: `change_24h` = `percentage` (last price vs the price 24 h ago),
  `range_24h` = (24 h high ÷ 24 h low − 1) × 100, `volume_24h` = `quoteVolume` (24 h, USDT).
- **Shortlist** — bigger of |change| and range ≥ 15 %, and 24 h volume ≥ $20M; coins passing on |change| rank first, then the biggest move; cap 25.
  Since DL 464 (2026-11-04) Alpha-tagged coins get **their own list (cap 25), appended**. **Before DL 464, FRENZY read no Alpha-tagged coin at all**
  (`alpha_subtype_filter_enabled` ON since 2026-05-05).
- **Read list** — the shortlist plus every flagged coin (a flag lasts ≤ 96 h and can only start while the coin is read).

## Method
1. **Data.** 5-minute klines (quote volume included) for every USD-M USDT perpetual on data.binance.vision, delisted coins included: 942 symbols listed,
   918 with klines between 2024-12-20 and 2026-12-08. Built from the two existing caches plus new archive downloads (no API weight). One exchangeInfo read
   gave listing dates, coin type and today's Alpha tag.
2. **The 24 h ticker, rebuilt** at every 5-minute pass (288 bars ending at the pass). This is finer than the hourly rebuild in the brief.
3. **Shortlist variants:** ONE list with cap 25 · ONE list with cap 50 · SPLIT (non-Alpha 25 + Alpha 25, using today's Alpha tag) ·
   **HIST** (SPLIT, but with every Alpha-tagged coin blocked before 2026-11-04 19:32 UTC, when DL 464 was committed). (Review note: the block is applied to EVERY date before 11-04 with TODAY's Alpha tags, although it only existed from 2026-05-05 — read HIST's split as Alpha vs non-Alpha coins before 11-04, not as a replay of the old config. Ordering note: `today()` applies one-per-coin before MARKET_CRASH, the engine the reverse; both orders give 335 here.)
4. **REACHABLE** means the pair was on the shortlist at some pass in [te − W, te]. W = 24 h is the main read; W = 96 h is the lenient one. W = 0 (the pass at te itself) is also shown.
5. **Today's stack** is step ③ of `scripts/HT_BACKTEST_AUDIT_2026-12-09.py`: FS off · dip ≥ 0.7 · BU off · one position per coin · MARKET_CRASH
   (the same crash-hours file). For the reachable set the stack is applied *after* dropping the unreachable signals, because a trade that never happens does not hold its coin.
   DCR uses one size, 0.75 × 0.24375 × 5, over 668 calendar days (2025-01-19 → 2026-11-17). The bootstrap resamples whole entry days.

## ① Is the 24 h ticker rebuilt correctly?
We compared our numbers with the ticker numbers the live bot wrote on 6,058 FRENZY_FOLLOW journal rows, at the same pass.
| | median gap | 90th percentile |
|---|---|---|
| change % | 0.18 pt | 0.90 pt |
| range % | 0.00 pt | 0.00 pt |
| volume (ours ÷ live) | 1.000 | 0.998 – 1.002 |

The rebuild reproduces the live ticker.

## ② Parity with the live followed list (journal, 2026-11-19 → 12-08)
There are 3,477 live "shortlist" FOLLOW rows (759 of them in the middle of a running process, not at a restart) and 808 UNFOLLOW rows caused by the move, the volume or the cap.
| variant | live FOLLOW on our list | mid-process FOLLOW on our list (Alpha / non-Alpha) | live UNFOLLOW also off our list | our list inside live list (hourly) | live list inside ours (hourly, floor) |
|---|---|---|---|---|---|
| ONE cap 25 | 74 % | 34 % (78 / 26) | 100 % | 100 % | 73 % |
| ONE cap 50 | 100 % | 99 % (98 / 99) | 68 % | 96 % | 92 % |
| **SPLIT 25 + Alpha 25** | **100 %** | **99 % (100 / 98)** | **98 %** | **100 %** | **92 %** |

- Every live shortlist FOLLOW row also passes our move, volume, age and universe rules before any cap (100 %).
- **SPLIT matches live best**, which is expected because it is the coded rule. Of the two simple sensitivities, cap 50 is closer to live than cap 25.
- The live list also holds flagged coins and restart seeds, so "live inside ours" (92 %) is a floor, not a miss.

## ③ Can the HT signals be reached?
| variant | reach at te (W 0) | W 24 h | W 96 h |
|---|---|---|---|
| ONE cap 25 | 96 % | 100 % | 100 % |
| ONE cap 50 | 99 % | 100 % | 100 % |
| SPLIT (today's rule) | 99 % | 100 % | 100 % |
| HIST (Alpha blocked before 11-04) | 62 % | 63 % | 63 % |

Every signal's pair is a COIN perpetual, not blacklisted and listed ≥ 90 days. Under today's rule every HT signal sits on a coin the live list would be reading.
That is close to automatic: an HT signal needs a fresh spike, and a fresh spike is a 24 h move above 15 % on a liquid coin.

**The 30 live-window kept signals.** All 11 taken trades are REACHABLE under every variant, including HIST.
All 19 never-taken signals are reachable under today's rule. **Under HIST, 8 of the 19 become unreachable.** All 8 are Alpha coins traded before DL 464:
DOOD 10-26, CAP 10-26, APR 10-28, BLESS 10-29, DOOD 10-30, EVAA 10-31, APR 11-01 and JCT 11-04 12:35. These 8 have no live journal row at all.
The next one, BMT (11-04 23:45, not Alpha), has journal rows but no WILLY row. Our rule puts BMT on the list, so its miss has some other cause.
The remaining 10 never-taken signals (AKE ×2, CYBER, INIT, ARIA, IDOL ×3, SOPH, KAVA) were on the list and in the journal, so the live bot read those coins and still did not trade.
**The coin list explains 8 of the 19 misses, and only through the old Alpha block.** That block has been gone since 11-04.

## ④ HT on today's stack (2025-01-19 → 2026-11-17)
| set | N | WR | avg % | w/o best 3 | DCR %/day | max DD | 25-H1 | 25-H2 | 26-H1 | 26-H2 |
|---|---|---|---|---|---|---|---|---|---|---|
| ALL (the backtest as read today) | 335 | 39 % | −0.12 | −0.19 | −0.110 | −70 % | 46·−0.81 | 73·+0.75 | 82·−0.87 | 134·+0.09 |
| REACHABLE, SPLIT (today's rule), W 24 h and W 96 h | 335 | 39 % | −0.12 | −0.19 | −0.110 | −70 % | same | same | same | same |
| REACHABLE, ONE cap 25, W 24 h | 334 | 39 % | −0.14 | −0.21 | −0.118 | −72 % | 46·−0.81 | 73·+0.75 | 82·−0.87 | 133·+0.04 |
| REACHABLE, HIST, W 24 h (= W 96 h) | 212 | 39 % | −0.11 | −0.21 | −0.068 | −60 % | 34·−0.84 | 44·−0.41 | 42·−0.23 | 92·+0.36 |
| unreachable, HIST | 123 | 39 % | −0.15 | −0.32 | −0.045 | −59 % | 12·−0.74 | 29·+2.52 | 40·−1.54 | 42·−0.50 |

Under ONE cap 25 only 1 trade is unreachable (+6.56). The cap-50 and SPLIT variants have no unreachable kept trade.

**Day-clustered bootstrap, 90 % confidence intervals**
- Reachable average under today's rule: [−0.57, +0.34].
- HIST, reachable average: [−0.69, +0.45]. Reachable minus unreachable: [−0.91, +1.01], so there is no difference.

**DESIGN / HOLDOUT** (the file's `blk` column)
- Today's rule: DESIGN 46 · 33 % · −0.81; HOLDOUT 289 · 40 % · −0.01.
- HIST, HOLDOUT: reachable 178 · +0.03 against unreachable 111 · −0.09.

**By today's Alpha tag**
| set | N | WR | avg % |
|---|---|---|---|
| non-Alpha coins | 199 | 38 % | −0.20 |
| Alpha coins | 136 | 40 % | −0.01 |
| Alpha, before 2026-11-04 | 123 | 39 % | −0.15 |
| Alpha, after 2026-11-04 | 13 | 54 % | +1.34 |

Alpha coins after 11-04 are N = 13, which is too few to read.

## What it means, in plain English
- **The coin list is not why the backtest looks worse than live.** Today's live list would have read every coin the HT backtest traded, so restricting the backtest to those coins leaves HT exactly where the audit put it:
  **335 trades · 39 % · −0.12 % avg · −0.110 %/day · max DD −70 %** over two years.
- The only coin-list effect in the live weeks was the old Alpha block before 11-04. It hid 8 of the 19 never-taken signals, and those 8 were not better or worse trades than the rest: 39 % against 39 % over two years, and the difference interval straddles zero.
- The remaining gap between the 11 taken signals (73 %) and the 11 never-taken non-Alpha-block signals sits **inside the bot, not in the list**. The bot was reading those coins.
  Candidate causes to check next: flag / episode state, the walk seeing a different spike high, restarts, slots, or other entry stamps.
- So the honest 2-year HT read stays negative on today's stack. Of the four half-years, only 2025-H2 is clearly positive, while 26-H2 is flat at +0.09.
  The strong live result (11 · +3.39) is a small sample from a period when the backtest itself, on the same coins, was mixed.

## Caveats
- **5m, not 1h.** The rebuild steps every 5 minutes like the live pass. It ignores the few seconds between the bar close and the live ticker read; the ticker check above shows the effect is tiny.
- **Alpha history.** We have only today's Alpha tags. Binance re-tagged about 62 coins on Oct-30/31, so HIST over-blocks Alpha coins before Oct-30. It is an upper bound on what the old block hid.
  The ONE-list variants (cap 25 / 50) need no tag and give the same answer.
- **Flags are approximated by the window.** The live list also keeps flagged coins for up to 96 h. "On the shortlist within the last 24 h / 96 h" stands in for that. Both windows give the same result.
- **Delisted coins.** We have no exchange metadata for them. Their coin type counts as unknown and they are kept, as the live bot does. Their listing date is taken from their first kline.
  Every backtest pair was found in the kline data. No data gap was hit.
- **Today's config is used for the whole period.** The blacklist, the $20M floor and the 15 % threshold as they stand today; any older settings are not modelled, except the Alpha block in HIST.
- The parity window (11-19 → 12-08) is after the backtest ends. It tests the rule, not the backtest period itself.
