# ENCORE — winners vs losers, THEORY FIRST, under today's exit (2026-12-18)

Pre-registration: reports/ENCORE_WL_THEORY_2026-12-18_PREREG.md (+ ADDENDUM 1, BTC regime × variable, written before any result). Script: scripts/ENCORE_WL_THEORY_2026-12-18.py (`feat` → cuts.json → `eval`). Caches: reports/ENCORE_WL_THEORY_2026-12-18_data/. Research only, no bot / config change.

## Question
Operator: "no winners vs losers analysis for encore in backtest, putting theory first of what's the trade about". Prior (not re-run): DL 681 blind 9,855-zone screen on the OLD exit → nothing beyond CHURN; DL 677 253 cells 0 pass; exits DL 689 / 776 / 777. NEW: theory first, 13 variables with fixed directions and cuts, TODAY's exit, after the MARKET_CRASH guard, a right-tail (GIANT) label, the spot share, and the BTC regime × variable 2D.

## Theory (3 lines)
1. ENCORE is a second-leg continuation bet: a coin HT already sold at +6 closes ≥ +10 % over HT's entry, so someone is still buying. Its money is the right tail.
2. GIANT = genuine new demand: spot buyers, open interest rising WITH price, taker buying that persists across hours, volume spread over the day, entry not stretched far above VWAP, funding not crowded, BTC calm or rising.
3. LOSER = a squeeze burst: OI falling, one vertical bar, perp-only buyers, crowded longs, a stretched entry and a weak market, so the forced buying ends and price falls through −10.

## Method
- **Cohort:** the DL 776 / 777 walk set (parity today's exit vs enc_walk FADE **0.0000**), R ≥ 1, CHURN skip, **MARKET_CRASH rows removed before** the one-per-coin pass (enc_walk `crash`; removes 3 + 4 trades, the DL 695 numbers) → **2025–26 106 (2025 62 · 2026 44) · 2021–24 45**. Outcome = today's net % (−10 net stop · 5 × ATR(1h) trail · buyers-fade @+30 · 120 h).
- **Variables (13, five families), all known at the entry bar's open:** spot_share24 · taker24h · taker_red (F1 who buys) · oi_4h · oi_vs_px24 · funding (F2 positioning) · vol_conc24 · buyhrs12 · vol24_7d (F3 persistence) · vs_vwap24 · ret60 (F4 extension) · btc24 · btc_reg (F5 market). Cuts = 2025–26 medians or round numbers, written to cuts.json before any outcome was joined. Coverage 100 % on every variable in both eras. Join check: our taker24h / vol24_7d equal the walk set's own columns (max |Δ| 0.0000).
- **PASS (fixed):** good-side gap > 0 in 2025, 2026 and 2021–24 (≥ 5 per side) ∧ > 0 without the era's best 3 trades (2025–26 and 2021–24) ∧ one-sided family max-null p ≤ 0.10 on 2021–24 (day-block permutation, 13 variables, net clipped at +100, 4,000 draws) ∧ the good side keeps ≥ 60 % of the giants. 2D adds ≥ 2 BTC regime stretches on each side in each era and uses a 24-candidate within-era shuffle null (2,000).

## Verdict: NOTHING passes — no observe line, no change
- **1D: 0 of 13 pass.** Only 2 of 13 point the theory's way in all three eras, about what chance gives (≈ 1.6): **oi_4h** (OI rising over the last 4 h; gaps +4.8 / +35.7 / +8.1, w/o best 3 +8.7 / +3.6, keeps 14 / 18 and 6 / 6 giants) and **vol24_7d** (+3.9 / +18.5 / +6.5). Both fail the family null (2021–24 p 0.64 and 0.81; 2025–26 p 0.21 / 0.79). oi_4h is the theory's best read, but on 9 fills "OI falling" in 2021–24 it cannot be told apart from luck.
- **The squeeze theory's other legs point the WRONG way in 2026, where the giants are.** Negative funding (shorts crowded), no spot market, volume packed into one hour and fewer buy-hours were all on the giant side. In 2026 the coins with no spot market averaged +35.2 (35 % giants) against +1.5 for spot-listed coins. That is the Alpha-listing giants (BR, FHE, POWER, AKE …): perp-only, squeezed shorts, and still the biggest winners. "Spot-led = good" is refuted for ENCORE. (2021–24 cannot test it: 44 of 45 had spot.)
- **2D (BTC_BULL × 12 variables, 24 candidates): 0 pass.** The window-units rule is binding: in 2025–26 BTC was bull in 2 stretches and bear in only ONE (2025-11-18 → 2026-09-03, 51 fills), so no bear-regime rule can reach ≥ 2 stretches. The one candidate pointing the right way in all three eras is **ret60 ≤ 10.8 % inside BTC bear** (a calmer last hour in a bear market: +20.6 / +18.5 / +24.1, w/o best 3 +6.1 / +4.6). It fails on p (0.70), giants (5 / 9 kept) and stretches (1 / 1). Information only, not a line.
- **BTC regime 1D:** giants 9 bull / 9 bear in 2025–26 and 4 / 2 in 2021–24 (13 / 11 in all, after the crash guard), so there is no separation. This matches the coordinator's 1D read (13 / 12 before the guard).

## What it means
- On today's stack ENCORE's profit is all in the tail. In 2025–26 the 18 giants carry Σ +1,590 of Σ +1,301, so the other 88 fills net −289. In 2021–24 the 6 giants carry +289 of +301.
- Losers are fast stops: 2025 28 of 38 and 2026 25 of 29 hit the −10 stop, with a median hold of 8 h and 3 h. About half of them first reached +10 % (45 / 52 / 55 %). No giant ever hit the stop.
- No entry-time variable we can compute, read the way the theory predicts, tells a giant from a fast stop better than chance. That is the same answer as DL 681's blind screen, now under today's exit and with theory-directed variables. The trade is a lottery-ticket continuation: the edge is "take every qualifying re-buy and let the tail pay" (current rule).
- Do not build a filter that removes perp-only, short-squeezed or one-burst coins. That is where 2026's giants came from.
- Real ENCORE fills: not computed. No variable passed, so per the PREREG there is nothing to show.

## Blind spots
Order-book depth and refill · liquidation feed · alt breadth · spot-vs-perp lead (which venue moved first) · news and social attention · float and unlocks. The spot share is exact only as far as data.binance.vision spot files exist. A missing file is read as "no spot"; the symbol is tried as-is and then with the 1000 / 1000000 / 1M prefix removed. The 2025–26 no-spot names checked are Alpha / perp-only listings. In 2021–24 the variable is nearly constant (98 % spot), so it cannot be evaluated there. The median rule turned spot_share24 into "has a spot market" (2025–26 median = 0).

## Review (caveman, own code)
- look-ahead: OK. 1m features use bars < ent_t; OI uses the snapshot at or before ent − 5 min (≤ 30 min stale); funding is the last settlement strictly before entry (≤ 9 h); spot and perp volume use the 24 FULL hours before the entry hour; BTC 1h uses close ≤ ent; BTC daily uses the last day CLOSED before entry. No outcome column is read in `feat`.
- join keys: OK. Merges on (nm, pair, te) with validate one_to_one, and taker24h / vol24_7d recompute the walk's own values exactly.
- units: OK. Funding in % (base 0.01), OI / returns in %, the spot share is a ratio of quote USDT, and spot-file microsecond timestamps (2025+) are divided by 1,000.
- era split: OK. 2021–24 = nm OOS; 2025 / 2026 by entry year inside DEV.
- one-per-coin: OK. Rebuilt with SE.one on TODAY_h AFTER removing crash rows (an engine-blocked entry frees the coin), giving 106 / 45 = DL 695.
- crash guard: OK. enc_walk `crash` has no NaN; 15 of 710 rows are flagged.
- null: one-sided (t < 0 gives p ≈ 1). With about one fill a day the day-block permutation is close to a plain permutation. The net is clipped at +100 only inside the t statistic; the gaps shown are raw.
- disclosed: 2025–26 outcomes were already searched by DL 681, so its p is information only. The 1D "w/o best 3" removes the era's best 3 from either side. Ties go to the "other" side for > cuts (buyhrs12 > 7, spot > 0) and to the good side for funding ≤ 0.01.
- data: 0 fapi weight used. 114 metrics days and 298 spot days came from data.binance.vision; the 1m data was already cached.

---
# Raw output

cohort: parity today vs enc_walk FADE 0.0000 · one-per-coin before crash guard {'2025-26': 109, '2021-24': 49} · after guard: 2025-26 106 (2025 62 · 2026 44) · 2021-24 45
cuts (frozen before outcomes, cuts.json 2026-12-18T12:51): spot_share24 0 · taker24h 0.5062 · taker_red 0.4763 · oi_4h 0 · oi_vs_px24 -16.15 · funding 0.01 · vol_conc24 0.1311 · buyhrs12 7 · vol24_7d 1.325 · vs_vwap24 15.06 · ret60 10.78 · btc24 0 · btc_reg 0

## Anatomy (today's exit) — giants (≥ +30) / other winners (0 … +30) / losers (≤ 0)
| era | group | N | share | avg net | median hold h | avg REACH while held | REACH ≥ +10 first | stop | trail | fade | time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2025 | GIANT | 7 | 11% | +61.09 | 34.7 | +115.4 | 100% | 0 | 7 | 0 | 0 |
| 2025 | WIN <30 | 17 | 27% | +14.08 | 27.4 | +39.0 | 100% | 0 | 13 | 4 | 0 |
| 2025 | LOSER | 38 | 61% | -8.10 | 8.1 | +10.8 | 45% | 28 | 10 | 0 | 0 |
| 2026 | GIANT | 11 | 25% | +105.70 | 47.7 | +164.9 | 100% | 0 | 6 | 4 | 1 |
| 2026 | WIN <30 | 4 | 9% | +9.11 | 20.8 | +36.6 | 100% | 1 | 3 | 0 | 0 |
| 2026 | LOSER | 29 | 66% | -8.88 | 3.3 | +11.4 | 52% | 25 | 4 | 0 | 0 |
| 2021-24 | GIANT | 6 | 13% | +48.10 | 48.3 | +69.8 | 100% | 0 | 3 | 3 | 0 |
| 2021-24 | WIN <30 | 17 | 38% | +11.00 | 29.2 | +32.3 | 100% | 0 | 16 | 0 | 1 |
| 2021-24 | LOSER | 22 | 49% | -7.94 | 17.3 | +11.0 | 55% | 11 | 11 | 0 | 0 |
- 2025-26: N 106 · WR 37% · avg +12.27 · w/o best 3 +6.88 · giants 18 carry Σ +1590 of Σ +1301 · losers' median REACH +9.0 % · losers hold median 5.3 h vs giants 38.7 h
- 2021-24: N 45 · WR 51% · avg +6.69 · w/o best 3 +3.03 · giants 6 carry Σ +289 of Σ +301 · losers' median REACH +10.8 % · losers hold median 17.3 h vs giants 48.3 h

## 1D — GOOD side vs other (avg net %, raw) · gap = good − other · p = one-sided family max-null (day-block, 13 vars, net clipped +100, 4,000 draws)
| var | family | good side | coverage 25-26/21-24 | 2025 good N·avg·G% / other | 2026 good / other | 2021-24 good / other | gap 2025 · 2026 · 21-24 | w/o best 3 gap 25-26 · 21-24 | t·p 21-24 (decides) | t·p 25-26 (info) | giants kept 25-26 · 21-24 | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spot_share24 | F1 who buys | > 0 | 100%/100% | 33·+4.3·9% / 29·+7.5·14% | 18·+1.5·11% / 26·+35.2·35% | 44·+7.0·14% / 1·-5.9·0% | -3.2 · -33.7 · — | -7.1 · +9.1 | — · nan | -2.01 · 1.00 | 5/18 · 6/6 | fail |
| taker24h | F1 who buys | > 0.506 | 100%/100% | 40·+10.6·15% / 22·-2.9·5% | 13·+10.7·15% / 31·+25.9·29% | 34·+6.1·12% / 11·+8.6·18% | +13.5 · -15.2 · -2.5 | +1.4 · -1.3 | -0.37 · 1.00 | +0.01 · 1.00 | 8/18 · 4/6 | fail |
| taker_red | F1 who buys | > 0.476 | 100%/100% | 34·+5.4·9% / 28·+6.3·14% | 19·+12.8·16% / 25·+27.9·32% | 20·+6.7·10% / 25·+6.7·16% | -0.9 · -15.1 · -0.0 | -3.6 · +2.7 | -0.00 · 1.00 | -0.97 · 1.00 | 6/18 · 2/6 | fail |
| oi_4h | F2 positioning | > 0 | 100%/100% | 37·+7.7·14% / 25·+2.9·8% | 26·+36.0·35% / 18·+0.3·11% | 36·+8.3·17% / 9·+0.2·0% | +4.8 · +35.7 · +8.1 | +8.7 · +3.6 | +1.64 · 0.64 | +2.18 · 0.21 | 14/18 · 6/6 | fail |
| oi_vs_px24 | F2 positioning | > -16.2 | 100%/100% | 31·+2.9·6% / 31·+8.6·16% | 22·+21.1·23% / 22·+21.6·27% | 31·+8.4·16% / 14·+3.0·7% | -5.7 · -0.5 · +5.4 | -8.5 · +0.1 | +1.00 · 0.89 | -0.87 · 1.00 | 7/18 · 5/6 | fail |
| funding | F2 positioning | ≤ 0.01 | 100%/100% | 47·+4.2·11% / 15·+10.9·13% | 37·+16.4·22% / 7·+48.0·43% | 41·+7.4·15% / 4·-0.5·0% | -6.7 · -31.7 · — | -11.1 · +3.9 | +1.23 · 0.81 | -1.31 · 1.00 | 13/18 · 6/6 | fail |
| vol_conc24 | F3 persistence | ≤ 0.131 | 100%/100% | 26·+11.1·15% / 36·+2.0·8% | 27·+3.9·11% / 17·+49.1·47% | 13·+5.7·15% / 32·+7.1·12% | +9.1 · -45.2 · -1.4 | -5.1 · -7.6 | -0.20 · 1.00 | -1.07 · 1.00 | 7/18 · 2/6 | fail |
| buyhrs12 | F3 persistence | > 7 | 100%/100% | 34·+9.6·15% / 28·+1.1·7% | 16·+19.9·31% / 28·+22.3·21% | 29·+5.7·10% / 16·+8.5·19% | +8.5 · -2.4 · -2.8 | +5.7 · -3.8 | -0.45 · 1.00 | +0.75 · 0.94 | 10/18 · 3/6 | fail |
| vol24_7d | F3 persistence | > 1.33 | 100%/100% | 37·+7.4·11% / 25·+3.5·12% | 16·+33.1·38% / 28·+14.7·18% | 33·+8.4·15% / 12·+1.9·8% | +3.9 · +18.5 · +6.5 | +4.7 · +1.6 | +1.24 · 0.81 | +1.15 · 0.79 | 10/18 · 5/6 | fail |
| vs_vwap24 | F4 extension | ≤ 15.1 | 100%/100% | 27·+7.0·11% / 35·+4.9·11% | 26·+18.0·19% / 18·+26.3·33% | 25·+8.8·12% / 20·+4.1·15% | +2.1 · -8.4 · +4.7 | -4.9 · +4.6 | +0.78 · 0.94 | -0.43 · 1.00 | 8/18 · 3/6 | fail |
| ret60 | F4 extension | ≤ 10.8 | 100%/100% | 36·+5.4·11% / 26·+6.4·12% | 17·+26.1·24% / 27·+18.5·26% | 32·+8.7·16% / 13·+1.8·8% | -1.0 · +7.6 · +6.8 | -1.7 · +1.8 | +1.27 · 0.80 | -0.21 · 1.00 | 8/18 · 5/6 | fail |
| btc24 | F5 market | > 0 | 100%/100% | 38·+7.7·13% / 24·+2.8·8% | 21·+11.1·19% / 23·+30.8·30% | 27·+8.8·19% / 18·+3.4·6% | +4.9 · -19.7 · +5.4 | -1.4 · -0.7 | +0.95 · 0.90 | -0.52 · 1.00 | 9/18 · 5/6 | fail |
| btc_reg | F5 market | > 0 | 100%/100% | 45·+5.0·9% / 17·+8.0·18% | 10·+54.8·50% / 34·+11.6·18% | 32·+5.7·12% / 13·+9.1·15% | -3.1 · +43.2 · -3.4 | +5.3 · -1.2 | -0.45 · 1.00 | +0.33 · 0.99 | 9/18 · 4/6 | fail |

direction right in all three eras: 2 of 13 (oi_4h, vol24_7d) · by chance ≈ 13 × 1/8 ≈ 1.6
signs (2025 / 2026 / 2021-24, + = theory's side earned more): spot_share24 −−· · taker24h +−− · taker_red −−− · oi_4h +++ · oi_vs_px24 −−+ · funding −−· · vol_conc24 +−− · buyhrs12 +−− · vol24_7d +++ · vs_vwap24 +−+ · ret60 −++ · btc24 +−+ · btc_reg −+−
1D PASS: none

## REACH (best gain while held, %) by side — descriptive, 2025-26 · 2021-24
| var | good 25-26 | other 25-26 | good 21-24 | other 21-24 |
|---|---|---|---|---|
| spot_share24 | +26.8 | +51.0 | +27.3 | +10.2 |
| taker24h | +36.9 | +41.8 | +26.6 | +27.7 |
| taker_red | +31.3 | +47.5 | +29.9 | +24.4 |
| oi_4h | +48.9 | +25.4 | +28.5 | +20.3 |
| oi_vs_px24 | +33.4 | +45.3 | +28.8 | +22.5 |
| funding | +34.5 | +57.8 | +27.8 | +17.6 |
| vol_conc24 | +35.7 | +43.0 | +21.0 | +29.3 |
| buyhrs12 | +40.1 | +38.7 | +24.0 | +32.2 |
| vol24_7d | +43.3 | +35.4 | +28.8 | +21.7 |
| vs_vwap24 | +39.2 | +39.6 | +27.9 | +25.6 |
| ret60 | +39.5 | +39.2 | +28.3 | +23.5 |
| btc24 | +35.3 | +44.5 | +26.6 | +27.3 |
| btc_reg | +38.6 | +40.2 | +22.8 | +36.8 |

## ADDENDUM 1 — BTC daily regime (BTC_BULL = 1d EMA50 > EMA200, last closed day) × every variable
- 2025-26: bull 55 fills · 2 stretches · avg +14.01 · giants 9 | bear 51 fills · 1 stretches · avg +10.40 · giants 9
- 2021-24: bull 32 fills · 2 stretches · avg +5.71 · giants 4 | bear 13 fills · 2 stretches · avg +9.11 · giants 2

Quadrants per era: N · avg net · giants (GOOD side | other side), inside each regime; p = one-sided max-null over all 24 regime × variable candidates (shuffle within era, 2,000)
| var | regime | 2025 good | 2025 other | 2026 good | 2026 other | 2021-24 good | 2021-24 other | gap 25 · 26 · 21-24 | w/o best 3 25-26 · 21-24 | stretches good/other (25-26; 21-24) | p 21-24 · 25-26 | giants kept | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spot_share24 | bull | 29·+4.1·2 | 16·+6.4·2 | 2·+12.9·1 | 8·+65.2·4 | 31·+6.1·4 | 1·-5.9·0 | -2.3 · — · — | -9.1 · +7.7 | 2/2; 2/1 | nan · 1.00 | 3/9 · 4/4 | fail |
| spot_share24 | bear | 4·+5.5·1 | 13·+8.8·2 | 16·+0.1·1 | 18·+21.8·5 | 13·+9.1·2 | 0·—·0 | — · -21.7 · — | -9.2 · — | 1/1; 2/0 | nan · 1.00 | 2/9 · 2/2 (pooled 4/11) | fail |
| taker24h | bull | 28·+9.0·3 | 17·-1.7·1 | 0·—·0 | 10·+54.8·5 | 21·+4.2·2 | 11·+8.6·2 | +10.6 · — · -4.4 | +0.3 · -3.7 | 1/2; 2/2 | 1.00 · 1.00 | 3/9 · 2/4 | fail |
| taker24h | bear | 12·+14.4·3 | 5·-7.3·0 | 13·+10.7·2 | 21·+12.1·4 | 13·+9.1·2 | 0·—·0 | +21.7 · -1.4 · — | +7.1 · — | 1/1; 2/0 | nan · 1.00 | 5/9 · 2/2 (pooled 7/11) | fail |
| taker_red | bull | 25·+4.6·2 | 20·+5.3·2 | 4·+40.1·2 | 6·+64.6·3 | 15·+3.4·1 | 17·+7.8·3 | -0.7 · — · -4.4 | +0.1 · -2.6 | 2/2; 2/2 | 1.00 · 1.00 | 4/9 · 1/4 | fail |
| taker_red | bear | 9·+7.4·1 | 8·+8.7·2 | 15·+5.6·1 | 19·+16.3·5 | 5·+16.6·1 | 8·+4.4·1 | -1.3 · -10.8 · +12.2 | -5.7 · +10.4 | 1/1; 1/2 | 0.99 · 1.00 | 2/9 · 1/2 (pooled 3/11) | fail |
| oi_4h | bull | 27·+7.1·3 | 18·+1.7·1 | 8·+59.5·4 | 2·+35.7·1 | 25·+7.1·4 | 7·+0.7·0 | +5.4 · — · +6.4 | -0.9 · +1.1 | 2/2; 2/2 | 0.96 · 0.99 | 7/9 · 4/4 | fail |
| oi_4h | bear | 10·+9.4·2 | 7·+6.0·1 | 18·+25.5·5 | 16·-4.1·1 | 11·+11.0·2 | 2·-1.6·0 | +3.4 · +29.7 · — | +6.6 · -0.6 | 1/1; 1/2 | 0.93 · 0.43 | 7/9 · 2/2 (pooled 9/11) | fail |
| oi_vs_px24 | bull | 23·+0.3·1 | 22·+9.9·3 | 6·+50.5·2 | 4·+61.2·3 | 21·+6.1·3 | 11·+5.0·1 | -9.6 · — · +1.0 | -6.3 · -0.7 | 2/2; 2/2 | 1.00 · 1.00 | 3/9 · 3/4 | fail |
| oi_vs_px24 | bear | 8·+10.7·1 | 9·+5.7·2 | 16·+10.1·3 | 18·+12.9·3 | 10·+13.2·2 | 3·-4.6·0 | +5.0 · -2.7 · — | +2.5 · +3.7 | 1/1; 2/1 | 0.78 · 1.00 | 4/9 · 2/2 (pooled 6/11) | fail |
| funding | bull | 35·+4.1·3 | 10·+8.0·1 | 8·+51.4·4 | 2·+68.2·1 | 28·+6.6·4 | 4·-0.5·0 | -4.0 · — · — | -2.3 · +2.4 | 2/2; 2/1 | 0.97 · 1.00 | 7/9 · 4/4 | fail |
| funding | bear | 12·+4.5·2 | 5·+16.6·1 | 29·+6.7·4 | 5·+39.9·2 | 13·+9.1·2 | 0·—·0 | -12.1 · -33.3 · — | -12.6 · — | 1/1; 2/0 | nan · 1.00 | 6/9 · 2/2 (pooled 8/11) | fail |
| vol_conc24 | bull | 18·+12.2·2 | 27·+0.1·2 | 3·-8.9·0 | 7·+82.1·5 | 11·+8.3·2 | 21·+4.3·2 | +12.2 · — · +4.0 | -1.8 · -3.9 | 2/2; 2/2 | 1.00 · 1.00 | 2/9 · 2/4 | fail |
| vol_conc24 | bear | 8·+8.5·2 | 9·+7.6·1 | 24·+5.5·3 | 10·+26.1·3 | 2·-8.8·0 | 11·+12.4·2 | +0.8 · -20.6 · — | -4.0 · -8.5 | 1/1; 1/2 | 1.00 · 1.00 | 5/9 · 0/2 (pooled 5/11) | fail |
| buyhrs12 | bull | 26·+8.3·3 | 19·+0.4·1 | 1·+33.1·1 | 9·+57.2·4 | 18·+4.6·2 | 14·+7.1·2 | +7.9 · — · -2.5 | +0.5 · -3.4 | 2/2; 2/2 | 1.00 · 1.00 | 4/9 · 2/4 | fail |
| buyhrs12 | bear | 8·+13.9·2 | 9·+2.8·1 | 15·+19.0·4 | 19·+5.7·2 | 11·+7.4·1 | 2·+18.5·1 | +11.2 · +13.3 · — | +8.5 · +8.9 | 1/1; 2/1 | 1.00 · 0.86 | 6/9 · 1/2 (pooled 7/11) | fail |
| vol24_7d | bull | 31·+6.5·3 | 14·+1.5·1 | 2·+57.0·2 | 8·+54.2·3 | 24·+6.1·3 | 8·+4.5·1 | +5.0 · — · +1.6 | +3.6 · -4.1 | 2/2; 2/2 | 1.00 · 1.00 | 5/9 · 3/4 | fail |
| vol24_7d | bear | 6·+11.9·1 | 11·+5.9·2 | 14·+29.7·4 | 20·-1.1·2 | 9·+14.6·2 | 4·-3.3·0 | +6.0 · +30.9 · — | +3.0 · +2.1 | 1/1; 2/1 | 0.82 · 0.67 | 5/9 · 2/2 (pooled 7/11) | fail |
| vs_vwap24 | bull | 19·+5.1·1 | 26·+4.9·3 | 8·+41.1·3 | 2·+109.5·2 | 20·+7.1·2 | 12·+3.4·2 | +0.2 · — · +3.7 | -5.8 · +1.7 | 2/2; 2/2 | 1.00 · 1.00 | 4/9 · 2/4 | fail |
| vs_vwap24 | bear | 8·+11.5·2 | 9·+4.9·1 | 18·+7.7·2 | 16·+16.0·4 | 5·+15.5·1 | 8·+5.1·1 | +6.5 · -8.3 · +10.4 | +0.1 · +7.9 | 1/1; 1/2 | 1.00 · 1.00 | 4/9 · 1/2 (pooled 5/11) | fail |
| ret60 | bull | 30·+2.2·2 | 15·+10.5·2 | 3·+43.0·1 | 7·+59.8·4 | 25·+5.4·3 | 7·+6.7·1 | -8.3 · — · -1.3 | -17.4 · -0.4 | 2/2; 2/2 | 1.00 · 1.00 | 3/9 · 3/4 | fail |
| ret60 | bear | 6·+21.4·2 | 11·+0.7·1 | 14·+22.4·3 | 20·+4.0·3 | 7·+20.2·2 | 6·-3.9·0 | +20.6 · +18.5 · +24.1 | +6.1 · +4.6 | 1/1; 1/2 | 0.70 · 0.89 | 5/9 · 2/2 (pooled 7/11) | fail |
| btc24 | bull | 28·+8.2·3 | 17·-0.5·1 | 3·-9.9·0 | 7·+82.5·5 | 20·+10.4·4 | 12·-2.1·0 | +8.7 · — · +12.6 | -4.7 · +6.3 | 2/2; 2/2 | 0.58 · 1.00 | 3/9 · 4/4 | fail |
| btc24 | bear | 10·+6.2·2 | 7·+10.6·1 | 18·+14.6·4 | 16·+8.2·2 | 7·+4.4·1 | 6·+14.6·1 | -4.4 · +6.4 · -10.3 | +1.4 · -12.0 | 1/1; 2/1 | 1.00 · 1.00 | 6/9 · 1/2 (pooled 7/11) | fail |

2D PASS: none
2D candidates with the theory's direction in all three eras: 1 of 24 (many eras have < 5 per side inside a regime → fail by rule)

VERDICT: NOTHING passes — no observe line, no change
