# HT_GAP_ENTRY — block WILLY_HT entries when futures trade below spot at the entry (PREREG, written 2026-12-21)

Operator 12-21: "yes pre-register and run it, theory first", after the bucket table (HT_PREMIUM / chat): the −1.0 … −0.5 % band lost in every set
(real 2 · 0 %, BT 2025 11 · 27 %, BT 2026 14 · 21 %); ≤ −1 % split (real 8 · 75 % vs BT 2025 16 · 19 %).
**Disclosure:** these buckets were SEEN before this file (exploratory, same data). The test below therefore cannot be out-of-sample on these 381 fills;
its value is the locked expectancy bar + the frozen bands + an observe line for fresh fills. Nothing here can arm a filter.

## Prior (not repeated)
DL 798 HT W/L on every entry stamp (incl. entry_funding_rate) → nothing · HT_PREMIUM 12-21 Part A (premium at entry: AUC 0.49–0.56, real fills only) ·
DL 580 CROWDED_LONGS (funding > 0) observe · DL 662 Frenzy longs exempt from the funding guard. New: the premium BAND at entry on the backtest.

## Theory (both sides, before the test)
- **Against the trade (block):** HT buys the first red 5m bar after a spike. If futures already trade 0.5–1 % under spot at that moment, futures sellers
  outweigh the spot bid — the bounce HT needs has no futures demand behind it, and the discount says the selling is still being absorbed.
- **For the trade (do not block):** a crash-sized discount (−4 … −8 %) is a liquidation flush: forced futures selling that snaps back with the spot bid.
- Predicted shape: the mid band (−1.0 … −0.5) bad; the deep band ambiguous (flush vs sustained selling).

## Variable
P0 = Binance premium index (futures vs spot index) of the last 5m bar CLOSED before the entry minute, in % (HT_PREMIUM cache, 381 / 381 scored).
Live equivalent = the engine's premiumIndex read at the red-bar decision (not stamped today → blind spot: a 0–5 min lag vs this read).

## Cohorts to block (frozen)
- **Primary B1:** −1.0 < P0 ≤ −0.5
- Secondary B2: P0 ≤ −0.2 (everything below) · B3: P0 ≤ −1.0
## Sets
REAL master 13 · REAL current batch 32 (11-18 → 12-21, incl. EDEN — the motivating fill is reported, never used to pick the band) · BACKTEST 2025 120 ·
2026 216 (HT_DELAY crash-kept set, today's exit, net-exact walk). Refused HT setups are NOT priced here (blind spot; COHORT COMPLETENESS caveat).

## Locked bar (CLAUDE.md "Pattern C → FILTER", expectancy version) on the blocked cohort, de-multiplied (one size)
① WR below HT's breakeven WR = |avg loss| / (avg win + |avg loss|) of today's kept fills (computed on all 381) ·
② avg %/fill < 0 with ≥ 95 % confidence by a WINDOW-clustered bootstrap (window = UTC day; 4,000 resamples) ·
③ ≥ 8 distinct windows, no single window or pair ≥ 50 % of the cohort loss · ④ N ≥ 15.
Judged on the pooled cohort (real + backtest; real alone cannot reach N 15) AND required direction-consistent: avg < 0 in BT 2025, BT 2026 and in REAL
(REAL with N < 5 = "not contradicting" only if its avg ≤ 0). Then the 30–50 % in-sample haircut is stated.
Shown per set: before → after N · WR · %/fill · DCR %/day (one size 0.75 × 0.24375 × 8, every calendar day) · max DD · worst day · leave-one-out.
**Outcome rule:** pass → an OBSERVE-only line (OBSERVE-FIRST rule; the bands were seen) for fresh HT fills, armed only by the operator after it meets the
gates on fresh fills; fail → NO CHANGE.
