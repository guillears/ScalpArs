# HT_GAP_PATH — the futures-vs-spot gap's PATH inside the trade (with open interest and flow) as an HT sell trigger (PREREG, 2026-12-21, before any number)

Operator 12-21: "do not study just the gap, but yes the whole history of the gap within the trade, something that might indicate the trigger for
selling, like this case" (EDEN table: gap −0.85 % at entry → −1.23 % at 07:40 next to the top, OI +$1.25M to its 07:50 peak, aggressive buy ÷ sell
1.05 → 0.77 by 08:00).

## Prior (not repeated, machinery re-used)
- STATE_EXIT 11-21 (HT / FB / EXH): every in-trade STATE incl. OI, top-trader and taker L/S from the 5m metrics and funding, 1D + every 2D quadrant,
  circular-shift null → 0 survivors. It had NO premium and no change-over-window of the premium.
- HT_PREMIUM 12-21 (today): premium LEVEL at entry = no separator (AUC 0.49–0.56); level exit ≤ −1 % FAIL; post-hoc lead "widened 0.3 pts while
  ≥ +1 % up" → its frozen backtest step runs separately (HT_PREMIUM_BT) and is reported on its own.
- DL 716 / 768 / 772: order-flow, one-minute shock and crowded pause exits FAIL (they fired on winners on the way up).
**New here:** the premium's path (change since entry, over 15 / 30 min, new widest since entry, slope) and its JOINT shape with OI and flow.

## Theory (written before any number)
"Futures sellers absorbing a rally": while the trade is up, the futures price falls further below spot (sellers in futures lean on the rise) at the
same time as open interest RISES (those sellers are opening new shorts, not longs closing) → the futures leg can no longer lift the price; the spike
is being capped. Confirmation: aggressive flow turns to selling. Counter-pattern (not a sell): the gap widens while OI FALLS (shorts covering /
longs leaving with no new supply) — ambiguous, reported only.

## Data (per fill, every 5m close from the entry to today's exit)
- premium: Binance `premiumIndexKlines` 5m close (HT_PREMIUM cache) — P(t), P0 = last close before entry.
- open interest $, top-trader long/short position ratio, taker buy/sell volume ratio: data.binance.vision daily 5m metrics
  (scripts/STATE_EXIT_2026-11-21_common.py fetch_mday / metrics; cached under its met/ folder). A fill with no metrics day keeps its premium-only reads.
- price: 1m futures bars (HT_DELAY cache); net = net-exact as HT_WILLY_EXIT.
- Features at a 5m close t (all known at t): netnow, peak so far, dd from peak, dP_entry = P(t) − P0, dP15 / dP30 = change over 3 / 6 bars,
  newlow = P(t) < min(P since entry) − 0.10, dOI30 % (6 bars), dOI_entry %, taker15 = mean taker ratio last 3 bars, dtop30 = change of the top-trader ratio.

## Theory rules (primary family — 4 rules, frozen; sell at the 1m close ending at t, taker 0.05 + 0.10 slip; today's exit otherwise)
- **A1 ABSORB:** netnow ≥ +1 ∧ dP30 ≤ −0.20 ∧ dOI30 > 0
- **A2 ABSORB_CONFIRM:** A1 ∧ taker15 < 1.0
- **A3 NEW_WIDEST:** netnow ≥ +1 ∧ newlow (gap widest since entry by ≥ 0.10 pts) ∧ dOI_entry > 0
- **A4 ABSORB_FROM_ENTRY:** netnow ≥ +1 ∧ dP_entry ≤ −0.30 ∧ dOI_entry > 0
(Counter-pattern C1: netnow ≥ +1 ∧ dP30 ≤ −0.20 ∧ dOI30 ≤ 0 — reported, decides nothing.)

## Broad screen (secondary — a screen, not a ship list)
Every feature above at sign (or median) / terciles, + every 2D pair of features, each crossed with netnow ≥ +1; thresholds frozen on BT 2025 (DESIGN)
decision points; statistic = mean per-fill Δ vs today; null = circular shift of each fill's condition sequence within its own in-trade bars,
300 shuffles, family-wise max. Coverage table + blind spots (fills / bars with no metrics) printed first.

## Sets
DESIGN = BT 2025 (120) · HOLDOUT = BT 2026 (216) · REAL = master 13 + batch 32 (today's stack, HT_WILLY_EXIT fills.csv), EDEN + OUSDT 12-16 (the motivating
cases) shown apart AND kept out of every leg.

## Pass bar (pre-committed; real fills lead — master over backtest)
A rule is a CANDIDATE (→ observe-only line first, operator decides) only if: Δ > 0 on REAL master AND REAL batch (ex-motivating), each > 0 without its
best fill · stops saved $ ≥ TPs cut $ on REAL · Δ ≥ 0 on HOLDOUT (backtest disagreement = stated caveat, not a veto, per MASTER OVER BACKTEST —
but a negative DESIGN and HOLDOUT both = no candidate) · ≥ 5 real fires on ≥ 4 days · screen rules must also beat their family-wise null on DESIGN.
Shown for every rule: N fires, saved / cut, Δ per set, DCR %/day, max DD, worst day, leave-one-out.
