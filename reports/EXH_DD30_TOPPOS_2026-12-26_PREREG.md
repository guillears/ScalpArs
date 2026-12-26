# EXH_DD30_TOPPOS — deep dive on the two EXH watch filters (pre-registered 2026-12-26, before any new outcome join; research only)
**Already known (not re-opened):** BTC ≤ −30 %: DL 759 (B30 24 · −0.42), DL 832 lead A FAIL (unseen 7 · +4.37), DL 837 (paired with 9 items, "BTC bounce" reverses at −20 / −25 %). Top-trader cut: DL 771 on our
recorder only (45 · +1.82 vs −0.67 = the opposite), forward 6 · −1.57 vs 5 · +5.27; the same feature FAILED for DIST on the archive (12-19, U-shaped). **New:** the top-trader feature on the archive (2021-12 →) for EXH;
theory pairs; a larger crash sample; overlap with the armed filters.
**The trade:** short a coin whose push just ran out at a fresh 24 h high. It wins if the buyers are spent; it loses if shorts are the fuel (squeeze) or the whole market bounces.
**Cohorts (today's rules incl. DL 832 + 838, TP 6, X 0.609, funding in):** backtest 2024-06 → 2026-11 · older 2020-09 → 2024-05 (top traders only from 2021-12) · B28 · live. Sensitivity for the BTC filter: the older-years EXH signals BEFORE
the spot-share / OI rules, at BTC ≤ −30 % (information).
**F30** = top-trader position L/S change over 30 min, scout_exh_toppos_771.toppos_chg lag rule on data.binance.vision metrics; parity gate against the recorder: median |diff| ≤ 0.02, zone agreement ≥ 80 %. Unreadable = never "rest".
**1D:** T ≤ −0.01 (frozen); also relative change (÷ level) and quintiles as shape. D ≤ −30 (frozen); dose −10 / −15 / −20 / −25 / −30 / −35.
**2D theory pairs (loser side stated first):**
- T1 cut ∧ OI up 1 h = big accounts opening SHORTS → squeeze fuel → loses · T2 cut ∧ OI down 1 h = longs leaving, the push is over → wins · T3 cut ∧ coin still up in the last hour (sold into strength) → wins ·
  T4 cut ∧ settled funding ≤ −0.10 % = shorts crowded → loses · T5 cut ∧ global accounts L/S rising 30 min (small traders buy what big ones sell) → wins · T6 cut ∧ BTC up 4 h → loses.
- D1 deep ∧ BTC up 4 h (market bounce) → loses · D2 deep ∧ BTC down 4 h → wins · D3 deep ∧ funding ≤ −0.10 % → loses · D4 deep ∧ market ≤ 38 % bearish (broad bounce) → loses · D5 deep ∧ top-trader cut. Deep = −30 on B28 / live, and −20
  on the backtest / older years as the readable proxy (said plainly).
**Then exhaustive:** each filter × every scored variable (cuts at the 20 / 33 / 50 / 67 / 80 % points, both sides), day-cluster sign-flip null over the whole family.
**Correlation:** overlap (share, phi) of both zones with each other and with today's armed filters' inputs, and the effect inside / outside.
**Pass as a filter:** backtest zone avg < 0 and < rest, family luck p ≤ 0.05, same direction in the older years AND B28, N ≥ 15 on ≥ 8 days, worse in ≥ 60 % of half-years, %/day not lower. **Worth-trading bar (operator):** a zone
≥ 0.8 pts worse than the rest with luck p ≤ 0.05 and the same sign in all three samples is also brought. Anything else = watch or retire.
