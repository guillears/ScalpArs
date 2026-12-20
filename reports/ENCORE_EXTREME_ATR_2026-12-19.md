# ENCORE_LONG at EXTREME ATR(1h) at entry — take the re-buy or not? (2026-12-19, research only)

PREREG (frozen before any extreme-bucket number): reports/ENCORE_EXTREME_ATR_2026-12-19_PREREG.md · script: scripts/ENCORE_EXTREME_ATR_2026-12-19.py · raw: reports/ENCORE_EXTREME_ATR_2026-12-19_raw.md

## Question
INIT ENCORE 12-19 22:00 UTC entered at ATR(1h) 13.1 % of price → trail 5 × ATR ≈ 65 % under the best, −10 stop one average hour away. Should ENCORE buy coins moving ≥ 10 % an hour at all? Operator had asked on 12-18 whether the trail should depend on ATR; that study read ATR only as an EXIT (cap) question with terciles ending at 5.83 % — the extreme end was never read (my miss).

## Theory
For a block: −10 stop = 1 ATR → noise hits it; trail inactive until +40–60 %; random walk between −1 / +3 ATR hits −1 first ≈ 75 %. Against: extreme ATR = manias where the giants live. Discriminator: WR / median / stop share vs avg with and without the best 3.

## ① Current batch (real fills, ATR(1h) at entry)
| ATR at entry | closed fills | Σ booked | avg |
|---|---|---|---|
| ≥ 10 % | 1 (EVAA 12-03, 16.1 %) | −9.7 | −9.7 |
| 8–10 % | 1 (O 12-18, 8.4 %) | −8.1 | −8.1 |
| < 8 % | 4 (5.8–6.7 %) | −12.4 | −3.1 |
Open: INIT 12-19 at 13.1 % (+5.2 now, best +12.9 — screenshot read). N too small to read — information only.

## ② Backtest (710 walked ≥ $130M re-buys, live rule, today's exit, one per coin; 2025-26 109 · 2021-24 49)
ATR at entry: 2025-26 median 4.9 % / p90 8.3 % / max 38.5 %; 2021-24 median 3.6 % / p90 5.4 % / max 13.1 %.

| era | slice | N | WR | avg | w/o best 3 | median | stop / trail / fade-end | giants ≥ +30 |
|---|---|---|---|---|---|---|---|---|
| 2025-26 | all | 109 | 36 % | +11.65 | +6.40 | −7.70 | 52 / 39 / 8 % | 18 |
| 2025-26 | ATR ≥ 8 | 14 | 21 % | +14.66 | −9.93 | −10.09 | 79 / 21 / 0 % | 3 |
| 2025-26 | **ATR ≥ 10** | **9** | **33 %** | **+28.41** | **−9.80** | **−10.09** | 67 / 33 / 0 % | **3** |
| 2025-26 | ATR ≥ 12 | 6 | 50 % | +47.69 | −9.44 | +28.50 | 50 / 50 / 0 % | 3 |
| 2025-26 | ATR < 10 | 100 | 36 % | +10.14 | +4.58 | −7.36 | 51 / 40 / 9 % | 15 |
| 2025 | ATR ≥ 10 | 1 | 0 % | −10.10 | n/a (N 1) | −10.10 | stop | 0 |
| 2026 | ATR ≥ 10 | 8 | 38 % | +33.22 | −9.74 | −9.12 | 62 / 38 / 0 % | 3 |
| 2021-24 | ATR ≥ 10 | 1 | 0 % | −8.19 | n/a (N 1) | −8.19 | stop | 0 |

The 9 extreme re-buys of 2025-26: six stops at ≈ −10 (Σ ≈ −59) and three giants — POWER 02-24 (ATR 14.6) +168.5, AKE 11-06 (13.5) +80.8, EVAA 07-12 (38.5) +65.1 — all three sold by the wide trail after long runs.

**Removal case at 0.75 × 5× (X 0.914) — %/day · max DD · worst day**
| era | today | block ≥ 8 | block ≥ 10 | block ≥ 12 |
|---|---|---|---|---|
| 2025-26 | +0.942 · −53.5 · −18.5 | +0.838 · −55.7 · −18.4 | +0.764 · −63.4 · −18.5 | +0.721 · −66.8 · −18.5 |
| 2021-24 | +0.222 · −37.6 · −16.7 | +0.230 · −37.6 · −9.4 | same | same |

## Frozen bar (10 % cut)
① WR 33 % vs breakeven 15 % → fail · ② P(avg < 0) 0.07 (avg is +28) → fail · ③ 8 days, top pair 17 %, top day 34 % → pass · ④ N 9 → fail · ⑤ 2021-24 1 row → NOT TESTABLE · ⑥ %/day lower (+0.94 → +0.76), max DD worse (−53 → −63) → fail.

## Verdict: NO CHANGE — no filter, no observe line (blocked avg positive)

## What it means
- Both theories are true at once: at extreme ATR the trade IS a coin flip weighted to the stop (two thirds hit −10, median −10, without the best 3 −9.8) — AND one in three is a giant (+65…+168). It is a lottery ticket with a positive payoff in the backtest: 6 × −10 vs 3 × ≈ +105.
- The "crazy" +57 % trail is exactly what let those three run: POWER / AKE / EVAA had ATR 13–38 %; any tight line sells them on their first 15–25 % shake (the 12-18 cap study: cost sits where the giants are).
- Blocking ≥ 10 % would have removed 3 of the 18 giants and ≈ 20 % of the 2025-26 return, and made the drawdown worse (the giants were what pulled the curve back up).
- Caveats: N 9, all three giants in 2026 (mania year), 2025 and 2021-24 have 1 extreme row each (−10.1 / −8.2) — the positive average rests on 3 trades; 30–50 % haircut still leaves it positive, but it is fragile. The current batch's one closed extreme fill lost −9.7.
- For the open INIT: expect ≈ 2 / 3 odds of the −10 stop and ≈ 1 / 3 of a long run; the trail is not supposed to protect +13 % on a coin moving 13 % an hour.
- Re-open with new data: ≥ 10 fresh extreme-ATR (≥ 10 %) ENCORE fills (real + backtest refresh) — if their avg without the best 3 stays ≈ −10 AND no giant appears, re-read; the frozen 10 % cut is the only one to test.

## Addendum 1 — buyers-fade arm on the extreme-ATR re-buys (PREREG addendum 1; script scripts/ENCORE_EXTREME_ATR_FADE_2026-12-19.py; parity arm 30 = today 0.0)
| arm (ATR ≥ 10 % rows only) | Σ 10 rows | avg | giants Σ (3) | losers Σ (7) | what changed |
|---|---|---|---|---|---|
| +30 (today) | +247.5 | +24.8 | +314.5 | −67.0 | — |
| +10 | +108.7 | +10.9 | +155.5 | −46.8 | EVAA 07-10 −10.1 → +10.1 · POWER +168.5 → **+9.5** |
| +15 / +20 / +50 | +247.5 | +24.8 | +314.5 | −67.0 | nothing |
**Verdict: NO CHANGE, no observe line** (frozen rule: keep all 3 giants AND rescue ≥ 2 of 3 losers — no cell does). BAS 10-22 reached +35.9 above the +30 arm and still stopped at −10: the fade SIGNAL (net buying collapse after a fresh high) never fired — the arm level is not what failed there. A lower arm only adds early sales, and the first one sold the biggest giant at +9.5. Consistent with DL 776 (all-trade arm test: hurts 2026).

## Addendum 2 — other exits on the extreme-ATR (≥ 10 %) re-buys (PREREG addendum 2; scripts/ENCORE_EXTREME_ATR_EXITS_2026-12-19.py; parity today 0.0)
| exit (extremes only) | Σ 10 rows | giants Σ (kept) | losers Σ |
|---|---|---|---|
| today | +247.5 | +314.5 (100 %) | −67.0 |
| **L15F0: best ≥ +15 → floor 0 net** | **+267.5** | **+314.5 (100 %)** | **−47.0** (BAS, ARC → ≈ 0) |
| L15F5 (post-hoc check added after the frozen cells, = ENCORE_LOCK's +15 → +5) | +141.4 | +178.3 (57 %) | −37.0 |
| L30F10 | +196.5 | +243.5 (77 %) | −47.0 |
| L20F5 | +186.6 | +238.6 (76 %) | −52.0 |
| L10F0 | +194.2 | +231.3 (74 %) | −37.0 |
| CAP20 | +242.1 | +286.5 (91 %) | −44.5 |
| CAP25 | +244.2 | +299.4 (95 %) | −55.2 |
| CAP30 | +231.7 | +293.6 (93 %) | −62.0 |
- 4 of the 7 losers never went above +8 (SOL, BULLA, JCT, AKE 11-10): no exit rescues them — they are the coin-flip side of the trade.
- By the letter of the frozen rule (giants ≥ 90 % ∧ losers better) L15F0, CAP20, CAP25, CAP30 qualify; only L15F0 also raises the total. Caps were refuted on all trades 12-18 and lower the total here → not proposed.
- **L15F0 is a knife edge:** AKE 11-06 dipped to between 0 and +5 after passing +15 — floor 0 keeps the +80.8 giant, floor +5 sells it at +4.9. The +20 gain is BAS + ARC (2 trades). Information only (N 10; 2021–24 1 row).
- **Frozen rule outcome: OBSERVE** (L15F0, and by the letter CAP20 / 25 / 30). **Final: overridden — no observe line.** Caps: refuted on all trades 12-18 and lower the total here. L15F0: a knife edge resting on 2 trades, and addendum 3 (POST-HOC) shows the same lock loses in 2025–26 and is non-monotonic across ATR. The override rests on post-hoc evidence — disclosed; the watch line was offered to the operator, then withdrawn after addendum 3.

## Addendum 3 — lock grid on ALL trades by ATR (information, post-hoc; scripts/ENCORE_EXTREME_ATR_LOCKS_2026-12-19.py; parity 0.0)
| era | ATR | N | today Σ | +15→0 | +15→+5 | +20→+5 | +30→+10 |
|---|---|---|---|---|---|---|---|
| 2025-26 | < 10 | 100 | +1014 | −82 (14/15 giants) | −132 (12/15) | −14 (13/15) | −276 (13/15) |
| 2025-26 | ≥ 10 | 9 | +256 | +20 (3/3) | −106 (1/3) | −61 (2/3) | −51 (2/3) |
| 2025-26 | all | 109 | +1270 | −62 | −238 | −75 | −327 |
| 2021-24 | all | 49 | +332 | +32 | +93 | +60 | −40 |

By ATR bucket, 2025–26 (Δ, giants kept): +15→0 <5 +13 (9/9) · 5–8 −105 (5/6) · 8–10 +10 · ≥10 +20 (3/3); +20→+5 <5 −19 · 5–8 +5 · ≥10 −61; 2021–24 +15→0 <5 +30 · 5–8 +2. One-per-coin set fixed under today's exit (a lock exiting earlier could free a coin for a re-buy the set skipped — not modelled; information only).
2026 alone: −85 / −166 / −21 / −349. Every lock loses in 2025–26 (giants cut); some win in 2021–24 — the DL 681 / 776 pattern. The ≥ 10 % "+20" of +15→0 is two trades. **NO CHANGE, no watch line recommended.**
