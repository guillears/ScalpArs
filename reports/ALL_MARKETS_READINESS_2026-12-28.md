# Is the bot ready for every market condition? (2026-12-28)
Plan: ALL_MARKETS_READINESS_2026-12-28_PREREG.md. Scripts: scripts/ALL_MARKETS_READINESS_2026-12-28_{1,2,3}.py. Research only. Today's rules, 2023-07 -> 2026-11 (HT / WILLY from 2025); the filters were chosen on this data.
## Average per trade (trades)
| Condition (share of time) | HT | WILLY | ENCORE | EXH | DIST | Account per day (sum) |
|---|---|---|---|---|---|---|
| Crash (2 %) | +2.63 (6) | -1.03 (9) | +54.97 (4) | +0.57 (9) | +1.83 (17) | +6.60 % |
| Rally (9 %) | +1.34 (13) | +0.11 (37) | -0.98 (12) | +0.24 (252) | +0.76 (186) | +1.20 % |
| Bull pullback (9 %) | +0.06 (17) | -0.06 (37) | -2.21 (10) | +1.23 (91) | +1.37 (76) | +0.89 % |
| Bull quiet (56 %) | +0.15 (82) | +0.23 (202) | +13.82 (58) | +1.23 (702) | +1.08 (601) | +2.03 % |
| Bear bounce (4 %) | +1.31 (28) | -0.16 (45) | +23.67 (8) | +2.50 (70) | +1.21 (88) | +6.71 % |
| Bear fall (4 %) | +0.49 (22) | **-0.85 (31)** | +10.74 (6) | +1.36 (73) | -0.07 (41) | +1.49 % |
| Bear quiet (17 %) | +0.06 (97) | -0.06 (153) | +8.04 (37) | +1.30 (335) | +1.91 (292) | +3.45 % |
## Biggest falls
2023-25: -34 % (2024-11-13 -> 18), -26 % (2024-03-04 -> 09), -26 % (2024-02-10 -> 19): only shorts lost, 72-86 % of the time in a rally. 2025-26: -57 % (2025-09-20 -> 10-08, 31 % rally, DIST) · -45 % (2026-01-28 -> 02-11, bear fall + crash: DIST -24, HT -15, WILLY -14) · -44 % · -42 % · -39 %.
## Rally protections (trades · %/day / fall / worst day)
| | 2025-02 -> 2026-11 | 2023-07 -> 2025-02 | 2025-26 with 1-8 Oct taken out |
|---|---|---|---|
| Today | 2,689 · +2.70 / -57 / -23 | 833 · +1.02 / -34 / -30 | 2,626 · +2.78 / -45 |
| DIST off in a rally | 2,633 · +2.71 / -45 / -23 | 736 · +0.92 / -28 / -20 | 2,584 · +2.72 / -45 |
| DIST off at new highs | 2,639 · +2.67 / -45 / -23 | 786 · +1.02 / -26 / -20 | 2,592 · +2.70 / -45 |
| DIST skips coins up >= 30 % in a rally | 2,662 · +2.74 / -45 / -23 | 815 · +1.03 / -32 / -28 | 2,606 · +2.78 / -45 |
| EXH A30 filter in a rally (DL 860) | 2,652 · +2.74 / -53 / -23 | 758 · +1.06 / -25 / -22 | 2,596 · +2.81 / -45 |
| **EXH A30 + DIST off in a rally** | 2,594 · +2.75 / -45 / -23 | 652 · +0.99 / -25 / **-9** | 2,552 · +2.75 / -45 |
| EXH A30 + DIST coins >= 30 % | 2,624 · +2.78 / -45 / -23 | 739 · +1.08 / -25 / -16 | 2,575 · +2.81 / -45 |
| Both off in a rally | 2,565 · +2.71 / -45 / -25 | 556 · +0.87 / -25 / -9 | 2,530 · +2.71 / -45 |
**Decided by the operator (12-28): only the EXH A30 filter is built (DL 865); DIST stays exactly as it is** — switching it off in a rally removes 186 trades that earn +0.76 % each. First proposal, withdrawn: EXH A30 + DIST off in a rally. The coin >= 30 % version scores a little higher but fails its own checks (DL 863). DIST's rally trades without 1-8 Oct made +1.30: this is protection, not extra profit. B28 / live: 0 trades in a rally.
Still open: WILLY (no edge in most conditions, worst in a bear fall), the 2026-01/02 bear fall (-45 %).
## Per sleeve, before -> after (trades taken in the account; %/day / fall of the sleeve alone)
| | 2025-02 -> 2026-11 | 2023-07 -> 2025-02 |
|---|---|---|
| EXH | 935 · 58 % · +1.20 (+1.06 / -39) -> 902 · 59 % · +1.32 (+1.10 / -33) | 486 · 53 % · +1.15 (+0.51 / -38) -> 415 · 56 % · +1.40 (+0.58 / -17) |
| DIST | 901 · 44 % · +1.07 (+0.89 / -50) -> 839 · 44 % · +1.12 (+0.88 / -43) | 306 · 44 % · +1.26 (+0.42 / -24) -> 196 · 47 % · +1.62 (+0.32 / -21) |
| HT / WILLY / ENCORE | unchanged (253 / 498 / 102) | unchanged (0 / 10 / 31) |
DIST off: 25.3 of 649 days (3.9 %) and 79.6 of 583 days (13.7 %); 190 stretches, median 3-4 h, longest 151 h (from 2024-11-07) and 125 h (from 2025-10-02). Since 2026-11-14: 0 hours. 1-8 Oct 2025: 17 of DIST's 26 trades blocked (12 % · -4.68), 9 remain (22 % · -2.24).

## Addendum: re-priced with the code the bot runs (DL 865)
The archive's ratio files label rows 5 min early from 2024-05 on, not before. The live rule uses the row ≥ 10 min old, which equals the study from 2024-05 (130 / 130 signals, rally state 661 / 661 hours) and one row fresher than the study before.
| | EXH alone | Whole account |
|---|---|---|
| 2025-02 -> 2026-11 | 1,005 · 58 % · +1.21 (+1.06 / -39) -> 966 · 59 % · +1.31 (+1.10 / -33) | 2,689 · +2.70 / -57 / -23 -> 2,652 · +2.74 / -53 / -23 |
| 2023-07 -> 2025-02 | 524 · 52 % · +1.01 (+0.51 / -38) -> 421 · 55 % · +1.37 (+0.57 / -17) | 833 · +1.02 / -34 / -30 -> 744 · +1.06 / -25 / -22 |
Skipped: 39 · 36 % · -1.16 and 103 · 40 % · -0.44; kept in a rally 110 · 56 % · +1.37. B28 (48) and live (6): 0 in a rally, unchanged.
**Weak point found while building:** the skipped group depends on the ratio row's age (file label 5 / 10 / 15 / 20 min before the signal: -0.10 / -0.61 / -0.86 / -1.27); it stays 1.5 points or more under the kept one at every age.
