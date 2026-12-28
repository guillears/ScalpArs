# BTC rally x one coin variable, for the shorts (2026-12-28)
Plan: SHORTS_RALLY_PAIR_2026-12-28_PREREG.md. Scripts: scripts/SHORTS_RALLY_PAIR_2026-12-28_{1..5}.py. Rally = DL 859's state. Today's rules, 2023-07 -> 2026-11, research only.
| Set | Rally trades | Variables / cells | Best split by luck | Cells agree between the two periods (r, luck) |
|---|---|---|---|---|
| EXH | 252 | 36 / 317 | 6.6 % | 0.33, 2 % |
| DIST | 186 | 54 / 460 | 45 % | 0.34, 2 % |
| Both, shared variables | 438 | 18 / 159 | 17 % | - |
**EXH: top traders' long/short ACCOUNT ratio, change over the last 30 min.** Not falling by 0.05 or more -> the short loses, only in a rally:
| | Skipped | Kept |
|---|---|---|
| Rally, all | 126 · 37 % · -0.86 | 126 · 56 % · +1.34 |
| 2023-07 -> 2025-02 | 87 · 37 % · -0.73 | - |
| 2025-02 -> 2026-11 | 39 · 36 % · -1.16 | - |
| No rally, same cut | 653 · 58 % · +1.36 | 627 · 58 % · +1.28 |
| Refused EXH signals in a rally (never used, to 2025-01) | 68 · 37 % · -0.10 | 125 · 44 % · +0.35 |
| 2020-09 -> 2023-06 (thin) | 11 · 45 % · +0.55 | 8 · 62 % · +1.82 |
P(skipped < 0) 0.95; 12 episodes, 9 negative; cuts -0.2 / -0.15 / -0.1 / 0 / 0.05 / 0.1: -0.17 / -0.29 / -0.51 / -0.85 / -0.75 / -1.59; 7 other rally definitions: -0.24 to -0.84. The found cut was -0.077, rounded to -0.05 (also the median).
**DIST: coin already up >= 40 % in its push:** 74 · 31 % · -0.90 (-0.73 / -1.02) vs 112 · 49 % · +1.85; luck 45 %, refused signals (>= 45 %) 70 · +0.72 against -> not proven.
| Whole account, trades · %/day / max DD / worst day | 2025-02 -> 2026-11 | 2023-07 -> 2025-02 |
|---|---|---|
| Today | 2,689 · +2.70 / -57 / -23 | 833 · +1.02 / -34 / -30 |
| Both shorts half size in the rally (DL 859) | 2,689 · +2.71 / -45 / -24 | 833 · +0.95 / -25 / -16 |
| EXH filter | 2,652 · +2.74 / -53 / -23 | 758 · +1.06 / -25 / -22 |
| EXH filter + DIST half size in the rally | 2,652 · +2.74 / -45 / -23 | 758 · +1.03 / -25 / -15 |
| EXH filter + DIST push >= 40 % skipped | 2,612 · +2.79 / -45 / -23 | 733 · +1.11 / -25 / -16 |
B28 / live: 0 trades in a rally.
**Verdict:** the EXH filter passes the plan's bar narrowly (P 0.95 at the rounded cut, 0.93 at the found one); on independent signals the gap is about a fifth as large. Operator decides.
