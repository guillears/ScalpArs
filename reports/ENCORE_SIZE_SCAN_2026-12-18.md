# ENCORE_LONG size scan — 2026-12-18 (DECISION_LOG 783)

Script: scripts/ENCORE_SIZE_SCAN_2026-12-18.py · input: the crash-guarded one-per-coin ≥ $130M set of reports/ENCORE_PRESS_WINNER_2026-12-18 (today's exit, 106 trades 2025–26 / 45 2021–24). X = invest × 0.24375 × leverage (share of the account in one trade). ENCORE alone: no concurrency with HT / EXH / DIST (the real account drawdown is worse); stops booked at −10.1, no gap-through-stop or liquidation modelled; data ends 11-13. Kelly X = the X maximising mean log daily growth; 5th pct from a 30-day block bootstrap (400 draws).

## 2025-26: N 106 · avg +12.27 · w/o best3 +6.88 · days 679 · full Kelly X 1.90 · 5th pct 1.10 · half-Kelly@5th 0.55
| size | X | %/day | max DD | worst day | total | one −10 stop |
| today 0.5×5× | 0.609 | +0.774 | -39.4 | -12.3 | +18735 | -6.1 |
| 0.75×5× | 0.914 | +0.986 | -53.5 | -18.5 | +77881 | -9.1 |
| 0.5×8× | 0.975 | +1.019 | -56.0 | -19.7 | +97286 | -9.8 |
| 0.75×6× | 1.097 | +1.077 | -60.5 | -22.2 | +143861 | -11.0 |
| 0.75×7× | 1.280 | +1.146 | -66.7 | -25.9 | +228787 | -12.8 |
| HT 0.75×8× | 1.462 | +1.195 | -72.0 | -29.6 | +318585 | -14.6 |

## 2021-24: N 45 · avg +6.69 · w/o best3 +3.03 · days 1060 · full Kelly X 3.20 · 5th pct 1.25 · half-Kelly@5th 0.62
| size | X | %/day | max DD | worst day | total | one −10 stop |
| today 0.5×5× | 0.609 | +0.144 | -26.7 | -6.2 | +362 | -6.1 |
| 0.75×5× | 0.914 | +0.199 | -37.6 | -9.4 | +724 | -9.1 |
| 0.5×8× | 0.975 | +0.209 | -39.7 | -10.0 | +813 | -9.8 |
| 0.75×6× | 1.097 | +0.227 | -43.5 | -11.2 | +1011 | -11.0 |
| 0.75×7× | 1.280 | +0.253 | -48.9 | -13.1 | +1350 | -12.8 |
| HT 0.75×8× | 1.462 | +0.275 | -53.9 | -15.0 | +1737 | -14.6 |

## 2026 only: N 44 · avg +21.40 · w/o best3 +8.52 · days 315 · full Kelly X 2.05 · 5th pct 0.85 · half-Kelly@5th 0.43
| size | X | %/day | max DD | worst day | total | one −10 stop |
| today 0.5×5× | 0.609 | +1.161 | -39.4 | -12.3 | +3690 | -6.1 |
| 0.75×5× | 0.914 | +1.466 | -53.5 | -18.5 | +9700 | -9.1 |
| 0.5×8× | 0.975 | +1.514 | -56.0 | -19.7 | +11272 | -9.8 |
| 0.75×6× | 1.097 | +1.599 | -60.5 | -22.2 | +14693 | -11.0 |
| 0.75×7× | 1.280 | +1.701 | -66.7 | -25.9 | +20207 | -12.8 |
| HT 0.75×8× | 1.462 | +1.777 | -72.0 | -29.6 | +25574 | -14.6 |

## 2025 only: N 62 · avg +5.79 · w/o best3 +1.64 · days 363 · full Kelly X 1.75 · 5th pct 0.45 · half-Kelly@5th 0.22
| size | X | %/day | max DD | worst day | total | one −10 stop |
| today 0.5×5× | 0.609 | +0.443 | -31.1 | -12.2 | +397 | -6.1 |
| 0.75×5× | 0.914 | +0.573 | -43.3 | -18.4 | +696 | -9.1 |
| 0.5×8× | 0.975 | +0.593 | -45.5 | -19.6 | +756 | -9.8 |
| 0.75×6× | 1.097 | +0.629 | -49.7 | -22.0 | +873 | -11.0 |
| 0.75×7× | 1.280 | +0.670 | -55.5 | -25.7 | +1027 | -12.8 |
| HT 0.75×8× | 1.462 | +0.696 | -60.7 | -29.4 | +1141 | -14.6 |

**Decision (operator 12-18):** 0.75 × 5× (X 0.914). HT size 0.75 × 8× declined: X 1.46 > Kelly 5th pct (1.10 / 1.25), worst day −30 % > the −20 % limit, 8× > ENCORE's liquidation cap 7.7× (DL 716). Note: X 0.91 is above the pessimistic full Kelly of 2025 alone (0.45) and 2026 alone (0.85). 0.5 × 8× ≈ the same bet as 0.75 × 5× with liquidation ≈ 1.5 pts past the −10 stop → 5× chosen.
