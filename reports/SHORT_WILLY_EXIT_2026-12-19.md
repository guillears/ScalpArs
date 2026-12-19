# EXH / DIST with the WILLY exit and trailing versions (2026-12-19)

Pre-registration: `reports/SHORT_WILLY_EXIT_2026-12-19_PREREG.md` (unchanged). Code: `scripts/SHORT_WILLY_EXIT_2026-12-19.py`. Net % per fill, no funding in the walks; %/day = daily compound at size 0.61. Batch first, backtest second.

ATR5m check (rebuilt from 1m vs the entry_atr_pct stamp, 88 batch fills): median ratio 1.00 · median |diff| 0.00 pts.

## DISTRIBUTION_SHORT — current batch on today's filters · parity today's walk vs booked median |gap| 0.11 (booked carries funding)

27 fills (0 out: no ATR or a path that ends early) · today's exit 37 % · +0.23 / fill · Σ +6.2 · %/day +0.033 · max DD -17.1 % · worst day -7.4 % · exits {'STOP': 17, 'TP': 10}

| exit | WR | avg % | Σ % | Δ / fill | interval (90 %) | better / worse fills | Σ Δ w/o best 5 % | %/day | max DD | worst day | exits | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **today's exit** | 37 % | +0.23 | +6.2 | – | – | – | – | +0.033 | -17.1 % | -7.4 % | | |
| WILLY exit exact (TP +1.25 · stop −4 · +0.25 after 30 min · 90 min) | 74 % | -0.11 | -3.0 | -0.34 | -2.56 … +1.65 | 17 / 10 | -16.6 | -0.066 | -7.6 % | -2.4 % | TP 20, STOP 7 | worse |
| WILLY runner (stop −4 · arm +1.25 → trail 2×ATR, floor +0.10 · 90 min) | 74 % | +0.20 | +5.5 | -0.03 | -2.23 … +2.03 | 18 / 9 | -12.8 | +0.072 | -10.0 % | -2.4 % | TRAIL 18, STOP 7, CAP 2 | worse |
| today's exit + WILLY runner trail (arm +1.25 → 2×ATR, floor +0.10) | 81 % | +0.36 | +9.7 | +0.13 | -1.75 … +1.88 | 12 / 7 | -4.4 | +0.164 | -8.1 % | -3.7 % | TRAIL 19, STOP 5, TP 3 | better |
| momentum-long trail (own stop · arm +0.40 → 1×ATR, floor +0.10 · 24 h) | 89 % | +0.78 | +21.0 | +0.55 | -1.72 … +2.59 | 15 / 9 | +3.6 | +0.379 | -3.6 % | -3.6 % | TRAIL 24, STOP 3 | better |

## EXHAUSTION_SHORT — current batch on today's filters · parity today's walk vs booked median |gap| 0.09 (booked carries funding)

61 fills (0 out: no ATR or a path that ends early) · today's exit 54 % · +1.14 / fill · Σ +69.4 · %/day +1.223 · max DD -17.9 % · worst day -10.2 % · exits {'TP': 30, 'STOP': 28, 'TIME': 3}

| exit | WR | avg % | Σ % | Δ / fill | interval (90 %) | better / worse fills | Σ Δ w/o best 5 % | %/day | max DD | worst day | exits | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **today's exit** | 54 % | +1.14 | +69.4 | – | – | – | – | +1.223 | -17.9 % | -10.2 % | | |
| WILLY exit exact (TP +1.25 · stop −4 · +0.25 after 30 min · 90 min) | 80 % | +0.20 | +12.2 | -0.94 | -2.14 … +0.20 | 29 / 32 | -79.5 | +0.224 | -10.3 % | -4.9 % | TP 48, STOP 12, LATE_TP 1 | worse |
| WILLY runner (stop −4 · arm +1.25 → trail 2×ATR, floor +0.10 · 90 min) | 80 % | -0.01 | -0.6 | -1.15 | -2.28 … -0.15 | 29 / 32 | -93.6 | -0.041 | -14.2 % | -4.9 % | TRAIL 44, STOP 12, CAP 4, LATE_TP 1 | worse |
| today's exit + WILLY runner trail (arm +1.25 → 2×ATR, floor +0.10) | 85 % | +0.40 | +24.6 | -0.73 | -1.63 … +0.18 | 19 / 24 | -59.6 | +0.421 | -10.5 % | -7.6 % | TRAIL 43, TP 9, STOP 9 | worse |
| momentum-long trail (own stop · arm +0.40 → 1×ATR, floor +0.10 · 24 h) | 90 % | -0.07 | -4.4 | -1.21 | -2.33 … -0.21 | 23 / 32 | -97.5 | -0.101 | -7.7 % | -3.7 % | TRAIL 55, STOP 6 | worse |

## DIST backtest (today's stack) · today's walk = the DL 752 V0_1m exit kind on every fill (level gap = funding, which the walks leave out) · ATR5m missing on 4 fills (out)

1489 fills (4 out: no ATR or a path that ends early) · today's exit 43 % · +1.07 / fill · Σ +1597.8 · %/day +0.670 · max DD -56.5 % · worst day -21.5 % · exits {'STOP': 843, 'TP': 523, 'TIME': 123}

| exit | WR | avg % | Σ % | Δ / fill | interval (Bonferroni 98.75 %) | better / worse fills | half-years Δ>0 | Σ Δ w/o best 5 % | %/day | max DD | worst day | exits | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **today's exit** | 43 % | +1.07 | +1597.8 | – | – | – | – | – | +0.670 | -56.5 % | -21.5 % | | |
| WILLY exit exact (TP +1.25 · stop −4 · +0.25 after 30 min · 90 min) | 79 % | +0.12 | +178.9 | -0.95 | -1.39 … -0.51 | 788 / 701 | 0/7 | -1977.5 | +0.078 | -26.2 % | -7.3 % | TP 1097, STOP 297, LATE_TP 80, CAP 15 | fail |
| WILLY runner (stop −4 · arm +1.25 → trail 2×ATR, floor +0.10 · 90 min) | 79 % | +0.37 | +544.0 | -0.71 | -1.13 … -0.29 | 838 / 651 | 0/7 | -1757.3 | +0.227 | -26.9 % | -9.4 % | TRAIL 950, STOP 294, CAP 168, LATE_TP 77 | fail |
| today's exit + WILLY runner trail (arm +1.25 → 2×ATR, floor +0.10) | 82 % | +0.37 | +545.5 | -0.71 | -1.07 … -0.34 | 595 / 485 | 0/7 | -1421.5 | +0.239 | -25.1 % | -7.7 % | TRAIL 1079, STOP 269, TP 139, TIME 2 | fail |
| momentum-long trail (own stop · arm +0.40 → 1×ATR, floor +0.10 · 24 h) | 89 % | +0.47 | +697.9 | -0.60 | -1.05 … -0.16 | 724 / 608 | 0/7 | -1580.1 | +0.314 | -15.9 % | -7.6 % | TRAIL 1329, STOP 157, TIME 3 | fail |

## EXH backtest (today's stack) · today's walk vs w7 max |gap| 0.000 · ATR5m missing on 0 fills (out)

1649 fills (0 out: no ATR or a path that ends early) · today's exit 52 % · +1.20 / fill · Σ +1976.1 · %/day +1.205 · max DD -42.3 % · worst day -23.3 % · exits {'TP': 830, 'STOP': 783, 'TIME': 36}

| exit | WR | avg % | Σ % | Δ / fill | interval (Bonferroni 98.75 %) | better / worse fills | half-years Δ>0 | Σ Δ w/o best 5 % | %/day | max DD | worst day | exits | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **today's exit** | 52 % | +1.20 | +1976.1 | – | – | – | – | – | +1.205 | -42.3 % | -23.3 % | | |
| WILLY exit exact (TP +1.25 · stop −4 · +0.25 after 30 min · 90 min) | 82 % | +0.22 | +364.0 | -0.98 | -1.33 … -0.61 | 740 / 909 | 0/6 | -2222.2 | +0.233 | -26.7 % | -14.0 % | TP 1166, STOP 279, LATE_TP 190, CAP 14 | fail |
| WILLY runner (stop −4 · arm +1.25 → trail 2×ATR, floor +0.10 · 90 min) | 82 % | +0.16 | +268.0 | -1.04 | -1.38 … -0.69 | 794 / 855 | 0/6 | -2314.9 | +0.151 | -32.2 % | -16.7 % | TRAIL 1005, STOP 279, LATE_TP 190, CAP 175 | fail |
| today's exit + WILLY runner trail (arm +1.25 → 2×ATR, floor +0.10) | 85 % | +0.32 | +529.3 | -0.88 | -1.19 … -0.56 | 539 / 648 | 0/6 | -1821.4 | +0.322 | -40.2 % | -21.6 % | TRAIL 1187, STOP 252, TP 210 | fail |
| momentum-long trail (own stop · arm +0.40 → 1×ATR, floor +0.10 · 24 h) | 92 % | +0.15 | +245.5 | -1.05 | -1.39 … -0.71 | 680 / 839 | 0/6 | -2282.0 | +0.149 | -24.7 % | -17.7 % | TRAIL 1518, STOP 130, TIME 1 | fail |

## Verdict

- DIST: 0 of 4 pass · W_EXACT -0.95 · W_RUNNER -0.71 · W_RUNNER_OWN -0.71 · M_TRAIL -0.60
- EXH: 0 of 4 pass · W_EXACT -0.98 · W_RUNNER -1.04 · W_RUNNER_OWN -0.88 · M_TRAIL -1.05

## What it means
- **A trail does exactly what it promises on the losers — and that is the problem.** In the backtest the momentum-long trail turns today's stops from −4.8 / −5.0 into −0.6 on average, and the win rate rises to 89–92 %. It also turns today's TP winners from +9.8 (DIST) / +6.9 (EXH) into +2.1 / +0.9. The WILLY runner on top of today's exit does the same: winners to +2.9 / +2.0, full TPs DIST 523 → 139, EXH 830 → 210. The payoff is avg win +8.9 (DIST) / +6.8 (EXH) vs avg loss −4.8 / −4.9, so the cut winners cost more than the saved losers in every variant:
  - Δ −0.60 … −1.05 per fill;
  - 0 of 6–7 half-years positive;
  - every interval below 0;
  - %/day DIST +0.67 → +0.08 … +0.31, EXH +1.20 → +0.15 … +0.32.
  
  Drawdown is smaller, but the return is smaller still (DL 645: "less return for less risk, never better").
- **Batch (today's filters, real 1m path).**
  - EXH: all 4 variants worse (−0.73 … −1.21 per fill).
  - DIST: the momentum-long trail is better (+0.55 per fill, 15 better / 9 worse fills, Σ without its best 5 % +3.6; 90 % interval −1.72 … +2.59). The runner on top of today's exit is slightly better (+0.13). Since 12-15 the trail would have turned BANK +9.9 into +0.1 and the four stops into +0.1 … +0.2.
  
  This is DIST's breakeven batch, where most losers went our way first — the one setting a trail is built for. The same rule loses on the 1,489-fill backtest in every half-year. Per the pre-registration this is a batch-only gain, so at most an observe line; DIST already has its frozen trail line (DIST_TRAIL_SHADOW, DL 647, 23 / 30).
- **The exact WILLY exit (+1.25 / −4 / 90 min) is a scalp exit for a scalp entry.** WILLY buys a dip expecting a quick bounce; EXH / DIST short a top expecting a multi-hour fall to −7 … −10 %. Their edge is that follow-through (DL 645: random entries gain from a trail, ours lose).

## Notes (deep review, applied before commit; no verdict changed)
- A trail line raised by the previous bar's new low is booked at the line, not at the next bar's open. The line was crossed inside that bar; the first run under-credited the trails by 0.05–0.18 per fill.
- 112 DIST fills (entries 00:00–02:59 UTC, day −1 missing from the local 1m cache) first had no ATR. Their ATR now comes from public fapi 1m bars (4 still out). They were better fills (today +1.85 vs +1.03), so the first run's base was low.
- EXH: the variant walk reads past 24 h, so no fill ends PENDING (1,649 / 1,649); today's walk keeps THEORY6's [T, T + 24 h).
- Runner line uses the engine's peak = max(best, target) once armed. ATR from closed 5m bars only (stamp check median ratio 1.00). The runner arms at maker net ≥ +1.25, the engine's arm_at; the PREREG's "+1.22" wording means the same level on the taker net. The "batch Δ ≥ 0" leg is read by hand (no cell reached it).

## Verdict
**FAIL — 0 / 8 backtest cells, NO CHANGE.** No new observe line: DIST's trail is already observed by DL 647, and the DL 753 "exit line CLOSED" stands. If you want the momentum-long trail tracked on new DIST fills beside DL 647, that is a separate observe line for you to decide.
