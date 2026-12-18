# ENCORE trail CAP — should the 5 × ATR(1h) trail be bounded on high-ATR coins? (2026-12-18, research only)

PREREG (frozen before any cap number): reports/ENCORE_TRAIL_CAP_2026-12-18_PREREG.md · script: scripts/ENCORE_TRAIL_CAP_2026-12-18.py · raw output: reports/ENCORE_TRAIL_CAP_2026-12-18_raw.md · cache: reports/ENCORE_TRAIL_CAP_2026-12-18_data/

## Question
Operator: "the 5×ATR trail shouldn't depend on the ATR level? you checked that for different ATR sizes?" On a coin with ATR(1h) 6–8 % the trail sits 30–40 % under the best, so the −10 stop is the real exit and a +20 % run can go back to −10 (INIT 12-18: ATR 5.4 % → trail ≈ 27 % under the best). Tested: trail line = running best − min(5 × ATR, cap % × running best), caps 15 / 20 / 25 / 30 %. Everything else unchanged (−10 net stop, buyers-fade @30, 120 h).

Prior work (PREREG table): DL 677 fixed 20 / 30 % trails replacing the ATR trail (old exit) · DL 689 ratchet / frozen ATR · DL 777 3 / 4 / 6 / 7 × ATR on every trade. A CAP (min of the two) was new.

## Theory and predictions
For: a trail should give back a bounded share of a run; on volatile coins the ATR trail never becomes active. Against: high ATR is where the giants live; a cap sells them on a normal retrace. Predicted if "for" is right: ① gain concentrated in the high-ATR tercile, ② giants mostly kept, ③ tighter caps affect more trades.

## Method
DL 776 / 777 rows (710 walked ≥ $130M UP10 re-buys; live rule R ≥ 1, CHURN skip; today's one-per-coin set 2025–26 109 / 2021–24 49). Exit-search walk() copied verbatim with the cap cells added. **Parity: uncapped cell vs exit-search TODAY and vs enc_walk FADE, max |Δ| 0.0000 on all 710 rows.** Paired Δ on today's set (winsorised ± 100); each cell's own one-per-coin set rebuilt with its own hold times for the risk view. OOS null: 2021–24 day-block bootstrap, studentised max-null over the 4 cells.

## Results — paired Δ vs today and the frozen bar
| cell | affected 25-26 / 21-24 | changed result | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (25-26 / 21-24) | OOS p | giants ≥ +30 kept (pooled) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| CAP15 | 87 / 36 | 78 / 28 | +1.01 | **−11.08** | +0.21 | −5.06 / −0.64 | 0.79 | 13 / 25 = 52 % | fail |
| CAP20 | 60 / 23 | 45 / 15 | +1.10 | **−4.38** | −0.17 | −2.08 / −1.05 | 0.94 | 22 / 25 = 88 % | fail |
| CAP25 | 40 / 20 | 25 / 7 | +0.38 | **−6.14** | +0.05 | −3.00 / −0.34 | 0.81 | 24 / 25 = 96 % | fail |
| CAP30 | 25 / 8 | 9 / 2 | +0.15 | **−1.68** | −0.48 | −1.00 / −0.56 | 0.99 | 24 / 25 = 96 % | fail |

Every cell affects ≥ 8 rows of 2021–24 → all testable; none passes. Every cell is negative in 2026 and negative without its best 3 in both eras.

## Each cell on its own one-per-coin set (0.5 × 5× one size)
| cell | era | N | WR | avg | w/o best 3 | median | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|---|
| TODAY | 2025-26 | 109 | 36% | +11.65 | +6.40 | −7.70 | +0.746 | −39.4 | −12.3 |
| TODAY | 2021-24 | 49 | 51% | +6.78 | +3.45 | +1.28 | +0.160 | −26.7 | −11.1 |
| CAP15 | 2025-26 | 111 | 45% | +5.84 | +2.99 | −1.97 | +0.450 | −34.5 | −12.3 |
| CAP15 | 2021-24 | 49 | 57% | +6.99 | +3.87 | +3.49 | +0.170 | −17.9 | −11.1 |
| CAP20 | 2025-26 | 110 | 44% | +9.49 | +5.92 | −3.54 | +0.692 | −37.7 | −12.3 |
| CAP20 | 2021-24 | 49 | 51% | +6.61 | +3.04 | +0.99 | +0.157 | −25.7 | −11.1 |
| CAP25 | 2025-26 | 109 | 37% | +8.51 | +5.00 | −6.41 | +0.595 | −39.4 | −12.3 |
| CAP25 | 2021-24 | 49 | 51% | +6.83 | +3.58 | +1.28 | +0.163 | −25.6 | −11.1 |
| CAP30 | 2025-26 | 109 | 36% | +11.01 | +5.74 | −7.40 | +0.725 | −39.4 | −12.3 |
| CAP30 | 2021-24 | 49 | 51% | +6.31 | +3.42 | +1.28 | +0.151 | −26.7 | −11.1 |

## By ATR tercile at entry (today's set; paired Δ, affected rows in brackets)
| tercile | era | N | today avg | today exit stop / trail / fade-end | CAP15 | CAP20 | CAP25 | CAP30 |
|---|---|---|---|---|---|---|---|---|
| calm ≤ 4.23 | 2025-26 | 37 | +7.64 | 38 / 59 / 3 % | −0.96 (28) | +1.50 (21) | −0.13 (13) | +0.59 (8) |
| mid 4.23–5.83 | 2025-26 | 36 | +17.50 | 50 / 33 / 17 % | −7.46 (30) | −5.82 (20) | −5.83 (15) | +0.33 (7) |
| high > 5.83 | 2025-26 | 36 | +9.93 | 69 / 25 / 6 % | −4.28 (29) | +0.47 (19) | −1.39 (12) | −2.87 (10) |
| calm ≤ 4.23 | 2021-24 | 39 | +5.26 | 23 / 67 / 10 % | +0.28 (29) | +0.77 (18) | +0.50 (15) | +0.06 (4) |
| mid 4.23–5.83 | 2021-24 | 6 | +22.67 | 17 / 67 / 17 % | −3.42 (5) | −7.45 (3) | −3.01 (3) | −4.27 (3) |
| high > 5.83 | 2021-24 | 4 | −2.23 | 75 / 25 / 0 % | +4.95 (2) | +1.60 (2) | +0.22 (2) | +0.00 (1) |

## Giants (today ≥ +30): Σ booked
| era | N | today | CAP15 | CAP20 | CAP25 | CAP30 |
|---|---|---|---|---|---|---|
| 2025-26 | 18 | +1,590 | +680 | +1,222 | +1,215 | +1,505 |
| 2021-24 | 7 | +319 | +226 | +293 | +316 | +296 |

## Real ENCORE fills (all 5 = current batch; information only)
Re-walk parity: 4 of 5 within 0.6 pts of booked; RIVER 12-02 re-walks +50.5 under today's exit (booked +6.0 under the pre-DL 689 exit, as DL 777). Four of the five entered at ATR ≥ 5.8 % (one at 16 %).
| cell | Σ | avg | WR | affected | Δ Σ vs today |
|---|---|---|---|---|---|
| TODAY | +22.7 | +4.54 | 40 % | 0 | 0 |
| CAP15 | +27.5 | +5.49 | 40 % | 4 | +4.8 (INIT +3.4, two stops end ≈ 0.5–0.8 pts less negative) |
| CAP20 / 25 / 30 | +22.7 | +4.54 | 40 % | 1 / 1 / 0 | 0 |

## Null
Studentised day-bootstrap max-null on 2021–24: best cell p 0.79 — nothing distinguishable from zero even where the mean is positive.

## Verdict: NO CHANGE
All four caps fail the frozen bar (2026 negative on every cell, negative without the best 3 in both eras, p ≥ 0.79; CAP15 also keeps only 52 % of giants). The 5 × ATR(1h) trail stays uncapped. No observe line.

## What it means
- Prediction ① failed: the gain is NOT in the high-ATR tercile (2025–26 high tercile −4.28 / +0.47 / −1.39 / −2.87). The damage sits in the MID tercile, where the giants are (today +17.50 avg there) — the cap sells them on a normal pullback.
- The "trail is too far on volatile coins" picture is real (high-ATR trades exit at the stop 69 % of the time), but a cap does not fix it: on those coins the moves that reach +15–30 % mostly retrace hard anyway, and the ones that don't are the runners the cap cuts. This is the same pattern as DL 777 (caps win small, lose the right tail), now shown to hold when the cap applies only to wide trails.
- Caps buy a smoother path (CAP15: WR 36 → 45 %, DD −39 → −35 % in 2025–26, −27 → −18 % in 2021–24) at the price of half the 2025–26 return (+0.746 → +0.450 %/day). Same trade-off as the DL 776 locks.
- Answer to the operator: yes — checked by ATR size; the ATR-scaled trail is not worse on high-ATR coins than a bounded one. Re-open only with new information (a separator that tells a giant from a round trip at the moment the cap would bind), not with another cap level.

## Caveman self-review
- ATR look-ahead: atr1h = mean true range of the last 14 CLOSED hours, shifted one minute → no look-ahead; tercile ATR = the value at the entry minute.
- Cap on the best, not the entry: cap × pk, pk = running best high of EARLIER minutes (same as today's line) → OK.
- Fees / funding: same book() as the exit search (0.05 % taker each leg, × 0.999 exit, real funding) → parity 0.0000 on 710.
- One-per-coin per cell: own-set table rebuilt per cell (N 109–111); the bar uses paired Δ on today's set (DL 776 / 777 convention) — both views give the same answer (own-set avg lower than today in 2025–26 for every cell).
- "Affected" = cap line above today's line on any bar while held; caps 15 / 20 also bind on calm coins (5 × 4.2 % = 21 %) and when ATR rises after entry, so "calm coins unchanged" held only for CAP25 / 30. Disclosed, not a verdict issue.
- Giants "kept" leg (≥ +30) is lenient — CAP25 keeps 17 / 18 by count but gives up ≈ 375 pts of Σ in 2025–26; the Σ table is shown for that reason.
- 2021–24 high-ATR tercile has 4 trades: the OOS leg tests the cap mostly on calm coins — the underpowering stated in the PREREG; no rows were added.
- Δ winsorised ± 100 (matters only for the giants); the motivating 2025–26 read was in-sample and is disclosed.
