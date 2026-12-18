# ENCORE — best exit search after INIT 12-17/18 (best +24.9 % → sold +2.4 %) — NO CHANGE, all 17 cells fail

Pre-registered: reports/ENCORE_EXIT_SEARCH_2026-12-18_PREREG.md (before any number) · script: scripts/ENCORE_EXIT_SEARCH_2026-12-18.py · chart: reports/ENCORE_EXIT_SEARCH_2026-12-18_INIT.png. Research only.

## 1 · INIT — what happened
- The +24.9 % best was ONE 1m bar (02:26 UTC: open +10.3 → high +24.9 → close +13.4; $6.5M traded in the minute vs ≈ $0.2M normal, 70 % taker buys). A sweep of a thin ask book / a short squeeze; back at +6.4 % three minutes later. No market order could have sold near +24.9.
- BTC: that minute +0.08 %; 02:26 → 02:36 −0.5 %; entry → exit −2.7 % (INIT rose +10 % while BTC fell all evening). **BTC did not cause the drop — the wick un-wound on its own.**
- Exit line: before the wick the best was +10.9 % and the trail (best − 5 × ATR(1h), ATR ≈ 4.4 %) sat at ≈ −11 % (0.1979, just under the −10 stop) → the −10 stop was the active exit. The wick LIFTED the line to +2.7 %; INIT's normal swing hit it at 02:36 → +2.4 % (0.20 % slippage). Without the wick the trade would still be open (≈ +6 … +9 % at 02:40). Engine worked as designed.

## 2 · Prior studies (not re-run)
DL 677 (20 % trail, 13 exhaustion signals, give-back / tight-trail locks) · DL 681 (locks from +10…+30) · DL 689 (ratchet / frozen ATR; buyers-fade armed) · DL 776 (locks +3/5/7, fade arm 10/15/20). New here: trail on closes, trail multiplier for the whole trade, fixed TP, resting spike limit, BTC-shock exit.

## 3 · Result (paired Δ per trade vs today's exit, today's trades; pass needs > 0 in 2025, 2026, 2021–24, > 0 w/o best 3 in both eras, OOS p ≤ 0.10)
| cell | 2025 | 2026 | 2021–24 | w/o best 3 (25-26 / 21-24) | p | why it fails |
|---|---|---|---|---|---|---|
| trail on 1m close (PKC1) | −0.34 | −0.37 | −1.89 | −1.59 / −2.35 | 1.00 | wick highs also protect after real tops |
| trail on 5m close (PKC5) | +0.36 | −1.28 | −1.98 | −1.93 / −2.44 | 1.00 | same |
| 3 / 4 × ATR | +2.02 / +1.37 | −7.44 / −3.42 | −1.73 / −0.27 | neg | 1.00 | cuts FHE / BR |
| 6 / 7 × ATR | +0.55 / +0.47 | −0.55 / −2.05 | −1.16 / −2.63 | neg | 1.00 | gives back more |
| TP +20 / +30 / +50 | −0.74 / −0.37 / +0.49 | −11.8 / −11.9 / −10.1 | +1.93 / +0.72 / +0.23 | neg 25-26 | ≥ 0.89 | sells all 5 giants |
| TP +100 | +1.63 | −2.52 | +1.74 | −1.63 / 0.00 | 0.61 | BR / FHE / AKE / BANANAS31 capped at +100 |
| spike limit +8 / +12 / +15 % | +0.79 / +1.78 / +1.59 | −12.4 / −7.1 / −1.15 | +2.29 / +0.90 / −0.62 | neg 25-26 | ≥ 0.20 | giants have violent minutes too |
| spike limit +2 × ATR (SPA2) | +0.88 | −3.89 | +2.08 | −2.54 / +0.81 | **0.089** | 2026: BR +262 → +18, FHE +162 → +17 |
| spike limit +3 × ATR (SPA3) | +2.41 | −1.78 | +0.48 | −0.40 / −0.41 | 0.94 | 2026: FHE +162 → +39 |
| BTC 1h ≤ −1.5 / −2.5 % | −0.42 / +0.24 | −0.32 / −1.05 | −2.16 / +0.29 | neg | ≥ 0.97 | ENCORE coins run on their own flow |

Today's reference: 2025-26 109 · 36 % · +11.65 (w/o best 3 +6.40) · +0.746 %/day · max DD −39 % · 2021-24 49 · 51 % · +6.78 · +0.160 %/day. Parity 0.0000 on 710 rows.

**The pattern behind every cell (5 studies, ≈ 60 exit variants now):** the capping exits HELP most trades — spike limits median +7…+10 per fire (SP8 +4; SPA3 helped 11 of 15), and 21 of 158 trades (13 %) reach ≥ +20 WHILE HELD then close < +5 (avg −4.4 %; TP20 turns them into +19.9 but costs −7.4 on the other 137) — but each cuts a few giants (BR +262, FHE +162, POWER +169, AKE +147, BANANAS31 +124), and one giant cut costs as much as 6–10 helps. 2021–24 had no ≥ +100 giant → caps win there; 2025–26 had five → today wins. The sleeve was built to catch giants (EVAA); an exit that caps them removes the reason it exists.

## 4 · Real ENCORE fills (current batch = all 5 real ENCORE trades), re-walked on their own 1m paths
| exit | RIVER 12-02 | EVAA 12-03 | RIVER 12-04 | STRK 12-08 | INIT 12-17 | Σ | Δ |
|---|---|---|---|---|---|---|---|
| today (as now, with fade) | +50.5 | −10.1 | −10.1 | −10.1 | +2.5 | +22.7 | — |
| spike +2 × ATR / +8 % | +50.5 | −10.1 | −10.1 | −10.1 | +18.9 | +39.1 | +16.4 |
| spike +3 × ATR / +12 % | +50.5 | −10.1 | −10.1 | −10.1 | +23.4 | +43.6 | +20.8 |
| TP +20 | +19.8 | −10.1 | −10.1 | −10.1 | +19.8 | +9.3 | −13.4 |
| TP +50 | +49.8 | … | … | … | +2.5 | +22.0 | −0.7 |
| 3 × ATR | +50.5 | … | … | … | +11.4 | +31.6 | +8.9 |
| BTC −1.5 % | +50.5 | … | … | … | +7.9 | +28.1 | +5.4 |
RIVER 12-02 booked +6.0 live (before the buyers-fade existed, DL 689); today's exit re-walks it at +50.5. The three stops are the same under every cell (they never went up). The whole real gain of every alternative is INIT — the trade that motivated the study (not evidence).

## 5 · Re-questioning (what would make this wrong)
- Limit fills booked with taker fee + 0.1 % slippage and a 0.1 % queue haircut; stop first on a shared bar → pessimistic for the limits by ≈ 0.13 per fire — cannot close a −1.8 … −12 2026 gap.
- Δ winsorised at ± 100 → UNDER-states the cost of cutting a +262 giant; the true 2026 losses are larger.
- 2026 decides because the giants are there; if the next year looks like 2021–24 (no giants), SPA2 / TP100 / spike limits would earn ≈ +1…+2 per trade. That is a bet on the regime, not something the data proves — and a cap's worst case (miss an EVAA +700 %) is far bigger than its best case (+10 on a round trip).
- The 13 % round-trip rate (best ≥ +20 while held, sold < +5) is real and expensive; it is the price of the wide trail. Nothing in five studies removes it without cutting the giants.

## 6 · Verdict
**Keep today's exit (−10 stop · 5 × ATR(1h) trail · buyers-fade from +30 · 120 h).** No cell passes; by the pre-registered rule none qualifies as an observe line (SPA2 clears p but fails 2026 and w/o best 3). Re-open trigger: ≥ 5 real ENCORE fills where a one-minute wick lifted the line and the trade then sold < +5 % (INIT = 1).

## Review (caveman + deep, applied; no verdict changes)
- Round trips were first counted on the best over the whole 120 h (incl. moves after today's sale) → 50 / 158 (32 %); re-run on the best WHILE HELD → 21 / 158 (13 %), avg −4.37. Cell tables unchanged.
- Trail level before the wick ≈ −11 % (was mis-written −20 %). TP100: POWER books +112 = +100 fill + funding income. SP8's median per fire is +4.0 (the others +7…+10).
- The pass rule's null is STUDENTISED (DL 776 used a raw max; the PREREG says studentised). Very-few-fire cells (TP100 2, TP50 4 in 2021–24) make the family p conservative; no cell passes the other legs.
- BTC cells skip 15m closes in the first 29 min (inherited from the fade); real-fill walks now capped at 7,200 bars; the entry minute's pre-entry high / low feeds the first line test on the real walks (no effect on the 5 rows; earliest exit 31 min).

---
## Raw output
DEV walked 189
OOS walked 521
rows walked 710 · parity today's exit vs enc_walk FADE: max |Δ| 0.0000 (gate < 0.01)
live-rule rows (R ≥ 1, CHURN skip): 164 · today's one-per-coin set: 2025-26 109 · 2021-24 49

## Today's exit (reference)
  2025-26: N 109 · WR 36% · avg +11.65 · w/o best 3 +6.40 · %/day +0.746 · max DD -39.4 · worst day -12.3 · giants ≥ +100 5 · best ≥ +20 WHILE HELD but sold < +5: 14
  2021-24: N 49 · WR 51% · avg +6.78 · w/o best 3 +3.45 · %/day +0.160 · max DD -26.7 · worst day -11.1 · giants ≥ +100 0 · best ≥ +20 WHILE HELD but sold < +5: 7

## Cells — paired Δ vs today on today's trades (winsorised ± 100); OOS p = 2021–24 day-bootstrap STUDENTISED max-null over all cells
| cell | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (25-26 / 21-24) | OOS p | WR today → cell (25-26) | giants cut (25-26 / 21-24) | fires (25-26 / 21-24) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| PKC1 | -0.34 | -0.37 | -1.89 | -1.59 / -2.35 | 1.000 | 36% → 33% | 0 / 0 | 41 / 31 | fail |
| PKC5 | +0.36 | -1.28 | -1.98 | -1.93 / -2.44 | 1.000 | 36% → 33% | 0 / 0 | 42 / 31 | fail |
| K3 | +2.02 | -7.44 | -1.73 | -2.99 / -2.76 | 1.000 | 36% → 41% | 1 / 0 | 74 / 41 | fail |
| K4 | +1.37 | -3.42 | -0.27 | -1.53 / -0.68 | 1.000 | 36% → 40% | 1 / 0 | 48 / 31 | fail |
| K6 | +0.55 | -0.55 | -1.16 | -1.72 / -1.54 | 1.000 | 36% → 36% | 0 / 0 | 40 / 30 | fail |
| K7 | +0.47 | -2.05 | -2.63 | -2.85 / -3.07 | 1.000 | 36% → 33% | 0 / 0 | 41 / 30 | fail |
| TP20 | -0.74 | -11.75 | +1.93 | -6.47 / +0.11 | 0.888 | 36% → 45% | 5 / 0 | 47 / 27 | fail |
| TP30 | -0.37 | -11.94 | +0.72 | -6.44 / -0.62 | 0.977 | 36% → 37% | 5 / 0 | 34 / 16 | fail |
| TP50 | +0.49 | -10.05 | +0.23 | -5.09 / -0.53 | 0.994 | 36% → 36% | 4 / 0 | 20 / 4 | fail |
| TP100 | +1.63 | -2.52 | +1.74 | -1.63 / +0.00 | 0.610 | 36% → 36% | 0 / 0 | 13 / 2 | fail |
| SP8 | +0.79 | -12.37 | +2.29 | -5.77 / +0.81 | 0.203 | 36% → 39% | 5 / 0 | 26 / 13 | fail |
| SP12 | +1.78 | -7.10 | +0.90 | -2.93 / -0.24 | 0.746 | 36% → 38% | 3 / 0 | 18 / 6 | fail |
| SP15 | +1.59 | -1.15 | -0.62 | -1.55 / -1.56 | 1.000 | 36% → 37% | 1 / 0 | 12 / 5 | fail |
| SPA2 | +0.88 | -3.89 | +2.08 | -2.54 / +0.81 | 0.089 | 36% → 38% | 3 / 0 | 15 / 11 | fail |
| SPA3 | +2.41 | -1.78 | +0.48 | -0.40 / -0.41 | 0.940 | 36% → 38% | 1 / 0 | 10 / 5 | fail |
| BTC15 | -0.42 | -0.32 | -2.16 | -0.80 / -3.16 | 1.000 | 36% → 38% | 0 / 0 | 17 / 16 | fail |
| BTC25 | +0.24 | -1.05 | +0.29 | -0.60 / -0.41 | 0.974 | 36% → 39% | 0 / 0 | 8 / 6 | fail |

## Risk view (each cell's OWN one-position-per-coin set, 0.5 × 5×; information)
| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|
| TODAY | 2025-26 | 109 | 36% | +11.65 | +6.40 | +0.746 | -39.4 | -12.3 |
| TODAY | 2021-24 | 49 | 51% | +6.78 | +3.45 | +0.160 | -26.7 | -11.1 |
| PKC1 | 2025-26 | 109 | 33% | +11.68 | +6.23 | +0.720 | -39.5 | -12.3 |
| PKC1 | 2021-24 | 49 | 45% | +4.89 | +1.37 | +0.109 | -28.7 | -11.1 |
| PKC5 | 2025-26 | 109 | 33% | +11.68 | +6.44 | +0.726 | -39.7 | -12.3 |
| PKC5 | 2021-24 | 49 | 43% | +4.80 | +1.28 | +0.105 | -28.4 | -11.1 |
| K3 | 2025-26 | 111 | 41% | +8.50 | +5.16 | +0.624 | -34.3 | -12.3 |
| K3 | 2021-24 | 49 | 51% | +5.06 | +1.83 | +0.120 | -15.0 | -11.1 |
| K4 | 2025-26 | 110 | 41% | +10.43 | +6.66 | +0.708 | -38.8 | -12.3 |
| K4 | 2021-24 | 49 | 51% | +6.51 | +3.36 | +0.155 | -23.9 | -11.1 |
| K6 | 2025-26 | 109 | 36% | +12.10 | +6.53 | +0.749 | -40.3 | -12.3 |
| K6 | 2021-24 | 49 | 49% | +5.63 | +2.21 | +0.128 | -26.9 | -11.1 |
| K7 | 2025-26 | 108 | 33% | +12.42 | +6.30 | +0.732 | -42.4 | -12.3 |
| K7 | 2021-24 | 49 | 47% | +4.15 | +0.85 | +0.090 | -29.3 | -11.1 |
| TP20 | 2025-26 | 114 | 45% | +3.66 | +3.18 | +0.312 | -47.9 | -12.3 |
| TP20 | 2021-24 | 49 | 61% | +8.71 | +7.51 | +0.225 | -16.8 | -6.2 |
| TP30 | 2025-26 | 113 | 37% | +4.47 | +3.69 | +0.360 | -45.0 | -12.3 |
| TP30 | 2021-24 | 49 | 51% | +7.51 | +5.75 | +0.184 | -26.7 | -6.2 |
| TP50 | 2025-26 | 110 | 36% | +6.68 | +5.36 | +0.499 | -39.6 | -12.3 |
| TP50 | 2021-24 | 49 | 51% | +7.01 | +4.17 | +0.167 | -26.7 | -11.1 |
| TP100 | 2025-26 | 109 | 36% | +10.92 | +8.17 | +0.763 | -39.4 | -12.3 |
| TP100 | 2021-24 | 49 | 51% | +8.52 | +3.46 | +0.194 | -26.7 | -11.1 |
| SP8 | 2025-26 | 111 | 41% | +4.92 | +3.31 | +0.383 | -42.3 | -12.3 |
| SP8 | 2021-24 | 49 | 59% | +9.07 | +6.17 | +0.223 | -19.2 | -11.1 |
| SP12 | 2025-26 | 111 | 39% | +9.32 | +5.89 | +0.669 | -39.4 | -12.3 |
| SP12 | 2021-24 | 49 | 53% | +7.69 | +4.15 | +0.182 | -26.7 | -11.1 |
| SP15 | 2025-26 | 110 | 37% | +13.12 | +8.61 | +0.899 | -39.4 | -12.3 |
| SP15 | 2021-24 | 49 | 53% | +6.16 | +3.32 | +0.147 | -26.7 | -11.1 |
| SPA2 | 2025-26 | 111 | 39% | +10.00 | +5.86 | +0.702 | -39.4 | -12.3 |
| SPA2 | 2021-24 | 49 | 57% | +8.86 | +5.38 | +0.212 | -19.5 | -11.1 |
| SPA3 | 2025-26 | 110 | 38% | +13.26 | +8.15 | +0.892 | -39.4 | -12.3 |
| SPA3 | 2021-24 | 49 | 51% | +7.26 | +3.45 | +0.170 | -26.7 | -11.1 |
| BTC15 | 2025-26 | 110 | 37% | +11.08 | +6.01 | +0.736 | -32.6 | -12.3 |
| BTC15 | 2021-24 | 49 | 51% | +4.62 | +1.15 | +0.106 | -26.1 | -12.4 |
| BTC25 | 2025-26 | 109 | 39% | +11.34 | +6.22 | +0.741 | -39.4 | -12.3 |
| BTC25 | 2021-24 | 49 | 53% | +7.07 | +3.76 | +0.170 | -26.7 | -6.2 |

## Round-trip shape (today's set, 2025-26 + 2021-24): trades whose best WHILE HELD ≥ +20 % and today sells < +5 % — what each cell books on THEM vs the rest
| cell | round-trips N | today avg | cell avg | rest N | rest Δ |
|---|---|---|---|---|---|
| PKC1 | 21 | -4.37 | -5.21 | 137 | -0.83 |
| PKC5 | 21 | -4.37 | -5.53 | 137 | -0.81 |
| K3 | 21 | -4.37 | +2.29 | 137 | -3.28 |
| K4 | 21 | -4.37 | -1.13 | 137 | -1.15 |
| K6 | 21 | -4.37 | -5.64 | 137 | -0.16 |
| K7 | 21 | -4.37 | -4.75 | 137 | -1.37 |
| TP20 | 21 | -4.37 | +19.87 | 137 | -7.39 |
| TP30 | 21 | -4.37 | +1.54 | 137 | -4.91 |
| TP50 | 21 | -4.37 | -4.37 | 137 | -3.14 |
| TP100 | 21 | -4.37 | -4.37 | 137 | +0.49 |
| SP8 | 21 | -4.37 | +4.99 | 137 | -4.50 |
| SP12 | 21 | -4.37 | -0.62 | 137 | -1.88 |
| SP15 | 21 | -4.37 | -1.61 | 137 | -0.32 |
| SPA2 | 21 | -4.37 | +0.99 | 137 | -1.02 |
| SPA3 | 21 | -4.37 | -1.71 | 137 | +0.24 |
| BTC15 | 21 | -4.37 | -1.73 | 137 | -1.48 |
| BTC25 | 21 | -4.37 | -4.12 | 137 | -0.18 |

## REAL ENCORE fills (current batch = every real ENCORE trade so far), re-walked on their own 1m paths at the real entry price
parity: TODAY vs booked → RIVERUSDT +50.50 vs +6.01 · EVAAUSDT -10.09 vs -9.66 · RIVERUSDT -10.12 vs -10.71 · STRKUSDT -10.09 vs -10.15 · INITUSDT +2.51 vs +2.41
| cell | RIVER 12-02 | EVAA 12-03 | RIVER 12-04 | STRK 12-08 | INIT 12-17 | Σ | Δ vs TODAY |
|---|---|---|---|---|---|---|---|
| TODAY | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +2.5 (trai) | +22.7 | +0.0 |
| PKC1 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +6.8 (end) | +27.0 | +4.3 |
| PKC5 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +6.8 (end) | +27.0 | +4.3 |
| K3 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +11.4 (trai) | +31.6 | +8.9 |
| K4 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +6.9 (trai) | +27.1 | +4.4 |
| K6 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +6.8 (end) | +27.0 | +4.3 |
| K7 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +6.8 (end) | +27.0 | +4.3 |
| TP20 | +19.8 (limi) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +19.8 (limi) | +9.3 | -13.4 |
| TP30 | +29.8 (limi) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +2.5 (trai) | +2.0 | -20.7 |
| TP50 | +49.8 (limi) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +2.5 (trai) | +22.0 | -0.7 |
| TP100 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +2.5 (trai) | +22.7 | +0.0 |
| SP8 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +18.9 (limi) | +39.1 | +16.4 |
| SP12 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +23.3 (limi) | +43.5 | +20.8 |
| SP15 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +2.5 (trai) | +22.7 | +0.0 |
| SPA2 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +18.9 (limi) | +39.1 | +16.4 |
| SPA3 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +23.4 (limi) | +43.6 | +20.8 |
| BTC15 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +7.9 (sign) | +28.1 | +5.4 |
| BTC25 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +2.5 (trai) | +22.7 | +0.0 |
(an 'end' exit = still open at the data end, marked at the last close)

PASS cells: none
