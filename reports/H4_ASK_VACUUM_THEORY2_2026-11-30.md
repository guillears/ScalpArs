# H4 ask vacuum — second theory pass (2026-11-30, research only, PREREG Addendum 14)
Prior study: DL 641 (12 theory lines, 63 variables 1D, exhaustive 2D, exit grid — no separator). NEW here: path decomposition + 10 theory lines from the per-minute summaries.
Rows: only those already seen (signals ≤ 11-24 16:00, 225 trades at TP 5 / stop 3 / 24 h; 261 at TP 5 / stop 5 / 4 h; 23 four-hour windows, 4–5 days, one BTC regime). No later outcome was aggregated. In-sample.
Code: scripts/H4_ASK_VACUUM_THEORY2_2026-11-30.py (`followup` = written after the first run).

## Path (TP 5 / stop 3 / 24 h): 47 % · +0.33
| label | N | avg % | total % | price touched +5 after the stop (inside the 24 h) |
|---|---|---|---|---|
| TP | 92 | +4.81 | +442.7 | |
| small win at 24 h | 13 | +1.23 | +15.9 | |
| never worked (< +1 %) → stop | 42 | −3.45 | −145.0 | 33 % |
| +1 … +3 then stop | 46 | −3.47 | −159.6 | 20 % |
| +3 or more then stop | 21 | −3.49 | −73.2 | 19 % |
| lost at 24 h | 11 | ≈ −0.6 | −6.6 | |

## Theory lines (predicted side frozen before the run; market removed = outcome minus the mean of the same 4 h window, itself included; descriptive)
One of ten leans: N2 "asks eaten" (5-min buy $ ÷ missing ask $; split at the in-sample median, descriptive). 24 h: 112 · 55 % · +0.90 vs 113 · 38 % · −0.24 (t 2.18, family luck p 0.72; market removed
t 2.46, p 0.10). 4 h: 130 · 56 % · +0.67 vs 131 · 43 % · −0.33 (p 0.42; market removed t 3.02, p 0.02). Corrected over the four reads ≈ 0.05 (review: rotation 0.054, within-window permutation 0.048),
before counting DL 641's 63 variables on the same rows; only 185 / 221 distinct rotations. Right way on all four reads: N1, N2, N10 (N1 / N10 |t| ≤ 1.4). N4, N8 and N9 wrong on 4 of 4; N3, N6, N7 on 3 of 4; N5 on 2.
All other |t| ≤ 2.23, family p ≥ 0.47. 23 four-hour windows on the 24 h read, 27 on the 4 h read.

## Stress of N2 (written after the first run)
- Placebo (SELL $ ÷ missing ask $; correlation with N2 0.94), t raw / market removed: 24 h 1.44 / 1.76 (N2 2.18 / 2.46) · 4 h 2.06 / 2.37 (N2 2.51 / 3.02). Net buying: nothing at 24 h (0.50 / −0.07), 2.00 / 1.89 at 4 h;
  buy share 0.81 / −0.06 and 2.62 / 1.96. Buyer direction versus plain turnover relative to the hole is NOT resolved.
- A step, not a dose-response: 24 h quarters +0.16 / −0.64 / +1.00 / +0.80; 4 h −0.42 / −0.23 / +0.72 / +0.62.
- The GAP survives every removal; the good side's own PROFIT mostly does not. Good vs bad, 24 h / 4 h: all +0.90 vs −0.24 / +0.67 vs −0.33 · the best 5 coins of the whole cohort removed +0.40 vs −0.78 / +0.16 vs −0.57 ·
  without 11-21 +0.27 vs −0.72 / −0.10 vs −0.82 · walkable-book rows only 32 · +1.04 vs 39 · −1.26 / 34 · +1.39 vs 46 · −1.06 (the rest use a 0.10 % default slip, below the walked mean 0.19 / 0.14).
  Good > bad on 4 of 4 days (24 h) and 4 of 5 (4 h; wrong way on 11-20). On 11-20 (BTC −4.9 %) −1.89 vs −2.75.
- Good-side CI by hour +0.08 … +1.69 (24 h) / −0.06 … +1.38 (4 h) — too narrow for overlapping holds; by 4 h window −0.21 … +1.88 / −0.18 … +1.44: includes 0.
- Controls repeated from DL 641: 15-min volume vs its norm (T2; 191 / 223 rows scored) t −1.97 at 24 h, −0.18 at 4 h; 15-min taker-buy share 0.42 / 1.92.
- Count and size (good side): 24 h read 112 in 4 days (21 / 44 / 20 / 27 a day = 28), 57 coins, up to 14 open at once; median ask $ within 0.5 % $3.8k, ≥ $6k 43, ≥ $12k 19 (+0.79).

## Verdict
No separator, nothing armed, nothing added to the 12-10 scan. N2 is NOT registered: testing it on rows ≥ 12-07 needs its own addendum (cut, side, exit, gates) before any such row is read. The two Addendum 9 lines stand.
Blind spots: 4–5 days, one regime, 20-level book (69 % of rows too thin to walk $6k), no order-by-order read of pulled vs filled asks (needs the raw 0.5 s book and trades).

## 2D around N2 (Addendum 15; scripts H4_ASK_VACUUM_2D_THEORY_2026-11-30.py · H4_ASK_VACUUM_2D_N2_2026-11-30.py)
- Theory-first, increment inside N2 HIGH, ten partners with the winning side frozen: none adds anything in the predicted direction (best predicted-way t 1.73: buyers aggressors 4 h 65 · 60 % · +1.22 vs +0.12, right way on 5 of 5 days, family p 0.65; nothing at 24 h).
  Four go the WRONG way: wall above (4 h family p 0.01 / market removed 0.08: a wall just above did better), wide spread (0.11), shorts paying (0.17 … 0.8), bids building (0.24 market removed at 24 h).
- Blind: 365 pairs × 4 quadrants, 6 reads: best |t| 3.7 – 4.8 against luck bars 4.2 – 5.4, family p 0.07 – 0.21 → nothing beats luck.
- Post-hoc (not pre-registered, seen while counting trades): N2 HIGH ∧ ask ≥ $6k within 0.5 %: 24 h 43 · 67 % · +1.85 (N2 HIGH ∧ < $6k 69 · 48 % · +0.31; N2 LOW ∧ ≥ $6k 32 · 38 % · −0.46); 4 h 46 · 70 % · +1.76; ≈ 11 a day; 21 coins; 23 of the 43 on 11-21 (without it ≈ +0.45); without its best 3 coins +1.06. Not monotone: ≥ $12k is 19 · 58 % · +0.79.
