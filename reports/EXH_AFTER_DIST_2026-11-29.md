# EXH after DIST on the same coin — 2026-11-29 (research only, no bot change)
PREREG + script of the same name. Backtest 2024-06 → 2026-11 on today's filters of both sleeves (EXH 2,302 · +0.83 · breakeven WR 44.2 %; DIST 1,493 · +0.98; same spike). The engine refuses an EXH while the DIST is open (EXH_PAIR_HELD, 137 · +0.71).
| Last DIST on the coin | EXH N · WR · avg | matched random | luck p |
|---|---|---|---|
| none | 1,797 · 52 % · +0.90 | +0.83 | 0.29 |
| WON | 60 · 62 % · +2.18 | +0.93 | 0.11 |
| WON, EXH ≤ 6 h later (ROBO's case) | 20 · 70 % · +2.72 | +0.65 | 0.12 |
| LOST | 308 · 48 % · +0.22 | +0.82 | 0.07 |
| PRIMARY: any closed DIST ≤ 6 h | 212 · 54 % · +0.91 | +0.73 | 0.68 |
DCR (EXH alone, engine rules): +1.07 · DD −51.5 → block after WON ≤ 6 h +1.03 / −53.5 · after any ≤ 6 h +0.96 / −54.4 · after LOST ≤ 24 h +1.05 / −48.7 · every EXH after a DIST +0.97 / −51.6.
Real: 7 EXH after a closed DIST, as traded (WON 2 · 0 wins · −5.68; LOST 5 · 1 win · −2.57); tiny, same windows, part of them blocked by today's filters.
Theory H1 (DIST's win already spent the drop) refuted in direction; H2 (continuation) only suggestive (N 20 / 60 < 30 or WR < 70, p > 0.05; ~25 reads run). Verdict: no filter, no boost.

## Part 2 — theory of the post-hoc cell "EXH 6–24 h after a LOST DIST" (86 · 38 % · −0.86) — NO FILTER
In-sample: below matched EXH (+0.78, single-cell p 0.005), max-stat over 75 gap cells **p 0.08**; Pattern-C confidence 0.92 < 0.95; leave-one-coin −1.05 … −0.61; block = DCR +1.07 → +1.13, DD −51.5 → −47.8 (in-sample).
Fresh data, same cell: RSI-refused DIST signals 59 · 58 % · **+1.59** · EXH before 2024-06 18 · 50 % · **+0.86** · refused signals before 2024-06 17 · 53 % · **+1.62** — none reproduces it.
Theory: T1 squeeze refuted (0–0.5 h after the loss is good +1.53; funding < 0 not worse). T2 age refuted (same-age EXH without DIST +0.87 … +1.57). T3 second leg: fits half — LOST fills with a new high after the stop weak, without one +1.62 — but the cell is 77 of 79 new-high, so it adds no contrast. T4 repeat EXH refuted. T5 chance cannot be excluded.
The volume split is not used (the volume column was not verified). Real fills in the cell: 0.
