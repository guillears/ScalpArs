# HT_DEEP_GAP — who made the gap? Futures ≥ 1 % below spot at a WILLY_HT entry (PREREG, written 2026-12-23 before any outcome by group)

Operator 12-23 (DIAUSDT HT live, −3.04 %: futures 30 % below spot at the entry, coin +144 %): "yes run the study, theory first".

## Prior (not repeated)
DL 804 / HT_GAP_ENTRY 12-21: every gap ≤ −1.0 % pooled = 52 · 40 % · −0.02 (real 8 · 75 % · +3.48) → FAIL, not a filter. −1.0 … −0.5 % → armed. HT_PREMIUM: level at entry AUC
0.49–0.56. HT_GAP_PATH: gap path AFTER the entry, nothing. **New here:** what made the gap BEFORE the entry.
**Seen before this file:** the pooled ≤ −1 % results above, the names of the 8 real fills, and counts by depth (≤ −10 %: 3 of 381). NOT seen: any outcome by the groups below.

## Theory
- **FLUSH (futures fell away from spot after the top):** forced futures selling; spot did not follow → snaps back. Good for HT's long.
- **SPOT-LED (spot ran ahead while the coin was still rising):** futures never believed the spot price. The gap persists because it cannot be arbitraged (no borrow / withdrawals closed /
  thin spot book). It closes when spot falls, and futures traders are proven right → the long has no engine. Bad for HT's long.
- **Other side:** crowded shorts far under spot are squeeze fuel, and negative funding pays the long.
- Mechanism check (descriptive): in the hour after entry, a SPOT-LED gap should close by spot FALLING; a FLUSH gap by futures RISING.

## Variables (closed 5m bars only, before the entry minute)
P0 = premium index close of the last closed 5m bar. Window = the 12 bars closed before the entry minute. Top bar = the highest futures close in the window. G_top = premium close at the top bar.
- **T1 SPOT_LED (primary):** P0 ≤ −1.0 ∧ G_top ≤ −1.0
- **T2 SPOT_LED_TURNED (secondary):** T1 ∧ the spot index's last close is below its highest close in the window (the leader has turned down)
- FLUSH (comparison, never blocked): P0 ≤ −1.0 ∧ G_top > −1.0
- DEEP ≤ −10 %: 3 past fills → reported as a count, NOT testable.
The −1.0 cut is the existing DL 804 edge; no other cut will be tried.

## Sets
The 381 fills of HT_GAP_ENTRY (master 13 · batch 32 · BT 2025 120 · BT 2026 216) at today's exit; before = today's stack, i.e. the −1.0 … −0.5 band already removed (DL 804).
DIA 12-23 = the motivating fill: shown apart, never counted.

## Bar (locked expectancy bar on the blocked cohort) + luck
① WR < HT breakeven WR · ② avg < 0 with P ≥ 0.95 (day-clustered bootstrap, 4,000) · ③ ≥ 8 days, no day / pair ≥ 50 % of the loss · ④ N ≥ 15 · ⑤ avg < 0 in BT 2025, BT 2026, real ≤ 0 ·
⑥ worse than FLUSH: label shuffle inside the gap ≤ −1 % fills (10,000), p ≤ 0.025 (two tests).
Pass → proposal to the operator with the 30–50 % haircut. Fails only on N / confidence with every set negative → observe-line candidate. Otherwise NO CHANGE.
