# NOSPOT + EXH — pause during the BTC bear crash? (2026-12-15, research only, NO bot / config change)

**Question (operator, after the 12-15 export: "NoSpot continues to bring bad trades" → "yes pre-register and run it, theory first" → "yes run it on EXH too").**
Rule P, frozen: no entry while BTC's last closed daily bar has EMA50 < EMA200 AND its close is ≤ −20 % under the 30-day high (the DL 727 / B29_SHORT_CRASH_PAUSE crash state).
Pre-registration: reports/NOSPOT_CRASH_PAUSE_2026-12-15_PREREG.md (NOSPOT) + its Addendum 1 (EXH, written after the NOSPOT result, before the EXH run).
Scripts: scripts/NOSPOT_CRASH_PAUSE_2026-12-15.py · scripts/EXH_CRASH_PAUSE_2026-12-15.py (`<orders export>`; run on scalpars_orders_paper_2026-12-15_12-24-48).

## Prior-study check
| DL | date | tested | verdict | relation |
|---|---|---|---|---|
| 727 | 12-11 | NOSPOT build; crash split printed as a caveat (cell in the crash 49 · +0.09) | sleeve built, PAPER | the motivation; never tested as a rule |
| B29_SHORT_CRASH_PAUSE / 724 | 12-11 | the same crash pause for **Flatbase + DIST** | OBSERVE (FB_BEAR_CRASH / DIST_THIN_CRASH lines), not a ship | same state, other sleeves — missed in the first prior-study table, disclosed here; consistent with this result |
| 759 / 760 / 761 | 12-14 | EXH ≤ −30 % observe line; BTC drawdown × RSI ≥ 60 block (EXH, NOSPOT) | observe / ARMED | this study reads the crash cohort AFTER those blocks |
**New:** P on NOSPOT and EXH, on today's stack, vs %/day, max DD, worst day, the shared book and real fills.

## Theory (written first)
A no-spot coin has no spot market to cap a perp squeeze; in a BTC crash shorts are crowded and a BTC relief bounce re-pumps tired pumps → shorts should lose in the crash (pause case). Against: in a crash alts bleed and pumps fail → shorts should win. DL 760 / 761 already remove the bounce part (BTC RSI ≥ 60). EXH coins have a spot market → the effect should be weaker there.

## The 4 NOSPOT fills of the 12-15 export vs today's filters
| coin | opened UTC | BTC drawdown | BTC RSI (closed 5m) | DL 761 | net % |
|---|---|---|---|---|---|
| 1000000MOG | 12-13 05:30 | −33.4 | 78.5 | BLOCKED | −6.18 |
| SKYAI | 12-13 16:15 | −33.4 | 45.1 | kept | +6.97 |
| FIGHT | 12-14 15:30 | −30.5 | 61.9 | BLOCKED | −3.54 |
| O | 12-15 04:00 | −30.8 | 40.7 | kept | −6.73 |
On today's stack: 2 fills · +0.12. The other NOSPOT gates (vol_decay, crowd) passed all 4. O = never worked (best 0 %, stopped in 4.5 min, 0.7 % past the 6 % stop; price ran −15 % further). MOG / O were real squeezes — the stops saved 9–11 points each.

## NOSPOT (backtest 543 = DL 727 cell, minus 14 DL 761 zone fills → 529)
| cohort | N · WR · avg · Σ | stop rate | 80 % LB | episodes (+) |
|---|---|---|---|---|
| crash (paused by P) | 36 · 47 % · +0.15 · +5.4 | 53 % | −0.64 | 4 (2): −2.40 · −5.21 · +0.89 · +1.25 |
| not crash | 493 · 53 % · +1.00 · +494.1 | 46 % | +0.76 | — |

| rule | paused | DCR %/day | max DD | worst day |
|---|---|---|---|---|
| **P (decides)** | 36 · +0.15 | +0.248 → +0.247 | −31.9 → −31.9 | −9.39 → −9.39 |
| info: drawdown ≤ −20 % alone | 38 · +0.22 | → +0.245 | same | same |
| info: ≤ −30 % ∧ EMA bear | 3 · −1.31 | → +0.250 | same | same |
| info: EMA50 < EMA200 alone | 263 · +0.74 | → +0.154 | → −22.4 | → −8.44 |
Shared book (EXH + FB + L4 + DIST + NOSPOT lowest priority): DCR +1.805 → +1.806, max DD −66.7 unchanged. Leave one episode out: 0 / 4 hold.
Real crash era, DL 761-kept: DL 727 cell 6 · +4.81 (in-sample) + B30 2 · +0.12 → 8 · 75 % · +3.64, 80 % LB +2.02 — contradicts a pause.
Not crash by half-year: 23-H2 2 · −4.75 · 24-H1 5 · +3.92 · 24-H2 16 · +0.90 · 25-H1 36 · +1.05 · 25-H2 171 · +1.24 · 26-H1 136 · +0.63 · 26-H2 127 · +1.06; without the best +0.99; top coin MYX 9 %; daily bear (not crash) 227 · +0.84, bull 266 · +1.14.
Theory read: crash stops a little more often (53 vs 46 %) but not faster (median 25 vs 27 min) — the squeeze mechanism is weak once the bounce zone is removed.
**Legs:** 1 ✗ · 2 ✗ · 3 ✓ · 4 ✗ · 5 ✗ → **NO CHANGE** (the DL 727 revert alert reads at 20 fills; 4 now).

## EXH (backtest 1,672 kept on today's stack, net = today's TP 7 exit, minus 23 DL 760 zone fills → 1,649)
| cohort | N · WR · avg · Σ | 80 % LB | episodes (+) |
|---|---|---|---|
| crash (paused by P) | 61 · 49 % · +0.64 · +39.3 | +0.13 | 5 (4): 11-18 +0.75 · 12-02 −3.50 · 02-02 +0.72 · 06-04 +1.12 · 07-01 +0.64 |
| not crash | 1,588 · 52 % · +1.22 · +1,936.8 | +1.09 | — |
Crash by half-year: 25-H2 23 · +0.38 · 26-H1 32 · +0.83 · 26-H2 6 · +0.64.

| rule | paused | DCR %/day | max DD | worst day |
|---|---|---|---|---|
| **P (decides)** | 61 · +0.64 | +1.178 → +1.155 | −41.3 → −41.3 | −21.89 → −21.89 |
| info: drawdown ≤ −20 % alone | 69 · +1.03 | → +1.134 | same | same |
| info: ≤ −30 % ∧ EMA bear | 1 · +6.93 | → +1.173 | same | same |
| info: EMA50 < EMA200 alone | 654 · +1.49 | → +0.583 | → −44.7 | same |
Shared book (joint_short_sim, its own 11-18 EXH baseline rows paused, 172 of 3,368): DCR +1.659 → +1.653, max DD −64.6 unchanged. Leave one episode out: 0 / 5 hold (episodes = runs of crash DAYS merged over gaps ≤ 4 days, as pre-registered; a first run built them from fill days → "7 (4)", corrected after the deep review).
Real EXH on today's stack (B30 54 + 1 newer, ALL in the crash, 11-19 → 12-15): 55 · 56 % · +1.28, 80 % LB +0.64 — contradicts a pause.
**Legs:** all 5 ✗ → **NO CHANGE**.

## Meaning
Both sleeves earn less inside the crash but stay positive; the losing part of the crash (a BTC bounce inside a deep drawdown) is already blocked by DL 760 / 761. A pause removes ≈ nothing on NOSPOT and costs %/day on EXH, with no drawdown benefit on either. NOSPOT's 4 B30 fills are variance in a ≈ zero-edge regime, two of the three losers already blocked.

## Caveats
- Leg 2 (max DD AND worst day better) cannot pass when the worst days fall outside the crash — but legs 1, 4 and 5 fail on their own.
- NOSPOT's crash flag = bt_trades.pkl `crash` (DL 727 build); EXH's = recomputed from fapi 1d closes (pandas EMA over ≤ 1,500 days vs the engine's 400-bar `_ema`) — both read the last closed day.
- EXH backtest books on the entry day (holds ≤ 24 h), as DL 726 / 760. The shared-book EXH rows are the 11-18 baseline (older exit).
- EXH real leg: the 1 fill newer than B30's today_stack (MANTRA +6.97) has only the DL 760 zone re-applied (E2 / B29 blocks not re-judged).
- Real-fill legs are small (NOSPOT 8) and partly in-sample (6 of the 8 picked the cell).
