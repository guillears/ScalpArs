# ENCORE on unseen 2021-12 → 2024-12 (research only, NOT reviewed, NOT committed; PREREG + Addenda 1–2: reports/ENCORE_OOS_2026-12-01_PREREG.md; tables: reports/ENCORE_OOS_2026-12-01.csv)
**Frozen read: MIXED.** P1 (turnover ≥ 1 with today's supply) PASS on both exits; P2 (+ unknown supply, delisted) fails the bootstrap gate (0.90 / 0.74 < 0.95; 5 × ATR also without-best-3 −0.6). ⚠ CORRECTION (review): the PREREG control gate peeked — the random minutes were drawn from touch + 5 min on episodes known to reach +10 %, ~16 % of them before the trigger; that gate is void on both exits. Draws at / after the trigger: unseen P2 random +1.10 vs trigger +1.37 (20 %) · +0.19 vs +0.67 (5 × ATR); 2025–26 +1.48 vs +4.45 · +5.65 vs +6.03 → the trigger is at or a little above a random later minute, most of the result is the coin. P1's 'above the below-cut group' gate is empty (N = 1).
| ≥ $130M re-buys | 20 % trail | 5 × ATR(1h) |
|---|---|---|
| P1 unseen | 54 · 48 % · +4.08 (w/o best 3 +0.95) | 54 · 46 % · +5.03 (+2.08) |
| P2 unseen | 195 · 37 % · +1.67 (+0.07) | 202 · 36 % · +0.78 (−0.62) |
| P2 < $130M | 81 · −3.01 | 81 · −3.48 |
| same machine 2025–26 P2 | 182 · +4.59 (+2.40) | 182 · +5.32 (+1.84) |
| today's HT filters kept, unseen P2 | 39 · +1.25 (−3.02) | 42 · +1.49 (−2.74) |
Years (P2, 5 × ATR): 2022 +3.4 · 2023 +2.4 · 2024 −2.3. The $130M cut holds in sign; higher cuts do not improve (no dose-response; in P1 the year-median split is reversed: 20 % trail above −0.9 / below +8.7). 2021 (5 cases) −8.7 / −3.3; 20 % trail 2022 +2.7 · 2023 +4.1 · 2024 −0.5; P1 2024 negative on both exits (−2.3 / −0.8).
**Entry separator (found 2025–26, confirmed once on unseen):** 20 frozen lines of 8,614 tests (DEV family p 0.81, i.e. luck alone could produce it) → ONE passes the pre-set 0.10 bar on the unseen pool (family p 0.082; 0.30 on R ≥ 1 or unknown alone): CHURN zone = market-buy share of the last 24 h ≤ 50.3 % ∧ 24 h volume > 1.613 × its 7-day mean. Unseen zone 164 · −3.2 / −3.1 vs rest 357 · +2.2 / +2.1; losing in every turnover class.
After skipping it (unseen, one position per coin, 20 % / 5 × ATR): P1 48 · +5.42 / +6.52 (w/o 3 +1.97 / +3.29); P2 154 / 158 · +2.85 / +2.41 (+0.96 / +0.65), P(>0) 0.97 / 0.96, DD −21 → −10 % (20 %) and −30 → −13 % (5 × ATR) at 0.15. R < 1 (WILLY-like, not tested on 2025–26): 184 · +2.23 / 188 · +2.36. The level after the skip is optimistic (the filter was confirmed on the same rows).
Real fills: zone = CAP 10-27 and JCT 11-06 (both lost, both already refused by HT's filters); the 9 kept re-buys are all outside it (EVAA 11-29 taker 24 h 50.7 %, volume 1.94 ×).
**Exits (exhaustion, 13 signals × 3 arm levels + 12 locks on top of 5 × ATR):** DEV nothing clears luck (best p 0.22); 3 frozen cells, all confirmed on unseen (all classes 521, Δ vs 5 × ATR): OI 4 h ≤ −8 % once best gain ≥ +100 % +0.57 (p 0.02; R ≥ 1 or unknown +0.74 p 0.08; R ≥ 1 p 0.18) · CVD divergence ≥ +30 % +0.53 (0.05) · crowd turns long ≥ +100 % +0.38 (0.06). They fire on 12 / 27 / 11 of 521. Taker share, volume deceleration, blow-off, wick, stalls, funding and give-back locks: no, most cost money.
On EVAA 11-29 they sell at +149 % / +135 % / +253 % against a +627 % peak.
Bugs fixed before any read was used: OI look-back age check (OI signals never fired in the first DEV run). Not reviewed: scripts need both reviews.
Limits: no historical market caps (P1 uses today's supply → survivors), klines / 5-min metrics, no book, 5 DEV-side choices; CHURN cut values are DEV medians.

## Addendum 3 — WILLY coins (turnover < 1), ≥ $130M, after the CHURN skip, one position per coin
2025–26 (decides): 20 % trail 134 · +3.40 (w/o 3 +0.03), 2026 negative → FAIL · 5 × ATR 134 · 35 % · +3.45 (w/o 3 **+0.02**), P 0.94 · 5 × ATR + OI exit 134 · +4.02 (+0.34) → formal PASS on the edge; 2026-H2 −4.5 (20); beats random minute only +1.43 vs +0.98 before the skip; CHURN zone 75 · −1.8. 2021–24 (already seen): 188 · +2.36 / +3.08.
Real WILLY fills 89: 16 re-buys reached +10 %, **0 of them ≥ $130M** (all $16–99M) → no real evidence; FIGHT 11-29 ($16M, zone) is the one giant (+215 % open, 5 × ATR) and the gate refuses it.
HT-like setups HT's filters REFUSED, after the skip: 2025–26 80 · 31 % · +5.15 (w/o 3 +0.61; 5 × ATR) · +6.28 with the OI exit (+1.24) · 2021–24 42 · 50 % · +4.55 (+1.58) / +6.48 (+1.61); + unknown supply 127 · +1.89 (−0.07) / +2.77 (+0.27). Real refused since 11-12: 48 setups, 13 touched +6, 10 closed ≥ +10 %, 1 ≥ $130M (EVAA 11-24, stop).
HT-kept after the skip: 2025–26 30 · 37 % · +28.7 (+8.2) / +32.8 with OI · 2021–24 7.

## Corrections and deviations (both-review pass)
- The levels quoted for the sleeve are in reports/ENCORE_FINAL_2026-12-01.csv (scripts/ENCORE_FINAL_EVAL_2026-12-01.py): what runs = 5 × ATR, CHURN skip, one position per coin, open-interest exit OFF (operator 12-01, shadow).
- Separator zone / rest means are winsorised at +100 and keep overlapping re-buys; level tables are one position per coin. The prereg label RAN was built but not tested (deviation). "Unseen" after the skip is optimistic.
- The open-interest exit fires on 9 of 189 (2025–26), 12 of 521 (2021–24), 1 of 216 WILLY rows (WILLY +3.45 → +4.02 is ONE trade). FIGHT 11-29 (WILLY, $16M): 5 × ATR +215 % open, open-interest exit +458 %.
- Exit parity gap ≤ 0.78 % on ≤ 4 rows (a funding settlement inside the exit minute); no verdict changes.
- scout 668 (HT_ENCORE line) has the same peeking control: its 'beats the control' clause is biased against the line — to be fixed or ignored at its read.
