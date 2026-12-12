# DIST TP 4 only in the BTC bear crash (2026-12-12, DECISION_LOG 733)

Operator 12-12: "study DIST TP 4 only in the BTC bear crash". Research only — **NO change**. Script `scripts/DIST_TP4_CRASH_2026-12-12.py`.
**Prior:** DL 730 (BTC ≤ −20 % under 30d high alone: backtest TP 4 −0.99 / fill) · DL 724 crash definition. **New:** the exact DL 724 crash
(BTC daily EMA50 < EMA200 ∧ ≤ −20 % under its 30-day high, runs merged over gaps ≤ 3 days), read per EPISODE (one crash = one observation).
Rule: TP 4 if the fill opens in the crash, today's Exit B otherwise. All futures prices (DL 732).

## Crash episodes since 2023-06 (first readable day): 7
2025-11-18 → 11-27 · 2025-12-02 · 2026-02-02 → 03-02 · 2026-06-04 → 06-14 · 2026-06-25 → 06-26 · 2026-07-01 · **2026-11-19 → now (B28)**

## Per episode — DIST total % today (Exit B) → TP 4 in the crash

| episode | source | fills | WR today → TP 4 | total today → TP 4 | Σ Δ | losers saved / winners cut |
|---|---|---|---|---|---|---|
| 2025-11-18 | backtest | 13 | 38 → 62 % | +1.7 → +6.9 | **+5.2** | 3 (+30.1) / 5 (−24.9) |
| 2025-12-02 | backtest | 2 | 0 → 0 % | −7.1 → −7.1 | 0.0 | 0 / 0 |
| 2026-02-02 | backtest | 18 | 44 → 56 % | +4.6 → −5.5 | **−10.1** | 2 (+20.0) / 6 (−31.7) |
| 2026-06-04 | backtest | 4 | 75 → 75 % | +24.1 → +7.1 | **−17.0** | 0 / 3 (−17.0) |
| 2026-07-01 | backtest | 1 | 0 → 0 % | −6.3 → −6.3 | 0.0 | 0 / 0 |
| **all 5 earlier crashes** | backtest | **38** | 42 → 55 % | **+17.1 → −4.8** | **−21.9** | 5 (+50.1) / 14 (−73.6) |
| **2026-11-19 (now)** | real, as traded | 22 | 27 → 55 % | **−29.1 → −8.5** | **+20.6** | 6 (+56.6) / 6 (−36.0) |
| 2026-11-19 (now) | real, today's filters | 18 | 33 → 61 % | −5.7 → +6.1 | +11.8 | 5 (+47.8) / 6 (−36.0) |

Earlier crashes better with TP 4: **1 of 5** (Σ −21.9; episode bootstrap 90 % −54.1 … +5.5). With the current one: 2 of 6.
Whole backtest with the rule (TP 4 in crash only): total +1,457 → +1,435, DCR +0.609 → +0.600 %/day. Outside the crash TP 4 loses −671 pts (1,455 fills).

## Meaning and verdict

- The current crash favours TP 4 (+20.6 as traded) — but it is the episode that raised the question (in-sample), and it is ONE observation.
- The five earlier crashes in the backtest say the opposite on balance: TP 4 helped in one (2025-11), hurt in two (2026-02, 2026-06), no change in two. In crashes too, DIST's winners often run to +10 (2026-06: 3 of 4 fills).
- **No change.** Crash-conditional TP 4 is not supported outside the episode that suggested it. The DIST_TP4_SHADOW line (DL 728) is collecting on fresh fills — every one of them is in this crash while it lasts.

**Blind spots:** only 38 backtest crash fills over 5 episodes (2 with ≤ 2 fills); the backtest ends 2026-11-17, before the current crash; no funding; 1m bars skip the fill minute.
