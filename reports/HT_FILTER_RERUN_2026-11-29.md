# WILLY_HT — NEAR_HIGH and BURST on real setups, correct labels and entry minute (2026-11-29, research only)
**Verdict: 🟡 neither is proven on real setups; NEAR_HIGH leans the right way.** This replaces the REAL-data half of HT_FILTER_THEORY_AUDIT_2026-11-28. Its pure-backtest tables stand; its pooled funding table (backtest + real) does not.

**The two errors it fixes:** ① FAILED_SPIKE was empty on every fill, so "kept" held 19–20 fills it refuses; ② every real setup was priced at the NEXT minute's open (the walker got a time with seconds), about 51 s late: 7 of 102 outcomes move by more than 1 point (4 fills, 3 refusals).
**Method:** the audit's 102 setups (62 fills + 40 live refusals; +6 net / −4 / 24 h), re-priced at the entry minute (median entry error vs the booked fill 0.26 %). FS from each fill's stamp; dip from the engine's decision stamp (8 fills) else spike-high stamp and fill price; a refusal counts as the bot's own line only. Each filter is judged on setups the OTHER TWO pass. Day-clustered bootstrap; one-sided trade shuffle (ignores day clustering). Script + tables: HT_FILTER_RERUN_2026-11-29(.py / _tables.txt).

| Filter | Blocked | Kept | Gap (95 % CI) | P(blocked mean < 0) | Locked bar |
|---|---|---|---|---|---|
| NEAR_HIGH, all real | 8 · 38 % · **−0.31** (7 days, LOO −1.21 … +0.23) | 24 · 71 % · +3.12 | −3.43 (−7.01 … −0.12; shuffle p 0.05) | 0.58 | 🔴 fails (N < 15, P < 0.95) |
| NEAR_HIGH, fills only | 4 · 25 % · −1.57 | 21 · 76 % · +3.67 | too few | – | 🔴 |
| NEAR_HIGH, live refusals | 4 · 50 % · **+0.95** | – | too few | – | – |
| BURST, all real | 4 · 25 % · −1.57 | 24 · 71 % · +3.12 | too few | – | 🔴 fails (N < 15) |

Per period (blocked | kept): NEAR_HIGH — B25 0 | 8 · +4.92 · B26 2 · +0.95 | 3 · +6.03 · B27 1 · −4.10 | 0 · current 1 · −4.10 | 10 · +1.95 · live refusals 4 · +0.95 | 3 · −0.74. BURST — B26 1 · current 2 (all −4.10) · live refusal 1 · +6.00 (PORTAL).
Path: NEAR_HIGH blocked best move +2.8 vs +6.6, worked 75 % vs 83 % (the theory's direction, N 8).

**What changes:** "NEAR_HIGH fundamentals confirmed" → leans right, unproven. "BURST P&L real: 14 · −1.90 vs +1.96" → those 14 include setups the other filters refuse; its own effect is 4 trades. Fills passing all three: **21 · 76 % · +3.67** (22 · +3.77 in the FAILED_SPIKE audit) — in-sample: the filters and the +6 exit were chosen on them.
**Caveats:** 4–8 blocked setups decide nothing. "Kept" includes 3 setups the depth / funding guard refused (TAC −4, SOPH −4, IDOL +6: never traded). The spike high of a refusal is a proxy (BLESS 11-23: the bot's NEAR_HIGH line, rebuilt dip 12.6 %). Floored entry is a few seconds before the decision. Price / lateness refusals are not in the cohort. The frozen live gates (NEAR_HIGH 15, BURST 10 refusals) decide; not touched.
