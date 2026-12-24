# DIST: target at least 5 % above the floor — pre-registration (2026-12-24, written before any result with this rule)
**Operator hypothesis:** "our target seems impossible in this chart" (ARPA 12-24) · "i want at least 5% above the floor · my hypothesis".
**Theory:** a DIST short sells a pump that is unwinding. The unwind has natural support at the price before the pump; a target under it asks for a new decline, not an unwind.
**Seen before (exploratory, 12-24, 340 of ~1,500 fills with cached prior data):** target below the 24 h low: 18 fills, 61 % reached +10; target set AT the low earned less (+3.42 vs +4.71). The 5 % margin and the full cohort are new. Related: DL 807 (fixed TP 4–20, none beats TP 10).
**Floors:** F24 = lowest low of the 24 h before entry (15m klines) · F72 = lowest low of the 72 h before entry (1h klines; the spike is ≤ 72 h old, so this is the pre-pump base).
**Rules (margin 5 %):** CAP = TP = min(10 %, distance from entry to floor × 1.05), a trade with less than 2 % left is skipped · SKIP = no trade when the 10 % target lies under floor × 1.05.
**Primary cells: 4** (CAP / SKIP × F24 / F72). Margins 0 / 2.5 / 7.5 / 10 % only as dose-response, never to pick.
**Reads:** DL 807 model (1m, own stop, 24 h, one position per coin, costs) at 0.5 × 5×: fills, WR, avg, %/day, max DD, worst day, %/day at DD −40, 7 half-years; B28 on real ticks; live fills shown.
**Passes only if, in the backtest:** %/day at equal DD above today's in DESIGN (< 2026) AND HOLDOUT (2026) · better in ≥ 5 of 7 half-years, OR max DD ≥ 25 % smaller with ≥ 85 % of today's %/day · for SKIP: the skipped trades average < 0 with ≥ 95 % (day bootstrap) · B28 not worse than today. Else no change.
