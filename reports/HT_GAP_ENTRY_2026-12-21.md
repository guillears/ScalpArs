# HT_GAP_ENTRY 2026-12-21 — block HT when futures trade 0.5–1.0 % below spot at entry → PASSES the locked bar (8 / 8) → observe-only candidate

Pre-registration: reports/HT_GAP_ENTRY_2026-12-21_PREREG.md · script scripts/HT_GAP_ENTRY_2026-12-21.py · raw reports/HT_GAP_ENTRY_2026-12-21_raw.md.

## Question
After the HT_PREMIUM bucket table (−1.0 … −0.5 % band lost in every set), operator: "yes pre-register and run it, theory first".
**The bands were seen before the PREREG** (same 381 fills) → this is NOT an out-of-sample test; the locked bar is applied with that disclosure.

## Theory
At the first red 5m bar after a spike, futures 0.5–1 % under spot = futures sellers outweigh the spot bid; the bounce HT buys has no futures demand.
A crash-sized discount (−4 … −8 %) is a liquidation flush that snaps back — a different state (not blocked by the primary band).

## Result — primary B1 (−1.0 < premium ≤ −0.5 % at entry), one size, blocked = no trade
| set | blocked N · WR · %/fill | kept %/fill before → after | %/day before → after | max DD | worst day |
|---|---|---|---|---|---|
| Master (10-30 → 11-13) | 0 | +4.45 → +4.45 | +5.42 → +5.42 | 0.0 → 0.0 | 0.0 |
| Current batch (11-18 → 12-21) | 2 · 0 % · −4.10 (EDEN 12-21, INIT 12-19) | +1.90 → +2.30 | +2.37 → +2.75 | −16.9 → −6.0 | −6.0 → −6.0 |
| Backtest 2025 | 11 · 27 % · −1.35 | +0.15 → +0.31 | −0.02 → +0.05 | −50.8 → −44.1 | −12.0 |
| Backtest 2026 | 14 · 21 % · −1.94 | −0.22 → −0.10 | −0.38 → −0.25 | −84.8 → −78.3 | −18.0 → −12.0 |

Locked bar on the pooled cohort 27 · 22 % · −1.86 %/fill: ① WR 22 % < breakeven 40.7 % · ② P(avg < 0) 0.978 (day-clustered) · ③ 27 days, top day 5 %,
top pair 10 % of the loss · ④ N 27 · consistent in BT 2025 (−1.35), BT 2026 (−1.94), real (2 · −4.10) → **8 / 8 PASS**.
In-sample haircut (30–50 %): kept-fill gain ≈ +0.16 / +0.12 %/fill (BT 2025 / 2026) → ≈ +0.06 … +0.11 after the haircut.

## Secondary bands — FAIL (NO CHANGE)
- B2 (≤ −0.2 %): 112 · 35 % · −0.58, P 0.91; real 14 · +1.67 (blocks BLUR, OUSDT 12-18, NOT, VANA, CYBER, IRYS, EVAA winners) → 6 / 8.
- B3 (≤ −1.0 %): 52 · 40 % · −0.02; BT 2026 +0.23, real 8 · +3.48 → 5 / 8. The deep discount is the flush state: do not block it.

## Caveats (stated before any arm)
1. Bands chosen after seeing the buckets — in-sample on all 381 fills.
2. Shape is not monotonic in real fills (deep band wins, mid band loses) — CLAUDE.md confound rule; in the backtest every band below −0.2 loses (−0.62 / −1.68 / −0.66),
   so the "hole" is a real-fill / 2026 feature of the deep flush band. A cut at −0.5 … −1.0 has a theory for both sides but rests on 2 real fills.
3. Refused HT setups not priced (COHORT COMPLETENESS) · premium read = last closed 5m bar before entry; the engine does not stamp the premium today
   (a new entry stamp is needed for any observe line — D13 stamp contract, D11 if a config field follows).
4. Frequency: 7 % of HT fills (27 / 381) → ~1 blocked fill every 2 weeks at today's HT rate; 15 fresh band fills ≈ several months.

## Verdict
Primary B1 passes the locked expectancy bar → per OBSERVE-FIRST (bands seen in-sample): an OBSERVE-only line on fresh HT fills (stamp the live premium at the
HT entry, price the band fills at each batch review, frozen band −1.0 < P0 ≤ −0.5, arm only when the fresh band cohort meets the same bar). Arming earlier
would be a DECLARED OVERRIDE (operator's call) with a tight priced revert. No bot change made here.
