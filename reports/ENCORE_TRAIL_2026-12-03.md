# ENCORE trail: the line that falls after the peak (2026-12-03) — trail kept; 🫗 buyers-fade exit added on top (DL 689)

PREREG: reports/ENCORE_TRAIL_2026-12-03_PREREG.md (frozen before reading). Scripts: scripts/ENCORE_TRAIL_2026-12-03.py (re-walk) · ENCORE_TRAIL_EVAL_2026-12-03.py (score) → reports/ENCORE_TRAIL_2026-12-03.csv.

**Question.** RIVER 12-02/03 peaked +62 % and sold +6 %: the 1h ATR grew 0.045 → 0.15 after the top, so best − 5 × ATR fell below the −10 stop. The engine and the DL 677 backtest both re-measure the ATR hourly (no code bug). Does a line that cannot fall do better?

**Method.** DL 677 rows (≥ $130M, +10 % 5m close, CHURN skip, R ≥ 1, one position per coin under each exit), same 1m paths and booking; today's exit reproduced on 926 / 926 (and the stored ratchet0@0 cell too). RATCHET = the line never moves down. FROZEN = 5 × the entry ATR.

| Era | Exit | N | WR | Avg % | w/o best 3 | Δ vs today | P(Δ>0) | DCR %/day (1.5×) | Max DD | Top-3 giants |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025–26 | today 5 × ATR | 109 | 33 % | +10.40 | +4.67 | — | — | +0.844 | −73.0 % | +639 |
| 2025–26 | RATCHET | 110 | 34 % | +10.73 | +5.02 | +0.48 (w/o 3 +0.01) | 0.91 | +0.918 | −72.4 % | +643 |
| 2025–26 | FROZEN | 111 | 41 % | +9.43 | +5.51 | −2.06 | 0.22 | +1.082 | −73.9 % | +346 |
| 2021–24 | today 5 × ATR | 48 | 50 % | +6.52 | +3.29 | — | — | +0.291 | −54.9 % | +165 |
| 2021–24 | RATCHET | 48 | 48 % | +5.29 | +2.43 | −1.25 (w/o 3 −1.63) | 0.05 | +0.233 | −48.1 % | +132 |
| 2021–24 | FROZEN | 48 | 56 % | +6.98 | +3.46 | +0.50 (w/o 3 −0.38) | 0.69 | +0.324 | −44.5 % | +166 |

Giants: 2025–26 BR +309 / POWER +169 / FHE +162 → FROZEN +124 / +204 / +18. 2021–24 BEL +71 / MASK +47 / TRB +47 → RATCHET +56 / +47 / +29.
RIVER-shape rows (best ≥ +30, today keeps < half): 2025–26 57 · today +12.9 · ratchet +13.7 · frozen +16.0; 2021–24 16 · +12.8 / +12.7 / +13.7 — the fix helps those rows by 1–3 points, but they are a minority.
Half-years: RATCHET Δ ≥ 0 in all 4 of 2025–26 but 2022H1 −6.6 / 2023H2 −2.1; FROZEN −10.2 / −8.3 in 2026H1 / H2 (cuts the giants), + elsewhere.
Real re-buys (DL 677, 9 after CHURN): RATCHET Δ 0.0 on all 9. RIVER (paper): today +6 · ratchet +19 · frozen +34 (one trade, not deciding).

**Pass rule.** RATCHET fails ① (2021–24 Δ −1.25, P 0.05 = reliably worse there), ② and ④. FROZEN fails ① ② ③ ⑤ (halves the 2025–26 giants). **Neither is a candidate.**

**Meaning.** The falling line costs on a parabolic top like RIVER, but the same room is what keeps the giants (FHE, BR) alive through their own violent swings; a line that cannot widen sells some of them early. Over both eras today's exit is as good or better. RIVER is the price of that design. FROZEN's higher 2025–26 DCR comes from shorter holds freeing the coin for re-buys, not from better trades — and it gives up half the giants.

**Verdict: keep 5 × ATR re-measured hourly.** Re-open only with new evidence (e.g. ≥ 5 real RIVER-shape fills where today keeps < half of a ≥ +30 best).

## Audit + the exit that shipped (same day, DL 689)
- Operator: "there must be a bug in your tests". The study code on RIVER's own 1m path: today +6.7 · ratchet +19.7 · frozen +34.0 (= the live fill and the independent replay). The giants re-priced with independent code on the engine's ATR: FHE +166, BR +316, POWER +155, BEL +64 (TRB +19 vs +47: its Sept-2023 funding, not modelled in the check). No bug.
- Every DL 677 profit lock (give-back 30–50 % after +30 / +100, tight 20 / 30 % trails after +100 / +200, 3 × ATR after +100): fails one era or costs the giants.
- The DL 677 frozen exhaustion cell **cvd_div@30** (buyers fade at a fresh high once ≥ +30): live-rule cohort 2025–26 +10.40 → +11.65 (w/o 3 +4.67 → +6.40, DCR +0.84 → +1.12, P 0.95, 8 fires 7 helped), 2021–24 +6.52 → +6.76 (4 fires 3 helped), giants 592 / 639 and 166 / 165; RIVER fires 12-03 02:30 → +51.3. Shipped as a declared override (DL 689); engine function parity with the cell 328 / 328 rows.
