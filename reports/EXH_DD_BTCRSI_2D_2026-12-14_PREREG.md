# EXH × (deep BTC drawdown ∧ BTC bouncing intraday) — 2D entry filter — PRE-REGISTRATION (written 2026-12-14, BEFORE the formal test was computed)

Operator 12-14: "what about a 2D … something about the pair or other macro condition?" · "BTC ADX? BTC going sideways?" · "something! find it" · "yes
pre-register and run it, theory first … show me the effect in current batch, before and after, and on today's trades". Research only.

## How it was found (disclosed — this is NOT a blind pre-registration)
B30 batch, EXH on today's stack, inside BTC ≤ −30 % under its 30-day high (23 fills): the 76-variable W/L scan's best separator = BTC 5m RSI at entry
(AUC 0.07, beyond the 500-shuffle luck 95 % = 0.38, p 0.00); cell BTC ≤ −30 % ∧ BTC 5m RSI ≥ 60 = 8 · 0 % · −5.37. A first look at the 2-year backtest
(computed in chat, BEFORE this file) showed the same shape: BTC ≤ −20 % ∧ RSI ≥ 60 25 · 36 % · −0.66 vs 74 · +1.26; ≤ −25 % 12 · −2.11; outside the
drawdown RSI ≥ 60 +1.68 (harmless). The cuts below are the round ones already used in that look (RSI 60 = the DL 752 refuted 1D cut; −20 % = the DL 752
observe-candidate cut); nothing is re-fit. The formal legs (CI, episodes, half-years, before → after) are computed only after this file.

## Theory
EXH shorts a tired, futures-led pump, betting nobody rescues it. In a deep BTC drawdown the market is in crash / relief mode: when BTC itself is bouncing
intraday (5m RSI high), fresh buyers and covering shorts flood into alts → tired pumps get a second leg → EXH is squeezed. In a normal market a BTC bounce
carries no such relief flow, so BTC RSI does not matter there (the DL 752 1D refutation is consistent: the effect lives only inside the drawdown).

## Rule tested (block)
ZONE = BTC's LAST CLOSED daily close ≤ **−20 %** under its 30-day high (max of the last 30 closed daily highs) ∧ BTC 5m RSI(14) on the last closed bar at
entry ≥ **60**. Sensitivities (reported, not decisive): drawdown ≤ −25 % · RSI ≥ 55. ADX not included (no consistent read).
Data: EXH backtest 1,672 kept fills (B29 bt_tp_state.csv w7 = today's TP-7 exit; BTC 5m RSI from reports/BATCH28_REVIEW_2026-12-09_data/exh_btc_rsi5.csv;
BTC daily from fapi). Real: B30 EXH fills on today's stack (newest export) — BTC RSI = the entry_btc_rsi_closed stamp, drawdown = the previous daily close
(the same definition as the backtest; the live entry_btc_off30d_high_pct stamp shown beside).
## Pass bar (entry filter, CLAUDE.md expectancy bar on the BLOCKED cohort, one hypothesis + 2 sensitivities shown)
① zone WR < EXH breakeven WR · ② zone avg < 0 with the two-sided 95 % DAY-BLOCK CI below 0 · ③ ≥ 8 distinct days AND ≥ 3 episodes (zone days merged over
gaps ≤ 3 days), no day / pair ≥ 50 % of the zone's gross loss · ④ N ≥ 15 · ⑤ same sign in ≥ 2 / 3 of the half-years holding ≥ 5 zone fills · ⑥ blocking
raises the one-size DCR (X = 0.609) and does not worsen max DD on the full span. All six → FILTER CANDIDATE (operator decides; declared-override arm with
a tight revert, or observe first). ① ③ ④ ⑥ but ② fails → OBSERVE line (or half-size) candidate. Otherwise refuted.

## Addendum 1 — DIST and NOSPOT (written 2026-12-14, after the EXH result, BEFORE either sleeve was computed)
Operator 12-14: "it applies to nonspot too?" · "do similar analysis for DIST too … to understand if something similar happens" · "for non spot, the same
filter as for EXH". The armed EXH block (DL 760) judges EXHAUSTION_SHORT only. Same question asked of the two other pump-short sleeves.
- **Theory carries over unchanged:** DIST and NOSPOT also short a pump that should fade; a relief bounce in BTC inside a deep drawdown should re-pump it
  the same way. Prediction: the zone loses on both. NOSPOT has no spot leg (pure futures pump) — if anything the squeeze risk is larger.
- **Same zone, frozen:** BTC last CLOSED daily close ≤ −20 % under its 30-day high ∧ BTC 5m RSI(14) on the last closed bar at entry ≥ 60. Same two
  sensitivities (≤ −25 % · RSI ≥ 55). No other cut is tried for either sleeve.
- **Same six legs**, per sleeve, at that sleeve's own breakeven WR, its own today's exit and its own one-size X; batch (B30, today's stack, newest export)
  shown first, the 2-year backtest decides. A sleeve with < 15 backtest zone fills is reported "too few to judge" — never pooled with EXH.
