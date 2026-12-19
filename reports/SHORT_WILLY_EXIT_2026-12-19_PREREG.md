# EXH / DIST with the WILLY exit (and trailing versions) — PRE-REGISTRATION (2026-12-19, before any outcome)

**Ask (operator, 12-19):** "isnt trailing exit the best option!? test the momentum long trailing strategy, or the WILLY trailing strategy — in EXH and in DIST" → "test exactly same WIlly exit for DIST and EXH, in current batch (with current filters) show me before and after, then in backtest".

## Prior-study check
| What | DL | Verdict | Same? |
|---|---|---|---|
| DIST ATR trail, start +1 / +1.5 / +2 %, 0.5–2 × ATR (15m ATR), own stop / TP / 24 h | 645 | all below Exit B, 0 / 7 half-years | trail family: yes (different ATR, arm and floor) |
| DIST_EXIT 11-18: trail arm 2–4 % × gap 1–3 %, arm 3 × 1 / 2 ATR | 11-18 | below Exit B | partly |
| EXH / DIST lock / BE / trail | 11-18 short exits | refuted | partly |
| DIST_TRAIL_SHADOW (+2 / 0.5 × ATR) | 647 | forward Σ Δ −0.90 (23 / 30) | partly |
| **The exact WILLY exit** (+1.25 TP · −4 stop · late +0.25 @ 30 min · 90 min cap) on shorts | — | never tested | **new** |
| **WILLY runner** (arm at +1.25 → max(peak − 2 × 5m ATR, +0.10)) on shorts | — | never tested | **new** |
| Momentum-long trail (arm +0.40 → peak − 1 × ATR, floor +0.10) on shorts | — | never tested | **new** |

## Theory (before computing)
- **For:** most losers go our way first (batch: 19 / 25 DIST WORKED; the 4 newest losers peaked +2.3 … +5.4 %). An exit that banks early, or trails after the first move, keeps those gains instead of riding back to the −6 stop.
- **Against:** the sleeves' edge is the follow-through. Winners book +7 … +10, losers −5 … −6, at a breakeven WR of 36–42 %.
  - A +1.25 TP needs a win rate near 80 % against a −4 stop.
  - A tight trail cuts the +10 winners into +1 … +3 exits (the DL 645 finding: random entries gain from a trail, ours lose).
  - The 90-min cap turns slow winners into small exits.
- **Prediction:** W_EXACT and W_RUNNER lose clearly on the backtest; a trail that keeps the sleeve's own stop / hold loses less; the batch may look better on its give-back losers.

## Variants (frozen; Δ vs today's exit on the same walker)
| id | rule |
|---|---|
| **W_EXACT** | the WILLY exit as live, minus the spike-high target (no short analogue): TP +1.25 net (maker) · stop −4 % · from 30 min the TP is +0.25 · exit at 90 min |
| **W_RUNNER** | stop −4 % · before arming: late TP +0.25 from 30 min · arms when net reaches +1.22 (WILLY arm_at) → line = max(best net − 2 × ATR5m, +0.10) · 90 min cap (engine: once armed, the cap only) |
| **W_RUNNER_OWN** | the runner trail ADDED to today's exit: own stop / own TP / 24 h kept; arms at +1.25 → max(best − 2 × ATR5m, +0.10) |
| **M_TRAIL** | the momentum-long trail on today's exit: own stop · no fixed TP · arms at best ≥ +0.40 → max(best − 1 × ATR5m, +0.10) · 24 h |

**ATR5m** = the 5m ATR(14) % at entry: the stamp `entry_atr_pct` on real fills, rebuilt from 1m → 5m bars before the entry in the backtest. The rebuild is checked against the stamp on the batch fills first.

**Walk conventions:** stop / trail checked on the bar high first (conservative), then TP on the low, then the best low updates. Trail / stop / cap exits are taker (fee 0.05 + slip ≥ 0.10). TPs are maker (0.02).

## Data
- **Batch:** current batch, EXH / DIST kept on today's filters, real 1m futures path (scout walker conventions).
- **Backtest:** today's stack (DIST 1,493 DL 752 V0 · EXH the DL 769 keys), 1m local caches.

## Verdict (per sleeve, per variant)
A variant is a **SHIP CANDIDATE** only if ALL hold on the backtest:
1. Δ / fill > 0 with a day-clustered interval excluding 0 (Bonferroni over 4 variants: two-sided 98.75 %).
2. ≥ 5 / 7 half-years positive.
3. One-size %/day after ≥ before and max DD not deeper.
4. Σ Δ without the best 5 % of the changed fills > 0.

AND batch Δ ≥ 0. A batch-only gain = at most an observe line. Otherwise **NO CHANGE**. The operator decides.
