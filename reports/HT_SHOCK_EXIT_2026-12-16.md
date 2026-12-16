# HT — sell on a one-minute shock after the trade has been well up (2026-12-16)

Pre-registered: reports/HT_SHOCK_EXIT_2026-12-16_PREREG.md. Research only.

**Parity:** 363 of 363 G-363 fills walked; today's exit reproduces the DL 755 net within 0.01 on 99.7 % (max |gap| 1.193: ONEUSDT 2026-09-29 09:45 — funding: the local funding file now holds an hourly negative-funding squeeze the g363 ref was built without; the rule does not fire there, Δ = 0). The 98 % parity tolerance is set in code, not in the PREREG (disclosed).

Today's exit: 363 · WR 41 % · avg +0.08 · TP 148 · STOP 214 · TIME 1

## ① Every cell (A = armed at +A % price, S = one-minute drop ≥ S %)

| cell | fires | today STOP → saved | today TP → cut | today TIME | Δ on fires (avg) | mean Δ all fills | DESIGN Δ | HOLDOUT Δ | rule avg/fill |
|---|---|---|---|---|---|---|---|---|---|
| A 3 · S 2 | 32 | 24 | 8 | 0 | +1.25 | +0.110 | -0.030 | +0.179 | +0.19 |
| A 3 · S 3 | 12 | 10 | 2 | 0 | +1.61 | +0.053 | +0.012 | +0.074 | +0.13 |
| A 3 · S 4 | 1 | 1 | 0 | 0 | +1.64 | +0.005 | +0.000 | +0.007 | +0.08 |
| A 4 · S 2 | 22 | 16 | 6 | 0 | +1.22 | +0.074 | -0.089 | +0.153 | +0.15 |
| A 4 · S 3 **(primary)** | 11 | 9 | 2 | 0 | +1.54 | +0.047 | +0.012 | +0.064 | +0.12 |
| A 4 · S 4 | 1 | 1 | 0 | 0 | +1.64 | +0.005 | +0.000 | +0.007 | +0.08 |
| A 5 · S 2 | 10 | 8 | 2 | 0 | +2.36 | +0.065 | -0.046 | +0.119 | +0.14 |
| A 5 · S 3 | 5 | 5 | 0 | 0 | +3.41 | +0.047 | +0.000 | +0.070 | +0.12 |
| A 5 · S 4 | 1 | 1 | 0 | 0 | +1.64 | +0.005 | +0.000 | +0.007 | +0.08 |

## ② Primary cell A 4 · S 3

- mean Δ +0.047 %/fill · day-block 95 % CI -0.026 … +0.126
- DESIGN (2025) +0.012 (1 fire) · HOLDOUT (2026) +0.064 (10 fires) · per half-year (Δ · fires): 2025-H1 +0.000 · 0 · 2025-H2 +0.019 · 1 · 2026-H1 +0.243 · 5 · 2026-H2 -0.027 · 5
- the 'both eras' leg rests on ONE 2025 fire — read it as untested in 2025, not as a pass.
- luck test: t +1.20 vs family max-t 95th +2.47 (best cell t +2.03)
- without the best day: +0.033 %/fill
- one size X 1.4625: %/day -0.087 → -0.048 · max DD -87.8 → -82.9 · worst day -18.0 → -18.0
- legs: CI > 0 ✗ · both eras ✓ · luck ✗ · without best day ✓ · DCR up, DD not worse ✓ → **FAIL**

## ③ What the rule trades away (primary)

- fires on 11 of 363 fills (3.0 %)
- saved (today STOP): 9 · Δ +28.8 pts in all
- cut (today TP +6): 2 · Δ -11.8 pts in all
- time exits: 0 · Δ +0.0 pts in all
- fill realism (caveat): 5 of the saved fires exit on the minute right before the stop minute, at that close × 0.999 in a crashing market; OUSDT's real stop filled 0.23 % below the modelled line, so the saved total is optimistic by about that per fire.

## ④ Real HT fills (in-sample: OUSDT motivated the rule) — 38 re-priced from the booked entry

- today's exit +3.11/fill → rule +2.73 · fires 2 (today STOP 0 · TP 2 · TIME 0)
- OUSDT 12-16: today -4.15 (STOP) → rule -4.15 (no fire). The 13:50 minute was −2.29 % open → close (−3.46 % open → low: the PREREG's '−3.5 % candle' was the wick); 13:53 −2.22 %; 13:55 the stop. So the frozen S 3 cannot fire on the case that motivated it; S 2 would have sold at the 13:50 close 1.0210 (S is not re-fit). Re-priced −4.15 vs booked −4.37: the model fills at the stop line × 0.999, paper filled 0.23 % lower near the minute's low.
