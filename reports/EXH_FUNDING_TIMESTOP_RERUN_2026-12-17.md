# DL 616 time-stop re-run on the new real EXH / NOSPOT fills (2026-12-17)

Rule and read frozen in the script header (scripts/EXH_FUNDING_TIMESTOP_RERUN_2026-12-17.py). Research only.

```
cohort: 70 CLOSED EXH / NOSPOT fills opened ≥ 2026-11-21 21:10:00 UTC · walked 70 (EXH 64 · NOSPOT 6) · unwalked 0
parity today's walk vs booked net: median |diff| 0.06 pts · within 0.5 pts 93% (gate median < 0.3)
funding in the walk: mean -0.27 % of notional per fill · fills paying > 1 %: 5 (booked funding mean -0.27 %)

| time stop | fires (still open at T) | saved | cut | mean Δ / fill | day-block 95 % CI | without the best day | today → rule avg net |
|---|---|---|---|---|---|---|---|
| 6 h | 10 | 3 | 7 | -0.198 | -0.573 … +0.153 | -0.332 | -0.78 → -0.98 |
|  ↳ EXHAUSTION_SHORT | 8 | 2 | 6 | -0.250 | | | |
|  ↳ NOSPOT_SHORT | 2 | 1 | 1 | +0.350 | | | |
| 8 h | 7 | 3 | 4 | -0.070 | -0.400 … +0.241 | -0.196 | -0.78 → -0.85 |
|  ↳ EXHAUSTION_SHORT | 5 | 2 | 3 | -0.116 | | | |
|  ↳ NOSPOT_SHORT | 2 | 1 | 1 | +0.421 | | | |
| 12 h | 6 | 3 | 3 | -0.035 | -0.327 … +0.261 | -0.158 | -0.78 → -0.81 |
|  ↳ EXHAUSTION_SHORT | 4 | 2 | 2 | -0.045 | | | |
|  ↳ NOSPOT_SHORT | 2 | 1 | 1 | +0.074 | | | |

VERDICT: DL 616 STANDS — no time stop helps on the new fills
```
