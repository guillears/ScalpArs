# Does the HT backtest have the DIST-trail flaw? (2026-12-22) → NOT AFFECTED: the exit is right; a live-like entry looks slightly worse, within noise

Written before the results: _PREREG.md · script scripts/HT_BAR_MODEL_AUDIT_2026-12-22.py · output _raw.md. 336 backtest fills (HT_PREMIUM 12-21 set: before the funding guard and the DL 804 premium-gap filter) + 45 real kept fills. HT's exit is fixed (+6 resting / −4 / 24 h), so nothing arms inside a minute.

| check | backtest 336 | real 45 |
|---|---|---|
| ① a minute holding both +6 and −4 | 0 | 0 |
| ② a level reached in the entry minute | 7 (settled on real trades) | 1 (YB: real trades confirm the stop) |
| ③ +6 touched, not traded through | 0 | 0 |
| stop first → TP first, avg / fill | −0.085 → −0.085 | +2.633 → +2.633 |
| ⑤ stop | −4.10 assumed | −3.91 really booked on 13 (worst −4.43) |

**Parity (clean check):** the 22 real fills opened on today's +6 / −4 exit booked +1.95 vs +1.87 modelled, same exit 22 of 22. The other 23 closed on older exits, so their +2.63 is a re-pricing; as really traded all 45 averaged +2.07.

**④ Entry.** The backtest buys at the minute's open; live fills come ≈ 8–11 s later. On real trades for all 336:

| entry | registered | avg / fill | WR | %/day (0.75 × 8×) | max DD | Δ avg (day-bootstrap 90 % CI) |
|---|---|---|---|---|---|---|
| the open (as modelled) | — | −0.085 | 40 % | −0.197 | −85 | — |
| 8 s later | yes | −0.176 | 39 % | −0.262 | −90 | −0.09 (−0.25 … +0.06) |
| 8 s later + 0.05 % spread | no | −0.236 | 38 % | −0.307 | −92 | −0.15 (−0.31 … 0.00) |
| 20 s later | no | −0.205 | 39 % | −0.279 | −91 | −0.12 (−0.30 … +0.03) |

- **Pre-registered read:** 0.09 < 0.10 → NOT AFFECTED. The two variants added afterwards cross the bar (0.15, 0.12).
- **Noise:** the 8 s effect is a net 3 trades (7 win → loss, 4 loss → win), all in 2025 (−0.25); 2026 is 0.00.
- **Real fills:** entry averages 0.10 % above its minute's open (10.8 s in), yet pricing the 45 from the open gives the same +2.633 (4 flips).

**Meaning.** The 2-year HT backtest was already a small loss (−0.085; DL 755 −0.10, DD −86 %); this confirms it and points slightly lower. Do not apply a correction to other quoted HT levels.
**Limits.** Ticks (data.binance.vision daily files, not the API named in the PREREG) cover the entry minute only; later minutes use bar extremes (exact here, since no minute holds both levels). No funding.
**Verdict.** No bot change.
