# EXH / NOSPOT — no short after BTC already dropped ≥ 5 % in 24 h (research only)

Pre-registered: reports/SHORT_AFTER_BTC_DROP_2026-12-17_PREREG.md. ZONE = last closed BTC 1h close ≤ −5 % under the 24 h high. net % at 1× after modelled costs; %/day at one size per sleeve over every calendar day.

EXH backtest 1649 · zone coverage 100.0%
NOSPOT backtest 529 · zone coverage 100.0%
DIST backtest 1493 · zone coverage 100.0%

parity: 1h read vs the 5m engine stamp on 7 newest fills — same side of −5 %: 86%

## 1 · Backtest — before → after (decides)

| cohort | before N · WR · avg % | blocked N · WR · avg | after N · WR · avg | Σ % before → after | %/day (one size) | max DD % | worst day % |
|---|---|---|---|---|---|---|---|
| EXH | 1649 · 52% · +1.20 | 27 · 37% · -0.94 | 1622 · 52% · +1.23 | +1976.1 → +2001.5 | +1.211 → +1.230 | -41.3 → -41.3 | -21.89 → -21.89 |
| NOSPOT | 529 · 53% · +0.94 | 16 · 50% · +0.79 | 513 · 53% · +0.95 | +499.5 → +486.8 | +0.248 → +0.242 | -31.9 → -31.9 | -9.39 → -9.39 |
| DIST (control, info) | 1493 · 43% · +1.00 | 25 · 48% · +2.05 | 1468 · 43% · +0.98 | +1491.4 → +1440.3 | +0.624 → +0.602 | -53.0 → -58.8 | -18.77 → -18.77 |

## 2 · Theory predictions (backtest, information)

| sleeve | cohort | N · WR · avg | stop rate | median min to stop | TP rate |
|---|---|---|---|---|---|
| EXH | zone −5 … −8 | 27 · 37% · -0.94 | 59% | 72 | 37% |
| EXH | zone ≤ −8 | 0 | | | |
| EXH | outside | 1622 · 52% · +1.23 | 47% | 64 | 51% |
| NOSPOT | zone −5 … −8 | 14 · 43% · -0.07 | 50% | 15 | 36% |
| NOSPOT | zone ≤ −8 | 2 · 100% · +6.83 | 0% | nan | 100% |
| NOSPOT | outside | 513 · 53% · +0.95 | 47% | 27 | 51% |
| DIST | zone −5 … −8 | 24 · 50% · +2.36 | 46% | 22 | 50% |
| DIST | zone ≤ −8 | 1 · 0% · -5.53 | 100% | 25 | 0% |
| DIST | outside | 1468 · 43% · +0.98 | 57% | 26 | 35% |

## 3 · Current batch (B30 from 2026-11-18, today's stack, + newer closed fills) — before → after

| cohort | before N · WR · avg % | blocked N · WR · avg | after N · WR · avg | Σ % before → after | %/day (one size) | max DD % | worst day % |
|---|---|---|---|---|---|---|---|
| EXH | 57 · 56% · +1.28 | 13 · 62% · +2.15 | 44 · 55% · +1.02 | +72.9 → +45.0 | +1.425 → +0.845 | -17.9 → -21.0 | -10.18 → -10.18 |
| NOSPOT | 5 · 20% · -3.12 | 2 · 0% · -6.43 | 3 · 33% · -0.92 | -15.6 → -2.8 | -0.334 → -0.059 | -9.7 → -2.2 | -4.10 → -2.16 |
| DIST (control) | 24 · 42% · +0.93 | 7 · 57% · +3.57 | 17 · 35% · -0.16 | +22.3 → -2.7 | +0.393 → -0.100 | -13.9 → -16.1 | -7.42 → -7.42 |
| EXH + NOSPOT together | 62 · 53% · +0.92 | 15 | 47 · 53% · +0.90 | +57.3 → +42.3 | +1.090 → +0.782 | -21.0 → -22.5 | -10.18 → -10.18 |

blocked batch fills: RAREUSDT EXH 11-20 20:00 BTC -6.5 % → +6.93 · RAREUSDT EXH 11-21 13:45 BTC -5.4 % → -5.46 · SAHARAUSDT EXH 11-24 05:15 BTC -6.5 % → +6.93 · ALGOUSDT EXH 12-03 13:30 BTC -14.6 % → +6.93 · STRKUSDT EXH 12-03 14:00 BTC -12.8 % → -6.20 · CKBUSDT EXH 12-03 14:00 BTC -12.8 % → +6.93 · STRKUSDT EXH 12-03 14:45 BTC -12.8 % → -6.20 · ACTUSDT EXH 12-05 05:46 BTC -15.6 % → +6.93 · ZKUSDT EXH 12-05 18:01 BTC -11.7 % → -5.22 · ALGOUSDT EXH 12-05 22:16 BTC -10.5 % → +6.93 · APEUSDT EXH 12-10 16:00 BTC -7.6 % → +6.93 · MANTRAUSDT EXH 12-15 03:15 BTC -5.1 % → +6.97 · OUSDT NOSPOT 12-15 04:00 BTC -5.2 % → -6.73 · FFUSDT EXH 12-16 17:00 BTC -6.5 % → -4.49 · OUSDT NOSPOT 12-16 17:45 BTC -6.5 % → -6.14

## 4 · Today (fills opened 2026-12-16 UTC) — before → after

| coin | sleeve | opened UTC | BTC vs 24 h high (1h read) | rule B | net % |
|---|---|---|---|---|---|
| VTHOUSDT | DIST | 04:00 | -2.9 % | kept | -6.03 |
| VTHOUSDT | EXH | 05:00 | -2.5 % | kept | +6.96 |
| FFUSDT | EXH | 17:00 | -6.5 % | BLOCKED | -4.49 |
| OUSDT | NOSPOT | 17:45 | -6.5 % | BLOCKED | -6.14 |

EXH today: 2 · 50% · +1.23 → after 1 · 100% · +6.96 (Σ +2.47 → +6.96)

NOSPOT today: 1 · 0% · -6.14 → after 0 (Σ -6.14 → +0.00)

## 5 · Verdict legs (pre-registered)


### EXH — verdict legs

- ✅ 1 zone N 27 on 18 days · top day 13% · top coin 13% of the zone loss
- ❌ 2 zone WR 37% vs breakeven 42% · zone mean -0.94, 95 % day-block upper bound +1.10
- ✅ 3 %/day +1.211 → +1.230 · max DD -41.3 → -41.3
- ✅ 4 half-years with ≥ 3 zone fills: zone worse in 3 / 4 (2025-H1 4 · 0% · -5.73 vs +0.72 · 2025-H2 9 · 67% · +2.96 vs +1.03 · 2026-H1 6 · 17% · -3.87 vs +1.46 · 2026-H2 6 · 33% · -1.61 vs +1.44)
- ✅ 5 luck: matched day-shuffle p 0.026 · cuts -4 %: 64 · +0.88 vs +1.21 · -6 %: 14 · -0.48 vs +1.21 · -7 %: 7 · -2.37 vs +1.21
- ❌ 6 real zone fills 13 · 62% · +2.15 · 80 % LB +1.20

**EXH VERDICT: NO CHANGE**

### NOSPOT — verdict legs

- ✅ 1 zone N 16 on 14 days · top day 32% · top coin 32% of the zone loss
- ❌ 2 zone WR 50% vs breakeven 45% · zone mean +0.79, 95 % day-block upper bound +3.48
- ❌ 3 %/day +0.248 → +0.242 · max DD -31.9 → -31.9
- ❌ 4 half-years with ≥ 3 zone fills: zone worse in 1 / 3 (25-H1 3 · 100% · +6.17 vs +0.58 · 25-H2 4 · 50% · +1.69 vs +1.05 · 26-H1 7 · 43% · -0.55 vs +0.74)
- ❌ 5 luck: matched day-shuffle p 0.411 · cuts -4 %: 32 · +1.79 vs +0.89 · -6 %: 10 · -0.14 vs +0.97 · -7 %: 3 · +6.83 vs +0.91
- ✅ 6 real zone fills 2 · 0% · -6.43 · 80 % LB -6.73

**NOSPOT VERDICT: NO CHANGE**

## Verdict

**EXH: NO CHANGE** · **NOSPOT: NO CHANGE**
