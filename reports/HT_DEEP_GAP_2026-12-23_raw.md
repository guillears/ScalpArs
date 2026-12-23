# HT_DEEP_GAP 2026-12-23 — raw

Fills on today's stack 354 · gap <= -1 %: 52 · unreadable 0 · deeper than -10 %: 3 · breakeven WR 40.7 %

| set | all gap <= -1 | FLUSH | SPOT_LED (T1) | SPOT_LED_TURNED (T2) |
|---|---|---|---|---|
| REAL master | 2 · 50% · +0.95 | 0 | 2 · 50% · +0.95 | 2 · 50% · +0.95 |
| REAL batch | 6 · 83% · +4.32 | 0 | 6 · 83% · +4.32 | 6 · 83% · +4.32 |
| BT 2025 | 16 · 19% · -2.21 | 3 · 33% · -0.73 | 13 · 15% · -2.55 | 11 · 9% · -3.18 |
| BT 2026 | 28 · 43% · +0.23 | 4 · 0% · -4.10 | 24 · 50% · +0.95 | 23 · 48% · +0.73 |
| REAL all | 8 · 75% · +3.48 | 0 | 8 · 75% · +3.48 | 8 · 75% · +3.48 |
| BT all | 44 · 34% · -0.66 | 7 · 14% · -2.66 | 37 · 38% · -0.28 | 34 · 35% · -0.54 |
| ALL | 52 · 40% · -0.02 | 7 · 14% · -2.66 | 45 · 44% · +0.39 | 42 · 43% · +0.23 |

Mechanism, 60 min after the entry bar (median): 
- FLUSH: N 7 · spot -1.85 % · futures -1.64 % · gap change +0.57 pts · before the entry (60 min): spot +9.0 %, futures +7.6 %
- SPOT_LED: N 45 · spot -2.56 % · futures -1.29 % · gap change +1.11 pts · before the entry (60 min): spot +14.5 %, futures +10.5 %
- SPOT_LED_TURNED: N 42 · spot -2.56 % · futures -1.31 % · gap change +1.10 pts · before the entry (60 min): spot +14.3 %, futures +10.5 %

## T1 SPOT_LED blocked

| set | %/fill before -> after | N | DCR %/day | max DD | worst day |
|---|---|---|---|---|---|
| REAL master | +4.45 -> +5.08 | 13 -> 11 | +5.42 -> +5.23 | 0.0 -> 0.0 | 0.0 -> 0.0 |
| REAL batch | +2.30 -> +1.79 | 30 -> 24 | +2.83 -> +1.74 | -6.0 -> -6.7 | -6.0 -> -6.0 |
| BT 2025 | +0.31 -> +0.69 | 109 -> 96 | +0.05 -> +0.21 | -44.1 -> -39.0 | -12.0 -> -12.0 |
| BT 2026 | -0.10 -> -0.24 | 202 -> 178 | -0.25 -> -0.32 | -78.3 -> -81.5 | -12.0 -> -12.0 |

45 · 44% · +0.39 · WR vs breakeven 44 / 40.7 FAIL · P(avg<0) 0.316 FAIL · days 41 top day 8 % pair 12 % pass · N 45 pass · BT25 -2.55 · BT26 +0.95 · real 8 · 75% · +3.48 · vs other gap fills +3.05, shuffle p 0.943 · leave-one-out +0.26 … +0.49

## T2 SPOT_LED_TURNED blocked

| set | %/fill before -> after | N | DCR %/day | max DD | worst day |
|---|---|---|---|---|---|
| REAL master | +4.45 -> +5.08 | 13 -> 11 | +5.42 -> +5.23 | 0.0 -> 0.0 | 0.0 -> 0.0 |
| REAL batch | +2.30 -> +1.79 | 30 -> 24 | +2.83 -> +1.74 | -6.0 -> -6.7 | -6.0 -> -6.0 |
| BT 2025 | +0.31 -> +0.70 | 109 -> 98 | +0.05 -> +0.22 | -44.1 -> -39.0 | -12.0 -> -12.0 |
| BT 2026 | -0.10 -> -0.21 | 202 -> 179 | -0.25 -> -0.30 | -78.3 -> -79.8 | -12.0 -> -12.0 |

42 · 43% · +0.23 · WR vs breakeven 43 / 40.7 FAIL · P(avg<0) 0.395 FAIL · days 38 top day 8 % pair 12 % pass · N 42 pass · BT25 -3.18 · BT26 +0.73 · real 8 · 75% · +3.48 · vs other gap fills +1.30, shuffle p 0.867 · leave-one-out +0.09 … +0.33

DIA 12-23 (motivating, not counted): {'P0x': np.float64(-30.196120999999998), 'gtop': np.float64(-31.434929), 'turned': np.True_, 'spot60': np.float64(237.65368933108735), 'fut60': np.float64(136.8731563421829), 'aspot': np.float64(-24.118634051501065), 'afut': np.float64(-9.464508094645085), 'aprem': np.float64(13.799659999999996)}
