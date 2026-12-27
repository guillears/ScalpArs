# ENCORE — an old top between us and the profit level, and the market direction (2026-12-26)

Pre-registration: reports/ENCORE_OLD_TOP_ROOM_2026-12-26_PREREG.md (written before any join). Verdict: **NOTHING passes (0 of 24 reads, 0 of 1 exit) — no change.**

- Cohort: the DL 781 study's 151 re-buys on today's rule and exit (2025 62 · 2026 44 · 2021-24 45), 150 scored on hourly candles closed before entry; own ATR vs the study's: median difference 0.004 points.
- **Old top below our breakeven level (SKYAI's shape), 38 trades: BETTER, not worse** — avg +16.3 vs ≈ +8.9 for the rest; 2025 +3.0 vs +6.7 · 2026 +36.7 vs +15.6 · 2021-24 +12.3 vs +4.9. 74 % broke the old top, 58 % reached the breakeven level (all ENCORE ≈ 47 %). Blocking them loses 8 of the 24 winners ≥ +30.
- **Bull only (BTC daily EMA50 > EMA200; cited from DL 781, re-counted):** bull +5.0 / +54.8 / +5.7 (2025 / 2026 / 2021-24), bear +8.0 / +11.6 / +9.1 → bear positive in all three. BTC 3 / 7 / 30-day direction and the daily EMA20: no consistent side, p 0.98–1.00.
- **BTC like at the SKYAI entry** (daily bear, up over 3 days, down over 30; post-hoc, information): 18 trades, +9.7 / −5.6 / +3.1.
- **Selling at the old top** (when ≥ 5 % above entry): Δ +1.44 / −10.73 / −1.12 → fails (cuts the giants).
- **Best move < +3 % after ≈ 8 h (post-hoc):** 9 trades, 56 % positive, avg +3.9, −4.9 without the best 3, 4 stops, none ≥ +30; best ≥ +5 %: 79 trades, avg +21.3, 20 of ≥ +30.
- B28 (5 kept fills, RIVER 12-02 re-priced on today's exit +50.6): all five entered with BTC's daily trend down → bull-only = 0 trades; the old-top block removes INIT +11.0, INIT +2.4, STRK −10.2.
- Caveats: hourly candles (the entry hour's earlier minutes are left out); X_TOP uses the study's peak while held; 24 winners ≥ +30 in total → low power (audit DL 781); at today's 0.75 × 5× the ENCORE-only backtest drawdown is −53 % in 2026.
- Method scripts: session scratch (not kept in the repo); numbers below.

```
rows 151 unscored 1 ATR% own vs study median abs diff 0.004241949135098899
run7 median 106.8861209964413
TOP_BELOW_BE                     BAD 15·47%·+3.0 | 12·50%·+36.7 | 11·64%·+12.3  GOOD 47·36%·+6.7 | 32·28%·+15.6 | 34·47%·+4.9  big kept 16/24 w3 -7.1/-4.5 p 1.00 
UNDER_OLD_TOP                    BAD 28·36%·+3.0 | 34·29%·+21.5 | 11·73%·+13.6  GOOD 34·41%·+8.1 | 10·50%·+21.1 | 34·44%·+4.5  big kept 10/24 w3 +1.1/+0.5 p 1.00 
ROUND_TRIP                       BAD 25·40%·+5.9 | 31·29%·+21.9 | 6·67%·+7.0  GOOD 37·38%·+5.7 | 13·46%·+20.1 | 39·49%·+6.6  big kept 11/24 w3 -1.0/+6.3 p 1.00 
RUN7                             BAD 31·42%·+11.9 | 21·29%·+13.4 | 11·45%·+2.6  GOOD 31·35%·-0.3 | 23·39%·+28.7 | 34·53%·+8.0  big kept 13/24 w3 -5.3/+7.4 p 0.99 
BTC3<=0                          BAD 28·39%·+4.3 | 24·38%·+29.9 | 15·47%·+6.3  GOOD 34·38%·+7.0 | 20·30%·+11.2 | 30·53%·+6.9  big kept 12/24 w3 -2.4/+7.9 p 1.00 
BTC7<=0                          BAD 33·33%·+2.5 | 21·43%·+35.8 | 16·62%·+8.3  GOOD 29·45%·+9.5 | 23·26%·+8.2 | 29·45%·+5.8  big kept 13/24 w3 -1.9/-1.7 p 1.00 
BTC30<=0                         BAD 37·35%·+4.3 | 16·38%·+24.5 | 22·55%·+8.0  GOOD 25·44%·+8.1 | 28·32%·+19.6 | 23·48%·+5.4  big kept 11/24 w3 -0.9/+0.4 p 0.98 
BTC<EMA20d                       BAD 39·33%·+3.8 | 21·38%·+33.8 | 17·53%·+6.3  GOOD 23·48%·+9.1 | 23·30%·+10.1 | 28·50%·+6.9  big kept 11/24 w3 -1.2/+1.4 p 1.00 
TOP_BELOW_BE & BTC3<=0           BAD 6·33%·+4.8 | 8·50%·+49.3 | 3·33%·+18.5  GOOD 56·39%·+5.9 | 36·31%·+15.2 | 42·52%·+5.8  big kept 18/24 w3 -14.5/+11.6 p 1.00 
TOP_BELOW_BE & BTC7<=0           BAD 6·50%·+5.7 | 5·80%·+84.2 | 6·83%·+23.3  GOOD 56·38%·+5.8 | 39·28%·+13.3 | 39·46%·+4.1  big kept 18/24 w3 -24.1/-12.1 p 1.00 
TOP_BELOW_BE & BTC30<=0          BAD 9·44%·+3.6 | 3·67%·+101.9 | 5·60%·+16.6  GOOD 53·38%·+6.2 | 41·32%·+15.5 | 40·50%·+5.5  big kept 19/24 w3 -9.6/+0.2 p 1.00 
TOP_BELOW_BE & BTC<EMA20d        BAD 9·44%·+5.6 | 6·50%·+61.3 | 5·60%·+16.6  GOOD 53·38%·+5.8 | 38·32%·+15.1 | 40·50%·+5.5  big kept 18/24 w3 -12.7/+0.2 p 1.00 
UNDER_OLD_TOP & BTC3<=0          BAD 11·36%·+7.3 | 20·35%·+34.7 | 6·67%·+19.3  GOOD 51·39%·+5.5 | 24·33%·+10.3 | 39·49%·+4.7  big kept 13/24 w3 -6.9/+6.1 p 1.00 
UNDER_OLD_TOP & BTC7<=0          BAD 10·40%·+3.8 | 18·39%·+39.5 | 5·80%·+19.1  GOOD 52·38%·+6.2 | 26·31%·+8.9 | 40·48%·+5.1  big kept 15/24 w3 -7.2/-3.3 p 1.00 
UNDER_OLD_TOP & BTC30<=0         BAD 21·38%·+4.9 | 13·38%·+30.7 | 6·67%·+13.0  GOOD 41·39%·+6.2 | 31·32%·+17.5 | 39·49%·+5.7  big kept 15/24 w3 -4.8/+2.0 p 1.00 
UNDER_OLD_TOP & BTC<EMA20d       BAD 20·30%·+3.7 | 17·41%·+42.5 | 5·80%·+17.5  GOOD 42·43%·+6.8 | 27·30%·+8.1 | 40·48%·+5.3  big kept 13/24 w3 -5.4/-1.1 p 1.00 
ROUND_TRIP & BTC3<=0             BAD 11·55%·+13.0 | 18·33%·+34.3 | 4·75%·+12.6  GOOD 51·35%·+4.2 | 26·35%·+12.5 | 41·49%·+6.1  big kept 15/24 w3 -7.2/+4.7 p 1.00 
ROUND_TRIP & BTC7<=0             BAD 10·40%·+7.4 | 17·35%·+37.0 | 2·50%·-3.7  GOOD 52·38%·+5.5 | 27·33%·+11.6 | 43·51%·+7.2  big kept 17/24 w3 -5.3/+7.0 p 1.00 
ROUND_TRIP & BTC30<=0            BAD 21·43%·+7.7 | 12·42%·+34.1 | 4·50%·-3.5  GOOD 41·37%·+4.8 | 32·31%·+16.6 | 41·51%·+7.7  big kept 16/24 w3 -8.2/+7.2 p 1.00 
ROUND_TRIP & BTC<EMA20d          BAD 20·35%·+6.6 | 16·38%·+40.0 | 3·67%·-1.4  GOOD 42·40%·+5.4 | 28·32%·+10.8 | 42·50%·+7.3  big kept 15/24 w3 -4.7/+4.7 p 1.00 
RUN7 & BTC3<=0                   BAD 16·44%·+7.0 | 8·38%·+23.3 | 5·60%·+9.1  GOOD 46·37%·+5.4 | 36·33%·+21.0 | 40·50%·+6.4  big kept 18/24 w3 -7.2/+5.9 p 1.00 
RUN7 & BTC7<=0                   BAD 18·33%·+5.4 | 9·33%·+19.7 | 2·50%·-3.3  GOOD 44·41%·+6.0 | 35·34%·+21.8 | 43·51%·+7.2  big kept 19/24 w3 -4.4/+6.6 p 0.98 
RUN7 & BTC30<=0                  BAD 22·41%·+8.1 | 9·33%·+19.2 | 6·67%·+1.0  GOOD 40·38%·+4.5 | 35·34%·+22.0 | 39·49%·+7.6  big kept 17/24 w3 -6.4/+2.4 p 0.99 
RUN7 & BTC<EMA20d                BAD 20·35%·+7.9 | 8·38%·+23.3 | 5·60%·+0.5  GOOD 42·40%·+4.8 | 36·33%·+21.0 | 40·50%·+7.5  big kept 17/24 w3 -7.5/+2.9 p 0.99 
X_TOP changed 23
2025 today +5.79 X_TOP +7.24 WR 0.39 0.42 changes 10 helped 8 d 1.44
2026 today +21.40 X_TOP +10.66 WR 0.34 0.36 changes 8 helped 2 d -10.73
2021-24 today +6.69 X_TOP +5.57 WR 0.51 0.53 changes 5 helped 1 d -1.12
best move: reached breakeven level (5xATR) {'2021-24': 0.6, '2025': 0.45, '2026': 0.34} avg net if reached 32.0 else -7.8 WR else 0.04
TOP_BELOW_BE 38 reach BE 0.58 avg 16.3 broke the old top 0.74
old top above BE level 47 reach BE 0.36 avg 9.5 broke the old top 0.13
no old top (<=2% above) 65 reach BE 0.48 avg 8.4 broke the old top 1.0
bull ['45·38%·+5.0', '10·50%·+54.8', '32·50%·+5.7']
bear ['17·41%·+8.0', '34·29%·+11.6', '13·54%·+9.1']
bear & 3d up & 30d down ['7·43%·+9.7', '6·17%·-5.6', '5·60%·+3.1']
            n_   net  room    be    dd    run7    b3    b7   b30    e20   h30  TOP_BELOW_BE  UNDER_OLD_TOP  ROUND_TRIP  RUN7  BTC3<=0  BTC7<=0  BTC30<=0  BTC<EMA20d
0         INIT  11.0  41.0  65.3 -54.5   136.8   7.4  -1.6 -23.3  False -26.9             1              1           1     1        0        1         1           1
1            O  -8.1  72.8  42.0 -52.8    40.8   1.4  -2.3 -26.5  False -29.2             0              1           1     0        0        1         1           1
2         INIT   2.4   7.6  33.5 -54.5   104.1  -1.4  -3.9 -29.2  False -29.5             1              1           1     0        1        1         1           1
3         STRK -10.2  17.0  29.7 -37.9   155.2   6.4 -22.2 -38.2  False -38.5             1              1           0     1        0        1         1           1
4  RIVER*crash -10.7  52.2  28.9 -50.2    82.5 -17.2 -18.1 -35.6  False -37.8             0              1           1     0        1        1         1           1
5   EVAA*crash  -9.7  46.6  80.5 -69.1  1102.9  -9.9 -13.5 -32.5  False -35.3             1              1           1     1        1        1         1           1
6        RIVER  50.6  71.8  28.8 -50.2    61.7  -0.6   2.0 -22.9  False -26.4             0              1           1     0        1        0         1           1
7   SKYAI live   NaN  22.6  27.7 -65.4   173.8   5.6   4.6 -18.4   True -20.7             1              1           1     1        0        0         1           0
still open at 8h 93 of 151
best<3% 9 WR 56 avg 3.9 w/o3 -4.9 median 5.4 >=30: 0 stops 4 by era {'2021-24': {'size': 4, 'mean': 13.5}, '2025': {'size': 4, 'mean': -2.2}, '2026': {'size': 1, 'mean': -10.1}}
best<5% 14 WR 50 avg 5.9 w/o3 -2.2 median -0.2 >=30: 1 stops 4 by era {'2021-24': {'size': 8, 'mean': 5.2}, '2025': {'size': 5, 'mean': 10.2}, '2026': {'size': 1, 'mean': -10.1}}
best<5 & now<0 11 WR 55 avg 3.4 w/o3 -3.3 median 5.4 >=30: 0 stops 4 by era {'2021-24': {'size': 6, 'mean': 9.4}, '2025': {'size': 4, 'mean': -2.2}, '2026': {'size': 1, 'mean': -10.1}}
best>=5 79 WR 56 avg 21.3 w/o3 14.3 median 2.8 >=30: 20 stops 12 by era {'2021-24': {'size': 26, 'mean': 12.5}, '2025': {'size': 32, 'mean': 10.6}, '2026': {'size': 21, 'mean': 48.5}}
2025 before 62 · 39% · +5.79 · +0.57%/d · DD -43.3 · worst -18.4
2025 no old top 47 · 36% · +6.69 · +0.50%/d · DD -37.4 · worst -18.4
2025 bull only 45 · 38% · +4.95 · +0.31%/d · DD -43.3 · worst -18.4
2026 before 44 · 34% · +21.40 · +1.46%/d · DD -53.5 · worst -18.5
2026 no old top 32 · 28% · +15.65 · +0.64%/d · DD -56.9 · worst -18.4
2026 bull only 10 · 50% · +54.77 · +0.87%/d · DD -18.4 · worst -18.4
2021-24 before 45 · 51% · +6.69 · +0.20%/d · DD -37.6 · worst -9.4
2021-24 no old top 34 · 47% · +4.86 · +0.10%/d · DD -34.1 · worst -9.3
2021-24 bull only 32 · 50% · +5.71 · +0.12%/d · DD -37.6 · worst -9.4
B28 before 5 · 60% · +9.17 · +0.96%/d · DD -14.2 · worst -9.3
B28 no old top 2 · 50% · +21.27 · +0.90%/d · DD -7.4 · worst -7.4
bull only: none
```

---
# Addendum 1 — every pair of variables (2026-12-26 night)
84 variables, 79,753 zones, 151 trades, all three eras must agree. Best real pair: luck p 0.57 (net), 0.12 (win: coin up 24 h AND ETH up 4 h). Zones negative in all three eras: 21, luck gives 21.5. **No filter.**
Strongest theme = BTC / ETH falling in the hours before the buy. BTC 1h close at / under its EMA20: 2021-24 15 · 27 % · −2.6 (rest +11.3) · 2025 23 · 22 % · −1.7 (rest +10.2) · 2026 21 · 38 % · +26.0 (rest +17.2; three giants, +3.1 without them) · B28 4 · 25 % · −6.1 (rest 3 · +1.8) · live 0 (SKYAI was above). %/day keep-only: +0.20 → +0.24 · +0.58 → +0.74 · +1.52 → +0.62 · B28 −0.58 → +0.12. ETH down 4 h: +2.2 / +3.0 / +14.6, never negative. Fails: it costs 8 of the 24 biggest winners.
