cuts from the 2025 zone — rs: median 5.96 · bottom third 3.54 · bottom quarter 2.6

BACKTEST today: 2025 DCR -0.006 · DD -47.6 % | 2026 -0.442 · DD -88.0 % | both -0.210 · DD -88.0 % · worst day -18.0 %
rule (REFUSE …)                              refused 25/26  ΔDCR 2025 ΔDCR 2026        both: DCR · DD · worst  refused avg net
V1 dip < 0.5 × ATR                               9 / 25        +0.015    +0.031    -0.188 ·  -85.6 % · -12.0 %   34 · 41% · -0.04
V1 dip < 0.75 × ATR                             28 / 70        +0.053    +0.203    -0.087 ·  -70.2 % · -12.0 %   98 · 37% · -0.41
V1 dip < 1.0 × ATR                              50 / 104       -0.089    +0.404    -0.068 ·  -69.9 % · -12.0 %  154 · 38% · -0.24
V2 dip < 3 % of the run                          8 / 18        -0.059    +0.037    -0.224 ·  -87.9 % · -17.7 %   26 · 46% · +0.62
V2 dip < 5 % of the run                         32 / 66        -0.034    +0.276    -0.098 ·  -74.3 % · -12.0 %   98 · 38% · -0.30
V2 dip < 8 % of the run                         58 / 125       -0.118    +0.488    -0.044 ·  -70.3 % · -12.0 %  183 · 38% · -0.23
V3 zone ∧ BTC 1 h < −0.10 % (post-hoc)           6 / 17        +0.019    +0.150    -0.129 ·  -82.7 % · -18.0 %   23 · 26% · -1.46
V3 zone ∧ BTC 1 h < −0.20 % (post-hoc)           5 / 13        +0.044    +0.163    -0.110 ·  -81.5 % · -18.0 %   18 · 17% · -2.41
V3 zone ∧ BTC 1 h < −0.30 % (post-hoc)           4 / 11        +0.026    +0.125    -0.137 ·  -82.1 % · -18.0 %   15 · 20% · -2.08
V4 zone ∧ coin vs BTC < median                  15 / 27        +0.034    +0.107    -0.142 ·  -82.0 % · -18.0 %   42 · 36% · -0.55
V4 zone ∧ coin vs BTC < bottom third            10 / 14        -0.011    +0.041    -0.197 ·  -85.4 % · -18.0 %   24 · 42% · -0.03
V4 zone ∧ coin vs BTC < bottom quarter           8 / 11        -0.005    -0.019    -0.221 ·  -87.7 % · -18.0 %   19 · 47% · +0.51
V5 zone ∧ breadth bear > 60 %                    5 / 13        +0.005    +0.117    -0.153 ·  -83.2 % · -18.0 %   18 · 28% · -1.29
V5 zone ∧ breadth bear > 70 %                    5 / 9         +0.005    +0.087    -0.166 ·  -83.8 % · -18.0 %   14 · 29% · -1.21
V5 zone ∧ breadth bear > 80 %                    4 / 3         -0.012    +0.016    -0.209 ·  -87.1 % · -18.0 %    7 · 43% · +0.23

LUCK TEST (net shuffled within each year; statistic = the best rule's worse-year ΔDCR):
  V1 dip < 0.75 × ATR                          worse-year ΔDCR +0.053 · family-wise p 0.609
  V3 zone ∧ BTC 1 h < −0.20 % (post-hoc)       worse-year ΔDCR +0.044 · family-wise p 0.688
  V4 zone ∧ coin vs BTC < median               worse-year ΔDCR +0.034 · family-wise p 0.737
  V3 zone ∧ BTC 1 h < −0.30 % (post-hoc)       worse-year ΔDCR +0.026 · family-wise p 0.789
  V3 zone ∧ BTC 1 h < −0.10 % (post-hoc)       worse-year ΔDCR +0.019 · family-wise p 0.828
  V1 dip < 0.5 × ATR                           worse-year ΔDCR +0.015 · family-wise p 0.859

ROBUST (all 3 cuts improve the DCR in BOTH years):
  V1: no (+0.015 · +0.053 · -0.089)
  V2: no (-0.059 · -0.034 · -0.118)
  V3: YES (+0.019 · +0.044 · +0.026)
  V4: no (+0.034 · -0.011 · -0.019)
  V5: no (+0.005 · +0.005 · -0.012)

REAL (crash-kept, today's exit) — unscored: atr 0 · run 0 · rs 14 (new fills: no rs stamp) · bear 3
  master B25–B27: today 13 · DCR +4.884 · DD 0.0 % · worst day 0.0 %
    V1 dip < 0.5 × ATR                           refuses  4 (3 W / 1 L, Σ +14.0) → DCR +3.730 · DD 0.0 % · worst 0.0 %
    V1 dip < 0.75 × ATR                          refuses  7 (6 W / 1 L, Σ +32.0) → DCR +2.282 · DD 0.0 % · worst 0.0 %
    V1 dip < 1.0 × ATR                           refuses  8 (7 W / 1 L, Σ +38.0) → DCR +1.777 · DD 0.0 % · worst 0.0 %
    V2 dip < 3 % of the run                      refuses  3 (2 W / 1 L, Σ +8.0) → DCR +4.205 · DD 0.0 % · worst 0.0 %
    V2 dip < 5 % of the run                      refuses  9 (8 W / 1 L, Σ +45.4) → DCR +1.091 · DD -6.0 % · worst -6.0 %
    V2 dip < 8 % of the run                      refuses 11 (9 W / 2 L, Σ +47.3) → DCR +0.999 · DD 0.0 % · worst 0.0 %
    V5 zone ∧ breadth bear > 60 %                refuses  1 (1 W / 0 L, Σ +6.0) → DCR +4.380 · DD 0.0 % · worst 0.0 %
    V5 zone ∧ breadth bear > 70 %                refuses  1 (1 W / 0 L, Σ +6.0) → DCR +4.380 · DD 0.0 % · worst 0.0 %
    V5 zone ∧ breadth bear > 80 %                refuses  1 (1 W / 0 L, Σ +6.0) → DCR +4.380 · DD 0.0 % · worst 0.0 %
  current batch: today 34 · DCR +3.447 · DD -11.4 % · worst day -6.0 %
    V1 dip < 0.5 × ATR                           refuses  4 (4 W / 0 L, Σ +24.0) → DCR +2.447 · DD -11.4 % · worst -6.0 %
    V1 dip < 0.75 × ATR                          refuses 10 (6 W / 4 L, Σ +19.5) → DCR +2.648 · DD -10.1 % · worst -5.9 %
    V1 dip < 1.0 × ATR                           refuses 18 (10 W / 8 L, Σ +27.3) → DCR +2.387 · DD -5.9 % · worst -5.9 %
    V2 dip < 3 % of the run                      refuses  3 (3 W / 0 L, Σ +18.0) → DCR +2.688 · DD -11.4 % · worst -6.0 %
    V2 dip < 5 % of the run                      refuses  8 (5 W / 3 L, Σ +17.4) → DCR +2.790 · DD -11.4 % · worst -5.9 %
    V2 dip < 8 % of the run                      refuses 16 (12 W / 4 L, Σ +55.5) → DCR +1.151 · DD -12.9 % · worst -6.4 %
    V3 zone ∧ BTC 1 h < −0.10 % (post-hoc)       refuses  2 (1 W / 1 L, Σ +1.6) → DCR +3.373 · DD -11.4 % · worst -6.0 %
    V4 zone ∧ coin vs BTC < median               refuses  2 (2 W / 0 L, Σ +12.0) → DCR +2.921 · DD -11.4 % · worst -6.0 %
    V4 zone ∧ coin vs BTC < bottom third         refuses  1 (1 W / 0 L, Σ +6.0) → DCR +3.184 · DD -11.4 % · worst -6.0 %
    V4 zone ∧ coin vs BTC < bottom quarter       refuses  1 (1 W / 0 L, Σ +6.0) → DCR +3.184 · DD -11.4 % · worst -6.0 %
    V5 zone ∧ breadth bear > 60 %                refuses  1 (0 W / 1 L, Σ -4.1) → DCR +3.620 · DD -11.4 % · worst -6.0 %
    V5 zone ∧ breadth bear > 70 %                refuses  1 (0 W / 1 L, Σ -4.1) → DCR +3.620 · DD -11.4 % · worst -6.0 %

UNSEEN 12-14 rebuild after 11-17: 28 fills · zone 5 (avg +2.05) — V1 / V2 / V4 / V5 not readable (no ATR / run / rs / breadth columns)
  V3 −0.10: refuses 1 · 1 W / 0 L · Σ +6.0
  V3 −0.20: refuses 0 · 0 W / 0 L · Σ +0.0
  V3 −0.30: refuses 0 · 0 W / 0 L · Σ +0.0
