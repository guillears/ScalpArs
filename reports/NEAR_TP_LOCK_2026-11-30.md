# NEAR_TP_LOCK 2026-11-30 — results (PREREG in the matching file; scripts/NEAR_TP_LOCK_2026-11-30.py)

Verdict: no sleeve passes the frozen rule (real ΣΔ > 0 AND backtest Δ ≥ 0 AND ≥ 5 armed real fills on ≥ 4 windows). WILLY has no backtest here and its walk does not match its re-priced master (+0.47 vs +1.33) → not decidable. Full table:
```
WILLY master without spike high (TP 1.25 used): 10

### EXH BATCH: N 23 · 61% · avg +1.59 · DCR +1.73 DD -13.1 · exits {'TP': 13, 'STOP': 9, 'TIME': 1}
    parity: walk +1.59 vs booked/re-priced +1.65; |diff| median 0.02; max 0.51
    reached within X of TP but NOT the TP: 0.25: 1 0.5: 1 1.0: 2 1.5: 2 2.0: 2 3.0: 2
    X 0.25 F 0.1  armed    7 · locked   1 · saved   1 (+6.2) · cut   0 (+0.0) · avg +1.59 → +1.86 (ΣΔ +6.2) WR 61% · DCR +2.05 DD -13.1
    X 0.25 F 0.2  armed    7 · locked   1 · saved   1 (+6.3) · cut   0 (+0.0) · avg +1.59 → +1.86 (ΣΔ +6.3) WR 65% · DCR +2.05 DD -13.1
    X 0.25 F 2.0  armed    7 · locked   1 · saved   1 (+8.1) · cut   0 (+0.0) · avg +1.59 → +1.94 (ΣΔ +8.1) WR 65% · DCR +2.14 DD -13.1
    X 0.25 F half armed    7 · locked   2 · saved   1 (+9.6) · cut   1 (-3.5) · avg +1.59 → +1.85 (ΣΔ +6.1) WR 65% · DCR +2.04 DD -13.1
    X 0.5  F 0.1  armed    9 · locked   1 · saved   1 (+6.2) · cut   0 (+0.0) · avg +1.59 → +1.86 (ΣΔ +6.2) WR 61% · DCR +2.05 DD -13.1
    X 0.5  F 0.2  armed    9 · locked   1 · saved   1 (+6.3) · cut   0 (+0.0) · avg +1.59 → +1.86 (ΣΔ +6.3) WR 65% · DCR +2.05 DD -13.1
    X 0.5  F 2.0  armed    9 · locked   2 · saved   1 (+8.1) · cut   1 (-4.3) · avg +1.59 → +1.75 (ΣΔ +3.8) WR 65% · DCR +1.92 DD -13.1
    X 0.5  F half armed    9 · locked   3 · saved   1 (+9.6) · cut   2 (-6.3) · avg +1.59 → +1.73 (ΣΔ +3.3) WR 65% · DCR +1.90 DD -13.1
    X 1.0  F 0.1  armed   12 · locked   4 · saved   1 (+6.2) · cut   3 (-17.8) · avg +1.59 → +1.08 (ΣΔ -11.6) WR 48% · DCR +1.16 DD -13.5
    X 1.0  F 0.2  armed   12 · locked   4 · saved   1 (+6.3) · cut   3 (-17.5) · avg +1.59 → +1.10 (ΣΔ -11.2) WR 57% · DCR +1.18 DD -13.4
    X 1.0  F 2.0  armed   12 · locked   6 · saved   1 (+8.1) · cut   5 (-20.5) · avg +1.59 → +1.05 (ΣΔ -12.3) WR 65% · DCR +1.11 DD -13.1
    X 1.0  F half armed   12 · locked   7 · saved   1 (+9.6) · cut   6 (-15.8) · avg +1.59 → +1.32 (ΣΔ -6.2) WR 65% · DCR +1.43 DD -13.1
    X 1.5  F 0.1  armed   12 · locked   4 · saved   1 (+6.2) · cut   3 (-17.8) · avg +1.59 → +1.08 (ΣΔ -11.6) WR 48% · DCR +1.16 DD -13.5
    X 1.5  F 0.2  armed   12 · locked   4 · saved   1 (+6.3) · cut   3 (-17.5) · avg +1.59 → +1.10 (ΣΔ -11.2) WR 57% · DCR +1.18 DD -13.4
    X 1.5  F 2.0  armed   12 · locked   6 · saved   1 (+8.1) · cut   5 (-20.5) · avg +1.59 → +1.05 (ΣΔ -12.3) WR 65% · DCR +1.11 DD -13.1
    X 1.5  F half armed   12 · locked   9 · saved   1 (+9.6) · cut   8 (-22.8) · avg +1.59 → +1.02 (ΣΔ -13.2) WR 65% · DCR +1.08 DD -15.0
    X 2.0  F 0.1  armed   13 · locked   5 · saved   1 (+6.2) · cut   4 (-24.7) · avg +1.59 → +0.78 (ΣΔ -18.5) WR 43% · DCR +0.82 DD -13.5
    X 2.0  F 0.2  armed   13 · locked   5 · saved   1 (+6.3) · cut   4 (-24.3) · avg +1.59 → +0.80 (ΣΔ -18.0) WR 57% · DCR +0.85 DD -13.4
    X 2.0  F 2.0  armed   13 · locked   7 · saved   1 (+8.1) · cut   6 (-25.5) · avg +1.59 → +0.83 (ΣΔ -17.4) WR 65% · DCR +0.87 DD -13.1
    X 2.0  F half armed   13 · locked   9 · saved   1 (+9.6) · cut   8 (-22.5) · avg +1.59 → +1.03 (ΣΔ -12.9) WR 65% · DCR +1.10 DD -15.0
    X 3.0  F 0.1  armed   14 · locked   5 · saved   1 (+6.2) · cut   4 (-24.7) · avg +1.59 → +0.78 (ΣΔ -18.5) WR 43% · DCR +0.82 DD -13.5
    X 3.0  F 0.2  armed   14 · locked   5 · saved   1 (+6.3) · cut   4 (-24.3) · avg +1.59 → +0.80 (ΣΔ -18.0) WR 57% · DCR +0.85 DD -13.4
    X 3.0  F 2.0  armed   14 · locked   7 · saved   1 (+8.1) · cut   6 (-25.5) · avg +1.59 → +0.83 (ΣΔ -17.4) WR 65% · DCR +0.87 DD -13.1
    X 3.0  F half armed   14 · locked  13 · saved   1 (+9.6) · cut  12 (-37.5) · avg +1.59 → +0.37 (ΣΔ -27.9) WR 65% · DCR +0.36 DD -15.0

### DIST BATCH: N 7 · 57% · avg +3.16 · DCR +1.08 DD -3.8 · exits {'TP': 4, 'STOP': 3}
    parity: walk +3.16 vs booked/re-priced +3.20; |diff| median 0.04; max 0.24
    reached within X of TP but NOT the TP: 0.25: 0 0.5: 0 1.0: 0 1.5: 0 2.0: 1 3.0: 1
    X 0.25 F 0.1  armed    2 · locked   1 · saved   0 (+0.0) · cut   1 (-9.9) · avg +3.16 → +1.74 (ΣΔ -9.9) WR 43% · DCR +0.58 DD -4.4
    X 0.25 F 0.2  armed    2 · locked   1 · saved   0 (+0.0) · cut   1 (-9.8) · avg +3.16 → +1.75 (ΣΔ -9.8) WR 43% · DCR +0.59 DD -4.4
    X 0.25 F 2.0  armed    2 · locked   1 · saved   0 (+0.0) · cut   1 (-8.0) · avg +3.16 → +2.01 (ΣΔ -8.0) WR 57% · DCR +0.68 DD -3.8
    X 0.25 F half armed    2 · locked   1 · saved   0 (+0.0) · cut   1 (-5.0) · avg +3.16 → +2.44 (ΣΔ -5.0) WR 57% · DCR +0.83 DD -3.8
    X 0.5  F 0.1  armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-9.9) · avg +3.16 → +1.74 (ΣΔ -9.9) WR 43% · DCR +0.58 DD -4.4
    X 0.5  F 0.2  armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-9.8) · avg +3.16 → +1.75 (ΣΔ -9.8) WR 43% · DCR +0.59 DD -4.4
    X 0.5  F 2.0  armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-8.0) · avg +3.16 → +2.01 (ΣΔ -8.0) WR 57% · DCR +0.68 DD -3.8
    X 0.5  F half armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-5.0) · avg +3.16 → +2.44 (ΣΔ -5.0) WR 57% · DCR +0.83 DD -3.8
    X 1.0  F 0.1  armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-9.9) · avg +3.16 → +1.74 (ΣΔ -9.9) WR 43% · DCR +0.58 DD -4.4
    X 1.0  F 0.2  armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-9.8) · avg +3.16 → +1.75 (ΣΔ -9.8) WR 43% · DCR +0.59 DD -4.4
    X 1.0  F 2.0  armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-8.0) · avg +3.16 → +2.01 (ΣΔ -8.0) WR 57% · DCR +0.68 DD -3.8
    X 1.0  F half armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-5.1) · avg +3.16 → +2.42 (ΣΔ -5.1) WR 57% · DCR +0.82 DD -3.8
    X 1.5  F 0.1  armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-9.9) · avg +3.16 → +1.74 (ΣΔ -9.9) WR 43% · DCR +0.58 DD -4.4
    X 1.5  F 0.2  armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-9.8) · avg +3.16 → +1.75 (ΣΔ -9.8) WR 43% · DCR +0.59 DD -4.4
    X 1.5  F 2.0  armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-8.0) · avg +3.16 → +2.01 (ΣΔ -8.0) WR 57% · DCR +0.68 DD -3.8
    X 1.5  F half armed    3 · locked   1 · saved   0 (+0.0) · cut   1 (-5.1) · avg +3.16 → +2.42 (ΣΔ -5.1) WR 57% · DCR +0.82 DD -3.8
    X 2.0  F 0.1  armed    4 · locked   2 · saved   1 (+6.2) · cut   1 (-9.9) · avg +3.16 → +2.63 (ΣΔ -3.7) WR 43% · DCR +0.91 DD -2.6
    X 2.0  F 0.2  armed    4 · locked   2 · saved   1 (+6.3) · cut   1 (-9.8) · avg +3.16 → +2.66 (ΣΔ -3.5) WR 57% · DCR +0.92 DD -2.6
    X 2.0  F 2.0  armed    4 · locked   2 · saved   1 (+8.1) · cut   1 (-8.0) · avg +3.16 → +3.17 (ΣΔ +0.1) WR 71% · DCR +1.10 DD -2.6
    X 2.0  F half armed    4 · locked   2 · saved   1 (+11.1) · cut   1 (-5.1) · avg +3.16 → +4.01 (ΣΔ +6.0) WR 71% · DCR +1.40 DD -2.6
    X 3.0  F 0.1  armed    4 · locked   2 · saved   1 (+6.2) · cut   1 (-9.9) · avg +3.16 → +2.63 (ΣΔ -3.7) WR 43% · DCR +0.91 DD -2.6
    X 3.0  F 0.2  armed    4 · locked   2 · saved   1 (+6.3) · cut   1 (-9.8) · avg +3.16 → +2.66 (ΣΔ -3.5) WR 57% · DCR +0.92 DD -2.6
    X 3.0  F 2.0  armed    4 · locked   2 · saved   1 (+8.1) · cut   1 (-8.0) · avg +3.16 → +3.17 (ΣΔ +0.1) WR 71% · DCR +1.10 DD -2.6
    X 3.0  F half armed    4 · locked   3 · saved   1 (+11.1) · cut   2 (-10.1) · avg +3.16 → +3.31 (ΣΔ +1.1) WR 71% · DCR +1.15 DD -3.4

### HT BATCH: N 12 · 67% · avg +2.63 · DCR +1.52 DD -2.5 · exits {'TP': 8, 'STOP': 4}
    parity: walk +2.63 vs booked/re-priced +2.62; |diff| median 0.00; max 0.03
    reached within X of TP but NOT the TP: 0.25: 0 0.5: 0 1.0: 0 1.5: 0 2.0: 0 3.0: 2
    X 0.25 F 0.1  armed    3 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 0.25 F 0.2  armed    3 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 0.25 F 2.0  armed    3 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 0.25 F half armed    3 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 0.5  F 0.1  armed    6 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 0.5  F 0.2  armed    6 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 0.5  F 2.0  armed    6 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 0.5  F half armed    6 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 1.0  F 0.1  armed    7 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 1.0  F 0.2  armed    7 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 1.0  F 2.0  armed    7 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 1.0  F half armed    7 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +2.63 → +2.63 (ΣΔ +0.0) WR 67% · DCR +1.52 DD -2.5
    X 1.5  F 0.1  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-6.0) · avg +2.63 → +2.13 (ΣΔ -6.0) WR 58% · DCR +1.23 DD -2.5
    X 1.5  F 0.2  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-5.9) · avg +2.63 → +2.13 (ΣΔ -5.9) WR 67% · DCR +1.23 DD -2.5
    X 1.5  F 2.0  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-4.1) · avg +2.63 → +2.28 (ΣΔ -4.1) WR 67% · DCR +1.32 DD -2.5
    X 1.5  F half armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-3.1) · avg +2.63 → +2.37 (ΣΔ -3.1) WR 67% · DCR +1.37 DD -2.5
    X 2.0  F 0.1  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-6.0) · avg +2.63 → +2.13 (ΣΔ -6.0) WR 58% · DCR +1.23 DD -2.5
    X 2.0  F 0.2  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-5.9) · avg +2.63 → +2.13 (ΣΔ -5.9) WR 67% · DCR +1.23 DD -2.5
    X 2.0  F 2.0  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-4.1) · avg +2.63 → +2.28 (ΣΔ -4.1) WR 67% · DCR +1.32 DD -2.5
    X 2.0  F half armed    8 · locked   4 · saved   0 (+0.0) · cut   4 (-12.7) · avg +2.63 → +1.56 (ΣΔ -12.7) WR 67% · DCR +0.91 DD -2.5
    X 3.0  F 0.1  armed   10 · locked   5 · saved   2 (+8.2) · cut   3 (-18.0) · avg +2.63 → +1.81 (ΣΔ -9.8) WR 42% · DCR +1.08 DD -0.0
    X 3.0  F 0.2  armed   10 · locked   5 · saved   2 (+8.4) · cut   3 (-17.7) · avg +2.63 → +1.85 (ΣΔ -9.3) WR 83% · DCR +1.10 DD 0.0
    X 3.0  F 2.0  armed   10 · locked   6 · saved   2 (+12.0) · cut   4 (-17.3) · avg +2.63 → +2.18 (ΣΔ -5.3) WR 83% · DCR +1.31 DD 0.0
    X 3.0  F half armed   10 · locked  10 · saved   2 (+13.9) · cut   8 (-29.8) · avg +2.63 → +1.30 (ΣΔ -15.9) WR 83% · DCR +0.79 DD -0.2

### HT MASTER: N 12 · 92% · avg +5.28 · DCR +1.45 DD 0.0 · exits {'TP': 11, 'STOP': 1}
    parity: walk +5.28 vs booked/re-priced +5.29; |diff| median 0.00; max 0.08
    reached within X of TP but NOT the TP: 0.25: 0 0.5: 0 1.0: 0 1.5: 0 2.0: 0 3.0: 0
    X 0.25 F 0.1  armed    1 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +5.28 → +5.28 (ΣΔ +0.0) WR 92% · DCR +1.45 DD 0.0
    X 0.25 F 0.2  armed    1 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +5.28 → +5.28 (ΣΔ +0.0) WR 92% · DCR +1.45 DD 0.0
    X 0.25 F 2.0  armed    1 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +5.28 → +5.28 (ΣΔ +0.0) WR 92% · DCR +1.45 DD 0.0
    X 0.25 F half armed    1 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +5.28 → +5.28 (ΣΔ +0.0) WR 92% · DCR +1.45 DD 0.0
    X 0.5  F 0.1  armed    5 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +5.28 → +5.28 (ΣΔ +0.0) WR 92% · DCR +1.45 DD 0.0
    X 0.5  F 0.2  armed    5 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +5.28 → +5.28 (ΣΔ +0.0) WR 92% · DCR +1.45 DD 0.0
    X 0.5  F 2.0  armed    5 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +5.28 → +5.28 (ΣΔ +0.0) WR 92% · DCR +1.45 DD 0.0
    X 0.5  F half armed    5 · locked   1 · saved   0 (+0.0) · cut   1 (-3.1) · avg +5.28 → +5.02 (ΣΔ -3.1) WR 92% · DCR +1.38 DD 0.0
    X 1.0  F 0.1  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-6.0) · avg +5.28 → +4.78 (ΣΔ -6.0) WR 83% · DCR +1.31 DD 0.0
    X 1.0  F 0.2  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-5.9) · avg +5.28 → +4.79 (ΣΔ -5.9) WR 92% · DCR +1.31 DD 0.0
    X 1.0  F 2.0  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-4.1) · avg +5.28 → +4.94 (ΣΔ -4.1) WR 92% · DCR +1.36 DD 0.0
    X 1.0  F half armed    8 · locked   2 · saved   0 (+0.0) · cut   2 (-6.7) · avg +5.28 → +4.72 (ΣΔ -6.7) WR 92% · DCR +1.30 DD 0.0
    X 1.5  F 0.1  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-6.0) · avg +5.28 → +4.78 (ΣΔ -6.0) WR 83% · DCR +1.31 DD 0.0
    X 1.5  F 0.2  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-5.9) · avg +5.28 → +4.79 (ΣΔ -5.9) WR 92% · DCR +1.31 DD 0.0
    X 1.5  F 2.0  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-4.1) · avg +5.28 → +4.94 (ΣΔ -4.1) WR 92% · DCR +1.36 DD 0.0
    X 1.5  F half armed    8 · locked   3 · saved   0 (+0.0) · cut   3 (-10.1) · avg +5.28 → +4.44 (ΣΔ -10.1) WR 92% · DCR +1.22 DD 0.0
    X 2.0  F 0.1  armed    9 · locked   1 · saved   0 (+0.0) · cut   1 (-6.0) · avg +5.28 → +4.78 (ΣΔ -6.0) WR 83% · DCR +1.31 DD 0.0
    X 2.0  F 0.2  armed    9 · locked   1 · saved   0 (+0.0) · cut   1 (-5.9) · avg +5.28 → +4.79 (ΣΔ -5.9) WR 92% · DCR +1.31 DD 0.0
    X 2.0  F 2.0  armed    9 · locked   2 · saved   0 (+0.0) · cut   2 (-8.2) · avg +5.28 → +4.60 (ΣΔ -8.2) WR 92% · DCR +1.26 DD 0.0
    X 2.0  F half armed    9 · locked   4 · saved   0 (+0.0) · cut   4 (-12.9) · avg +5.28 → +4.21 (ΣΔ -12.9) WR 92% · DCR +1.16 DD 0.0
    X 3.0  F 0.1  armed    9 · locked   2 · saved   0 (+0.0) · cut   2 (-12.0) · avg +5.28 → +4.28 (ΣΔ -12.0) WR 75% · DCR +1.18 DD 0.0
    X 3.0  F 0.2  armed    9 · locked   2 · saved   0 (+0.0) · cut   2 (-11.8) · avg +5.28 → +4.30 (ΣΔ -11.8) WR 92% · DCR +1.18 DD 0.0
    X 3.0  F 2.0  armed    9 · locked   3 · saved   0 (+0.0) · cut   3 (-12.3) · avg +5.28 → +4.26 (ΣΔ -12.3) WR 92% · DCR +1.17 DD 0.0
    X 3.0  F half armed    9 · locked   8 · saved   0 (+0.0) · cut   8 (-27.0) · avg +5.28 → +3.03 (ΣΔ -27.0) WR 92% · DCR +0.84 DD 0.0

### WILLY BATCH: N 3 · 67% · avg +0.46 · DCR +0.07 DD -0.7 · exits {'TP': 2, 'TIME': 1}
    parity: walk +0.46 vs booked/re-priced +0.90; |diff| median 0.01; max 1.28
    reached within X of TP but NOT the TP: 0.25: 1 0.5: 1 1.0: 1 1.5: 1 2.0: 1 3.0: 1
    X 0.25 F 0.1  armed    2 · locked   1 · saved   1 (+1.1) · cut   0 (+0.0) · avg +0.46 → +0.83 (ΣΔ +1.1) WR 67% · DCR +0.13 DD 0.0
    X 0.25 F 0.2  armed    2 · locked   1 · saved   1 (+1.2) · cut   0 (+0.0) · avg +0.46 → +0.87 (ΣΔ +1.2) WR 100% · DCR +0.13 DD 0.0
    X 0.25 F 2.0  armed    2 · locked   2 · saved   1 (+1.4) · cut   1 (-0.7) · avg +0.46 → +0.69 (ΣΔ +0.7) WR 100% · DCR +0.11 DD 0.0
    X 0.25 F half armed    2 · locked   2 · saved   1 (+1.4) · cut   1 (-0.7) · avg +0.46 → +0.69 (ΣΔ +0.7) WR 100% · DCR +0.11 DD 0.0
    X 0.5  F 0.1  armed    2 · locked   1 · saved   1 (+1.1) · cut   0 (+0.0) · avg +0.46 → +0.83 (ΣΔ +1.1) WR 67% · DCR +0.13 DD 0.0
    X 0.5  F 0.2  armed    2 · locked   1 · saved   1 (+1.2) · cut   0 (+0.0) · avg +0.46 → +0.87 (ΣΔ +1.2) WR 100% · DCR +0.13 DD 0.0
    X 0.5  F 2.0  armed    2 · locked   2 · saved   1 (+1.3) · cut   1 (-0.7) · avg +0.46 → +0.65 (ΣΔ +0.6) WR 100% · DCR +0.10 DD 0.0
    X 0.5  F half armed    2 · locked   2 · saved   1 (+1.3) · cut   1 (-0.7) · avg +0.46 → +0.65 (ΣΔ +0.6) WR 100% · DCR +0.10 DD 0.0
    X 1.0  F 0.1  armed    2 · locked   1 · saved   1 (+1.1) · cut   0 (+0.0) · avg +0.46 → +0.83 (ΣΔ +1.1) WR 67% · DCR +0.13 DD 0.0
    X 1.0  F 0.2  armed    2 · locked   1 · saved   1 (+1.2) · cut   0 (+0.0) · avg +0.46 → +0.85 (ΣΔ +1.2) WR 100% · DCR +0.13 DD 0.0
    X 1.0  F 2.0  armed    2 · locked   2 · saved   1 (+1.2) · cut   1 (-0.7) · avg +0.46 → +0.60 (ΣΔ +0.4) WR 100% · DCR +0.09 DD 0.0
    X 1.0  F half armed    2 · locked   2 · saved   1 (+1.2) · cut   1 (-0.7) · avg +0.46 → +0.60 (ΣΔ +0.4) WR 100% · DCR +0.09 DD 0.0
    X 1.5  F 0.1  armed    2 · locked   1 · saved   1 (+0.9) · cut   0 (+0.0) · avg +0.46 → +0.77 (ΣΔ +0.9) WR 67% · DCR +0.12 DD -0.1
    X 1.5  F 0.2  armed    2 · locked   1 · saved   1 (+0.9) · cut   0 (+0.0) · avg +0.46 → +0.77 (ΣΔ +0.9) WR 67% · DCR +0.12 DD -0.1
    X 1.5  F 2.0  armed    2 · locked   2 · saved   1 (+0.9) · cut   1 (-0.7) · avg +0.46 → +0.52 (ΣΔ +0.2) WR 67% · DCR +0.08 DD -0.1
    X 1.5  F half armed    2 · locked   2 · saved   1 (+0.9) · cut   1 (-0.7) · avg +0.46 → +0.52 (ΣΔ +0.2) WR 67% · DCR +0.08 DD -0.1
    X 2.0  F 0.1  armed    2 · locked   1 · saved   1 (+0.9) · cut   0 (+0.0) · avg +0.46 → +0.77 (ΣΔ +0.9) WR 67% · DCR +0.12 DD -0.1
    X 2.0  F 0.2  armed    2 · locked   1 · saved   1 (+0.9) · cut   0 (+0.0) · avg +0.46 → +0.77 (ΣΔ +0.9) WR 67% · DCR +0.12 DD -0.1
    X 2.0  F 2.0  armed    2 · locked   2 · saved   1 (+0.9) · cut   1 (-0.7) · avg +0.46 → +0.52 (ΣΔ +0.2) WR 67% · DCR +0.08 DD -0.1
    X 2.0  F half armed    2 · locked   2 · saved   1 (+0.9) · cut   1 (-0.7) · avg +0.46 → +0.52 (ΣΔ +0.2) WR 67% · DCR +0.08 DD -0.1
    X 3.0  F 0.1  armed    2 · locked   1 · saved   1 (+0.9) · cut   0 (+0.0) · avg +0.46 → +0.77 (ΣΔ +0.9) WR 67% · DCR +0.12 DD -0.1
    X 3.0  F 0.2  armed    2 · locked   1 · saved   1 (+0.9) · cut   0 (+0.0) · avg +0.46 → +0.77 (ΣΔ +0.9) WR 67% · DCR +0.12 DD -0.1
    X 3.0  F 2.0  armed    2 · locked   2 · saved   1 (+0.9) · cut   1 (-0.7) · avg +0.46 → +0.52 (ΣΔ +0.2) WR 67% · DCR +0.08 DD -0.1
    X 3.0  F half armed    2 · locked   2 · saved   1 (+0.9) · cut   1 (-0.7) · avg +0.46 → +0.52 (ΣΔ +0.2) WR 67% · DCR +0.08 DD -0.1

### WILLY MASTER: N 24 · 79% · avg +0.47 · DCR +0.18 DD -2.8 · exits {'TP': 19, 'STOP': 4, 'TIME': 1}
    parity: walk +0.47 vs booked/re-priced +1.33; |diff| median 0.00; max 5.35
    reached within X of TP but NOT the TP: 0.25: 2 0.5: 2 1.0: 4 1.5: 4 2.0: 4 3.0: 4
    X 0.25 F 0.1  armed    7 · locked   2 · saved   2 (+6.6) · cut   0 (+0.0) · avg +0.47 → +0.74 (ΣΔ +6.6) WR 79% · DCR +0.18 DD -2.8
    X 0.25 F 0.2  armed    7 · locked   3 · saved   2 (+6.8) · cut   1 (-1.2) · avg +0.47 → +0.70 (ΣΔ +5.6) WR 88% · DCR +0.15 DD -3.5
    X 0.25 F 2.0  armed    7 · locked   7 · saved   2 (+8.1) · cut   5 (-2.6) · avg +0.47 → +0.70 (ΣΔ +5.5) WR 88% · DCR +0.12 DD -4.1
    X 0.25 F half armed    7 · locked   5 · saved   2 (+7.7) · cut   3 (-2.1) · avg +0.47 → +0.70 (ΣΔ +5.6) WR 88% · DCR +0.13 DD -4.1
    X 0.5  F 0.1  armed   10 · locked   5 · saved   2 (+6.5) · cut   3 (-4.7) · avg +0.47 → +0.55 (ΣΔ +1.8) WR 67% · DCR +0.15 DD -3.6
    X 0.5  F 0.2  armed   10 · locked   5 · saved   2 (+6.6) · cut   3 (-4.6) · avg +0.47 → +0.55 (ΣΔ +2.0) WR 75% · DCR +0.15 DD -3.6
    X 0.5  F 2.0  armed   10 · locked  10 · saved   2 (+7.3) · cut   8 (-6.3) · avg +0.47 → +0.51 (ΣΔ +1.0) WR 75% · DCR +0.09 DD -4.7
    X 0.5  F half armed   10 · locked   7 · saved   2 (+7.1) · cut   5 (-5.5) · avg +0.47 → +0.54 (ΣΔ +1.6) WR 75% · DCR +0.11 DD -4.4
    X 1.0  F 0.1  armed   19 · locked  13 · saved   4 (+14.2) · cut   9 (-13.3) · avg +0.47 → +0.51 (ΣΔ +0.9) WR 42% · DCR +0.23 DD -2.5
    X 1.0  F 0.2  armed   19 · locked  14 · saved   4 (+14.3) · cut  10 (-14.2) · avg +0.47 → +0.48 (ΣΔ +0.2) WR 71% · DCR +0.23 DD -2.5
    X 1.0  F 2.0  armed   19 · locked  18 · saved   4 (+14.4) · cut  14 (-16.4) · avg +0.47 → +0.39 (ΣΔ -2.0) WR 71% · DCR +0.17 DD -2.5
    X 1.0  F half armed   19 · locked  17 · saved   4 (+14.4) · cut  13 (-16.4) · avg +0.47 → +0.38 (ΣΔ -2.0) WR 71% · DCR +0.17 DD -2.5
    X 1.5  F 0.1  armed   19 · locked  15 · saved   4 (+12.4) · cut  11 (-17.0) · avg +0.47 → +0.28 (ΣΔ -4.7) WR 33% · DCR +0.12 DD -3.2
    X 1.5  F 0.2  armed   19 · locked  16 · saved   4 (+12.4) · cut  12 (-17.9) · avg +0.47 → +0.24 (ΣΔ -5.6) WR 54% · DCR +0.12 DD -3.2
    X 1.5  F 2.0  armed   19 · locked  18 · saved   4 (+12.4) · cut  14 (-18.6) · avg +0.47 → +0.21 (ΣΔ -6.2) WR 54% · DCR +0.09 DD -3.2
    X 1.5  F half armed   19 · locked  17 · saved   4 (+12.4) · cut  13 (-18.4) · avg +0.47 → +0.22 (ΣΔ -6.1) WR 54% · DCR +0.10 DD -3.2
    X 2.0  F 0.1  armed   19 · locked  15 · saved   4 (+12.4) · cut  11 (-17.0) · avg +0.47 → +0.28 (ΣΔ -4.7) WR 33% · DCR +0.12 DD -3.2
    X 2.0  F 0.2  armed   19 · locked  16 · saved   4 (+12.4) · cut  12 (-17.9) · avg +0.47 → +0.24 (ΣΔ -5.6) WR 54% · DCR +0.12 DD -3.2
    X 2.0  F 2.0  armed   19 · locked  18 · saved   4 (+12.4) · cut  14 (-18.6) · avg +0.47 → +0.21 (ΣΔ -6.2) WR 54% · DCR +0.09 DD -3.2
    X 2.0  F half armed   19 · locked  17 · saved   4 (+12.4) · cut  13 (-18.4) · avg +0.47 → +0.22 (ΣΔ -6.1) WR 54% · DCR +0.10 DD -3.2
    X 3.0  F 0.1  armed   19 · locked  15 · saved   4 (+12.4) · cut  11 (-17.0) · avg +0.47 → +0.28 (ΣΔ -4.7) WR 33% · DCR +0.12 DD -3.2
    X 3.0  F 0.2  armed   19 · locked  16 · saved   4 (+12.4) · cut  12 (-17.9) · avg +0.47 → +0.24 (ΣΔ -5.6) WR 54% · DCR +0.12 DD -3.2
    X 3.0  F 2.0  armed   19 · locked  18 · saved   4 (+12.4) · cut  14 (-18.6) · avg +0.47 → +0.21 (ΣΔ -6.2) WR 54% · DCR +0.09 DD -3.2
    X 3.0  F half armed   19 · locked  18 · saved   4 (+12.4) · cut  14 (-22.2) · avg +0.47 → +0.06 (ΣΔ -9.8) WR 54% · DCR +0.02 DD -3.2

### FB BATCH: N 10 · 40% · avg -4.12 · DCR -2.17 DD -23.1 · exits {'STOP': 6, 'TP': 4}
    parity: walk -4.12 vs booked/re-priced -4.09; |diff| median 0.06; max 0.29
    reached within X of TP but NOT the TP: 0.25: 0 0.5: 1 1.0: 1 1.5: 1 2.0: 2 3.0: 2
    X 0.25 F 0.1  armed    3 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg -4.12 → -4.12 (ΣΔ +0.0) WR 40% · DCR -2.17 DD -23.1
    X 0.25 F 0.2  armed    3 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg -4.12 → -4.12 (ΣΔ +0.0) WR 40% · DCR -2.17 DD -23.1
    X 0.25 F 2.0  armed    3 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg -4.12 → -4.12 (ΣΔ +0.0) WR 40% · DCR -2.17 DD -23.1
    X 0.25 F half armed    3 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg -4.12 → -4.12 (ΣΔ +0.0) WR 40% · DCR -2.17 DD -23.1
    X 0.5  F 0.1  armed    4 · locked   1 · saved   1 (+10.1) · cut   0 (+0.0) · avg -4.12 → -3.11 (ΣΔ +10.1) WR 40% · DCR -1.61 DD -17.7
    X 0.5  F 0.2  armed    4 · locked   1 · saved   1 (+10.2) · cut   0 (+0.0) · avg -4.12 → -3.10 (ΣΔ +10.2) WR 40% · DCR -1.61 DD -17.7
    X 0.5  F 2.0  armed    4 · locked   1 · saved   1 (+12.0) · cut   0 (+0.0) · avg -4.12 → -2.92 (ΣΔ +12.0) WR 50% · DCR -1.52 DD -16.8
    X 0.5  F half armed    4 · locked   1 · saved   1 (+12.5) · cut   0 (+0.0) · avg -4.12 → -2.87 (ΣΔ +12.5) WR 50% · DCR -1.49 DD -16.5
    X 1.0  F 0.1  armed    5 · locked   1 · saved   1 (+10.1) · cut   0 (+0.0) · avg -4.12 → -3.11 (ΣΔ +10.1) WR 40% · DCR -1.61 DD -17.7
    X 1.0  F 0.2  armed    5 · locked   1 · saved   1 (+10.2) · cut   0 (+0.0) · avg -4.12 → -3.10 (ΣΔ +10.2) WR 40% · DCR -1.61 DD -17.7
    X 1.0  F 2.0  armed    5 · locked   1 · saved   1 (+12.0) · cut   0 (+0.0) · avg -4.12 → -2.92 (ΣΔ +12.0) WR 50% · DCR -1.52 DD -16.8
    X 1.0  F half armed    5 · locked   2 · saved   1 (+12.5) · cut   1 (-2.6) · avg -4.12 → -3.12 (ΣΔ +10.0) WR 50% · DCR -1.62 DD -17.8
    X 1.5  F 0.1  armed    5 · locked   1 · saved   1 (+10.1) · cut   0 (+0.0) · avg -4.12 → -3.11 (ΣΔ +10.1) WR 40% · DCR -1.61 DD -17.7
    X 1.5  F 0.2  armed    5 · locked   1 · saved   1 (+10.2) · cut   0 (+0.0) · avg -4.12 → -3.10 (ΣΔ +10.2) WR 40% · DCR -1.61 DD -17.7
    X 1.5  F 2.0  armed    5 · locked   3 · saved   1 (+12.0) · cut   2 (-6.2) · avg -4.12 → -3.54 (ΣΔ +5.8) WR 50% · DCR -1.84 DD -20.0
    X 1.5  F half armed    5 · locked   3 · saved   1 (+12.5) · cut   2 (-5.5) · avg -4.12 → -3.42 (ΣΔ +7.0) WR 50% · DCR -1.78 DD -19.4
    X 2.0  F 0.1  armed    5 · locked   1 · saved   1 (+10.1) · cut   0 (+0.0) · avg -4.12 → -3.11 (ΣΔ +10.1) WR 40% · DCR -1.61 DD -17.7
    X 2.0  F 0.2  armed    5 · locked   1 · saved   1 (+10.2) · cut   0 (+0.0) · avg -4.12 → -3.10 (ΣΔ +10.2) WR 40% · DCR -1.61 DD -17.7
    X 2.0  F 2.0  armed    5 · locked   3 · saved   1 (+12.0) · cut   2 (-6.2) · avg -4.12 → -3.54 (ΣΔ +5.8) WR 50% · DCR -1.84 DD -20.0
    X 2.0  F half armed    5 · locked   3 · saved   1 (+12.5) · cut   2 (-5.1) · avg -4.12 → -3.38 (ΣΔ +7.4) WR 50% · DCR -1.76 DD -19.2
    X 3.0  F 0.1  armed    5 · locked   1 · saved   1 (+10.1) · cut   0 (+0.0) · avg -4.12 → -3.11 (ΣΔ +10.1) WR 40% · DCR -1.61 DD -17.7
    X 3.0  F 0.2  armed    5 · locked   1 · saved   1 (+10.2) · cut   0 (+0.0) · avg -4.12 → -3.10 (ΣΔ +10.2) WR 40% · DCR -1.61 DD -17.7
    X 3.0  F 2.0  armed    5 · locked   5 · saved   1 (+12.1) · cut   4 (-13.5) · avg -4.12 → -4.26 (ΣΔ -1.4) WR 50% · DCR -2.23 DD -23.7
    X 3.0  F half armed    5 · locked   5 · saved   1 (+12.1) · cut   4 (-13.0) · avg -4.12 → -4.21 (ΣΔ -0.9) WR 50% · DCR -2.20 DD -23.4

### FB MASTER: N 17 · 100% · avg +5.00 · DCR +1.96 DD 0.0 · exits {'TP': 17}
    parity: walk +5.00 vs booked/re-priced +4.95; |diff| median 0.06; max 0.06
    reached within X of TP but NOT the TP: 0.25: 0 0.5: 0 1.0: 0 1.5: 0 2.0: 0 3.0: 0
    X 0.25 F 0.1  armed    6 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +5.00 → +5.00 (ΣΔ +0.0) WR 100% · DCR +1.96 DD 0.0
    X 0.25 F 0.2  armed    6 · locked   0 · saved   0 (+0.0) · cut   0 (+0.0) · avg +5.00 → +5.00 (ΣΔ +0.0) WR 100% · DCR +1.96 DD 0.0
    X 0.25 F 2.0  armed    6 · locked   1 · saved   0 (+0.0) · cut   1 (-3.1) · avg +5.00 → +4.82 (ΣΔ -3.1) WR 100% · DCR +1.89 DD 0.0
    X 0.25 F half armed    6 · locked   1 · saved   0 (+0.0) · cut   1 (-2.6) · avg +5.00 → +4.85 (ΣΔ -2.6) WR 100% · DCR +1.90 DD 0.0
    X 0.5  F 0.1  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-5.0) · avg +5.00 → +4.70 (ΣΔ -5.0) WR 94% · DCR +1.85 DD -0.0
    X 0.5  F 0.2  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-4.9) · avg +5.00 → +4.71 (ΣΔ -4.9) WR 100% · DCR +1.85 DD 0.0
    X 0.5  F 2.0  armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-3.1) · avg +5.00 → +4.82 (ΣΔ -3.1) WR 100% · DCR +1.89 DD 0.0
    X 0.5  F half armed    8 · locked   1 · saved   0 (+0.0) · cut   1 (-2.6) · avg +5.00 → +4.85 (ΣΔ -2.6) WR 100% · DCR +1.91 DD 0.0
    X 1.0  F 0.1  armed   13 · locked   2 · saved   0 (+0.0) · cut   2 (-10.0) · avg +5.00 → +4.41 (ΣΔ -10.0) WR 88% · DCR +1.73 DD -0.0
    X 1.0  F 0.2  armed   13 · locked   2 · saved   0 (+0.0) · cut   2 (-9.8) · avg +5.00 → +4.42 (ΣΔ -9.8) WR 100% · DCR +1.74 DD 0.0
    X 1.0  F 2.0  armed   13 · locked   3 · saved   0 (+0.0) · cut   3 (-9.3) · avg +5.00 → +4.45 (ΣΔ -9.3) WR 100% · DCR +1.75 DD 0.0
    X 1.0  F half armed   13 · locked   3 · saved   0 (+0.0) · cut   3 (-7.8) · avg +5.00 → +4.54 (ΣΔ -7.8) WR 100% · DCR +1.79 DD 0.0
    X 1.5  F 0.1  armed   15 · locked   3 · saved   0 (+0.0) · cut   3 (-15.2) · avg +5.00 → +4.10 (ΣΔ -15.2) WR 82% · DCR +1.62 DD -0.0
    X 1.5  F 0.2  armed   15 · locked   3 · saved   0 (+0.0) · cut   3 (-14.9) · avg +5.00 → +4.12 (ΣΔ -14.9) WR 94% · DCR +1.63 DD 0.0
    X 1.5  F 2.0  armed   15 · locked   6 · saved   0 (+0.0) · cut   6 (-19.3) · avg +5.00 → +3.86 (ΣΔ -19.3) WR 100% · DCR +1.53 DD 0.0
    X 1.5  F half armed   15 · locked   8 · saved   0 (+0.0) · cut   8 (-22.4) · avg +5.00 → +3.68 (ΣΔ -22.4) WR 100% · DCR +1.45 DD 0.0
    X 2.0  F 0.1  armed   16 · locked   4 · saved   0 (+0.0) · cut   4 (-20.2) · avg +5.00 → +3.81 (ΣΔ -20.2) WR 76% · DCR +1.50 DD -0.0
    X 2.0  F 0.2  armed   16 · locked   5 · saved   0 (+0.0) · cut   5 (-24.7) · avg +5.00 → +3.55 (ΣΔ -24.7) WR 94% · DCR +1.40 DD 0.0
    X 2.0  F 2.0  armed   16 · locked  10 · saved   0 (+0.0) · cut  10 (-32.9) · avg +5.00 → +3.06 (ΣΔ -32.9) WR 100% · DCR +1.21 DD 0.0
    X 2.0  F half armed   16 · locked  12 · saved   0 (+0.0) · cut  12 (-34.4) · avg +5.00 → +2.98 (ΣΔ -34.4) WR 100% · DCR +1.18 DD 0.0
    X 3.0  F 0.1  armed   16 · locked   7 · saved   0 (+0.0) · cut   7 (-35.4) · avg +5.00 → +2.92 (ΣΔ -35.4) WR 59% · DCR +1.15 DD -0.1
    X 3.0  F 0.2  armed   16 · locked   9 · saved   0 (+0.0) · cut   9 (-44.5) · avg +5.00 → +2.38 (ΣΔ -44.5) WR 88% · DCR +0.94 DD -0.0
    X 3.0  F 2.0  armed   16 · locked  15 · saved   0 (+0.0) · cut  15 (-54.4) · avg +5.00 → +1.80 (ΣΔ -54.4) WR 100% · DCR +0.71 DD 0.0
    X 3.0  F half armed   16 · locked  16 · saved   0 (+0.0) · cut  16 (-56.7) · avg +5.00 → +1.67 (ΣΔ -56.7) WR 100% · DCR +0.66 DD 0.0

ROBO EXH        pair             te   ref   why    pk   tp  booked
0  ROBOUSDT  1795977026000 -6.22  STOP  6.81  7.0   -5.71
9  ROBOUSDT  1795841120000  6.93    TP  7.03  7.0    6.97 
 {(0.25, 0.1): 6.93, (0.25, 0.2): 6.93, (0.25, 2.0): 6.93, (0.25, 'half'): 6.93, (0.5, 0.1): 6.93, (0.5, 0.2): 6.93, (0.5, 2.0): 6.93, (0.5, 'half'): 6.93, (1.0, 0.1): 6.93, (1.0, 0.2): 6.93, (1.0, 2.0): 6.93, (1.0, 'half'): 6.93, (1.5, 0.1): 6.93, (1.5, 0.2): 6.93, (1.5, 2.0): 6.93, (1.5, 'half'): 6.93, (2.0, 0.1): 6.93, (2.0, 0.2): 6.93, (2.0, 2.0): 6.93, (2.0, 'half'): 6.93, (3.0, 0.1): 6.93, (3.0, 0.2): 6.93, (3.0, 2.0): 6.93, (3.0, 'half'): 3.15}

### BACKTEST FB: N 545 · 75% · avg +1.25 · DCR +0.42 DD -34.2 · exits {'TP': 395, 'STOP': 121, 'TIME': 29}
    reached within X of TP but NOT the TP: 0.25: 13 0.5: 20 1.0: 37 1.5: 47 2.0: 59 3.0: 88
    X 0.25 F 0.1  armed  148 · locked  23 · saved   6 (+50.0) · cut  17 (-90.2) · avg +1.25 → +1.18 (ΣΔ -40.2) WR 72% · DCR +0.39 DD -34.2
    X 0.25 F 0.2  armed  148 · locked  24 · saved   6 (+50.6) · cut  18 (-93.5) · avg +1.25 → +1.17 (ΣΔ -42.9) WR 73% · DCR +0.39 DD -34.2
    X 0.25 F 2.0  armed  148 · locked  38 · saved   7 (+62.6) · cut  31 (-102.6) · avg +1.25 → +1.18 (ΣΔ -40.1) WR 76% · DCR +0.39 DD -36.9
    X 0.25 F half armed  148 · locked  45 · saved   7 (+67.0) · cut  38 (-104.8) · avg +1.25 → +1.18 (ΣΔ -37.8) WR 76% · DCR +0.40 DD -36.4
    X 0.5  F 0.1  armed  228 · locked  34 · saved  11 (+94.0) · cut  23 (-122.3) · avg +1.25 → +1.20 (ΣΔ -28.2) WR 72% · DCR +0.40 DD -34.2
    X 0.5  F 0.2  armed  228 · locked  35 · saved  11 (+95.1) · cut  24 (-124.9) · avg +1.25 → +1.20 (ΣΔ -29.8) WR 74% · DCR +0.40 DD -34.2
    X 0.5  F 2.0  armed  228 · locked  64 · saved  13 (+116.6) · cut  51 (-172.1) · avg +1.25 → +1.15 (ΣΔ -55.5) WR 77% · DCR +0.39 DD -36.9
    X 0.5  F half armed  228 · locked  80 · saved  13 (+124.7) · cut  67 (-188.4) · avg +1.25 → +1.13 (ΣΔ -63.7) WR 77% · DCR +0.38 DD -37.5
    X 1.0  F 0.1  armed  319 · locked  71 · saved  22 (+198.5) · cut  49 (-244.6) · avg +1.25 → +1.17 (ΣΔ -46.1) WR 68% · DCR +0.39 DD -35.6
    X 1.0  F 0.2  armed  319 · locked  72 · saved  22 (+200.7) · cut  50 (-244.7) · avg +1.25 → +1.17 (ΣΔ -43.9) WR 72% · DCR +0.40 DD -35.6
    X 1.0  F 2.0  armed  319 · locked 134 · saved  25 (+242.6) · cut 109 (-358.3) · avg +1.25 → +1.04 (ΣΔ -115.7) WR 79% · DCR +0.35 DD -42.5
    X 1.0  F half armed  319 · locked 170 · saved  27 (+257.5) · cut 143 (-402.3) · avg +1.25 → +0.99 (ΣΔ -144.7) WR 79% · DCR +0.33 DD -42.9
    X 1.5  F 0.1  armed  367 · locked 115 · saved  31 (+276.4) · cut  84 (-419.3) · avg +1.25 → +0.99 (ΣΔ -142.8) WR 62% · DCR +0.33 DD -30.8
    X 1.5  F 0.2  armed  367 · locked 116 · saved  31 (+279.4) · cut  85 (-415.8) · avg +1.25 → +1.00 (ΣΔ -136.4) WR 69% · DCR +0.34 DD -30.4
    X 1.5  F 2.0  armed  367 · locked 202 · saved  37 (+336.2) · cut 165 (-550.1) · avg +1.25 → +0.86 (ΣΔ -213.9) WR 80% · DCR +0.29 DD -32.6
    X 1.5  F half armed  367 · locked 256 · saved  39 (+355.8) · cut 217 (-614.6) · avg +1.25 → +0.78 (ΣΔ -258.8) WR 80% · DCR +0.26 DD -32.8
    X 2.0  F 0.1  armed  400 · locked 160 · saved  42 (+360.5) · cut 118 (-595.2) · avg +1.25 → +0.82 (ΣΔ -234.7) WR 56% · DCR +0.27 DD -32.5
    X 2.0  F 0.2  armed  400 · locked 163 · saved  42 (+364.6) · cut 121 (-598.9) · avg +1.25 → +0.82 (ΣΔ -234.3) WR 66% · DCR +0.27 DD -34.0
    X 2.0  F 2.0  armed  400 · locked 279 · saved  48 (+440.3) · cut 231 (-771.8) · avg +1.25 → +0.64 (ΣΔ -331.4) WR 81% · DCR +0.21 DD -34.6
    X 2.0  F half armed  400 · locked 335 · saved  49 (+462.0) · cut 286 (-825.2) · avg +1.25 → +0.59 (ΣΔ -363.3) WR 82% · DCR +0.19 DD -34.3
    X 3.0  F 0.1  armed  458 · locked 278 · saved  69 (+621.8) · cut 209 (-1046.8) · avg +1.25 → +0.47 (ΣΔ -425.0) WR 40% · DCR +0.15 DD -38.7
    X 3.0  F 0.2  armed  458 · locked 280 · saved  69 (+628.8) · cut 211 (-1035.8) · avg +1.25 → +0.50 (ΣΔ -407.0) WR 63% · DCR +0.16 DD -37.4
    X 3.0  F 2.0  armed  458 · locked 427 · saved  76 (+737.1) · cut 351 (-1263.4) · avg +1.25 → +0.29 (ΣΔ -526.4) WR 86% · DCR +0.09 DD -47.4
    X 3.0  F half armed  458 · locked 444 · saved  76 (+747.4) · cut 368 (-1273.4) · avg +1.25 → +0.29 (ΣΔ -526.1) WR 86% · DCR +0.09 DD -43.0

### BACKTEST HT: N 260 · 40% · avg -0.02 · DCR -0.02 DD -44.2 · exits {'STOP': 156, 'TP': 104}
    parity: walk -0.02 vs booked/re-priced -0.02; |diff| median 0.00; max 0.00
    reached within X of TP but NOT the TP: 0.25: 1 0.5: 4 1.0: 10 1.5: 18 2.0: 27 3.0: 44
    X 0.25 F 0.1  armed   29 · locked   4 · saved   1 (+4.1) · cut   3 (-18.0) · avg -0.02 → -0.07 (ΣΔ -13.9) WR 39% · DCR -0.04 DD -45.0
    X 0.25 F 0.2  armed   29 · locked   4 · saved   1 (+4.2) · cut   3 (-17.7) · avg -0.02 → -0.07 (ΣΔ -13.5) WR 40% · DCR -0.04 DD -44.9
    X 0.25 F 2.0  armed   29 · locked   8 · saved   1 (+6.0) · cut   7 (-30.5) · avg -0.02 → -0.11 (ΣΔ -24.5) WR 40% · DCR -0.05 DD -44.9
    X 0.25 F half armed   29 · locked  10 · saved   1 (+7.0) · cut   9 (-30.6) · avg -0.02 → -0.11 (ΣΔ -23.5) WR 40% · DCR -0.05 DD -43.9
    X 0.5  F 0.1  armed   46 · locked   7 · saved   4 (+16.4) · cut   3 (-18.0) · avg -0.02 → -0.03 (ΣΔ -1.6) WR 39% · DCR -0.03 DD -44.8
    X 0.5  F 0.2  armed   46 · locked   7 · saved   4 (+16.8) · cut   3 (-17.7) · avg -0.02 → -0.02 (ΣΔ -0.9) WR 42% · DCR -0.02 DD -44.7
    X 0.5  F 2.0  armed   46 · locked  12 · saved   4 (+24.0) · cut   8 (-34.6) · avg -0.02 → -0.06 (ΣΔ -10.6) WR 42% · DCR -0.03 DD -44.4
    X 0.5  F half armed   46 · locked  17 · saved   4 (+28.2) · cut  13 (-42.8) · avg -0.02 → -0.08 (ΣΔ -14.7) WR 42% · DCR -0.04 DD -43.4
    X 1.0  F 0.1  armed   74 · locked  15 · saved  10 (+41.0) · cut   5 (-30.0) · avg -0.02 → +0.02 (ΣΔ +11.0) WR 39% · DCR -0.01 DD -43.4
    X 1.0  F 0.2  armed   74 · locked  15 · saved  10 (+42.0) · cut   5 (-29.5) · avg -0.02 → +0.03 (ΣΔ +12.5) WR 44% · DCR -0.01 DD -43.3
    X 1.0  F 2.0  armed   74 · locked  23 · saved  10 (+60.0) · cut  13 (-56.1) · avg -0.02 → -0.00 (ΣΔ +3.9) WR 44% · DCR -0.02 DD -44.3
    X 1.0  F half armed   74 · locked  34 · saved  10 (+68.4) · cut  24 (-77.5) · avg -0.02 → -0.06 (ΣΔ -9.2) WR 44% · DCR -0.03 DD -45.1
    X 1.5  F 0.1  armed   92 · locked  26 · saved  18 (+73.8) · cut   8 (-48.0) · avg -0.02 → +0.08 (ΣΔ +25.8) WR 39% · DCR +0.00 DD -41.1
    X 1.5  F 0.2  armed   92 · locked  26 · saved  18 (+75.6) · cut   8 (-47.2) · avg -0.02 → +0.09 (ΣΔ +28.4) WR 47% · DCR +0.00 DD -40.9
    X 1.5  F 2.0  armed   92 · locked  43 · saved  18 (+108.0) · cut  25 (-105.3) · avg -0.02 → -0.01 (ΣΔ +2.7) WR 47% · DCR -0.02 DD -39.8
    X 1.5  F half armed   92 · locked  58 · saved  18 (+125.1) · cut  40 (-127.3) · avg -0.02 → -0.03 (ΣΔ -2.2) WR 47% · DCR -0.02 DD -42.4
    X 2.0  F 0.1  armed  106 · locked  41 · saved  27 (+110.8) · cut  14 (-84.0) · avg -0.02 → +0.08 (ΣΔ +26.8) WR 37% · DCR +0.00 DD -38.9
    X 2.0  F 0.2  armed  106 · locked  41 · saved  27 (+113.5) · cut  14 (-82.6) · avg -0.02 → +0.10 (ΣΔ +30.9) WR 50% · DCR +0.01 DD -38.5
    X 2.0  F 2.0  armed  106 · locked  58 · saved  27 (+157.7) · cut  31 (-131.4) · avg -0.02 → +0.08 (ΣΔ +26.3) WR 50% · DCR +0.00 DD -33.3
    X 2.0  F half armed  106 · locked  78 · saved  27 (+177.9) · cut  51 (-163.8) · avg -0.02 → +0.03 (ΣΔ +14.2) WR 50% · DCR -0.01 DD -32.9
    X 3.0  F 0.1  armed  136 · locked  75 · saved  44 (+180.3) · cut  31 (-187.7) · avg -0.02 → -0.05 (ΣΔ -7.4) WR 32% · DCR -0.03 DD -38.6
    X 3.0  F 0.2  armed  136 · locked  75 · saved  44 (+184.7) · cut  31 (-184.6) · avg -0.02 → -0.02 (ΣΔ +0.1) WR 57% · DCR -0.02 DD -36.9
    X 3.0  F 2.0  armed  136 · locked 104 · saved  44 (+256.2) · cut  60 (-255.5) · avg -0.02 → -0.02 (ΣΔ +0.7) WR 57% · DCR -0.02 DD -32.6
    X 3.0  F half armed  136 · locked 130 · saved  44 (+281.4) · cut  86 (-301.3) · avg -0.02 → -0.10 (ΣΔ -19.9) WR 57% · DCR -0.04 DD -37.3

### BACKTEST EXH: N 2302 · 51% · avg +0.83 · DCR +1.12 DD -55.3 · exits {'TP': 1141, 'STOP': 1112, 'TIME': 49}
    parity: walk +0.83 vs booked/re-priced +0.83; |diff| median 0.00; max 0.00
    reached within X of TP but NOT the TP: 0.25: 28 0.5: 47 1.0: 89 1.5: 137 2.0: 188 3.0: 302
    X 0.25 F 0.1  armed   43 · locked  43 · saved  21 (+109.1) · cut  22 (-144.1) · avg +0.83 → +0.82 (ΣΔ -34.9) WR 50% · DCR +1.10 DD -55.3
    X 0.25 F 0.2  armed   43 · locked  43 · saved  21 (+111.2) · cut  22 (-141.9) · avg +0.83 → +0.82 (ΣΔ -30.6) WR 51% · DCR +1.10 DD -55.3
    X 0.25 F 2.0  armed   70 · locked  70 · saved  21 (+151.1) · cut  49 (-231.6) · avg +0.83 → +0.80 (ΣΔ -80.5) WR 52% · DCR +1.07 DD -55.3
    X 0.25 F half armed   98 · locked  98 · saved  22 (+183.7) · cut  76 (-258.4) · avg +0.83 → +0.80 (ΣΔ -74.7) WR 52% · DCR +1.08 DD -55.3
    X 0.5  F 0.1  armed   79 · locked  79 · saved  37 (+185.7) · cut  42 (-280.2) · avg +0.83 → +0.79 (ΣΔ -94.5) WR 50% · DCR +1.06 DD -55.3
    X 0.5  F 0.2  armed   82 · locked  82 · saved  37 (+189.4) · cut  45 (-290.5) · avg +0.83 → +0.79 (ΣΔ -101.2) WR 52% · DCR +1.06 DD -55.3
    X 0.5  F 2.0  armed  118 · locked 118 · saved  38 (+259.9) · cut  80 (-380.1) · avg +0.83 → +0.78 (ΣΔ -120.2) WR 53% · DCR +1.05 DD -55.3
    X 0.5  F half armed  173 · locked 173 · saved  39 (+318.1) · cut 134 (-454.3) · avg +0.83 → +0.77 (ΣΔ -136.3) WR 53% · DCR +1.04 DD -56.3
    X 1.0  F 0.1  armed  152 · locked 152 · saved  68 (+342.3) · cut  84 (-550.2) · avg +0.83 → +0.74 (ΣΔ -207.9) WR 48% · DCR +0.99 DD -56.5
    X 1.0  F 0.2  armed  157 · locked 157 · saved  68 (+349.1) · cut  89 (-569.2) · avg +0.83 → +0.74 (ΣΔ -220.1) WR 52% · DCR +0.98 DD -56.4
    X 1.0  F 2.0  armed  231 · locked 231 · saved  69 (+477.3) · cut 162 (-757.6) · avg +0.83 → +0.71 (ΣΔ -280.3) WR 54% · DCR +0.95 DD -54.2
    X 1.0  F half armed  349 · locked 349 · saved  75 (+584.4) · cut 274 (-921.3) · avg +0.83 → +0.69 (ΣΔ -336.9) WR 54% · DCR +0.92 DD -54.1
    X 1.5  F 0.1  armed  242 · locked 242 · saved 106 (+542.0) · cut 136 (-880.1) · avg +0.83 → +0.69 (ΣΔ -338.1) WR 45% · DCR +0.92 DD -53.8
    X 1.5  F 0.2  armed  247 · locked 247 · saved 106 (+552.6) · cut 141 (-893.9) · avg +0.83 → +0.68 (ΣΔ -341.3) WR 52% · DCR +0.91 DD -53.5
    X 1.5  F 2.0  armed  369 · locked 369 · saved 108 (+750.3) · cut 261 (-1218.5) · avg +0.83 → +0.63 (ΣΔ -468.2) WR 56% · DCR +0.83 DD -50.9
    X 1.5  F half armed  561 · locked 561 · saved 117 (+916.1) · cut 444 (-1493.8) · avg +0.83 → +0.58 (ΣΔ -577.6) WR 56% · DCR +0.77 DD -52.9
    X 2.0  F 0.1  armed  350 · locked 350 · saved 153 (+782.0) · cut 197 (-1282.5) · avg +0.83 → +0.62 (ΣΔ -500.5) WR 43% · DCR +0.82 DD -54.1
    X 2.0  F 0.2  armed  356 · locked 356 · saved 153 (+797.3) · cut 203 (-1297.0) · avg +0.83 → +0.62 (ΣΔ -499.7) WR 53% · DCR +0.82 DD -53.8
    X 2.0  F 2.0  armed  513 · locked 513 · saved 156 (+1081.1) · cut 357 (-1686.3) · avg +0.83 → +0.57 (ΣΔ -605.2) WR 58% · DCR +0.76 DD -54.6
    X 2.0  F half armed  784 · locked 784 · saved 166 (+1312.7) · cut 618 (-2106.5) · avg +0.83 → +0.49 (ΣΔ -793.8) WR 58% · DCR +0.64 DD -68.0
    X 3.0  F 0.1  armed  594 · locked 594 · saved 262 (+1335.2) · cut 332 (-2165.5) · avg +0.83 → +0.47 (ΣΔ -830.4) WR 37% · DCR +0.61 DD -67.2
    X 3.0  F 0.2  armed  604 · locked 604 · saved 262 (+1361.4) · cut 342 (-2193.8) · avg +0.83 → +0.47 (ΣΔ -832.4) WR 55% · DCR +0.61 DD -66.8
    X 3.0  F 2.0  armed  865 · locked 865 · saved 267 (+1842.3) · cut 598 (-2840.8) · avg +0.83 → +0.40 (ΣΔ -998.5) WR 62% · DCR +0.52 DD -62.1
    X 3.0  F half armed 1240 · locked 1240 · saved 282 (+2194.7) · cut 958 (-3393.3) · avg +0.83 → +0.31 (ΣΔ -1198.6) WR 63% · DCR +0.40 DD -70.0

### BACKTEST DIST: N 1493 · 43% · avg +1.00 · DCR +0.62 DD -54.9 · exits {'STOP': 844, 'TP': 526, 'TIME': 123}
    parity: walk +1.00 vs booked/re-priced +0.98; |diff| median 0.00; max 16.13
    reached within X of TP but NOT the TP: 0.25: 17 0.5: 24 1.0: 51 1.5: 75 2.0: 114 3.0: 169
    X 0.25 F 0.1  armed   13 · locked  13 · saved  11 (+60.4) · cut   2 (-15.1) · avg +1.00 → +1.03 (ΣΔ +45.3) WR 43% · DCR +0.64 DD -53.0
    X 0.25 F 0.2  armed   13 · locked  13 · saved  11 (+61.5) · cut   2 (-14.9) · avg +1.00 → +1.03 (ΣΔ +46.6) WR 43% · DCR +0.64 DD -52.9
    X 0.25 F 2.0  armed   17 · locked  17 · saved  11 (+81.3) · cut   6 (-40.8) · avg +1.00 → +1.02 (ΣΔ +40.5) WR 43% · DCR +0.64 DD -52.4
    X 0.25 F half armed   30 · locked  30 · saved  11 (+113.5) · cut  19 (-90.2) · avg +1.00 → +1.01 (ΣΔ +23.3) WR 44% · DCR +0.63 DD -52.8
    X 0.5  F 0.1  armed   22 · locked  22 · saved  15 (+78.3) · cut   7 (-64.7) · avg +1.00 → +1.01 (ΣΔ +13.6) WR 42% · DCR +0.63 DD -51.2
    X 0.5  F 0.2  armed   22 · locked  22 · saved  15 (+79.8) · cut   7 (-64.0) · avg +1.00 → +1.01 (ΣΔ +15.8) WR 43% · DCR +0.63 DD -51.1
    X 0.5  F 2.0  armed   33 · locked  33 · saved  16 (+107.8) · cut  17 (-128.2) · avg +1.00 → +0.98 (ΣΔ -20.4) WR 44% · DCR +0.61 DD -52.9
    X 0.5  F half armed   55 · locked  55 · saved  16 (+155.0) · cut  39 (-193.5) · avg +1.00 → +0.97 (ΣΔ -38.5) WR 44% · DCR +0.61 DD -52.1
    X 1.0  F 0.1  armed   43 · locked  43 · saved  24 (+127.2) · cut  19 (-172.3) · avg +1.00 → +0.97 (ΣΔ -45.1) WR 42% · DCR +0.60 DD -48.8
    X 1.0  F 0.2  armed   43 · locked  43 · saved  24 (+129.6) · cut  19 (-170.4) · avg +1.00 → +0.97 (ΣΔ -40.8) WR 44% · DCR +0.60 DD -48.7
    X 1.0  F 2.0  armed   62 · locked  62 · saved  26 (+174.1) · cut  36 (-255.5) · avg +1.00 → +0.94 (ΣΔ -81.5) WR 44% · DCR +0.58 DD -53.3
    X 1.0  F half armed  112 · locked 112 · saved  28 (+256.0) · cut  84 (-387.5) · avg +1.00 → +0.91 (ΣΔ -131.5) WR 44% · DCR +0.56 DD -51.6
    X 1.5  F 0.1  armed   63 · locked  63 · saved  37 (+196.8) · cut  26 (-226.6) · avg +1.00 → +0.98 (ΣΔ -29.7) WR 41% · DCR +0.61 DD -51.7
    X 1.5  F 0.2  armed   63 · locked  63 · saved  37 (+200.5) · cut  26 (-223.9) · avg +1.00 → +0.98 (ΣΔ -23.4) WR 44% · DCR +0.61 DD -51.5
    X 1.5  F 2.0  armed   94 · locked  94 · saved  40 (+269.0) · cut  54 (-375.9) · avg +1.00 → +0.93 (ΣΔ -106.9) WR 45% · DCR +0.58 DD -56.1
    X 1.5  F half armed  170 · locked 170 · saved  44 (+394.2) · cut 126 (-575.9) · avg +1.00 → +0.88 (ΣΔ -181.7) WR 45% · DCR +0.54 DD -55.0
    X 2.0  F 0.1  armed   90 · locked  90 · saved  54 (+294.2) · cut  36 (-314.8) · avg +1.00 → +0.98 (ΣΔ -20.6) WR 40% · DCR +0.62 DD -49.5
    X 2.0  F 0.2  armed   91 · locked  91 · saved  54 (+299.6) · cut  37 (-313.3) · avg +1.00 → +0.99 (ΣΔ -13.7) WR 45% · DCR +0.62 DD -49.3
    X 2.0  F 2.0  armed  140 · locked 140 · saved  58 (+398.9) · cut  82 (-562.3) · avg +1.00 → +0.89 (ΣΔ -163.4) WR 46% · DCR +0.55 DD -52.1
    X 2.0  F half armed  250 · locked 250 · saved  70 (+589.0) · cut 180 (-820.0) · avg +1.00 → +0.84 (ΣΔ -231.0) WR 46% · DCR +0.52 DD -52.3
    X 3.0  F 0.1  armed  148 · locked 148 · saved  83 (+445.4) · cut  65 (-557.7) · avg +1.00 → +0.92 (ΣΔ -112.2) WR 39% · DCR +0.58 DD -51.3
    X 3.0  F 0.2  armed  150 · locked 150 · saved  83 (+453.7) · cut  67 (-563.2) · avg +1.00 → +0.92 (ΣΔ -109.5) WR 45% · DCR +0.58 DD -50.9
    X 3.0  F 2.0  armed  224 · locked 224 · saved  89 (+606.5) · cut 135 (-923.8) · avg +1.00 → +0.78 (ΣΔ -317.4) WR 48% · DCR +0.49 DD -52.8
    X 3.0  F half armed  397 · locked 397 · saved 110 (+894.3) · cut 287 (-1349.8) · avg +1.00 → +0.69 (ΣΔ -455.5) WR 48% · DCR +0.43 DD -48.6
```
