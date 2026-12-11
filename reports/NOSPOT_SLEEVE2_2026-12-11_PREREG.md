# NOSPOT_SLEEVE2 — PRE-REGISTRATION (frozen 2026-12-11 20:50 UTC, before any outcome × variable read of this study)

Scope: BACKTEST part B. Trades = the NOSPOT_SLEEVE NS0 rows (EXH trigger on no-spot coins, 2023-07 → 2026-11) priced at TODAY's EXH exit
(cell TODAY in reports/NOSPOT_TODAY_EXIT_data/sim_ns0.npz: TP min(20 × ATR15, 7 %) / SL min(1.5 × ATR15, 6 %) / 24 h), net of the
NOSPOT_TODAY_EXIT cost model, one position per pair. DESIGN < 2025-07-01 · HOLDOUT ≥ 2025-07-01.
Cut points written "tercile" are the terciles of the FEATURE on DESIGN trades (feature values only, no outcome), computed by the script.

| id | theory (why a no-spot short should lose / win) | KEEP rule (the rest is "filtered") |
|---|---|---|
| P1 SQUEEZE_FUEL | crowded shorts / shorts paying funding = fuel for a squeeze through the stop | glA ≥ 1.0 ∧ f_last ≥ 0 |
| P2 LEVERAGE_UNWIND | on a perp-only coin the pump is leverage; it dumps when OI leaves, squeezes while OI still builds | oi_chg1h ≤ 0 |
| P3 ROOM_LEFT | a coin already far below its high has less room to the 7 % TP and more bounce risk | dd_hi ≤ DESIGN upper-tercile cut (drop the deepest third) |
| P4 TOO_EARLY | in the first hours after the spike the momentum crowd is still in | hrs_since_spike ≥ DESIGN lower-tercile cut (drop the earliest third) |
| P5 CRASH_THIN (DL 724) | in the BTC bear crash, thin coins squeeze on relief bounces | drop (crash ∧ vol24 ≤ $48.5M); crash = BTC last closed 1d EMA50 < EMA200 ∧ last close ≤ −20 % below the 30-day high |
| P6 LIQUIDITY | thin books get squeezed through the stop | vol24 ≥ DESIGN median |
| P7 STOP_IN_NOISE | a 1.5 × ATR stop on a low-ATR coin sits inside the noise against a fixed 7 % TP | atrp ≥ DESIGN lower-tercile cut |
| P8 SELLERS_IN_CONTROL | the dump continues when takers already sell (re-read of the 11-18 R5 idea at today's exit — flagged as a repeat family member) | taker1h < 1.0 |

Test per theory: kept-cohort N · WR · breakeven WR · avg %/trade · window-clustered 95 % CI (15-min windows) · Δ vs all · DESIGN / HOLDOUT /
half-year signs · top-pair share · Kelly at the one-sided 95 % Wilson WR floor. Family null: the time-ordered keep mask circularly shifted
(≥ 30 days, 2,000 shifts), statistic = Δ(kept − all) on ALL, max over the 8 theories → p_fw.

2D (exhaustive market × coin): market vars {btc1h, btc4h, btc24h, btc_ema_gap (1d EMA50/EMA200 − 1), btc_dd30} × every entry-time coin var
in X; each at DESIGN terciles → 9 cells per pair (+ the crash flag × coin terciles). DESIGN screen: N ≥ 60, avg > 0, CI low > 0. Family null =
the max DESIGN cell avg (N ≥ 60) under circular shifts of the outcome vector against the features (500 shifts). 3D only from 2D DESIGN
survivors, third var from the theory variables (glA, f_last, oi_chg1h, dd_hi, hrs_since_spike, vol24, atrp, taker1h), N ≥ 40.

Locked sleeve-candidate bar (from the operator brief, not relaxed): HOLDOUT avg > 0 with window-clustered CI low > 0 · Kelly at the WR floor > 0 ·
p_fw < 0.05 · ≥ 4 half-years positive · no pair > 30 % of profit · holds sign on the REAL forward cohort (or untested, said so).
Below the bar but same sign in DESIGN, HOLDOUT and REAL = OBSERVE candidate only. 30–50 % in-sample haircut on any Δ.
