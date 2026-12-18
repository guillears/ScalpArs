# ENCORE — squeeze vs breakout burst exit — THEORY REFUTED, NO CHANGE

Pre-registered: reports/ENCORE_SQUEEZE_EXIT_2026-12-18_PREREG.md · script: scripts/ENCORE_SQUEEZE_EXIT_2026-12-18.py · follow-up of reports/ENCORE_EXIT_SEARCH_2026-12-18.md. Research only.

**Question.** INIT 12-18 02:26 was a short squeeze (price +10.6 → +24.9 % in ≈ 0.1 s, open interest −4.2 %, ≈ 68 % of accounts short), then the fade. Theory: bursts with FALLING open interest (shorts forced out) fade → sell; bursts with RISING open interest (new longs) are real legs → ride. If the giants' bursts were breakouts, selling only squeezes would keep the spike-limit help and spare the giants.

**Method.** 164 live-rule re-buys (parity 0.0000 with the exit-search walk), Binance 5m open-interest archive (1,095 coin-days); burst = 1m high ≥ previous close + 2 (or 3) × ATR(1h) and ≥ +10 %; OI at the first 5m snapshot after the burst vs the last before; squeeze (OI < 0 or ≤ −2 %) → market sale one minute after the snapshot. Control: the same sale on RISING OI.

**Theory check — it fails at the first step** (BR's OI fell only −0.4 %):
| first burst in the trade | OI read | OI change median | OI fell | fell ≥ 2 % |
|---|---|---|---|---|
| giants (today ≥ +100 %) | 4 of 5 | −2.5 % | **4 of 4** | 3 of 4 |
| round trips (best ≥ +20 while held, sold < +5) | 5 of 21 | −3.8 % | 80 % | 80 % |
| other | 20 of 132 | −4.2 % | 85 % | 65 % |
(the first 2 × ATR burst while today's exit still holds; trades with no such burst have no read)
The giants' bursts are short squeezes too. In these coins almost every violent up-minute burns shorts — the giants start the same way INIT did and then keep going. Open interest cannot tell them apart.

**Result (paired Δ per trade vs today):**
| cell | 2025 | 2026 | 2021–24 | w/o best 3 (25-26 / 21-24) | p | giants cut |
|---|---|---|---|---|---|---|
| squeeze 2 × ATR, OI < 0 | −0.98 | −3.33 | −0.35 | −2.97 / −1.59 | 0.89 | 3 |
| squeeze 2 × ATR, OI ≤ −2 % | −0.98 | −2.70 | −0.34 | −2.12 / −1.58 | 0.89 | 2 |
| squeeze 3 × ATR (both cuts; same fires on today's set) | +0.85 | −2.70 | +0.20 | −1.17 / −0.40 | 0.69 | 1 |
| control: rising OI | +0.60 | −3.25 | −0.48 | −1.49 / −0.51 | — | 0 |
Squeeze-only is no better than rising-OI averaged over all trades (2025-26 −1.99 vs −1.06) → the pre-registered theory check fails → no cell can pass. ⚠ Review: that average mostly reflects how often each fires (21 vs 6); PER FIRE the squeeze sale is less bad (25-26 −21.7 vs −23.2; 21-24 −1.6 on 11 vs −23.3 on 1). The decisive evidence is the giants' bursts being squeezes; the SQ cells also fail their own legs (2026 −2.7…−3.3, w/o best 3 negative, p 0.69–0.89) → verdict unchanged.

**Real fills (all 5 ENCORE trades = current batch):** only INIT had a burst (OI −4.2 %) → every squeeze cell sells it at +8.5 (one minute after the 02:30 snapshot) instead of +2.5 → Σ +22.7 → +28.7. The motivating trade; not evidence.

**Re-questioning.** ① Only 29 of 158 trades have a 2 × ATR burst while still held (OI read on all but a few) — small, but the giants' 4 / 4 is the decisive fact and it points the wrong way. ② The backtest reads OI with up to a 5-minute lag; a live build reading OI every few seconds would sell INIT nearer +13 — but faster reading cuts the giants just as surely, since their bursts look the same. ③ Possible next separators (not run; each needs new data): order-book depth refilling after the burst, spot vs futures leadership, liquidation feed — Route B records book / tape only since 11-19 (too few ENCORE bursts yet).

**Verdict: keep today's exit.** No observe line (fails the theory check, not just p). Same re-open trigger as the exit search (≥ 5 real INIT-shape fills).

---
## Raw output
metrics days 1095
rows 164 (live rule) · parity TODAY vs ENCORE_EXIT_SEARCH walk: max |Δ| 0.0000 (gate < 0.01)
today's set 2025-26 109 · 2021-24 49 · OI read on 29 first 2 × ATR bursts while held

## Theory check — OI change on the first 2 × ATR burst while today's exit still holds: giants (today ≥ +100) vs round-trips vs the rest
  giants ≥ +100: bursts with OI read 4 / 5 · OI change median -2.49 % · share OI down 100% · ≤ −2 % 75%
  round-trips (best while held ≥ +20, sold < +5): bursts with OI read 5 / 21 · OI change median -3.80 % · share OI down 80% · ≤ −2 % 80%
  other: bursts with OI read 20 / 132 · OI change median -4.20 % · share OI down 85% · ≤ −2 % 65%

## Cells — paired Δ vs today (winsorised ± 100); OOS p = 2021–24 day-bootstrap studentised max-null over the 4 SQ cells
| cell | 2025 Δ | 2026 Δ | 2021–24 Δ | w/o best 3 (25-26 / 21-24) | OOS p | fires (25-26 / 21-24) | helped / hurt | giants cut | verdict |
|---|---|---|---|---|---|---|---|---|---|
| SQ2_0 | -0.98 | -3.33 | -0.35 | -2.97 / -1.59 | 0.894 | 10 / 11 | 13 / 8 | 3 | fail |
| SQ2_2 | -0.98 | -2.70 | -0.34 | -2.12 / -1.58 | 0.892 | 7 / 10 | 11 / 6 | 2 | fail |
| SQ3_0 | +0.85 | -2.70 | +0.20 | -1.17 / -0.40 | 0.685 | 6 / 4 | 7 / 3 | 1 | fail |
| SQ3_2 | +0.85 | -2.70 | +0.20 | -1.17 / -0.40 | 0.685 | 6 / 4 | 7 / 3 | 1 | fail |
| BO2_0 (control) | +0.60 | -3.25 | -0.48 | -1.49 / -0.51 |  | 5 / 1 | 3 / 3 | 0 | — |
  per fire (post-hoc, review): SQ2_0 25-26 -21.69 on 10 · 21-24 -1.57 on 11
  per fire (post-hoc, review): BO2_0 25-26 -23.16 on 5 · 21-24 -23.32 on 1

Theory check (SQ2_0 Δ > BO2_0 Δ in both eras): NO — 25-26 -1.99 vs -1.06 · 21-24 -0.35 vs -0.48

## Risk view (own one-per-coin set, 0.5 × 5×; information)
| cell | era | N | WR | avg | w/o best 3 | %/day | max DD | worst day |
|---|---|---|---|---|---|---|---|---|
| TODAY | 2025-26 | 109 | 36% | +11.65 | +6.40 | +0.746 | -39.4 | -12.3 |
| TODAY | 2021-24 | 49 | 51% | +6.78 | +3.45 | +0.160 | -26.7 | -11.1 |
| SQ2_0 | 2025-26 | 110 | 38% | +9.22 | +5.36 | +0.627 | -39.4 | -12.3 |
| SQ2_0 | 2021-24 | 49 | 55% | +6.43 | +3.61 | +0.155 | -17.7 | -11.1 |
| SQ2_2 | 2025-26 | 110 | 38% | +11.05 | +6.06 | +0.730 | -39.4 | -12.3 |
| SQ2_2 | 2021-24 | 49 | 55% | +6.45 | +3.62 | +0.155 | -17.7 | -11.1 |
| SQ3_0 | 2025-26 | 109 | 38% | +11.71 | +6.86 | +0.771 | -39.4 | -12.3 |
| SQ3_0 | 2021-24 | 49 | 51% | +6.98 | +3.28 | +0.163 | -26.7 | -11.1 |
| SQ3_2 | 2025-26 | 109 | 38% | +11.96 | +6.95 | +0.784 | -39.4 | -12.3 |
| SQ3_2 | 2021-24 | 49 | 51% | +6.98 | +3.28 | +0.163 | -26.7 | -11.1 |

## REAL ENCORE fills (all 5 = the current batch), own 1m path + Binance 5m OI history
| cell | RIVER 12-02 | EVAA 12-03 | RIVER 12-04 | STRK 12-08 | INIT 12-17 | Σ | Δ |
|---|---|---|---|---|---|---|---|
| TODAY | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +2.5 (trai) | +22.7 | +0.0 |
| SQ2_0 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +8.5 (sign) | +28.7 | +6.0 |
| SQ2_2 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +8.5 (sign) | +28.7 | +6.0 |
| SQ3_0 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +8.5 (sign) | +28.7 | +6.0 |
| SQ3_2 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +8.5 (sign) | +28.7 | +6.0 |
| BO2_0 | +50.5 (sign) | -10.1 (stop) | -10.1 (stop) | -10.1 (stop) | +2.5 (trai) | +22.7 | +0.0 |
OI change on the first 2 × ATR burst while held: RIVER no burst · EVAA no burst · RIVER no burst · STRK no burst · INIT -4.21 %

PASS cells: none (theory check failed → no cell can pass)
