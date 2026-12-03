# ENCORE trail: does the sell line fall after the peak? (PREREG, 2026-12-03, written before any number is read)

**Question (operator after RIVER 12-02/03: peak +62 %, sold +6 %).** Today's exit = best price − 5 × ATR(1h), the ATR re-measured each hour. When a coin goes parabolic the ATR keeps growing after the top, so the line FALLS. Two variants stop that:
- **RATCHET** — the same line, but it never moves down (running max of best − 5 × ATR). Already priced per trade in the DL 677 study (cell `ratchet0@0`, scratch enc_exit*.pkl), never reported on its own.
- **FROZEN** — 5 × the ATR measured at the entry minute, never re-measured (line = best − 5 × ATR_entry). NEW.

**Prior study (DL 677 / 681):** 5 × ATR vs 3 × ATR / 20 % / 30 % trails, 12 profit locks incl. ratchet ("no, most cost money", no per-cell number kept), ENCORE_LOCK +15 → +5 (observe). Only the two variants above are run; nothing else is added after seeing the numbers.

**Rows:** the DL 677 backtest re-buys exactly as quoted for the live rule: ≥ $130M 24 h volume, first 5m close ≥ +10 %, CHURN skip (taker24h ≤ 0.503 ∧ vol24/7d > 1.613 removed), turnover R ≥ 1, one position per coin under EACH exit's own hold. 2025–26 (DEV + DEVW) = design era; 2021–24 (OOS) = unseen era. Same booking as the study (entry o × 1.001, exit × 0.999, 0.05 % fee per side, real funding, −10 net stop, 5 days). Real fills: the DL 677 real re-buys (enc_real) + RIVER 12-02 shown, not deciding.

**Read per variant, per era:** N · WR · avg % · avg without best 1 / 3 · paired Δ vs today (same rows) · day-block bootstrap P(Δ > 0) · DCR at ONE size (0.3 × 5× = 1.5 × the account per % → r_d = Σ fill % × 1.5 / 100) with max drawdown · the giants: today's top-3 trades per era, what each variant books on them.

**Pass rule (frozen):** a variant is a CANDIDATE only if ALL of: ① paired Δ > 0 in BOTH eras · ② Δ without the 3 best-Δ rows > 0 in both eras · ③ P(Δ > 0) ≥ 0.90 in 2025–26 · ④ DCR not lower than today in either era · ⑤ the giants keep ≥ 80 % of today's sum per era. Otherwise: keep today's exit; the falling line stays on record. A candidate goes to the operator (no change without OK) with an in-sample haircut and a revert gate.
