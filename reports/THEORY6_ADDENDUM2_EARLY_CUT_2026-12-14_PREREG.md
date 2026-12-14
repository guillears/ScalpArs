# Addendum 2 to THEORY6 — ⑩ 1-HOUR EARLY CUT (DIST · EXH) — PRE-REGISTRATION (written 2026-12-14, BEFORE this rule's outcome was computed)

Routed by Addendum 1 ⑧ (reports/THEORY6_ADD1_2026-12-14.md): DIST / EXH read "decided EARLY" on the backtest (AUC at 1 h 0.74 / 0.73); fills at
≤ −2 % after 1 h finished DIST 7 % WR · −4.56, EXH 20 % WR · −2.88 (descriptive, the same data — hence the full pass bar below; in-sample risk stated).
Operator 12-14: "Explain me better what you are recommending, and the effect in current batch and in backtest, per sleeve".

RULE: a fill still open 60 min after its entry (the close of the 1m bar ending at entry + 60 min) whose P&L (net of entry costs, the ⑧ `pl_1h`) is
≤ **−2.0 %** is closed at that close (taker fee 0.05 + 0.10 model slip ⇒ booked `pl_1h − 0.15`); otherwise today's exit unchanged.
Sensitivity (reported, not decisive): ≤ −3.0 %. Sleeves: DIST, EXH (Flatbase shown for information only — ⑧ read MIXED).
Data: the ⑧ per-fill paths (reports/THEORY6_ADD1_2026-12-14_data/: batch_fills.csv, bt_dist.csv.gz, bt_exh.csv.gz; `net0` = today's exit,
`x0` its exit ms). Order: current batch (kept on today's stack, then all as traded; in-sample) → backtest (decides).
Pass bar = THEORY6 §1 exit bar: backtest Δ/fill > 0 with the 95 % day-block CI above 0, better in ≥ 4 / 7 (DIST) or ≥ 4 / 6 (EXH) half-years,
Σ Δ without the best 5 % > 0, DCR and max DD not worse; real fills Δ ≥ 0. Saved (cut fills that finished below the cut price) vs cut winners
(cut fills that finished above it, incl. later winners) reported. A pass = OBSERVE line candidate (in-sample discovery on the same backtest:
30–50 % haircut, fresh-fill confirmation before any arm), operator decides.
