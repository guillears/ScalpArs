# ENCORE — a trail line that never falls, on TODAY's exit (PREREG, 2026-12-20, written before any number below is computed)

**Operator ask (12-20, INIT ENCORE open, 🏃 flag moving):** "what about the TP value … that keeps dropping? is that ok?" → "run the ENCORE never-lower trail study after the push".

## Prior-study check
| Tested | DL | Exit era then | Verdict |
|---|---|---|---|
| RATCHET (line = running max of best − 5 × ATR(1h)) · FROZEN entry ATR | 689 (12-03) | −10 stop + 5 × ATR trail + 120 h, **buyers-fade NOT yet armed**, no crash guard | RATCHET 2025–26 Δ +0.48 / fill (w/o best 3 +0.01) but 2021–24 −1.25 (P 0.05) → fail; FROZEN fail |
| locks / caps / k 3–7 / TP / spike limit / close-peak / BTC shock / trail CAP 15–30 % | 677 · 681 · 776 · 777 · 781 · 795 | today's exit | all fail |

**NEW here (the only thing run):** RATCHET on top of TODAY's exit — −10 net stop · 5 × ATR(1h) trail · buyers-fade @30 (DL 689, armed) · 120 h — on the live-rule rows with TODAY's entry gates incl. the DL 693 MARKET_CRASH guard (crash-state entries removed via reports/ENCORE_CRASH_2026-12-09_blocked.csv), plus the real ENCORE fills (incl. those after 12-03). FROZEN is not re-run (it failed on the giants by construction). One cell → no multiple-test family.

## Theory (before numbers)
- The line falls only when ATR(1h) grows faster than the best price. That happens (a) after a parabolic top — the ATR keeps rising on the volatile come-down while the best is fixed → today's line drops and gives back more; (b) mid-run on a volatility expansion that comes BEFORE a higher high (EVAA-type giants shake out on wide hourly bars and then go on).
- RATCHET wins on (a), loses on (b). The fade exit (armed since DL 689) already sells many (a) tops above +30 % — so RATCHET's remaining edge should be SMALLER than in DL 689 (+0.48), while its cost on (b) is unchanged. Expectation: fail again, unless the 2021–24 cost came from tops the fade now catches.

## Machinery
ENCORE_TRAIL_CAP_2026-12-18 / ENCORE_EXIT_SEARCH_2026-12-18 walk (parity gate: TODAY reproduces the exit-search TODAY and enc_walk FADE to < 0.0001 on all 710 rows). RATCHET line = max(running max of (best − 5 × ATR), −10 net stop); NaN ATR before the first reading → stop only (as today); a NaN hour later keeps the last ratchet line. Booking, funding, one-per-coin unchanged; DCR at TODAY's size 0.75 × 5× (DL 783; X = 0.75 × 0.24375 × 5 = 0.914 account % per 1 % fill).

## Read
Each era (2025–26 design, 2021–24 unseen) on its own one-per-coin set: N · WR · avg · w/o best 3 · DCR %/day at one size · max DD · worst day. Paired Δ vs TODAY on today's set: 2025 / 2026 / 2021–24, w/o best-3 Δ, day-block bootstrap P(Δ ≤ 0) on 2021–24, giants (today ≥ +30) kept. Real fills re-walked on their own 1m paths (information only).

## Pass rule (frozen — same as the 12-18 trail-cap study)
CANDIDATE only if ALL: Δ > 0 in 2025 AND 2026 AND 2021–24 · Δ without the 3 best-Δ rows > 0 in both eras · 2021–24 bootstrap p ≤ 0.10 · giants ≥ +30 keep ≥ 90 % (pooled) · DCR not lower than today in either era · ≥ 8 affected rows in 2021–24 (else NOT TESTABLE). Otherwise: today's exit stays (the falling line is by design, DL 677). A candidate goes to the operator with a 30–50 % haircut and a revert gate — no change without OK.
