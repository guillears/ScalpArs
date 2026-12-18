# ENCORE "press the winner" (add to an early-strong re-buy) — PRE-REGISTRATION (2026-12-18)

Written and saved BEFORE any cell result was computed. Script: scripts/ENCORE_PRESS_WINNER_2026-12-18.py · cache: reports/ENCORE_PRESS_WINNER_2026-12-18_data/ · report: reports/ENCORE_PRESS_WINNER_2026-12-18.md. Research only: no bot / config change.

## Question (operator: "yes pre-register and run it, theory first")
The W/L audit (reports/ENCORE_WL_AUDIT_2026-12-18.md §E) found that ENCORE fills more than +10 % up 1 h after entry became giants (net ≥ +30) 62 % of the time in 2025–26 (13 fills) vs 8 % when ≤ 0 (38 fills). Cutting early losers failed (T1_0 … T4_0). Does ADDING a second ticket to an early-strong ENCORE trade earn money, out of sample, beyond what simply more size or an add at a random time would earn?

## ⚠ In-sample disclosure
The +10 % / 1 h checkpoint was SEEN on 2025–26 (the audit's checkpoint table) before this pre-registration. 2025–26 is therefore in-sample for A1_10 (and partly for its neighbours A2_10 / A1_5 / A30_10, which were in the same table). Only 2021–24 (≥ $130M) and the ENCORE_LOW universe ($80–130M, both eras; never looked at for this checkpoint) are unseen. 2021–24 ≥ $130M had only 3 fills above +10 % at 1 h → the frozen "< 8 fires = NOT TESTABLE" rule will very likely make the primary OOS leg untestable; that is stated now, not discovered later.

## Prior-study check (CLAUDE_ARCHIVE/DECISION_LOG.md + reports/ grep: pyramid / add-on / scale-in / add leg / top-up)
| DL / file | date | what was tested | verdict | relevance |
|---|---|---|---|---|
| DL 313 · reports/AVERAGE_DOWN_2026-10-19.md | 10-19 | Averaging DOWN (add to a LOSER) on every sleeve; WILLY AD1 = 1× add at net −2 | No sleeve earns it; WILLY AD1 observe-only shadow line | Opposite side (adds to losers); machinery idea re-used: add leg judged ALONE, % of the base notional |
| reports/FRENZY_REALFILLS_EXIT_RUNNER_2026-10-19.md (Part C) | 10-19 | FRENZY "scale-in" starter at the 70× bar before the 100× bar | LODO −0.77 %/fill → refuted | Different sleeve, add BEFORE the main leg |
| reports/ML_PYRAMID_2026-11-11_rows.csv | 11-11 | Momentum-long add at +0.5 / +0.75 (rows file only; no DL entry / report found) | not logged | Different sleeve; no verdict to cite |
| DL 324 | 10-20 | Manual "➕ Add to an open position" button (execution feature) | built (manual only) | Not a rule; no evidence |
| DL 668 / 677 / 680 / 681 / 689 / 776 / 777 / 778 | 11-29 → 12-18 | HT_ENCORE line, ENCORE_LONG build, LOW line, LOCK, buyers-fade, earlier lock / fade arm, 17-cell exit search, squeeze exit | All are re-ENTRY (a new trade after HT sold) or EXIT studies | NONE tested adding to an OPEN ENCORE trade |
| ENCORE_WL_AUDIT 12-18 §E | 12-18 | Early checkpoints + 4 time-stop exits | time-stops fail; "press the winner" named, not tested | This study |
**Genuinely new:** an add-on to a WINNING open ENCORE trade (pyramid). Never tested on any sleeve with a verdict. Note: the operator dislikes HALF-SELLING (partial exits); that is not what this is — this adds; every exit stays whole-trade (the add leg leaves on the trade's own exit or its own −10 stop).

## Theory (first)
- **For:** a re-buy that is already > +10 % one hour later has shown that the second leg is real — demand absorbed the HT sellers and late shorts are being forced. ENCORE's money is all in the right tail (giants); adding at that moment raises exposure exactly where the tail lives, and the audit shows the tail is concentrated there (62 % vs 8 %).
- **Against:** +10 % at 1 h is often the squeeze top (INIT 12-18: +24.9 % in one 1m short squeeze, back under the pre-spike level in 3 min). The add enters at a worse price, its own −10 stop is closer to the trail line, and the shared 5 × ATR trail (often 20–30 % wide) means many adds are stopped at −10 on a round trip the base survives near break-even — adding converts round trips into bigger losses.
- **Predictions (must all hold for the "for" theory):** ① the ADD LEG ALONE has positive expectancy in every era; ② it beats an add at a RANDOM time on the same trades (selection, not just more size); ③ it beats simply a bigger base ticket with the same total added $ on %/day and max DD.

## Data / cohort (frozen)
- Machinery: scripts/ENCORE_EXIT_SEARCH_2026-12-18.py — build() walk (today's exit: −10 net stop, 5 × ATR(1h) trail on the running best high, buyers-fade armed at +30 on 15m closes, 120 h), one() one-position-per-coin, path() for %/day and max DD at XSIZE = 0.5 × 0.24375 × 5. Booking: exit price × 0.999, taker 0.05 % both legs, real funding, signals sell at the next 1m open; entry = next 1m open × 1.001.
- Cohort = the W/L audit's set: ≥ $130M UP10 re-buys, R ≥ 1, CHURN skip, MARKET_CRASH rows removed (enc_walk.pkl crash flag), one-per-coin on today's exit → expected **2025–26 106 · 2021–24 45** (stated N will be printed; parity gate: today's exit re-walked vs walk.pkl TODAY max |Δ| < 0.01, else STOP).
- **Second out-of-sample set (decided now, never added after results): ENCORE_LOW** = enc_{DEV,OOS}_B UP10 rows with usd24 in [$80M, $130M), walked with the identical code, the same R ≥ 1, CHURN (taker24h / vol24_7d computed exactly as ENCORE_CRASH_2026-12-09_walk.py), MARKET_CRASH removal (same services/market_crash state on macro.pkl) and one-per-coin. Read for both eras.

## Cells (frozen, 4)
ADD one extra ticket (1 × the base notional → exposure doubles) at the NEXT 1m open after the checkpoint if, at the checkpoint, the trade is still open (no stop / trail touch and no buyers-fade signal on any bar up to and including the checkpoint bar) and its net (mark = close of the last 1m bar ending AT the checkpoint, sale fees + funding included, exactly the audit's mark) ≥ the threshold:
| cell | checkpoint | threshold |
|---|---|---|
| A1_10 | 60 min | ≥ +10 % |
| A2_10 | 120 min | ≥ +10 % |
| A1_5 | 60 min | ≥ +5 % |
| A30_10 | 30 min | ≥ +10 % |
**Add leg exit:** the trade's own line (the same 5 × ATR(1h) trail on the running best high since the ORIGINAL entry, floored at the base −10 stop), the same buyers-fade signal and the same 120 h end from the ORIGINAL entry — plus the add leg's OWN −10 net stop from the add price (line = max(trade line, add stop)); whichever comes first for that leg. Add fill = next open × 1.001; sale × 0.999; taker 0.05 % both legs; real funding while the add is held. The add leg can never outlive the base (its line is ≥ the base line), so one-per-coin occupancy is unchanged.
**Add-leg P&L** = % of its own notional (= % of the base ticket, same notional). Combined trade = base + add (in base-ticket %); combined Δ vs today = the add leg (0 when it does not fire).

## Controls (frozen)
- **(i) RANDOM-ADD:** the SAME trade set, add at a uniformly random minute m ∈ [30, 120] (integer) regardless of P&L, if the trade is still open at minute m (same "still open" test), same add-leg exit / booking; 1,000 draws (seed 1218). Statistic = add-leg average per fire. A cell must beat the random-add distribution's 90th percentile in BOTH 2025–26 and 2021–24 (era must have ≥ 8 fires, else that leg is NOT TESTABLE).
- **(ii) BIGGER BASE:** every trade in the era at size k = 1 + fires / N (same total added notional, spread over all trades) → the cell must beat it on %/day AND max DD (max DD less negative or equal) in BOTH eras, combined path at XSIZE (each leg booked on its own exit day).

## PASS (frozen; all must hold)
1. Add-leg paired gain (Δ mean over the era's trades, winsorised ± 100) > 0 in 2025, in 2026 AND in 2021–24.
2. > 0 without the best 3 trades (top-3 Δ removed) in 2025–26 AND 2021–24.
3. 2021–24 day-bootstrap STUDENTISED max-null p ≤ 0.10 over the 4 cells (4,000 resamples of entry days, seed 1218; the exit-search code).
4. Beats both controls (above).
5. Combined max DD (2025–26 and 2021–24) not worse than today's max DD × 1.5.
6. **≥ 8 fires in 2021–24 (≥ $130M)** — else the cell is **NOT TESTABLE** on that era and cannot PASS.
7. **ENCORE_LOW confirmation:** the cell's add-leg Δ > 0 on LOW 2025–26 AND LOW 2021–24 (each era with ≥ 8 fires; an era with < 8 fires is stated NOT TESTABLE and does not veto, but at least one LOW era must be testable and positive).
**Pre-registered fallback read (if 6 makes every cell NOT TESTABLE):** the pooled UNSEEN set = 2021–24 ≥ $130M ∪ LOW 2021–24 ∪ LOW 2025–26 (LOW 2025–26 is unseen coins but the same calendar period — disclosed). Per cell: fires, add-leg avg / WR, Δ mean, w/o best 3, day-bootstrap studentised max-null p over the 4 cells, random-add 90th pct on the same pool. If a cell has ≥ 8 fires there AND Δ > 0 AND w/o best 3 > 0 AND p ≤ 0.10 AND beats random-add → **OBSERVE CANDIDATE** (a forward observe line for the operator to decide; never an arm). Otherwise **NO CHANGE**.
Any PASS → observe candidate for the operator (30–50 % haircut on 2025–26 numbers); else NO CHANGE.

## Also shown (information only)
Per cell per era: fires, add-leg WR / avg / w/o best 3, combined Δ, %/day and max DD at XSIZE, giants (today ≥ +30) among the fires and the add leg on them, add legs stopped at their own −10. The 5 real ENCORE fills (exports_archive/scalpars_orders_paper_2026-12-18_12-18-45.csv, ENCORE_LONG; fapi 1m at the real entry price): base walk vs booked and each cell's add leg. Sizing note: at 0.5 × 5× one ENCORE ticket ≈ 61 % of the account notional; an add makes ≈ 122 %, a −10 add stop ≈ another 6 % of the account.

## Look-ahead guard (frozen)
The decision at checkpoint tm uses only bars closed at t_entry + tm (bar index tm − 1 from the entry bar, which opens at the entry minute); the add fills at the open of bar tm. A stop / trail touch or a fade signal on any bar ≤ tm − 1 means the trade is not open → no add.
