# ENCORE trail CAP — should the 5 × ATR(1h) trail distance be bounded on high-ATR coins? (PREREG, 2026-12-18, written and saved BEFORE any cap-cell number is computed)

**Operator:** "the 5×ATR trail shouldn't depend on the ATR level? you checked that for different ATR sizes?" → "yes pre-register and run it, theory first". Research only — no bot code / config change.

## Prior-study check (what was already tested)

| DL | date | tested | verdict | exit era |
|---|---|---|---|---|
| 677 | 12-01 | 5 × ATR vs 3 × ATR / fixed 20 % / 30 % trails REPLACING the ATR trail, 12 profit locks | 5 × ATR kept | pre-fade exit |
| 681 | 12-01 | profit locks from +10 / 15 / 20 / 30 | none pass (ENCORE_LOCK observe) | pre-fade |
| 689 | 12-03 | ratchet ("line cannot fall"), frozen entry ATR; buyers-fade @30 armed | ratchet / frozen fail; fade armed | today's |
| 776 | 12-17 | locks armed at +3 / 5 / 7; fade arm +10 / 15 / 20 | all fail | today's |
| 777 | 12-18 | trail on closes, 3 / 4 / 6 / 7 × ATR on EVERY trade, TP, spike limits, BTC shock (17 cells) | all fail; caps cut the giants in 2026 | today's |

**Genuinely NEW here:** a CAP on the trail distance, active only where 5 × ATR is wider than the cap — trail line = running best − min(5 × ATR(1h), cap % × running best). Calm / mid coins are unchanged by construction; DL 777's K3/K4 moved every trade. No re-open trigger of DL 777 has fired (its trigger is ≥ 5 real wick round trips; INIT = 1) — this is a different mechanism, not a repeat.

## Motivating read (post hoc — disclosed)
Before this PREREG the main agent looked at today's 158-trade set (2025–26 109 / 2021–24 49; one-per-coin, R ≥ 1, CHURN skip): coins with 1h ATR at entry > 5.8 % have the trail ≈ 30–38 % below the best, so the −10 stop decides ≈ 70 % of them (calm ≤ 4.2 %: stop 29 %, trail 64 %); on those high-ATR trades 3–4 × ATR beat today in 2025–26 (+8.4 / +8.7 vs +6.7) but 2021–24 has only ≈ 4 such trades. That read is IN-SAMPLE on 2025–26 and suggested the question; it is not evidence. The ATR tercile cuts below (4.23 / 5.83 %) come from it and are frozen.

## Theory
- **For a cap:** a trail is meant to give back a bounded share of a run. 5 × ATR(1h) scales with volatility, so on a coin with ATR 6–8 % the trail sits 30–40 % under the best: it cannot become the active exit until the best is ≈ +25–35 %, the −10 stop is the real exit, and a +20 % run can go back to −10 (INIT 12-18: ATR ≈ 5.4 % → trail ≈ 27 % under the best; sold +2.4 after a +24.8 best). A cap (e.g. 20 % of the best) lets the trail lock profit earlier on exactly those coins.
- **Counter-theory:** high ATR is where the giants live (BR / FHE / POWER / AKE). Their pullbacks are proportional to their volatility; a cap at 15–25 % of the best sells them on a normal retrace and misses the +100–260 % legs. DL 777 showed tighter trails cut those giants in 2026.
- **Predictions (if the theory is right):** ① the gain is concentrated in the high-ATR tercile (> 5.83 %), ≈ 0 in the calm tercile; ② giants (today ≥ +30) are mostly kept (a giant's pullbacks stay inside the cap once the best is high, because the cap is a % of the best, which grows); ③ looser caps (25 / 30) affect fewer trades with smaller Δ, tighter caps (15) more trades and more giant risk.

## Method (frozen)
- **Rows:** the DL 776 / 777 set — ENCORE_CRASH ≥ $130M UP10 re-buys (710 walked rows), live rule R ≥ 1 and CHURN skip; eras 2025–26 (design; 2025 and 2026 read apart) and 2021–24 (unseen). Machinery = scripts/ENCORE_EXIT_SEARCH_2026-12-18.py walk() (today's exit: −10 net stop, 5 × ATR(1h) trail on the running best HIGH of earlier minutes, ATR re-measured hourly from closed hours, buyers-fade @30 → next 1m open, 120 h; entry next 1m open × 1.001, exit × 0.999, taker 0.05 % each leg, real funding).
- **Parity first:** the uncapped cell computed in the new script must equal the exit-search TODAY (walk.pkl) and enc_walk FADE to max |Δ| < 0.0001 on all 710 rows before any cap cell is read. Fail → stop.
- **Cells (frozen, 4):** CAP15, CAP20, CAP25, CAP30 — line = max(running best − min(5 × ATR, cap/100 × running best), −10 net stop line). Where ATR is undefined the line is the stop (as today). The buyers-fade signal, the stop and 120 h are unchanged. Booking at min(line, open) on the touch bar, as today.
- **Affected rows:** the cap line is strictly above today's line on at least one bar up to and including the cell's exit bar (the cap binds while held). Also reported: rows whose booked result changes.
- **Reads per cell × era:** N affected · WR · avg % · avg without best 3 · median · giants (today ≥ +30) kept (cell ≥ +30 on the same trade) · %/day (one size X = 0.5 × 0.24375 × 5, every calendar day) · max DD · worst day — on each cell's OWN one-position-per-coin set (rebuilt with its own hold times). Paired Δ vs TODAY on TODAY's one-per-coin set (the DL 776 / 777 convention), winsorised ± 100. By ATR tercile at entry (ATR(1h) at the entry minute ÷ entry price; cuts 4.23 / 5.83 % fixed): N · affected · paired Δ per era.
- **Null:** 2021–24 day-block bootstrap (4,000, seed 1218), studentised max-null over the 4 cells.
- **Real fills:** the 5 real ENCORE_LONG fills (exports_archive/scalpars_orders_paper_2026-12-18_12-18-45.csv) re-walked on their own Binance 1m paths at the real entry price, per cell — information only, never decides.

## PASS (frozen, same bar as DL 776 / 777 plus the right-tail leg)
A cell passes only if ALL: ① paired Δ vs TODAY > 0 in 2025, in 2026 AND in 2021–24 · ② Δ > 0 without its best 3 rows in 2025–26 and in 2021–24 · ③ 2021–24 studentised max-null p ≤ 0.10 · ④ giants (today ≥ +30) kept ≥ 90 %, pooled over both eras (per era shown).
**Power caveat stated up front:** 2021–24 has few high-ATR trades, so the out-of-sample leg may be underpowered. If a cell affects fewer than **8** rows of 2021–24 (today's set), its verdict is **NOT TESTABLE** (not a pass), whatever ①–④ say.
**No widening:** 2021–24 stays the DL 776 / 777 rows; no extra OOS rows (e.g. lower volume floor) are added — decided here, before any number. Nothing is added after seeing results.
**Outcome:** PASS → OBSERVE candidate for the operator (no change without them) · else NO CHANGE (the 5 × ATR trail stays uncapped).
