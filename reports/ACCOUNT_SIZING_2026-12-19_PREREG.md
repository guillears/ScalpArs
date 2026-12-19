# Whole-account sizing with the DIST trail at HT size — PRE-REGISTRATION (2026-12-19, before computing)

**Ask (operator, 12-19):** "yes run the whole account sizing study" — after the −23.8 % day (12-19) and the DL 792 DIST trail at 0.75 × 8×, to decide EXH's setup on the whole account.

**Prior:** DL 784 (12-18): combined backtest book at today's sizes, worst day −36 % (1.8 × the −20 % budget) → "size the account so the combined worst day ≤ −20 % (≈ 0.55 × all, or trim the clustering sleeves)". New here: DIST on the trail at HT size (DL 792), EXH on today's-stack 1m walks (1,649 fills, was the older exh_combo file), EXH TP variants, and the batch book.

## Book
- **Sleeves:** HT (crash-guarded G-rebuild) · WILLY · ENCORE (DL 784 files) · EXH (today's stack, 1m walk, TP cap variants) · DIST (today's stack, 1m walk, DL 792 trail).
- **Window:** 2025-02-03 → 2026-11-13. Live 4-position book (a fill opened while 4 are open is skipped) and uncapped. Daily compound over every calendar day.
- **Flatbase** has no per-fill backtest file (as in DL 784) → left out of the backtest book, in the batch book.
- **Batch book:** 11-18 → 12-19 on today's filters, same variants.

## Options (frozen)
| id | EXH | DIST | others |
|---|---|---|---|
| A (today after DL 792) | TP 7 · 0.5 × 5× | trail · 0.75 × 8× | today's sizes |
| B | TP 5 · 0.5 × 5× | trail · 0.75 × 8× | today's |
| C | TP 7 · 0.75 × 5× | trail · 0.75 × 8× | today's |
| D | TP 5 · 0.75 × 5× | trail · 0.75 × 8× | today's |
| E | TP 7 · 0.25 × 5× (half) | trail · 0.75 × 8× | today's |
| F (before DL 792) | TP 7 · 0.5 × 5× | Exit B · 0.5 × 5× | today's |

For each option:
- %/day · max DD · worst day at the listed sizes;
- the single multiplier K on EVERY size that brings the book's worst day to −20 % (K searched 0.05 … 2), and the %/day / max DD at that K.

## Decision rule
- The recommended option = the highest %/day at its −20 % K on the backtest 4-position book.
- An option within 0.05 %/day of the best counts as a tie → the one with the smaller max DD at K wins.
- The batch book is shown beside it; in-sample (several filters were built on it), so it never decides alone.
- The K itself is the account-level size recommendation (all sleeves × K); the operator decides.
