# EXH measured from the TOP of the spike — pre-registered 2026-12-24, before computing

Operator: "maybe EXH should look the top instead the low? focus on theory of whats the trade about".
Prior: EXH thesis-invalidation exits on a CLOSE above the signal bar's high (DL 753: −0.02 / fill) · late entry vs the 24 h high (DL 757, refuted) · stop above vs below the top as an entry filter (this day's EXH_FLOOR read: no effect). New: the stop PLACED at the top, and the entry moved toward the top.

**Theory.** EXH shorts a spike whose buyers ran out. The top is where the last buyers paid; the idea is wrong only when price makes a NEW top. Today's stop (1.5 × ATR, max 6 %) ignores where the top is, so it can fire on a bounce that never reaches it.
**Top** = highest high of the 96 closed 15m candles before the entry; stop line = top × 1.01, never nearer than 2 %.

**Cells (TP 6 %, 24 h, one position per coin, X 0.609375 at today's size).**
- A1 stop at the line, same size. A2 same, size scaled so one stop costs what today's stop costs (≤ today's size).
- B1 stop = the nearer of today's stop and the line. 
- C1 no market entry: a sell order halfway between the signal price and the top, valid 4 h; stop at the line; size by equal stop cost as A2. C2 same entry, today's stop % from the fill, today's size.
**Bar.** Backtest %/day up, max DD not deeper by > 1 pt, better in ≥ 5 of 6 half-years, day-clustered P(Δ > 0) ≥ 0.95, B28 not worse. Five cells: a lone marginal pass is luck-sized.
**Description.** Of today's stop-outs: how many happened without a new top, and how many of those later reached the target before a new top.
Limits: 1m bars, stop first on a shared bar, no funding, a limit counts as filled only when price trades above it.

## Addendum 1 — written AFTER the first run (post-hoc, stated as such)
First run: A1 raised %/day but deepened the max DD, so it fails its bar as written. Two questions before reading it: is it the TOP or just a WIDER stop, and what is left at the same drawdown? Added: A1 with the line capped at 10 / 12 / 15 %; controls = own stop × 1.5 / × 2, fixed 8 / 10 / 12 %; every cell also at the one constant size that gives today's max DD. Fee fix: TP cost 0.065 (0.16 used by mistake in run 1). The number of cells is now 14; read with that in mind.
