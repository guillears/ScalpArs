## Check 1 — 2026-11-28 13:34 UTC (window 12:50 → 13:34, covers the deploy)
- 🟢 Deploy restarted cleanly: "Application startup complete" 12:57:45 UTC (new process); bot alive, last log 13:34:21, scans every ~40 s.
- 🟢 0 ERROR / Traceback / exception lines.
- ⚪ Trades: 0 opened, 0 closed. One position already open (SKYUSDT — the WS tracker reconnected for it once, REST price fallback; normal after a restart).
- ⚪ WILLY_HT / WILLY: no setups this window (17 FRENZY coins flagged, no red-candle entry).
- ⚪ EXHAUSTION: 2 signals, both blocked (ACE vol-decay, SKYAI no spot). DIST / FLATBASE: nothing.
- ⚪ New behaviours (one-sided price check · funding exemption · EXEC_ rows): not triggered yet (no FRENZY entry reached the order).
- 🟡 1× IP weight high → a market refresh deferred (normal throttling, no 418 / 429).
## Check 2 — 2026-11-28 14:34 UTC (window 13:29 → 14:34)
- 🟢 Bot alive (last log 14:34:24), same process since the 12:57 restart, scans running.
- 🟢 0 errors · 0 warnings.
- ⚪ Trades: 0 opened, 0 closed (SKYUSDT still held).
- ⚪ WILLY_HT / WILLY: no setups.
- ⚪ Shorts: EXH 2 blocked (SKY pair held · LAB no spot) · DIST 1 blocked (SAGA not a volume-spike-wick candle).
- ⚪ New behaviours: not triggered yet.
- 🟢 No rate-limit warnings.
## Check 3 — 2026-11-28 15:34 UTC (window 14:29 → 15:34)
- 🟢 Bot alive (last log 15:34:07), same process, scans running.
- 🟢 0 errors. 2× price-feed websocket reconnect (normal).
- ⚪ Trades: 0 opened, 0 closed (SKYUSDT still held).
- ⚪ WILLY_HT / WILLY: no setups.
- ⚪ Shorts: DIST 2 blocked (XPIN, BULLA — no volume-spike red candle) · EXH 1 new blocked (LAB no spot, again).
- ⚪ New behaviours: not triggered yet. No rate-limit warnings.
## Check 4 — 2026-11-28 16:34 UTC (window 15:29 → 16:34)
- 🟢 Bot alive (last log 16:34:01), same process, scans running. 0 errors, 0 warnings, no rate limits.
- ⚪ Trades: 0 opened, 0 closed (SKYUSDT still held).
- ⚪ WILLY_HT / WILLY: no setups. New spike on PARTI 15:50 UTC — too little 24 h volume (EXH / DIST blocked it VOL24_LOW; not on the FRENZY flagged list), so no WILLY watch.
- ⚪ Shorts: DIST 4 blocked (COLLECT, ROBO, XPIN no volume-spike red candle · PARTI low volume) · EXH 2 blocked (COLLECT no spot · PARTI low volume).
- ⚪ New behaviours: not triggered yet.
## Check 5 — 2026-11-28 17:34 UTC (window 16:29 → 17:34)
- 🟢 Bot alive (last log 17:34:29), same process. 0 errors, no rate limits.
- 🟢 Trade CLOSED: EXHAUSTION_SHORT SKYUSDT hit its take profit 17:02 UTC → +6.94 % · +$263.02 (resting TP filled, paper).
- 🟡 Right after that close the balance sync corrected an in-memory drift of −$1,034.88 (memory 5,400.46 → database 6,435.34). Auto-corrected by design; likely the closed position's margin not yet returned in memory — watch whether it repeats.
- ⚪ 0 opened. WILLY_HT / WILLY: no setups (new FRENZY spike on RIF 16:45 UTC — tracked, no red-candle entry yet).
- ⚪ Shorts: EXH 5 blocked (O ×2, LAB, ELSA no spot · HEI low volume). DIST nothing.
- ⚪ New behaviours: not triggered yet.
## Check 6 — 2026-11-28 18:34 UTC (window 17:29 → 18:34)
- 🟢 Bot alive (last log 18:34:02), same process. 0 errors, no rate limits; 2 price-feed reconnects (normal). No repeat of the balance correction.
- ⚪ Trades: 0 opened, 0 closed. No open positions.
- ⚪ WILLY / WILLY_HT: RIF (spike 16:45) and PARTI (15:50) joined the FRENZY read late — they qualified on volume 11 and 25 five-minute bars after their spikes, past WILLY's 3-bar window → no entry by design (a late join is never chased).
- ⚪ Shorts: EXH 4 blocked (HEI ×2 and COOKIE low volume · RIF volume not decaying). DIST nothing.
- ⚪ New behaviours: not triggered yet.
## Check 7 — 2026-11-28 19:34 UTC (window 18:29 → 19:34)
- 🟢 Bot alive (last log 19:34:23), same process. 0 errors, 0 warnings, no rate limits.
- ⚪ Trades: 0 opened, 0 closed. No open positions.
- 🎲 WILLY_HT: 1 setup, MMT 18:55 UTC (turnover 2.84× market cap) — refused by FAILED_SPIKE (price 0.03 % below the spike's average) AND NEAR_HIGH (0.74 % below the high). Checked against Binance candles: consistent, not a bug (the engine VWAP reproduces exactly at 0.13384 from the 18:45 + 18:50 candles) — the spike was a slow grind whose average sits under 1 % below the high, so both filters judged the same small pullback; the FAILED_SPIKE margin was only 0.03 %. After the refusal MMT fell to a low of −2.9 % in the 19:20 candle (−4 stop not hit by 19:25) and had not reached +6: no outcome yet.
- ⚪ Plain WILLY on MMT: turnover R 2.84 ≥ 1 → routed to HT as designed.
- ⚪ Shorts: DIST 1 blocked (COOKIE, not a volume-spike red candle) · EXH 2 blocked (RIF volume decay · COOKIE low volume). New FRENZY spikes: MMT 18:50, GRVT 19:25.
- ⚪ New behaviours: not triggered yet (no DISLOC / FUNDING / EXEC row).
## Check 8 — 2026-11-28 20:34 UTC (window 19:29 → 20:34)
- 🟢 Bot alive (last log 20:34:01), same process. 0 errors, no rate limits; 1 price-feed reconnect (normal).
- ⚪ Trades: 0 opened, 0 closed. No open positions.
- ⚪ WILLY / WILLY_HT: no setups. New FRENZY spikes GRVT 19:25 and WCT 20:10 — low 24 h volume.
- ⚪ Shorts (since 19:45): DIST 2 blocked (GRVT, WCT low volume) · EXH 4 blocked (CVC, WCT low volume · GRVT no spot ×2).
- ⚪ New behaviours: not triggered yet.
## Check 9 — 2026-11-28 21:34 UTC (window 20:29 → 21:34)
- 🟢 Bot alive (last log 21:34:19), same process. 0 errors, 0 warnings, no rate limits.
- ⚪ Trades: 0 opened, 0 closed. No open positions.
- ⚪ WILLY / WILLY_HT: no setups.
- ⚪ Shorts (new this hour): DIST 1 blocked (WCT no volume-spike red candle) · EXH 2 blocked (PARTI volume not decaying · WCT low volume).
- ⚪ New behaviours: not triggered yet.
## Check 10 — 2026-11-28 22:34 UTC (window 21:29 → 22:34)
- 🟢 Bot alive (last log 22:34:30), same process. 0 errors, 3 price-feed reconnects, no rate limits.
- ⚪ 0 opened, 0 closed. WILLY_HT: no setup. Plain WILLY: OP 22:15 refused (WILLY_GAP + FAILED_SPIKE); WCT joined late (18 bars) → no entry.
- ⚪ Shorts: all blocked. New behaviours: not triggered.

## 10-hour summary (12:50 → 22:35 UTC, recomputed on the full log: 29,152 lines)
- 🟢 1 restart (the deploy, 12:57:45) · 496 scans · 0 errors · 17 warnings (10 feed closes; the rest single events) · 1 Binance-weight deferral, no 418 / 429.
- 🟢 Closed 1: EXHAUSTION_SHORT SKY TP +6.94 % / +$263.02. Opened 0.
- 🎲 WILLY_HT 1 setup (MMT 18:55) refused FAILED_SPIKE + NEAR_HIGH; Binance 1m: would have hit the −4 stop at 19:33 (low −8.45 %, best +0.97 %) → good refusal. Plain WILLY 1 refused (OP).
- ⚪ Shorts: 44 signals blocked (DIST not-VSW 13, low volume 4, RSI1h 1 · EXH no spot 11, low volume 9, vol decay 4, spot share 1, pair held 1). FLATBASE: 1 skipped (TLM, near base).
- ⚪ One-sided price check / funding exemption / EXEC_ rows: 0 fires → UNTESTED live.
- 🟡 BALANCE_SYNC −$1,034.88 once, at the SKY close; cause not investigated.

### Corrections to earlier statements
- "Flat book" (checks 6, 7, 8, 9) and "no open positions": inferred from no open / close lines, not read from the book.
- The helper did not match FLATBASE "SKIPPED" lines, so "FLATBASE: nothing" in check 1 (and silence later) was unproven.
- Check 4 "PARTI too small for FRENZY", check 6 "qualified on volume … by design", check 8 "low volume": inferred. WILLY later judged PARTI and WCT as flagged; the late-join cause is not known.
- WILLY_HT refusals since the last fill: NEAR_HIGH is 4 (5 with MMT), not 6; with BURST 1 that is 5 before today, not "about 7". DL 660 carries the wrong 6. "≈ 15" FAILED_SPIKE is right (15, + MMT jointly).
- Funding exemption rested on "≈ +2 % per trade" (37 re-walked fills, 19 of which FAILED_SPIKE refuses; the fills that pass today's filters are 21 · +3.67, in-sample — DL 664). The 2-year backtest reads −0.02 %, where the trade is not worth the ≈ 0.1 % payment. (An earlier version of this line also used 62 fills · +0.35 %, which include fills today's filters refuse — not comparable, withdrawn.)
- Price-check study: the 6 cheaper aborts include 1 plain WILLY with an estimated target, and 8 of 13 moves sit near the rebuild error; DL 660 says "fails the bar", shipped as an override.

### To decide
1. Late joins: 47 episodes got "no entry A" (joined late) vs 51 armed since 11-21 02:31 — about half. Not proven a bug (restarts explain some); the strongest lead on missing HT trades. Investigate?
2. Keep or undo the funding exemption, given the weaker basis.
3. Correct DL 660 (NEAR_HIGH 6 → 4).

### Outcome (2026-11-29, DL 663)
- Late joins: no bug found. 42 of 47 were under the $20M volume floor at the spike (21 were read on the bar they crossed it; 21 surfaced on a restart's first pass, 20 of them still under it), 5 were re-logged after a restart. DL 366 had partly answered it (4–12 bars late, 10 of the 42; plain-WILLY exit). The "strongest lead" line above is withdrawn.
- Funding exemption switched off. DL 660 count corrected.
