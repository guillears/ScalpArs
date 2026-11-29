## Check 1 — 2026-11-29 00:56 UTC (23:51 → 00:56)
- 🟢 Read: alive, last log 00:56:40. Two restarts, both clean ("startup complete" 00:10:55 = eec0e850, 00:35:52 = 3e56d1ba), about 13 s each.
- 🟢 Read: 0 errors. 1 price-feed close. 3 market-refresh (MKT_UP4H) skips on request weight 835–1,081; no 418 / 429.
- ⚪ Read: no open / close line. Open positions were not read (no line shows them).
- ⚪ WILLY_HT: no setup. Late joins: XAI (spike 22:20) and GRVT (19:25), both logged 00:11, right after the first restart.
- ⚪ Shorts: 6 EXH / DIST signals, all blocked (volume, RSI1h, vol decay, no VSW). FLATBASE LAB: S4 signal 0.03445, waiting ≤ 24 h for a 4-h close below.
- ⚪ New behaviours: none fired; no FUNDING_GUARD line on a FRENZY long. The exemption reading off in the live bot was not checked (no line shows it).
## Check 2 — 2026-11-29 01:56 UTC (00:51 → 01:56)
- 🟢 Read: alive, last log 01:56:40, same process since 00:35:52. 0 errors, 0 warnings, no rate limits.
- ⚪ Read: no open / close line (open positions not read). WILLY / WILLY_HT: no setup, no late join.
- ⚪ Shorts: 6 EXH / DIST signals, all blocked (DIST: RSI1h 1, position change 1, no VSW 2 · EXH: vol decay 1, low volume 1). FLATBASE: no line (LAB's confirm wait not re-logged).
- ⚪ New behaviours: none fired.
## Check 3 — 2026-11-29 02:56 UTC (01:51 → 02:56)
- 🟢 Read: alive, last log 02:56:46, same process since 00:35:52. 0 errors, 0 warnings, no rate limits.
- ⚪ Read: no open / close line (open positions not read). WILLY / WILLY_HT: no setup, no late join.
- ⚪ Shorts: 3 signals, all blocked (EXH vol decay 2: CFG, THE · DIST no VSW 1: THE). FLATBASE: no line.
- ⚪ New behaviours: none fired.
## Check 4 — 2026-11-29 03:56 UTC (02:51 → 03:56)
- 🟢 Read: alive, last log 03:56:44, same process since 00:35:52. 0 errors, 0 warnings, no rate limits.
- ⚪ Read: no open / close line (open positions not read). WILLY / WILLY_HT: no line, no late join. PEOPLE spiked 02:45; EXH blocked it on low 24 h volume at 03:30 (why WILLY logged nothing: not read; volume is the likely reason).
- ⚪ Shorts: 8 signals, all blocked (DIST no VSW 4: MMT, PARTI, PEOPLE, SKY · low volume 1: AIOT · EXH low volume 2: PEOPLE, HEI · no spot 1: AIOT). FLATBASE: no line.
- ⚪ New behaviours: none fired.
## Check 5 — 2026-11-29 04:56 UTC (03:51 → 04:56)
- 🟢 Read: alive, last log 04:56:38, same process since 00:35:52. 0 errors, no rate limits.
- 🟢 Read: OPENED 1 — EXHAUSTION_SHORT MMT 04:15:25, $784.31 × 5 ($3,922 notional, full size), TP 7.00 % / SL 4.47 %, total entry cost vs decision 0.29 %. 0 closes.
- 🟢 Read: the portfolio line before that open shows Margin 0.00 → the bot's book was flat at 04:15 UTC.
- 🟢 BALANCE_SYNC 784.31 = exactly MMT's margin. This corrects round 1: yesterday's "−1,034.88" at the SKY close = its $263.02 profit + $771.86, the size of its margin by subtraction (inferred; the open is read). Looks like routine book-keeping around an open / close, not a fault.
- ⚪ WILLY / WILLY_HT: no line, no late join. FLATBASE: WCT S4 signal 0.02701 → confirm wait ≤ 24 h; OP shadow only (turnover 0.28×); 6 coins under $20M.
- ⚪ Shorts blocked: DIST 2 (PARTI no VSW, TAG position change), EXH 1 (TAG no spot). New behaviours: none fired.
## Check 6 — 2026-11-29 05:56 UTC (04:51 → 05:56)
- 🟢 Read: alive, last log 05:56:38, same process since 00:35:52. 0 errors, 0 warnings, no rate limits.
- ⚪ Read: no open / close line; no close line for the MMT short (opened 04:15).
- 🎲 WILLY_HT: 2 setups, both refused by FAILED_SPIKE — PORTAL 05:15 (vs_vwap −0.37, shallow band) and THE 05:50 (−1.23, deep). Plain WILLY routed both to HT (turnover 7.29 / 6.06).
- ⚪ If taken (1m path, my estimate): no outcome yet — PORTAL best +1.7 / worst −2.6 after 42 min; THE best +1.5 / worst −0.8 after 7 min. Re-check next hour.
- ⚪ Shorts: 1 blocked (EXH XAI low volume). New FRENZY spikes: PORTAL 05:05, THE 05:45. No late join; FLATBASE no line. New behaviours: none fired.
## Check 7 — 2026-11-29 06:56 UTC (05:51 → 06:56)
- 🟢 Read: alive, last log 06:56:48, same process since 00:35:52. 0 errors, 2 price-feed closes, no rate limits.
- ⚪ Read: no open / close line; no close logged for the MMT short. WILLY / WILLY_HT: no new setup, no late join.
- 🎲 Earlier FAILED_SPIKE refusals, my 1m estimate: PORTAL (−0.37) would have STOPPED 06:21; THE (−1.23) would have hit TP +6 at 06:06 → 1 loser avoided, 1 winner missed (≈ +2 points net cost). N 2.
- ⚪ Shorts: 8 signals, all blocked (DIST no VSW 4: MANTRA, BULLA, THE, TLM · position change 1: LAB · low volume 1: CVC · EXH no spot 1: ELSA · vol decay 1: RIF). FLATBASE no line. New behaviours: none fired.
## Check 8 — 2026-11-29 07:56 UTC (06:51 → 07:56)
- 🟢 Read: alive, last log 07:56:43, same process since 00:35:52. 0 errors, 1 price-feed close, no rate limits.
- ⚪ Read: no open / close line; no close logged for the MMT short. WILLY / WILLY_HT: no line, no late join. EVAA new WIDE spike 07:10 (EXH tracks it).
- ⚪ Shorts: 6 signals, all blocked (DIST no VSW 3: O, BULLA, SAGA · position change 2: SKY, O · EXH low volume 1: ROBO). FLATBASE no line. New behaviours: none fired.
## Check 9 — 2026-11-29 08:56 UTC (07:51 → 08:56)
- 🟢 Read: alive, last log 08:56:42, same process since 00:35:52. 0 errors, 2 price-feed closes, no rate limits.
- ⚪ Read: no open / close line; no close logged for the MMT short.
- 🕰 WILLY: PEOPLE (spike 02:45) refused as a late join at 08:20 — supports check 4's reading (under the $20M floor; $14.6M at 03:30). WILLY_HT: no setup.
- ⚪ FLATBASE 08:00: WCT signal SKIPPED (near base: confirm close −3.84 % vs the base); PARTI new S4 signal 0.04031 (wait ≤ 24 h); 7 coins under $20M; PEOPLE now tracked. LAB (S4 00:00): no new line.
- ⚪ Shorts: 9 signals, all blocked (DIST no VSW 4, low volume 3, position change 1 · EXH no spot 1). New behaviours: none fired.
## Check 10 — 2026-11-29 09:56 UTC (08:51 → 09:56)
- 🟢 Read: alive, last log 09:57, same process since 00:35:52. 0 errors, no rate limits.
- 🟢 Read: CLOSED 1 — EXHAUSTION_SHORT MMT 09:25:17 at its take profit, +$256.10 = +6.53 % of notional after fees and funding (+7.05 % was the trigger reading; opened 04:15). No other open position is in the portfolio line before it (Margin 784.31 = MMT's own).
- 🎲 WILLY_HT: 1 setup, BULLA 09:20 refused by FAILED_SPIKE. Shorts: 9 signals, all blocked. No late join.
- ⚪ New behaviours: none fired.

## 10-hour summary (2026-11-28 23:51 → 11-29 09:57 UTC, recomputed on the full log: 34,201 lines)
- 🟢 2 restarts (both pushes: 00:10:55, 00:35:52) · 511 scans · 0 errors · 18 warnings (7 feed closes, 3 budget skips, the rest single events) · longest silence 31 s · no 418 / 429.
- 🟢 Opened 1, closed 1: EXHAUSTION_SHORT MMT 04:15 → 09:25, take profit, **+$256.10** net = +6.53 % of notional ($277.14 gross − $2.42 fees − $18.61 funding, all read; +7.05 % was the trigger reading). Portfolio margin read 0.00 before the open and after the close → the bot's book was flat at 04:15 and at 09:25 UTC.
- 🎲 WILLY_HT: 3 setups, all FAILED_SPIKE: PORTAL 05:15 (−0.37) → STOP · THE 05:50 (−1.23) → TP +6 · BULLA 09:20 (−2.12) → no outcome at 38 min (my 1m estimates). With MMT 11-28 18:55 (also NEAR_HIGH; stop): 4 forward refusals since the audit window, 3 resolved = 2 stops, 1 TP.
- 🕰 Late joins 3 (XAI, GRVT right after a restart; PEOPLE under $20M, read $14.6M at 03:30). Shorts: 58 blocked (DIST 39 · EXH 19), 1 opened. FLATBASE: 3 S4 signals (LAB, WCT, PARTI), WCT skipped near base, OP shadow.
- ⚪ One-sided price check, EXEC_ rows, FUNDING_GUARD on a FRENZY long: 0 fires → still untested live.
- 🟢 Balance corrections: both = the trade's own cash flow (−784.31 margin at the open; 784.31 + 256.10 + 2.42 BNB-paid fees = 1,042.83 at the close). Routine.

### Corrections
- Check 5's "$771.86 = SKY's margin" was rough: fees (paid in BNB) belong in it (≈ $769).
- Check 7's "≈ +2 points net cost" for FAILED_SPIKE on PORTAL + THE: −4 avoided, +6 missed (right); N 2, means nothing.
- Not established: that the funding exemption reads off in the live bot (no line shows it).
- MMT was first reported as "+7.05 %": that is the price reading that triggered the close; the booked result is +7.00 % after fees, +6.53 % after funding.

### For the operator
- Nothing needs a decision.
