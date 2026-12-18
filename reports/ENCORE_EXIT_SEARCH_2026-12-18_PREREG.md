# ENCORE — best exit search after INIT 12-17/18 (best +24.9 % → sold +2.4 %) — PRE-REGISTRATION

Frozen 2026-12-18 ~03:30 UTC. Written BEFORE any backtest number of the cells below was computed. Only the INIT forensic (1m INIT / BTC / ETH, 12-16 15:00 → 12-18 03:00 UTC) was looked at first.

## Operator ask
"analise in detail last encore trade, again it reached +24,8 % and closed at +2,4 % · what happened with BTC · do all studies … re-question your results … the goal is to find the best exit strategy" · "show impact in current batch trades + backtest too".

## INIT forensic (descriptive, motivates — is NOT evidence)
- Entry 12-17 15:15 UTC at 0.22262 (REFUSED HT setup, up +10.3 %, $226M 24 h). Exit 12-18 02:36 at 0.22822, ENCORE_TRAIL, +2.41 %, exit slippage 0.20 %.
- Best +24.9 % = ONE 1m bar (02:26: open +10.3, high +24.9, close +13.4, $6.5M in the minute vs ≈ $0.2M usual, 70 % taker buys). BTC that minute +0.08 %. Back at +6.4 % by 02:29.
- Before the wick the best was +10.9 % → trail line = best − 5 × ATR(1h) (ATR 0.0099 ≈ 4.4 %) ≈ −11 % → the −10 stop was the active exit. The wick lifted the line to 0.2287 (+2.7 %); the 02:36 low (+2.0 %) touched it. INIT was back at +8.8 % by 02:40 (high +12.2 %).
- BTC: −1.9 % over the 02:00 hour (45,234 → 44,430, gradual), ETH −2.25 %. The fall from +13 → +2 (02:27–02:36) happened while BTC fell ≈ 0.6 %. → the drop is the wick un-winding (a squeeze / thin-book sweep), BTC is at most a small contributor.

## Prior-study check (what is NOT re-run)
| Tested | DL | Verdict |
|---|---|---|
| 20 % trail vs 5 × ATR(1h) | 677 | 5 × ATR kept |
| 13 exhaustion signals × arm 0/30/100 (taker, volume, blow-off, wick 1h, OI, crowd, funding, cvd_div) | 677 | cvd_div@30 armed (DL 689); OI shadow |
| give-back locks 30/40/50 % after +30/+100; tight 20/30 % trail after +100/+200; 3 × ATR after +100 | 677 | fail |
| locks +10/15/20/30 → stop +5 | 681 | fail |
| RATCHET (line never falls), FROZEN entry ATR | 689 | fail |
| locks +3/5/7 → −3/0, fade arm 10/15/20 | 776 | fail |
NEW here (never tested on ENCORE): ① trail peak measured on CLOSES (wick-proof) ② fixed resting take-profit ③ a resting "spike" limit above the market (sell INTO a wick) ④ the trail multiplier over the whole trade (k 3 / 4 / 6 / 7; only 3 × after +100 was tested) ⑤ a BTC-shock exit.

## Theory (before numbers)
- ENCORE's money is the giants (2025–26 w/o best 3 ≈ half the average). Every exit that caps or tightens sells giants early; prior locks all failed for that reason. Prior expectation: TP and tight k LOSE; they win only if the cost of the cut giants < the give-back saved on the many +20…+60 % round trips.
- ① Close-peak: a wick high is not a price you could have sold at with a market order; the line should follow prices that held. Expected: small effect, both signs (a wick also lifts the line to protect after real tops). Cuts nothing big → giants safe.
- ③ Spike limit: a 1m bar that trades ≥ s above the previous close is a liquidity sweep / squeeze; such spikes mean-revert within minutes (INIT, also seen in DL 677 "pumps mean-revert"). A resting limit fills only in that sweep and is a maker order (no slippage). Risk: a giant's real leg also has +8…15 % minutes → sold the giant. Arming only on a net gain at the level ≥ +10 % keeps it away from the entry noise.
- ⑤ BTC shock: alts follow BTC beta; a BTC −2 % hour hurts a long. But ENCORE coins run on coin-specific flow (INIT's wick had BTC flat). Expected: weak; costs giants that run through BTC dips.

## Cells (all ON TOP of today's exit: −10 net stop + 5 × ATR(1h) trail + buyers-fade @30 + 120 h)
| cell | rule |
|---|---|
| PKC1 | trail peak = highest 1m CLOSE since entry (not the high) |
| PKC5 | trail peak = highest finished 5m close |
| K3 / K4 / K6 / K7 | trail = peak − k × ATR(1h), whole trade |
| TP20 / TP30 / TP50 / TP100 | resting sell at entry × (1 + X %) gross; fills when a 1m high ≥ the level |
| SP8 / SP12 / SP15 | each minute a resting sell at the previous 1m close × (1 + s %); armed only when that level is ≥ +10 % over entry; fills when the 1m high ≥ the level |
| SPA2 / SPA3 | same, level = previous 1m close + m × ATR(1h) |
| BTC15 / BTC25 | on each 15m close, BTC's last 1h return ≤ −1.5 % / −2.5 % → sell at the next 1m open |

Booking: today's walker (ENCORE_EXIT run(): price × 0.999, taker fee both legs, real funding). Limits (TP / SP) booked the SAME way (conservative: a maker fill pays no slippage and a lower fee) and fill at the level only when the 1m high is ≥ level × 1.001 (queue haircut). Same 1m bar: stop/trail touch is assumed FIRST when the bar's low ≤ line (pessimistic for the limits).

## Data
DL 776's walk: ≥ $130M UP10 re-buys, live rule (R ≥ 1, CHURN skip, one position per coin), parity vs enc_walk FADE must be < 0.01 (stop otherwise). BTC 15m klines from Binance futures for the shock cells.

## Pass rule (frozen — same as DL 776)
Paired Δ vs today on today's one-per-coin set (winsorised ± 100): > 0 in 2025, in 2026 AND in 2021–24 · > 0 without the best 3 in 2025–26 AND 2021–24 · 2021–24 day-bootstrap STUDENTISED max-null p ≤ 0.10 over the whole family. Also shown (information, never deciding): each cell's own one-per-coin risk view (%/day at 0.5 × 5×, max DD, worst day), giants cut, and the 5 REAL ENCORE fills (current batch, all real ENCORE trades so far) re-walked on their own 1m paths. INIT excluded from nothing but flagged as the motivating trade.
A cell that passes = CANDIDATE for the operator (no auto change; theory + haircut + the joint check with the fade). A mixed cell = observe line only if it fails just on p.
