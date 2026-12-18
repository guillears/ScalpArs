# 📡 Route B — status, watchlist, weekly HOLDOUT scan, cost and value (2026-12-18)

**Ask (operator):** "what about route b items watchlist? Any new possible sleeve? run full route b, makes sense to keep having route b costs? We need to make our bot profitable for the next weeks, to be confident of going live in January."
**Scope:** research only. No bot, config, recorder or AWS change. Summaries only.

**Short answer**
- **Route B has never shipped, armed or changed a trading rule.** About 25 studies and steps since 11-19 all ended in NO CHANGE, plus one weak post-hoc observe line.
- **The first HOLDOUT weekly scan ran today. It is all red.** The only DESIGN survivor, S2-b (DIST into a thin ask book), came back CONTRADICTED. H3 / H5 lose −0.28 … −0.54 % per trade. Both H4 frozen lines FAIL.
- **There is no new sleeve candidate**, verified or unverified.
- **The recorder costs about $11 a month today** ($9 spent so far). That rises to about $26 a month if AWS starts billing its server.
- **Recommendation: put it in maintenance mode with a sunset date.** Keep recording while it stays under about $15 a month, stop new Route B studies, and stop the recorder on 2027-02-28 unless a line passes before then. Route B will not help make the bot profitable for a January go-live.

---

## 1 · Prior Route B studies (DECISION_LOG + reports/)

| DL | date | question | verdict | shipped / armed? |
|---|---|---|---|---|
| 597 | 11-19 | Build the recorder (book top-20 / 500 ms, trades, liquidations, mark / funding) | built | recorder only |
| 598 | 11-20 | Hourly summaries + daily report + first view | entry cost 9 / 16 bps per side at $2.5k / $10k; taker-share lead = "few bps vs ~10 bps to trade" | no |
| 602 | 11-20 | DIST losers: Route B first look (N = 2) | nothing separates them | no |
| 611 | 11-21 | Full book for ≤ 30 bot coins + OI + positioning | recorder change | no |
| 612 | 11-21 | Loader + new-sleeve history (H1 / H2 / H5 / H6 on 3.4 y of klines) | all refuted; H1 / H2 kept as low-prior lines | no |
| 626 | 11-22 | Order flow at the peak / order-flow exit vs today's exit | marks the peak 2–33 % (bar 60 %); 0 of ~8k 2D cells | no |
| 631–635, 659 | 11-23 → 11-28 | Weekly scan PREREG + runner + H6 controls + priority + today's stack | plumbing | no |
| 637 | 11-24 | Route B at the TP touch: hold or sell? | no continuation signal | no |
| 640 | 11-24 | Interim new-sleeve look | H5 / H3 lose; H4 ask vacuum +0.17 %/trade, Kelly < 0, carried by one day | no |
| 641 / 673 | 11-24 / 11-30 | H4 ask vacuum: W/L, 2D, TP / stop | no separator; two FROZEN HOLDOUT lines (H4-T, H4-B) | no (observe) |
| 676 | 11-30 | H4 long on history (Binance bookDepth archive) | FAILED | no |
| 658 | 11-28 | Report to 11-28 + full-book cap 30 → 40 | recorder change | no |
| 677 | 12-01 | EVAA / HT +6 sale: anything readable? | nothing (60 variables) → the ENCORE re-buy sleeve was built on klines instead | **no** (Route B was a null input) |
| HT_GOOD_COIN | 12-01 | HT runners in Route B rows (Addendum 19) | no separation | no |
| 704 | 12-10 | Flatbase path study + Route B | no change | no |
| 716 | 12-10 | Frozen re-read of DL 626's order-flow exit (21 days) | RETIRED | no |
| 725 | 12-11 | One-time DESIGN screen (Q1 / Q2 / Q3) | no new sleeve; 1 OBSERVE survivor S2-b | no |
| 726 / B29_FB_DIST_ROUTEB | 12-11 | Order flow at FB / DIST entries | nothing | no |
| NOSPOT_SLEEVE2 | 12-11 | Book, flow, liquidations or OI: squeeze vs dump on no-spot coins | nothing separates (63 / 63 covered) | no (the DL 727 NOSPOT sleeve is kline-based) |
| 746 | 12-12 | DIST order-flow EXIT, 6 triggers | 0 / 6 pass | no |
| 753 | 12-14 | THEORY6 exits: Route B supplement | no separation | no |
| 771 | 12-17 | EXH order flow at the signal (4 mechanisms) | NOTHING; one reversed-sign post-hoc observe line (EXH_TOPPOS_CUT) | no (observe) |
| 777 | 12-18 | ENCORE squeeze exit | liquidation feed has too few bursts | no |
| **this run** | **12-18** | **First HOLDOUT weekly scan + H4 frozen lines** | **all judged lines FAILED / CONTRADICTED** | **no** |

**Exact answer: no Route B finding has ever shipped, armed, or changed a filter, exit, size or sleeve.** Route B touched the bot in two ways only, both plumbing:
- the bot publishes its coin list to S3 (DL 597);
- the research snapshot was kept in step when other rules changed (DL 635 / 660 / 694 / 747: "ENTRY_SNAPSHOT moved").

Its one practical use was measuring real entry cost on the book (DL 598, Q5 tables). That is descriptive, and the bot already stamps its own book reads (DL 551 / 583 / 584).

## 2 · Watchlist: every live Route B observe line

| line | frozen rule | gate | read today | status |
|---|---|---|---|---|
| **S2-b** (DL 725, DIST into a thin full-book ask) | ask $ within 0.5 % < the coin's 24 h median → fewer WORKED | ≥ 15 a side on ≥ 8 days; same sign, ≥ 50 % of DESIGN; CI excludes 0; NET agrees; LOO; no pair or day ≥ 50 % | HOLDOUT 63 / 26 on 11 / 10 days: effect **+7.4 pp (wrong sign)**, CI −6.2 … +24.0, NET disagrees, fails LOO and concentration | 🔴 **CONTRADICTED, frozen 12-18.** Line closed. DIST_THIN_CRASH (DL 724, kline-based) is untouched and now the only thin-liquidity DIST line |
| **H4-T** (DL 641) | ask $ within 0.5 % ≥ $12k, long, TP 5 / stop 3 / 24 h | ≥ 30 on ≥ 10 days, mean CI > 0, Δ vs controls > 0, Kelly > 0 | 196 trades on 11 days: **−0.80 %/trade** (CI −1.29 … −0.29), Δ vs random −0.69, Kelly@floor −0.28 | 🔴 **FAIL, frozen** |
| **H4-B** (DL 641) | H4-T split by BTC 4 h return | ≥ 10 days a side, gap CI and UP-side CI > 0 | gap +0.75 (CI −0.47 … +1.94); UP-side −0.41 | 🔴 **FAIL, frozen** |
| **EXH_TOPPOS_CUT** (DL 771) | top-trader L/S position Δ ≤ −0.01 over 30 min before an EXH fill | zone AND rest ≥ 15 each on ≥ 8 days | 0 / 0 (registered 12-17 14:10; newest export 12-18 12:18) | ⚪ COLLECTING. EXH runs about 2.3 fills a day and splits about half and half, so the read is due **≈ 2027-01-01 → 01-08**. It can only become a CANDIDATE (size tilt / study), never an armed filter |
| S1-b / S2-a / S4-b (HOLDOUT-only Q2) | frozen in SURVIVORS.json | ≥ 15 a side on ≥ 8 days | 18 / 108 (1 / 11 d) · 8 / 100 (7 / 11 d) · 2 / 41 (2 / 11 d) | ⚪ COLLECTING: weeks to months; low prior |
| S1-c (HOLDOUT-only Q2) | as frozen | same | 26 / 101 on 10 / 11 days: +0.115, CI −0.06 … +0.27 | 🔴 FAILED, frozen |
| Q4 market lines (4 sleeves × 16) | sleeve on / off by market state, day units | ≥ 10 days on each side | 11 HOLDOUT days, all BTC bear; smaller side 0 days | ⚪ COLLECTING: needs a BTC bull regime |

## 3 · Weekly scan (HOLDOUT)

**The scheduled runs.** The `route-b-weekly-scan` task ran on 12-10 and 12-17. **Both runs stopped during the ~17–60 min data build, before the scan.** No state file existed this morning, so **no HOLDOUT verdict had ever been read.**

**Today's run.**
1. `weekly_scan.py --dry-run` gave the counts: EXH 127, DIST 108, FB 10 and HT 43 HOLDOUT rows. The data runs to 12-18 12:00 (the daily task rebuilt it).
2. The real run passed every guard:
   - fresh data;
   - SURVIVORS.json committed and unmodified;
   - no `--late-design` needed. That flag is only for DESIGN, which already ran 12-11.
3. It exited 0 on Friday 12-18 instead of the Thursday slot. The runner has no weekday rule, and the verdicts freeze at the data cut-off (12-18 12:00).

| line | HOLDOUT N · days | result | verdict |
|---|---|---|---|
| Q2 S2-b (DIST) | 63 / 26 · 11 / 10 | wrong sign, NET disagrees | 🔴 CONTRADICTED |
| Q2 S1-c | 26 / 101 · 10 / 11 | CI includes 0 | 🔴 FAILED |
| Q3 H5 taker-buy climax | 1,281 · 11 | −0.54 %/trade (CI −0.66 … −0.42) | 🔴 FAILED |
| Q3 H5 taker-sell climax | 1,932 · 11 | −0.41 (−0.50 … −0.31) | 🔴 FAILED |
| Q3 H3 ask-heavy thin | 561 · 11 | −0.46 (−0.62 … −0.29) | 🔴 FAILED |
| Q3 H3 bid-heavy thin | 423 · 11 | −0.28 (−0.48 … −0.09) | 🔴 FAILED |
| H4-T / H4-B | 196 · 11 | −0.80; UP side −0.41 | 🔴 FAIL / FAIL |
| Q3 H1 / H2 / H4 / H6 / H7 (18 keys) | – | already failed at DESIGN | 🔴 (not re-read) |
| Q1 coin-level, 4 sleeves | – | 0 survivors at DESIGN | – |
| S1-b, S2-a, S4-b, Q4, EXH_TOPPOS_CUT | below floors | – | ⚪ COLLECTING |
| plain FRENZY_WILLY / ENCORE | – | not priceable / not in the PREREG | ⚪ UNTESTABLE |

**Runner outputs** (uncommitted; the operator commits them):
- `reports/ROUTE_B_WEEKLY_SCAN_2026-12-18.md`
- `reports/ROUTE_B_WEEKLY_SCAN_state.json` (frozen verdicts)
- `reports/H4_FROZEN_LINES_2026-12-18.md`
- `reports/H4_FROZEN_LINES_state.json` (modified)

**Checks not done.** The by-hand checks from Addenda 21 / 22 (HT with / without MARKET_CRASH, EXH with / without BTC funding < 0) were not run. No HT or EXH HOLDOUT cell reached a verdict, so they cannot change one.

**Descriptive.** Every HOLDOUT row is still in one BTC daily regime (bear). Even had a line passed, it would have been capped at OBSERVE.

## 4 · New sleeve?

**No.** Both the DESIGN screen (DL 725) and today's HOLDOUT scan give the same answer:
- every pre-registered trigger family (H1–H7, 22 keys) failed;
- the high-frequency ones (H3 / H5, 50–250 a day) **lose 0.3–0.5 % per trade after costs on HOLDOUT** and do not beat random same-coin minutes;
- H4 ask vacuum, the only interim lead, lost −0.80 %/trade forward.

Nothing has positive expectancy after taker 0.05 % per leg, slippage and funding. Not even an UNVERIFIED candidate remains.

**Untested ideas (ideas only, not hypotheses; each needs a pre-registration and a theory):**
- book refill speed after a burst (ENCORE / HT give-backs, DL 777);
- spot-vs-futures lead at the signal;
- liquidation clusters as an EXIT for ENCORE (too few bursts so far).

None is a sleeve; each is an exit or filter question for an existing sleeve.

## 5 · Cost (AWS Cost Explorer, eu-west-1)

**How the recorder share was found.** The account also runs the bot (t3.medium EB server, 8 GB disk, 1 IPv4, CodePipeline). The recorder's share is the difference against the October baseline and the per-usage-type lines.

| item | Nov (from 11-19) | Dec 1–17 | $/month now | note |
|---|---|---|---|---|
| EC2 t4g.small (recorder) | $0 (265 h) | $0 (408 h) | **$0** | billed $0, likely the AWS t4g.small free trial (not verified). If it ends: **+$13.4/mo** |
| EBS 30 GB gp3 | ≈ $1.0 | ≈ $1.4 | $2.6 | |
| Public IPv4 | ≈ $1.3 | $2.0 | $3.65 | |
| S3 storage + requests | ≈ $0.6 | ≈ $1.9 | ≈ $4.6 at steady state | 187 GB Standard on 12-17, growing ~6.7 GB/day |
| Data transfer out | ≈ $0.3 | ≈ $0.6 | ≈ $1 | attribution approximate |
| **Recorder total** | **≈ $3** | **≈ $6** | **≈ $11–12/mo** | **≈ $9 spent to date** |

**Storage by kind (12-17).**

| kind | GB/day | share |
|---|---|---|
| top-20 book (≈ 112 coins) | 3.9 | 58 % |
| mark / funding 1 s (all market) | 1.5 | 22 % |
| trades | 0.9 | 13 % |
| full book + snapshots (≤ 40 coins) | 0.45 | 7 % |
| liquidations, OI, ratios, events | < 0.01 | – |

**Lifecycle.** Raw data moves to Deep Archive after 30 days ($0.00099 per GB-month). Standard storage levels off at about 200 GB (≈ $4.6/mo). The archive adds about $0.20/mo every month (≈ $2.4/mo after a year).

| horizon | $/month (compute free) | $/month (compute billed) |
|---|---|---|
| Jan 2027 | ≈ $12 | ≈ $26 |
| Dec 2027 | ≈ $14 | ≈ $28 |

**Guards and budgets.**
- The budget brake (DL 610) stops the recorder above $100 for the month.
- The December account forecast is $50 (bot included).
- The daily health report and the weekly scan also use Claude task runs. That cost is not in AWS.

**Options**

| option | $ saved / month | what is lost |
|---|---|---|
| Keep as is | 0 | – |
| Shrink: top-20 book only for bot / full-book coins (drop ~70 non-bot hot coins) | ≈ $2.5 storage | H3 / H4 / H5-style market-wide trigger research (all FAILED) |
| Shrink: mark / funding every 10 s instead of 1 s | ≈ $0.9 | sub-10 s premium / mark detail (never used in any study) |
| Shrink: delete raw after 30 days instead of Deep Archive | ≈ $0.2, growing to ~$2.4 | any re-run on raw ticks older than 30 days (features stay) |
| Smaller instance (t4g.micro) | $0 now ($6.7 if billed) | RAM headroom; crash risk with 40 full books |
| Stop the recorder + the daily task | ≈ $11–12 (≈ $26 if billed) + Claude task runs | all future book / tape / liquidation history (cannot be back-filled); EXH_TOPPOS_CUT; S1-b / S2-a / S4-b; Q4 bull-regime lines; Q5 real-book cost reads |

## 6 · Value verdict

**Has Route B paid for itself?** No. In money terms it is cheap (≈ $9 so far, ≈ $0.35 a day), but:
- it produced **zero decision-changing findings**;
- its only positive contribution is negative knowledge: about 25 refutations, which stopped bad ideas (order-flow exits, H4 ask vacuum, DIST thin ask) from shipping;
- its real cost is **research attention**. Since 11-19 it accounts for ≈ 20 DECISION_LOG entries, 23 PREREG addenda and snapshot upkeep on every rule change.

**Is it worth keeping?** Looking forward, not at sunk cost:
- What it could still give is a read in a **BTC bull regime**. Every Route B row so far is bear, and the Q4 lines need both regimes.
- It could also give a few low-prior HOLDOUT-only lines and one weak EXH observe line.
- None of these can arm a rule before January.

**Recommendation: SHRINK TO MAINTENANCE WITH A SUNSET**
1. **Keep recording while the bill stays under about $15 a month.**
   - The data cannot be bought later.
   - The cost is about 0.01 % of a $10k account per month.
   - No AWS change is needed today.
2. **Stop opening new Route B studies.** Route B data is used only when a pre-registered theory names a Route B variable. The weekly scan and the EXH_TOPPOS_CUT scout keep running on their own. Fix the weekly task's time-out first: both scheduled runs died in the data build. This needs the operator's OK; nothing was changed here.
3. **Sunset rule (alert only, operator decides):**
   - On **2027-02-28**, if no Route B line has PASSED, stop the recorder and keep the S3 data.
   - Earlier: if AWS starts billing the t4g.small (bill above ≈ $15/mo), apply the two storage shrinks first (≈ −$3.4/mo), or stop.
4. **For a January go-live, look elsewhere.** The profitability levers are the existing sleeves (EXH, HT, DIST, Flatbase), their sizing, and the GO-LIVE PROTOCOL's paper-vs-live gap reads. The gap reads use the bot's own book stamps, not Route B.

## Could not run / caveats
- **Route B report rebuild not done.** The full "Route B report" (11-21 format, `scripts/ROUTE_B_REPORT_2026-12-09.py`) was not rebuilt to 12-18. The weekly scan report and the daily reports (to 12-17) cover health, coverage and cost. Rebuild on request.
- **Addenda 21 / 22 by-hand splits** were not run; no affected cell reached a verdict.
- **t4g.small $0 billing.** The reason was not verified (free-trial end date unknown).
- **Bot vs recorder split.** Data transfer and S3 requests were split from the bot by baseline, so those rows are approximate.
- **Frozen verdicts are uncommitted.** They are on disk and need the operator's "commit" (with the report and H4 state).
