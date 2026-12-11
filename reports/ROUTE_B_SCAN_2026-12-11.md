# 📡 Route B weekly scan — DESIGN screen, run once (2026-12-11, one day late)

**Ask (operator, 2026-12-11):** "any new sleeve possibility on route B?" → "yes run it now".
**Scope:** research only. No bot, config, recorder or AWS change. Nothing arms; every gate only alerts.
**Runner's own report:** `reports/ROUTE_B_WEEKLY_SCAN_2026-12-11_DESIGN.md`. The frozen list is `reports/ROUTE_B_WEEKLY_SCAN_SURVIVORS.json`. This file is the organised summary, with the SEEN table done by hand.

**Short answer: no new sleeve.**
- All 18 testable trigger keys (Q3) failed the family bar.
- No coin-level separator (Q1) beat its luck bar in any sleeve.
- One theory line survived DESIGN: **S2-b, DIST into a thin ask book → fewer winners**. It is a filter candidate for an existing sleeve, not a new sleeve. It now waits for HOLDOUT, it carries a low prior, and any pass is capped at OBSERVE.

---

## 1 · What ran

| Step | Result |
|---|---|
| PREREG **Addendum 23** (written 15:34 UTC, before any outcome was read) | Records the late run date and the operator OK (`--late-design`). DESIGN is unchanged: 11-19 23:23 → 12-07 00:00 |
| "Visible at the 12-10 run" cutoff | **Enforced and checked, counts only.** We compared DESIGN-time journal and order keys across two sets of exports: those stamped ≤ 12-10 23:59 UTC and those the dataset was built from (newest 12-11 01:17). Both hold 7,711 journal rows and 116 order keys. 0 rows and 0 status changes appear only in the later exports. The dataset was not rebuilt, so no later export can enter it |
| Data | Loader datasets built 12-11 12:31 UTC (< 24 h old). Data runs to 12-11 12:00. Exits match today's `trading_config.json`, so the runner's staleness guards passed |
| Tests | Route B suites: 341 passed. Full suite: 4,611 passed. `--dry-run` (counts only): OK |
| DESIGN screen | Ran **once** at 15:40 UTC on the frozen code (HEAD 91d3faeb) and exited 0. No re-run |
| Scheduled task | `route-b-weekly-scan` **does exist** (Thursdays 07:11 local). Its 12-10 run started at 10:12 UTC and was **stopped** before the screen ran. That is why this run is late. Next run: 12-17 |

## 2 · Data coverage (DESIGN, possibilities)

Counting rule: one row per coin per hold (possibilities). Raw events are in brackets.

| | sleeve | possibilities [raw events] | separate 15-min windows | days | coins | taken | book at entry | BTC daily trend |
|---|---|---|---|---|---|---|---|---|
| 🟢 | EXH | 153 [740] | 130 | 17 | 54 | 44 | 🟢 | bear only |
| 🟢 | DIST | 148 [185] | 135 | 17 | 62 | 14 | 🟢 | bear only |
| 🟢 | FLATBASE | 41 labelled [65] | 29 | 16 | 38 | 13 | 🟢 | bear only |
| 🟢 | WILLY_HT | 78 [78] | 73 | 16 | 41 | 20 | 🟢 | bear only |
| 🟢 | no-spot (S5) | 55 labelled of 358 | – | – | – | – | 🟢 | bear only |

**Every DESIGN row is in one BTC daily-trend sign (bear).** Under §6 B4, any HOLDOUT pass is labelled "one regime" and **capped at OBSERVE** until HOLDOUT also sees the other sign.

## 3 · Results by question

### Q1: coin-level separators, the exhaustive screen (1D sign / tercile / quintile + every 2D quadrant)

| | sleeve | tests (at the floor) | luck bar: 95th pct of the family-max \|t\| (1,000 rotations) | best \|t\| found | result |
|---|---|---|---|---|---|
| 🔴 | EXH | 12,185 (10,651) | 8.19 | 6.99 | nothing beats the bar |
| 🔴 | DIST | 11,878 (11,079) | 6.33 | 5.73 | nothing beats the bar |
| 🔴 | FLATBASE | 9,535 (5,028) | 2.96 | 2.27 | nothing beats the bar |
| 🔴 | WILLY_HT | 9,540 (7,444) | 4.68 | 4.59 | nothing beats the bar (closest miss) |

No Q1 test was nominated, including the HOLDOUT-only variables, so Q1 sends nothing to HOLDOUT.

### Q2: pre-declared theory lines (A2: one-sided window bootstrap, p < 0.10)

Effect = the difference in WORKED rate, line-on minus line-off. NET = the same difference in net %.

| | line | sleeve | prediction | N on / off (days) | effect | NET | p | status |
|---|---|---|---|---|---|---|---|---|
| 🟡 | **S2-b** thin ask book (full-book ask $ within 0.5 % < the coin's 24 h median) | DIST | fewer WORKED | 67 / 36 (14 / 14) | **−11.3 pp** (77.6 vs 88.9 %) | −2.33 % | 0.066 | **SURVIVED DESIGN** |
| 🔴 | S2-c crowded shorts × crowded accounts | DIST | fewer | 13 / 119 | −2.9 pp | +2.99 % | 0.42 | CONTRADICTED (NET the other way) |
| 🔴 | S4-a deep bid book | WILLY_HT | more | 13 / 29 | −2.4 pp | +2.14 % | 0.56 | CONTRADICTED (wrong sign) |
| 🔴 | S5 liquidations / OI build | EXH no-spot | fewer | 30 / 24 | −7.5 pp | +0.75 % | 0.28 | CONTRADICTED (NET the other way) |
| ⚪ | S1-a short-liquidation p99 | EXH | fewer | 0 / 150 | – | – | – | UNTESTABLE (never fired) |
| ⚪ | S3-a / S3-b squeeze build | FLATBASE | fewer | 8 / 31 · 0 / 41 | – | – | – | UNTESTABLE (below the floor) |
| ⚪ | S1-b · S1-c · S2-a · S4-b | EXH / DIST / HT | frozen | – | – | – | – | HOLDOUT-only (listed automatically) |

### Q3: new-sleeve triggers H1–H7 (matched random-minute Δ, family bar Δ +2.36 net %)

Listed in Addendum 4's frozen order. Possibilities = eligible openers, one per coin per 60 min; raw openers are in brackets.

| | key | possibilities [raw] · windows · days | best cell | Δ vs controls | halves | status |
|---|---|---|---|---|---|---|
| 🔴 | H4 ask vacuum · \|c | 2,373 [2,968] · 965 · 17 · \|c 280 | TP3/SL5 · TP3/SL3 | +0.29 · +0.53 | + / + | FAILED (Δ ≤ bar) |
| 🔴 | H4 bid vacuum · \|c | 2,534 [3,145] · 996 · 17 · \|c 328 | TP3/SL1 · TP3/SL5 | −0.11 · +0.57 | – | FAILED |
| ⚪ | H5 taker climax buy / sell | 1,633 / 2,597 | TP2/SL2 fixed | – | – | HOLDOUT-only |
| ⚪ | H3 thin-book imbalance ask / bid | 625 / 614 | TP2/SL2 fixed | – | – | HOLDOUT-only |
| 🔴 | H7a OI flush dump · \|c | 237 · 48 | TP3/SL1 | −0.20 · +0.04 | – | FAILED |
| 🔴 | H7b OI flush pump · \|c | 73 · **20** (20 windows, 12 days) | TP5/SL5 | −0.29 · **+2.360** | \|c + / + | FAILED: bar +2.364, missed by 0.004 (see §5) |
| 🔴 | H7c OI build pump · \|c | 161 · 23 | TP3/SL5 · TP3/SL1 | +0.23 · −0.18 | – | FAILED |
| 🔴 | H1 long-liquidation cascade · \|c | 322 [336] · 45 | TP2/SL5 · TP1/SL5 | +0.40 · −0.05 | – | FAILED |
| 🔴 | H2 short squeeze · \|c | 192 [198] · 65 | TP5/SL5 · TP3/SL5 | +0.45 · +0.78 | – | FAILED |
| 🔴 | H6 funding ≥ +0.1 % · \|c | 58 [474] · 27 | TP3/SL5 · TP5/SL5 | +0.94 · +1.02 | \|c − / + | FAILED |
| 🔴 | H6 funding ≤ −0.5 % · \|c | 72 [150] · 55 | TP1/SL2 · TP1/SL1 | +0.00 · −0.13 | – | FAILED |

**Every key with real N sits far below the bar** (H4 / H1 / H2 / H7 at +0.2 … +0.9 % vs +2.36). The only key near it has 20 openers. Separately, the H4 frozen HOLDOUT lines (Addenda 9 / 16: H4-T, H4-B, ASK_VACUUM_LONG) are untouched and read once on HOLDOUT.

### Q4: market row (sleeve on/off, day units)
HOLDOUT-only. Cuts were frozen on 16 complete DESIGN days. There are 4 complete HOLDOUT days so far, and each line needs ≥ 10 per side, so this reads in months.

## 4 · Survivors and what HOLDOUT needs

| | line | frozen definition | DESIGN effect (after the 30–50 % haircut) | HOLDOUT read needs (B1 + B2) | realistic first read |
|---|---|---|---|---|---|
| 🟡 | **Q2 S2-b** (DIST) | full-book ask $ within 0.5 % < the coin's prior 24 h median → fewer WORKED | −11.3 pp → **−5.6 … −7.9 pp** · NET −2.3 % · LOO pair 0.76 / day 0.79 | ≥ 15 on each side on ≥ 8 days each; same sign and ≥ 50 % of DESIGN; window-bootstrap 95 % CI excluding 0; no pair or day ≥ 50 %; NET agrees | DIST runs ~7 possibilities a day, ~70 % of them scored (full book). The "not thin" side is the scarce one (~2 a day), so **≈ 12-24 (Thursday) at the earliest, 12-31 realistic**. **"One regime" → capped at OBSERVE** unless HOLDOUT sees a BTC bull day |
| ⚪ | HOLDOUT-only lines | S1-b, S1-c, S2-a, S4-b (Q2) · H3 ×2, H5 ×2 (Q3, TP2/SL2) | none counts | Q2: ≥ 15 a side on ≥ 8 days, predicted sign · Q3: ≥ 30 on ≥ 10 days + B3 | H3 / H5 (dozens a day): **≈ 12-17 to 12-24** · S-lines: late Dec / Jan |

Caveats on S2-b:
- **The prior is low.** DIST_THIN, the same theory, was refuted on history.
- 45 of the 148 DIST rows are unscored (the coin was not on the full book), so the line can only ever cover the ~40 coins the recorder records in full.
- Its two-sided 95 % CI was −25.8 … +2.8 pp, so the p < 0.10 one-sided pass is thin.
- About one false pass in 11 lines was expected by chance (§6 A2).
- If it passes, it becomes an OBSERVE line that blocks DIST entries into a thin ask. Arming it later needs the locked expectancy bar, the entry × exit joint check, the one-size DCR before → after, and the operator's OK.

## 5 · SEEN rows: with and without (Addenda 18 / 19 / 20, done by hand; "without" decides)

These are the rows the operator opened before the scan:
- EVAA 11-29 → 12-01 (Addendum 18).
- HT fills 11-19 → 12-01, the coin from entry − 60 min to 12-01 end (Addendum 19, HT cells only).
- Every sleeve's fills opened ≥ 11-24 20:00, from entry − 60 min to exit, on any sleeve's signal on that coin (Addendum 20).

The fills are the 12-09 report's opened set. We also ran a stricter check that removes all 83 fills that report opened ("all83"); it changes no verdict.

| | cell | SEEN rows removed (days) | WITH | WITHOUT | decides |
|---|---|---|---|---|---|
| 🔴 | Q1 EXH family | 30 of 153 (9) | best \|t\| 6.99 vs bar 8.19 | best \|t\| 6.60, no test beats the bar | no survivor |
| 🔴 | Q1 DIST family | 19 of 148 (8) | 5.73 vs 6.33 | 5.46, none | no survivor |
| 🔴 | Q1 FLATBASE family | 12 of 41 (7) | 2.27 vs 2.96 | 1.50, none | no survivor |
| 🔴 | Q1 WILLY_HT family | 28 of 78 (12) | 4.59 vs 4.68 | 3.81, none | no survivor (the near-miss was carried by the SEEN rows) |
| 🟡 | **Q2 S2-b** | 4 + 4 | −11.3 pp · NET −2.33 · p 0.066 · 67 / 36 | **−11.3 pp · NET −2.78 · p 0.088 · 63 / 32 (14 / 13 days)** | **SURVIVED DESIGN holds** (all83: p 0.078) |
| 🔴 | Q2 S2-c | 3 + 16 | CONTRADICTED | −9.6 pp · NET +2.60 · p 0.27 (10 on, 5 days: below the floor) | dropped either way |
| 🔴 | Q2 S4-a | 8 + 7 | CONTRADICTED | 5 / 22: below the floor | dropped either way |
| 🔴 | Q2 S5 | 2 + 1 | CONTRADICTED | −5.3 pp · NET +1.05 · p 0.35 | dropped either way |
| ⚪ | Q2 S1-a / S3-a / S3-b | – | UNTESTABLE | still below the floor | UNTESTABLE |
| 🔴 | Q3 H7b \|c (1 EVAA opener) | 1 of 20 | Δ +2.360 vs bar +2.364 | Δ +2.75 on **19** openers (11 days): below the ≥ 20 floor | FAILED / UNTESTABLE: no survivor either way |
| 🔴 | other Q3 keys with EVAA rows (H1, H2, H4, H6, H7a/b) | 1–12 each | all far below the bar | Δ moves ≤ 0.15 %, all far below the bar | unchanged |

**What the SEEN rows changed:** nothing. S2-b survives without them, and nothing new crosses a bar without them.

## 6 · Blind spots

- **Plain FRENZY_WILLY: UNTESTABLE.** The loader cannot price its V2b exit.
- **ENCORE_LONG** is not in the PREREG sleeve list.
- **Only one regime** (BTC bear on every DESIGN row).
- **Power:**
  - FLATBASE has 41 labelled rows, and S3-a / S3-b could never fire enough.
  - S1-a never fired: the p99 liquidation leg is too strict at this sample.
  - H6 has few book-covered coins.
- **The full book covers ≤ 40 coins**, so S2-b and every `fb_*` variable see about 70 % of DIST.
- **Q4 / market** needs months of HOLDOUT days.
- **Liquidations are a 1-per-second sample.** The 20-level book understates depth on fine-tick coins.
- **The screen judges on WORKED** (+1 % before the stop). Its base rate is high (78–89 % here), so power is low.
- **Late run.** The cutoff check shows no DESIGN row arrived after 12-10, so lateness changes no input row. Pricing used the data available at 12-11 12:00, which for every DESIGN row lies past the hold guard.

## 7 · Next steps

1. **The operator commits** `reports/ROUTE_B_WEEKLY_SCAN_SURVIVORS.json` as written (PREREG A3), together with PREREG Addendum 23, this report and the runner's `ROUTE_B_WEEKLY_SCAN_2026-12-11_DESIGN.md`.
   - Nothing reads HOLDOUT until that commit.
   - The file must never be edited afterwards: the runner refuses to read HOLDOUT if it differs from its first commit.
2. **The weekly HOLDOUT reads start at the 12-17 run.**
   - Each run, refresh the datasets first: `build.py --no-report`, then `weekly_scan.py`.
   - After each run, also commit `reports/ROUTE_B_WEEKLY_SCAN_state.json` (read-once verdicts).
   - From 12-17, every HT HOLDOUT cell is reported with and without the MARKET_CRASH windows (Addendum 21), and every EXH cell with and without BTC funding < 0 (Addendum 22), by hand.
3. **The weekly task:**
   - It exists and is enabled; next run 12-17 ≈ 10:11 UTC.
   - Its 12-10 run was **stopped** mid-run, before the screen. Check its run log, and allow it enough time: the build took ~17 min today.
4. **First readable lines:**
   - H3 / H5 (HOLDOUT-only) ≈ 12-17 to 12-24.
   - S2-b ≈ 12-24 to 12-31.
   - The H4 frozen lines read on their own floors.
   - Any pass is "one regime" → OBSERVE only.
