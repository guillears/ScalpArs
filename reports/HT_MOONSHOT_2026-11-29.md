# HT_MOONSHOT 2026-11-29 — can WILLY_HT keep trades like EVAA? (research only, unreviewed, no change)
Pre-registration: HT_MOONSHOT_2026-11-29_PREREG.md · scripts HT_MOONSHOT / _EVAL / _ENTRY_2026-11-29.py · all 230 cells HT_MOONSHOT_2026-11-29_cells.csv. Today's exit reproduced on 325 / 325 fills.
EVAA 11-29: entry 2.3968, TP +6 at 11:03:12, 11:06 low −0.4 %, first through +15 % 12:45, high +129 % (16:45 UTC; still open when read). No other bot long after the TP (one HT entry per episode); two EXH short signals blocked by EXH_NO_SPOT.
Frequency (best price before −4, 48 h): backtest 260: ≥ +20 41 (16 %), ≥ +50 17 (6.5 %), ≥ +100 7 (2.7 %). Real kept 25: 7 / 3 / 1. Real all 65: 12 / 4 / 1.
Path after the TP: of the 41 backtest runners 31 fell below +5 and 7 below 0 within an hour; of the other TP hits 92 % fell below +5, 51 % below 0.
230 exits: 0 pass. Best family-wise p 0.38. A −4 stop after the TP loses most of the 50 % that fall back; a profit floor removes most runners.
Entry: no variable or pair separates runners beyond luck (1D p ≥ 0.71, 2D ≥ 0.58; TP-hit-only best 0.09, post-hoc).

Trails armed at +6 (HT_TRAIL6, 21 arms): none beats today on master (92 % · +5.29 · DCR +1.45); fixed 10 % −0.05, 3×ATR +0.17, 4×ATR −0.33; tight trails sell EVAA at ≈ +1.
Bear × wide-range lead: 260 set 63 % of TP hits ran (Δ +4.3/fill); refused setups (265) 35 %, Δ −0.2 … −0.8 → refuted there.
HT_CONT / HT_ENCORE (a separate sleeve after the +6): DECISION_LOG 668; cells HT_CONT_2026-11-29_cells.csv; observe line scripts/scout_ht_encore_668.py.
