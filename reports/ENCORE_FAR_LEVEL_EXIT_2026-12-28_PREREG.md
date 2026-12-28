# ENCORE: another exit only for trades whose breakeven level is above the last X days' high (pre-registration, 2026-12-28, before any result)
Operator: "you tried a different TP strategy for this trades that had their tp level past X days high ?" New vs DL 844 (sell at the 7-day top, all trades, old exit) and DL 854 (skip them).
- Group G(X): entry + 5 x ATR(1h) is above every daily high of the last X closed days (never reached counts). X = 30, 90 (main), 180. The other trades keep today's exit.
- Theory for: price must re-rate to a level nobody paid for months; sellers wait below it, so take what comes first. Against: ENCORE's profit is a few giants, and any earlier exit cuts them.
- Exits tried in G only: fixed TP +10 / +15 / +20 / +25 · TP at the highest price of the last X days when it is >= 5 % above the entry · trail 3 x ATR / 2 x ATR · lock: best >= +10 -> stop at 0, best >= +15 -> stop at +5. Stop -10, buyers fade, hourly EMA20 sale and 5 days stay. Stop counted before TP inside a minute.
- 151 backtest trades + B28 + live. Passes only if the change per G trade is > 0 in 3 / 3 eras, still > 0 without its 3 best improvements, and the daily return rises. 9 exits x 3 X = 27 cells: one or two good ones are expected by luck (random-group null: the same exit on random groups of the same size per era). Any trail / lock pass must be re-checked on ticks.

## Addendum 1 (after the first read; written before its own results)
One cell of 27 passes: X = 90, lock +15 -> +5. Robustness: neighbours arm +10 / 12 / 15 / 18 / 20 / 25 x stop 0 / 3 / 5 / 7 / 10, X = 60 / 90 / 120 / 180; the whole 27-cell search repeated on 1,000 within-era shuffles of the level age (how often does ANY cell pass?); trades changed, helped, hurt; pessimistic fill (0.5 % worse on the locked stop).
