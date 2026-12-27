# Does the HT flat-quiet filter (DECISION_LOG 850) fit WILLY or ENCORE? - PREREG (2026-12-27, written before any number)
Operator: "something similar to the recent HT filter might apply to Willy or Encore ?"
Theory. WILLY has the same entry signal as HT with a smaller target and lower turnover: the same reason could hold, weaker. ENCORE buys a coin already 10 % over HT's entry: it is rarely quiet, so 40 % may hit few trades; the "quiet" half is also read at the sleeve's own median range.
Reads (last closed hour): R1 = frozen, BTC 1h ADX(14) <= 20 AND coin 24 h range <= 40 %. R2 = ADX <= 20 AND range <= the sleeve's backtest median. R3 = ADX <= 20 alone. R4 = range <= 40 % alone.
Data: WILLY backtest rows with today_keep (WILLY_BACKTEST_TODAY_2026-12-10); ENCORE 151 backtest re-buys on the DL 848 exit; real fills = master + B28 + live on today's rules.
Pass: blocked avg < 0 and below the rest; day-block bootstrap P(blocked >= 0) <= 0.05 and P(difference >= 0) <= 0.10; blocked >= 15 trades on >= 8 days; worse than the rest in every period with >= 5 blocked; %/day rises; real fills do not contradict. 4 reads x 2 sleeves = 8 looks: luck stated.
Then, for WILLY only (never done on today's rules): every pair of the HT study's market / coin variables against a day-block shuffled null (ENCORE's was done, DECISION_LOG 845).
