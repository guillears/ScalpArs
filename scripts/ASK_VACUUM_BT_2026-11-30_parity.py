#!/usr/bin/env python3
"""ASK_VACUUM_BT parity: recorder H4 openers (already seen, ≤ 11-24 16:00) vs the archive proxy; quantile map of the two cuts. No outcomes except the seen-row walk (hold over by 11-24 20:00)."""
import os, sys, numpy as np, pandas as pd
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); D = os.path.join(R, "reports", "ASK_VACUUM_BT_2026-11-30_data")
CUT = int(pd.Timestamp("2026-11-24 16:00").value // 10**6); END = int(pd.Timestamp("2026-11-24 20:00").value // 10**6); MIN = 60_000
X = pd.read_pickle(os.path.join(D, "rows_seen.pkl")); t = pd.read_pickle(os.path.join(R, "reports/ROUTE_B_SIGNALS_data/triggers_H.pkl.gz"))
al = t[(t.signal_time <= pd.Timestamp("2026-11-24 16:00", tz="UTC")) & (t.trigger == "H4_ask_vacuum") & (t.h_cost_src != "no_book")]
rec = set(al.pair); f = pd.read_pickle(os.path.join(R, "reports/ROUTE_B_REPORT_2026-11-28_data/features_all.pkl.gz"))[["sym", "minute", "n_book"]]
f = f[(f.n_book > 0) & (f.minute <= CUT) & (f.minute >= int(pd.Timestamp("2026-11-20").value // 10**6))]; seenmin = set(zip(f.sym, f.minute))
for b in ("02", "1"):
    S = X[(X.band == b) & (X.tag == "S") & (X.m <= CUT)]; S = S[[(p, m) in seenmin for p, m in zip(S.pair, S.m)]]   # coin-minutes the recorder had a book for
    g = S.copy(); hit = [any((abs(al[al.pair == p].minute - m) <= 3 * MIN)) for p, m in zip(g.pair, g.m)]
    r = [any((abs(S[S.pair == p].m - m) <= 30 * MIN)) for p, m in zip(al.pair, al.minute)]
    print(f"\nband {b}: proxy openers on recorded coin-minutes {len(S)} · recorder openers {len(al)} · proxy within ±3 min of a recorder opener {np.mean(hit):.0%} · recorder openers with a proxy opener within ±30 min {np.mean(r):.0%} · coins {S.pair.nunique()}")
    z = S[(S.m + 1442 * MIN <= END)]; print(f"  seen outcome on proxy openers (hold over by 20:00): {len(z)} · {(z.net > 0).mean():.0%} · {z.net.mean():+.2f}")
    q = pd.DataFrame(dict(eat=S.eat, ask=S.ask)); m_eat = q.eat.median(); a33 = q.ask.quantile(1 - 75 / 225)
    print(f"  quantile map: EATEN median {m_eat:.2f} · ASK floor (share ≥ = 33 %) ${a33:.0f}")
    k = z[(z.eat >= m_eat) & (z.ask >= a33)]; print(f"  proxy ALL-layer seen: {len(k)} · {(k.net > 0).mean():.0%} · {k.net.mean():+.2f} (recorder 43 · 67 % · +1.85); EATEN only {len(z[z.eat >= m_eat])} · {z[z.eat >= m_eat].net.mean():+.2f}; ask only {z[z.ask >= a33].net.mean():+.2f}; rest {z[~((z.eat >= m_eat) & (z.ask >= a33))].net.mean():+.2f}")
    for c0 in (z,): print("   by day", c0.assign(d=pd.to_datetime(c0.m, unit="ms").dt.strftime("%m-%d")).groupby("d").net.agg(["size", "mean"]).round(2).to_dict("index"))
