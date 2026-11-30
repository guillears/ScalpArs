#!/usr/bin/env python3
"""H4 ask vacuum — theory-first 2D: N2 HIGH × ten partners, predicted side frozen (PREREG Addendum 15; already-seen rows only; research only)."""
import contextlib, importlib.util, io, os
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sp = importlib.util.spec_from_file_location("t2", os.path.join(ROOT, "scripts", "H4_ASK_VACUUM_THEORY2_2026-11-30.py")); T2 = importlib.util.module_from_spec(sp); sp.loader.exec_module(T2)
# why: heavy trading into a thin ask is bullish only if the trading is a buyer who is not finished / a seller who is finished
PAIRS = [("A buyers were the aggressors (5-min buy share)", "buyshare", "HIGH"), ("B price has not moved yet (15-min return)", "rb_ret_15m_pct", "LOW"), ("C bids hold under it (bid vs own norm)", "bid_norm", "HIGH"),
         ("D the market helps (BTC 60 min)", "mk_btc_ret_60m_pct", "HIGH"), ("E the hole stays open (m+1)", "persist", "HIGH"), ("F new positions, not covering (OI 15 min)", "oi_chg_15m", "HIGH"),
         ("G forced buyers (short liquidations 15 min)", "rb_liq_short_15", "HIGH"), ("H no wall above (ask 1 % / 0.5 %)", "wall", "LOW"), ("I shorts pay = squeeze fuel (funding)", "rb_funding_pct", "LOW"), ("J makers still there (spread)", "rb_spread_bps", "LOW")]
with contextlib.redirect_stdout(io.StringIO()): z = T2.main(write=False)
z = z.sort_values("minute").reset_index(drop=True); hi = z.eaten > z.eaten.median(); rng = np.random.default_rng(16)
print("N2 HIGH:", int((hi & z.net24.notna()).sum()), "(24 h) /", int((hi & z.net4.notna()).sum()), "(4 h); partner split = median inside N2 HIGH")
def sides(g, c, s):
    ok = g[c].notna(); v = g[c][ok]; h = (v > 0.5) if set(v.unique()) <= {0., 1.} else v > v.median(); good = h if s == "HIGH" else ~h; return ok[ok].index, good
for o in ("net24", "dnet24", "net4", "dnet4"):
    g = z[hi & z[o].notna()].copy(); raw = "net24" if "24" in o else "net4"; res = []; w = g.h4.to_numpy(); y0 = g[o].to_numpy()
    def stat(y):
        out = []
        for nm, c, s in PAIRS:
            ix, good = sides(g, c, s); yy = pd.Series(y, index=g.index)[ix]; out.append(T2.tst(yy[good], yy[~good]))
        return np.array(out)
    t = stat(y0); nl = []
    for _ in range(1000):
        y = y0.copy()
        for k in np.unique(w): q = np.where(w == k)[0]; y[q] = y[q][rng.permutation(len(q))]
        nl.append(np.nanmax(np.abs(stat(y))))
    print(f"\n== {o}: family bar |t| {np.percentile(nl, 95):.2f} (t > 0 = the predicted way)")
    for (nm, c, s), tt in zip(PAIRS, t):
        ix, good = sides(g, c, s); a, b = g.loc[ix][good], g.loc[ix][~good]; dd = [f"{a[a.day == d][raw].mean() - b[b.day == d][raw].mean():+.1f}" for d in sorted(g.day.unique()) if (a.day == d).sum() and (b.day == d).sum()]
        print(f"  {nm:48s} good {len(a):3d} · {(a[raw] > 0).mean():.0%} · {a[raw].mean():+.2f} | other {len(b):3d} · {(b[raw] > 0).mean():.0%} · {b[raw].mean():+.2f} | t {tt:+.2f} · family p {(np.array(nl) >= abs(tt)).mean():.2f} · by day {'/'.join(dd)} · no {g.day.nunique()}-day top-coin {a.groupby('pair')[raw].sum().max() / max(a[raw].sum(), 1e-9):.0%} · ask>=6k {int((a.rb_ask_usd_05 >= 6000).sum())}")
for o, n in (("net24", "24 h"), ("net4", "4 h")):
    g = z[hi & z[o].notna()]; print(f"\n{n}: N2 HIGH ask >= $6k: {int((g.rb_ask_usd_05 >= 6000).sum())} · avg {g[g.rb_ask_usd_05 >= 6000][o].mean():+.2f} · WR {(g[g.rb_ask_usd_05 >= 6000][o] > 0).mean():.0%}; days {g.day.nunique()}; < $6k avg {g[g.rb_ask_usd_05 < 6000][o].mean():+.2f}")
