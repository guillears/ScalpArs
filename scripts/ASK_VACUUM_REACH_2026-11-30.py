#!/usr/bin/env python3
"""The 43 seen sleeve trades split by the recorder book reach, concentration and luck (already-seen rows only). Research only."""
import contextlib, importlib.util, io, os, numpy as np, pandas as pd
R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sp = importlib.util.spec_from_file_location("t2", os.path.join(R, "scripts", "H4_ASK_VACUUM_THEORY2_2026-11-30.py")); T2 = importlib.util.module_from_spec(sp); sp.loader.exec_module(T2)
with contextlib.redirect_stdout(io.StringIO()): z = T2.main(write=False)
t = pd.read_pickle(os.path.join(R, "reports/ROUTE_B_SIGNALS_data/triggers_H.pkl.gz")); t = t[t.trigger == "H4_ask_vacuum"]
if "rb_reach_ask_pct" not in z: z = z.merge(t[["pair", "minute", "rb_reach_ask_pct"]], on=["pair", "minute"], how="left")
z = z[z.net24.notna()].copy(); z["deep"] = z.rb_reach_ask_pct >= .5
if "rb_spread_bps" in z: print("spread bps by reach", z.groupby("deep").rb_spread_bps.median().round(1).to_dict())
K = z[(z.eaten >= 3.64) & (z.rb_ask_usd_05 >= 6000)].copy()
def rd(nm, g):
    x = g.net24; days = sorted(g.day.unique()); pc = g.groupby("pair").net24.sum().sort_values(ascending=False); w = g.groupby("h4").net24.agg(["sum", "size"]); rng = np.random.default_rng(1); i = rng.integers(0, len(w), (4000, len(w))); b = w["sum"].values[i].sum(1) / w["size"].values[i].sum(1)
    print(f"\n{nm}: {len(g)} · {(x > 0).mean():.0%} · {x.mean():+.2f} | coins {g.pair.nunique()} · 4h windows {len(w)} · days {len(days)} | 4h CI {np.percentile(b, 2.5):+.2f} … {np.percentile(b, 97.5):+.2f}")
    print("  by day", {d: f"{(g.day == d).sum()} · {g[g.day == d].net24.mean():+.1f}" for d in days}); print("  top coins", pc.head(4).round(1).to_dict(), "total", round(x.sum(), 1), "| one per coin (first):", (lambda q: f"{len(q)} · {(q.net24 > 0).mean():.0%} · {q.net24.mean():+.2f}")(g.sort_values("minute").drop_duplicates("pair")))
    bd = g.groupby("day").net24.sum().idxmax(); print("  without best day", round(g[g.day != bd].net24.mean(), 2), "without best coin", round(g[g.pair != pc.index[0]].net24.mean(), 2), "without best 3 coins", round(g[~g.pair.isin(pc.index[:3])].net24.mean(), 2))
rd("SLEEVE 43", K); rd("reach >= 0.5", K[K.deep]); rd("reach < 0.5", K[~K.deep]); rd("ALL H4 triggers", z); rd("ALL H4, reach >= 0.5", z[z.deep]); rd("ALL H4, reach < 0.5", z[~z.deep])
rd("reach >= .5, not sleeve", z[z.deep & ~z.index.isin(K.index)])
d = z[z.deep]; rd("reach >= .5, eaten only", d[d.eaten >= 3.64]); rd("reach >= .5, ask only", d[d.rb_ask_usd_05 >= 6000])
# luck: shuffle the sleeve label over reach>=.5 rows is one split; the split of the 43 into 20 / 23 by a random 20 (within 4h window blocks rotated by window)
rng = np.random.default_rng(3); ob = K[K.deep].net24.mean() - K[~K.deep].net24.mean(); ws = K.groupby("h4"); n = 0
v = K.net24.to_numpy(); dv = K.deep.to_numpy(); wd = K.h4.to_numpy()
for _ in range(5000):
    y = v.copy()
    for k in np.unique(wd): q = np.where(wd == k)[0]; y[q] = y[q][rng.permutation(len(q))]
    n += (y[dv].mean() - y[~dv].mean()) >= ob
print("\nsplit gap", round(ob, 2), "one-sided luck p, shuffled inside 4 h windows", n / 5000)
n = 0
for _ in range(5000): p = rng.permutation(dv); n += (v[p].mean() - v[~p].mean()) >= ob
print("plain shuffle p", n / 5000); z.to_pickle(os.path.join(R, "reports/ASK_VACUUM_BT_2026-11-30_data/seen_z.pkl")); print("cost src", K.groupby("deep").h_cost_src.value_counts().to_dict())
