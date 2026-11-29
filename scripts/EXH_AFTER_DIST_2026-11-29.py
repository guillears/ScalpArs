#!/usr/bin/env python3
"""EXH_AFTER_DIST_2026-11-29 — see reports/EXH_AFTER_DIST_2026-11-29_PREREG.md (research only). argv: orders export."""
import importlib, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]
DD = importlib.import_module("DIST_DEEP_DIVE_2026-11-27"); W = DD.W; HR, DAY, SZ = 3_600_000, 86_400_000, .61; rng = np.random.default_rng(1129)
B = pd.read_pickle(os.path.join(R, "reports/BATCH28_REVIEW_2026-11-27_data/runner_bt_exh_1129.pkl")).sort_values("entry_ms").reset_index(drop=True)
t = pd.read_csv(os.path.join(R, "reports/DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False)
dd = DD.btc_dd(); t["dd"] = dd.reindex(pd.to_datetime(t.entry_ms, unit="ms").dt.normalize()).values
t["live"] = t.in_LIVE.astype(bool); K = t[(t.rsi1h >= 74.07) & t.net_LIVE.notna()].copy(); n0 = len(K); K = K[~((K.dd <= -20) & (K.fund_last >= .005 - 1e-9))]; S = t[t.net_LIVE.notna()].copy()
print("EXH pool", len(B), f"{(B.net>0).mean():.1%} {B.net.mean():+.2f}", "hrs<0.5:", (B.hrs < .5).sum(), "bear>80:", (B.bear > 80).sum(), "| DIST kept", n0, "→", len(K), f"{(K.net_LIVE>0).mean():.1%} {K.net_LIVE.mean():+.2f}", "in_LIVE share", K.live.mean(), "signals", len(S))
px = {}
def price(p, ms):
    if p not in px: px[p] = W.load(p)
    z = px[p]
    if z is None: return np.nan
    k = np.searchsorted(z[0], ms) - 1
    return float(z[4][k]) if 0 <= k < len(z[0]) else np.nan
def tag(D, X):
    G = {p: g.sort_values("entry_ms") for p, g in D.groupby("pair")}; o = []
    for r in X.itertuples():
        g = G.get(r.pair); rec = dict(st="none", gap=np.nan, dnet=np.nan, dent=np.nan, dx=np.nan)
        if g is not None:
            e = g.entry_ms.values; m = e < r.entry_ms; m &= (e >= r.spike_ms) if np.isfinite(r.spike_ms) else (e >= r.entry_ms - 72 * HR)
            if m.any():
                q = g[m].iloc[-1]; rec = dict(st="OPEN" if q.LIVE_x > r.entry_ms else ("WON" if q.net_LIVE > 0 else "LOST"), gap=(r.entry_ms - q.LIVE_x) / HR, dnet=q.net_LIVE, dent=q.entry_ms, dx=q.LIVE_x)
        o.append(rec)
    return pd.DataFrame(o, index=X.index)
B = B.join(tag(K, B)); B = B.join(tag(S, B).add_prefix("s_"))
B["hb"] = pd.cut(B.hrs, [0, 1, 4, 12, 24, 80], labels=False); w, l = B.net[B.net > 0], B.net[B.net <= 0]; BE = -l.mean() / (w.mean() - l.mean()); print("breakeven WR", round(BE, 3))
def line(nm, m):
    g = B[m]; n = len(g)
    if n < 5: print(f"{nm:42s} {n}"); return
    r = B[~m]; d = g.net.mean() - r.net.mean(); nl = []; v = B.net.values; st = B.groupby(["half", "hb"]).indices; mv = m.values
    for _ in range(1000):
        s = 0.
        for ix in st.values():
            c = mv[ix].sum()
            if c: s += v[rng.choice(ix, c, replace=False)].sum()
        nl.append(s / n)
    nl = np.array(nl); x = g.net.mean(); pv = 2 * min((nl <= x).mean(), (nl >= x).mean()); gd = g.groupby("day").net.agg(["sum", "size"]).values; bs = [(lambda q: q[:, 0].sum() / q[:, 1].sum())(gd[rng.integers(0, len(gd), len(gd))]) for _ in range(2000)]
    des, h = g[g.blk == "DESIGN"], g[g.blk == "HOLDOUT"]; ls = g[g.net < 0].groupby("pair").net.sum(); hp = g.groupby("half").net.mean()
    print(f"{nm:42s} {n} · {(g.net>0).mean():.0%} · {x:+.2f} | vs others {d:+.2f} · luck p {min(pv,1):.2f} | P(<0) {np.mean(np.array(bs)<0):.2f} | DESIGN {len(des)} {des.net.mean():+.2f} · HOLDOUT {len(h)} {h.net.mean():+.2f} | halves+ {(hp>0).sum()}/{len(hp)} | days {g.day.nunique()} worst-pair share {ls.min()/ls.sum():.0%} | matched rest {nl.mean():+.2f}")
print("\n== status of the last DIST trade on the coin (same spike)"); 
for s in ("none", "OPEN", "WON", "LOST"): line(s, B.st == s)
for lo, hi in ((0, .5), (0, 1), (0, 6), (0, 24), (0, 72)):
    for s in ("WON", "LOST"): line(f"after DIST {s} gap ≤ {hi} h", (B.st == s) & (B.gap <= hi))
line("after DIST (any closed) gap ≤ 6 h PRIMARY", B.st.isin(["WON", "LOST"]) & (B.gap <= 6)); line("WON 6–72 h", (B.st == "WON") & (B.gap > 6))
c = B.st.isin(["WON", "LOST"]); B["rel"] = np.nan
for i in B.index[c | (B.st == "OPEN")]: B.at[i, "rel"] = (price(B.pair[i], B.entry_ms[i]) / price(B.pair[i], B.dent[i]) - 1) * 100
print("\n== EXH price vs the DIST entry price"); 
for nm, m in (("EXH ≥ DIST entry", c & (B.rel >= 0)), ("EXH below by 0–5 %", c & (B.rel < 0) & (B.rel > -5)), ("EXH below by ≥ 5 %", c & (B.rel <= -5)), ("WON ∧ EXH below the DIST entry (ROBO)", (B.st == "WON") & (B.rel < 0)), ("WON ∧ EXH above the DIST entry", (B.st == "WON") & (B.rel >= 0))): line(nm, m)
print("\n== any DIST signal before (incl. RSI-refused) "); line("signal before ≤ 6 h (entry gap)", (B.entry_ms - B.s_dent <= 6 * HR)); line("signal before ≤ 1 h", (B.entry_ms - B.s_dent <= HR)); line("signal before, any", B.s_st != "none")
def dcr(m):
    r = (B[m].net * SZ / 100).groupby(B[m].xm // DAY).sum().reindex(range(int(B.xm.min() // DAY), int(B.xm.max() // DAY) + 1), fill_value=0); e = np.r_[1, (1 + r).cumprod()]; return f"DCR {(e[-1] ** (1/len(r)) - 1)*100:+.2f} DD {(e/np.maximum.accumulate(e)-1).min()*100:.1f} worst {r.min()*100:.1f}"
print("\n== before → after (EXH alone)"); held = B.st == "OPEN"; P = ~held
print("pool", dcr(B.net > -99)); print("engine (pair held out)", P.sum(), f"{B[P].net.mean():+.2f}", dcr(P))
for nm, m in (("block after DIST WON ≤6h", P & ~((B.st == "WON") & (B.gap <= 6))), ("block after DIST any ≤6h", P & ~(c & (B.gap <= 6))), ("block after DIST LOST ≤24h", P & ~((B.st == "LOST") & (B.gap <= 24))), ("block every EXH after a DIST", P & ~c)): print(nm, m.sum(), f"{B[m].net.mean():+.2f}", dcr(m))
# mirror
E = B[["pair", "entry_ms", "xm", "net"]]; GG = {p: g for p, g in E.groupby("pair")}; mm = []
for r in K.itertuples():
    g = GG.get(r.pair); s = "none"
    if g is not None:
        q = g[(g.entry_ms < r.entry_ms) & (g.entry_ms >= r.spike_ms)]
        if len(q): q = q.iloc[-1]; s = "OPEN" if q.xm > r.entry_ms else ("WON" if q.net > 0 else "LOST")
    mm.append(s)
K["m"] = mm; k = K[K.entry_ms >= B.entry_ms.min()]; print("\n== mirror: DIST after EXH", k.groupby("m").net_LIVE.agg(["size", "mean", lambda x: (x > 0).mean()]).round(2).to_string())
# real
o = pd.read_csv(sys.argv[1], low_memory=False); o = o[o.entry_strategy.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT"])]; o["op"] = pd.to_datetime(o.opened_at); o["cl"] = pd.to_datetime(o.closed_at); q = o[o.entry_strategy == "EXHAUSTION_SHORT"]; d = o[o.entry_strategy == "DISTRIBUTION_SHORT"]; print("\n== real", len(q), "EXH", len(d), "DIST")
res = []
for r in q[q.status == "CLOSED"].itertuples():
    x = d[(d.pair == r.pair) & (d.op < r.op) & (d.op >= r.op - pd.Timedelta(hours=72))]
    if len(x): x = x.iloc[x.op.argmax()]; res.append((r.pair, str(r.op)[5:16], round((r.op - x.cl).total_seconds() / 3600, 2), "WON" if x.pnl > 0 else "LOST", round(x.pnl_percentage, 2), round(r.pnl_percentage, 2), round(r.entry_price / x.entry_price * 100 - 100, 1)))
print(pd.DataFrame(res, columns="pair exh_open gap_h dist dist_net exh_net rel_to_dist_entry".split()).to_string())
B.to_csv(os.path.join(R, "reports/EXH_AFTER_DIST_2026-11-29_rows.csv"), index=False, columns=["pair", "entry_ms", "xm", "net", "half", "blk", "hrs", "st", "gap", "dnet", "rel"])
