#!/usr/bin/env python3
"""BATCH28 (11-18 → 11-29) per sleeve: AS TRADED → every filter and exit armed TODAY (research only). One size 0.61 × equity, DCR / max DD over
every calendar day 11-18 → 11-29 (the last one partial; open trades out). A fill already taken under today's exit keeps its BOOKED result; an older one is
re-priced (EXH: reports/BATCH28_REVIEW_2026-11-27_data/exh_batch_repriced.csv, funding in · HT: 1m walk of HT_MARGIN_STUDY, +6 / −4 · FLATBASE: KERNEL's stop
with the funding stop, scout_fb_net_tp_653.walk_fill). Filters: EXH no-spot, SSC_OIVOL, BEAR80, EARLY_SPIKE · DIST crash-funding · FB FUNDING_ABOVE_BASE ·
HT FAILED_SPIKE, NEAR_HIGH (decision price), BURST. Slots and the shared book are not re-simulated."""
import os, sys, glob, warnings, importlib
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]
import scout_fb_net_tp_653 as FB
o = pd.read_csv(sys.argv[1], low_memory=False); o = o[o.status == "CLOSED"].copy(); o["ts"] = pd.to_datetime(o.opened_at); o["cl"] = pd.to_datetime(o.closed_at)
DAYS = pd.date_range("2026-11-18", "2026-11-29"); X = 0.61
def m(net, cl):
    r = (pd.Series(np.asarray(net, float)) * X / 100).groupby(pd.to_datetime(pd.Series(np.asarray(cl))).dt.normalize()).sum().reindex(DAYS).fillna(0); eq = (1 + r).cumprod(); e = np.r_[1, eq]
    return (eq.iloc[-1] ** (1 / len(DAYS)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100
def st(net, cl):
    net = np.asarray(net, float); 
    if not len(net): return "0"
    a, b, c = m(net, cl); return f"{len(net)} · {(net > 0).mean():.0%} · {net.mean():+.2f} · Σ {net.sum():+.1f} · DCR {a:+.2f} · DD {b:.1f} · worst day {c:.1f}"
K = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "exh_batch_repriced.csv")); K["key"] = K.pair + pd.to_datetime(K["T"], unit="ms").dt.strftime("%Y-%m-%dT%H:%M")
out = {}; parts = []
for r in o.to_dict("records"):
    s, net, cl, blk = r["entry_strategy"], float(r["pnl_percentage"]), r["cl"], ""
    if s == "EXHAUSTION_SHORT":
        k = K[K.key == r["pair"] + r["opened_at"][:16]]
        if r["ts"] < pd.Timestamp("2026-11-21 21:09"):
            assert len(k) == 1, (r["pair"], r["opened_at"], len(k)); net = float(k.net.iloc[0]); cl = pd.to_datetime(int(k.xm.iloc[0]), unit="ms")
        if len(k) and (k.blk_nospot.iloc[0] or k.blk_ssc.iloc[0]): blk = "no-spot / SSC"
        elif float(r["entry_bear_pct"]) > 80: blk = "BEAR80"
        elif float(r["entry_frenzy_hours"]) < 0.5: blk = "EARLY_SPIKE"
    elif s == "DISTRIBUTION_SHORT" and float(r["entry_funding_rate"]) >= 0.00005 - 1e-12: blk = "crash-funding"
    elif s == "FLATBASE_SHORT":
        if float(r["entry_funding_rate"]) > 0.00005: blk = "FUNDING_ABOVE_BASE"
        if r["pair"] == "KERNELUSDT":
            w = FB.walk_fill(r["pair"], int(r["ts"].value // 10**6), float(r["entry_price"])); assert isinstance(w, dict), w; net = float(w["NTP_net"])
    elif s == "FRENZY_WILLY_HT": pass
    parts.append(dict(s=s, pair=r["pair"], op=r["opened_at"][:16], booked=float(r["pnl_percentage"]), usd=float(r["pnl"]), cl0=r["cl"], net=net, cl=cl, blk=blk))
P = pd.DataFrame(parts)
t = pd.read_pickle(sys.argv[2]); t = t[t.era == "B28"].copy(); t["op"] = t.opened; hk = {(a, b): (n, x, fs, nh, bu) for a, b, n, x, fs, nh, bu in zip(t.op, t.pair, t.net, t.xt, t.FS, t.NH, t.BU)}
for i, q in P[P.s == "FRENZY_WILLY_HT"].iterrows():
    n, x, fs, nh, bu = hk[(q.op, q.pair)]
    if q.op < "2026-11-21T21:09": P.loc[i, ["net"]] = n; P.at[i, "cl"] = pd.to_datetime(x, unit="ms")
    P.at[i, "blk"] = "FAILED_SPIKE" if fs else "NEAR_HIGH" if nh else "BURST" if bu else ""
for s, g in P.groupby("s"):
    k = g[g.blk == ""]; print(f"\n{s}\n  as traded     {st(g.booked, g.cl0)} · ${g.usd.sum():+.0f}\n  today's exit  {st(g.net, g.cl)}\n  + filters     {st(k.net, k.cl)}\n  filtered out  {len(g) - len(k)} {g[g.blk != ''].groupby('blk').net.agg(['size', 'mean']).round(2).to_dict('index')}")
    n = np.asarray(k.net); print("  LOO avg", f"{min((n.sum() - z) / (len(n) - 1) for z in n):+.2f}..{max((n.sum() - z) / (len(n) - 1) for z in n):+.2f}" if len(n) > 1 else "")
k = P[P.blk == ""]; print("\nBOOK as traded", st(P.booked, P.cl0), f"${P.usd.sum():+.0f}", "\nBOOK today   ", st(k.net, k.cl)); kx = k[k.s != "FLATBASE_SHORT"]; print("BOOK today without Flatbase", st(kx.net, kx.cl)); print("BOOK since 11-27 20:45 (all filters live), booked", st(P[P.op >= '2026-11-27T20:45'].booked, P[P.op >= '2026-11-27T20:45'].cl0))
a=P[P.op < "2026-11-27T20:45"]; b=P[P.op >= "2026-11-27T20:45"]; print("new-period by sleeve", {s: (len(g), round(g.booked.mean(), 2), round(g.usd.sum())) for s, g in b.groupby("s")}); P.to_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "before_after_1129.csv"), index=False)
