#!/usr/bin/env python3
"""WILLY_HT price cap 1.0 -> 0.95 — see reports/HT_PRICE_CAP_STUDY_2026-11-29_PREREG.md. Entry at the rebuilt ORDER price x 1.001, exit +6 / -4 / 24 h on 1m from the
next minute, funding in. Ticks: $CAP_SCRATCH/ticks (HT_PRICE_CAP_TICKS). Research only."""
import importlib, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; sys.dont_write_bytecode = True
FA = importlib.import_module("FAILED_SPIKE_AUDIT_2026-11-29"); C, AU, MIN, HR, DAY = FA.C, FA.AU, FA.MIN, FA.HR, FA.DAY
TK = os.path.join(os.environ["CAP_SCRATCH"], "ticks"); rng = np.random.default_rng(1129)
d = pd.read_csv(os.path.join(R, "reports", "HT_BLOCKERS_AUDIT_2026-11-27.csv")); d["te"] = d.te.astype("int64") // MIN * MIN
d["k"] = (d.vs_vwap > 0) & ~d.NH.astype(bool) & ~d.BU.astype(bool)
def px(t, p, ms):
    i = np.searchsorted(t, ms, "right") - 1; return p[i] if i >= 0 else np.nan
rows = []
for r in d.to_dict("records"):
    f = f"{TK}/{r['pair']}_{r['te']}.npz"
    if not os.path.exists(f): continue
    z = np.load(f); t, p, te = z["t"], z["p"], r["te"]
    if len(t) < 5: continue
    o = {f"p{s}": px(t, p, te + int(s * 1000)) for s in (1, 3, 6, 8, 9.7, 12, 40, 69)}
    D, O = o["p3"], o["p9.7"]; a = C.k1m(r["pair"], te, te + DAY + 2 * MIN)
    if a is None or not (O > 0 and D > 0): continue
    g = C.grid(a, te, te + DAY + MIN); i0 = 1                                  # exit checks from the next minute (the entry minute's remaining seconds are not used)
    E = O * 1.001; tp, sl = AU.ht_px(E, 6.0, 4.0); ft, fr = C.funding(r["pair"]); F = C.fund_cum(g["t"], g["o"], E, 1, ft, fr, te)
    w = C.walk(g, i0, min(i0 + 1440, len(g["t"])), E, 1, tp, sl, F, 0.10, C.TAKER, "price", 4.0)
    if w is None: continue
    h, l = g["h"][1:1441], g["l"][1:1441]; st = np.nonzero(l <= sl)[0]; js = st[0] if len(st) else len(l); up = np.nonzero(h >= E * 1.01)[0]
    rows.append(dict(pair=r["pair"], te=te, k=r["k"], half=r["half"], net=w["net"], why=w["why"], xt=int(g["t"][w["j"]]), net0=r["net"], move=(O / D - 1) * 100, m8=(o["p8"] / D - 1) * 100, m12=(o["p12"] / D - 1) * 100, m1=(O / o["p1"] - 1) * 100,
                     worked=bool(len(up) and up[0] < js), reach=(h[:max(js, 1)].max() / E - 1) * 100, rev40=(o["p40"] / O - 1) * 100, rev69=(o["p69"] / O - 1) * 100))
F = pd.DataFrame(rows).sort_values("te").reset_index(drop=True); F["day"] = pd.to_datetime(F.te, unit="ms").dt.strftime("%Y-%m-%d"); F["mon"] = F.day.str[:7]
def opc(x):
    last, k = {}, []
    for i, p, te, xt in zip(x.index, x.pair, x.te, x.xt):
        if not (p in last and te < last[p]): last[p] = xt; k.append(i)
    return x.loc[k]
s = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
def pn(g, n=3000):
    if len(g) < 5: return float("nan")
    u = g.day.unique(); ix = [g.net.values[g.day.values == q] for q in u]; return float(np.mean([np.concatenate([ix[i] for i in rng.integers(0, len(u), len(u))]).mean() < 0 for _ in range(n)]))
def dc(g, span):
    D = pd.date_range(*span); r = (g.net * .61 / 100).groupby(pd.to_datetime(g.xt, unit="ms").dt.floor("D")).sum().reindex(D, fill_value=0); e = np.r_[1, (1 + r).cumprod()]; return f"DCR {(e[-1] ** (1 / len(D)) - 1) * 100:+.2f} DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.0f}"
K = opc(F[F.k]); A = opc(F); print("setups with ticks", len(F), "of", len(d), "| kept by today's filters", int(F.k.sum()), "of", int(d.k.sum()), "| one per coin", len(K), "| move: median", round(F.move.median(), 2), "p90", round(F.move.quantile(.9), 2), "p99", round(F.move.quantile(.99), 2))
BD = [-99, 0, .3, .5, .7, .95, 1.0, 1.5, 99]
for lab, G in (("KEPT by today's filters", K), ("ALL setups", A)):
    print("\n##", lab, s(G), "rank corr move/net", round(G.move.rank().corr(G.net.rank()), 3), "| D at 1 s", round(G.m1.rank().corr(G.net.rank()), 3), "| O at 8 s / 12 s", round(G.m8.rank().corr(G.net.rank()), 3), round(G.m12.rank().corr(G.net.rank()), 3))
    for a, b in zip(BD[:-1], BD[1:]):
        g = G[(G.move > a) & (G.move <= b)]; print(f"  {a}..{b}: {s(g)} days {g.day.nunique()} P(mean<0) {pn(g):.2f} worked {g.worked.mean():.0%} reach {g.reach.median():+.1f} next 30 s {g.rev40.median():+.2f} 60 s {g.rev69.median():+.2f}" if len(g) else f"  {a}..{b}: 0")
    sp = (pd.to_datetime(G.te.min(), unit="ms").floor("D"), pd.to_datetime(G.xt.max(), unit="ms").floor("D"))
    for c in (99, 2, 1.5, 1.0, .95, .9, .8, .7, .5, .3):
        g = G[G.move <= c]; z = G[G.move > c]; print(f"  cap {c}: kept {s(g)} Σ {g.net.sum():+.0f} {dc(g, sp)} | killed {s(z)} P {pn(z):.2f} | by half " + " ".join(f"{h} {x.net.mean():+.2f}" for h, x in g.groupby("half")))
    print("  same bag: 0.8–1.0", s(G[(G.move > .8) & (G.move <= 1)]), "| 1.0–1.5", s(G[(G.move > 1) & (G.move <= 1.5)]), "| > 1.0", s(G[G.move > 1]), "| < 0.8", s(G[G.move <= .8]))
    caps = [2, 1.5, 1.0, .95, .9, .8, .7, .5, .3]; y = G.net.values; M = [(G.move > c).values for c in caps]; M = [q for q in M if 8 <= q.sum() <= len(G) - 8]
    def st(v): return np.array([(v[q].mean() - v[~q].mean()) / np.sqrt(v.var() * (1 / q.sum() + 1 / (~q).sum())) for q in M])
    o = st(y).min(); ix = [np.nonzero(G.mon.values == m)[0] for m in G.mon.unique()]; c_ = 0
    for _ in range(3000):
        v = y.copy()
        for i in ix: v[i] = v[rng.permutation(i)]
        c_ += st(v).min() <= o
    print("  luck p (best cap, month-stratified)", round((1 + c_) / 3001, 3))
# calibration on real fills: the rebuild vs the live drift stamp, where the ticks are cached
H = pd.read_pickle(sys.argv[1]) if len(sys.argv) > 1 else None
if H is not None:
    cc = []
    for p, te, dr in zip(H.pair, H.te, H.drift):
        ds = pd.to_datetime(te, unit="ms").strftime("%Y-%m-%d")
        for sub in ("ticks", "ticks_q"):
            f = os.path.join(R, "reports", "backtest_cache", sub, p, ds + ".npz")
            if os.path.exists(f):
                z = np.load(f); m = (z["t"] >= te - 5000) & (z["t"] < te + 20000); cc.append((dr, (px(z["t"][m], z["p"][m], te + 9700) / px(z["t"][m], z["p"][m], te + 3000) - 1) * 100)); break
    c = pd.DataFrame(cc, columns=["live", "rb"]).dropna(); print("\nCALIBRATION real fills with cached ticks", len(c), "corr", round(c.live.corr(c.rb), 2), "median |diff|", round((c.live - c.rb).abs().median(), 3))
