#!/usr/bin/env python3
"""RESULTS_PF_SIZE_2026-11-29 — per sleeve results on TODAY's filters + exits with profit factor, then EXH / HT size grid (research only).
Adds to SIZING_2026-11-29 (DL 668 session): the 20:58 export, the 0.95 price cap (DL 667, HT / WILLY drift), today's FB 0.2, PF. argv: ht65.pkl"""
import importlib, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; HT65 = sys.argv[1]; sys.argv = sys.argv[:1]
DD = importlib.import_module("DIST_DEEP_DIVE_2026-11-27"); DAY = 86_400_000; D = os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data"); rng = np.random.default_rng(1129)
ms = lambda s: pd.to_datetime(s, format="mixed").astype("datetime64[ns]").astype("int64") // 10**6
P = pd.read_csv(os.path.join(D, "before_after_1129_2058.csv")); P["xm"] = ms(P.cl); P["sl"] = P.s.map(dict(EXHAUSTION_SHORT="EXH", FRENZY_WILLY_HT="HT", DISTRIBUTION_SHORT="DIST", FRENZY_WILLY="WILLY", FLATBASE_SHORT="FB"))
t = pd.read_pickle(HT65); cap = t.drift <= .95 + 1e-9; cap |= t.drift.isna(); bl = set(zip(t[~cap].opened, t[~cap].pair)); P.loc[[(a, b) in bl and s == "HT" and not isinstance(q, str) for a, b, s, q in zip(P.op, P.pair, P.sl, P.blk)], "blk"] = "PRICE_CAP"
print("cap drops", [(a, b) for a, b in bl]); print(P[P.blk.notna()].groupby(["sl", "blk"]).net.agg(["size", "mean"]).round(2).to_string())
K = P[P.blk.isna()]; rows = [("batch", a, n, x) for a, n, x in zip(K.sl, K.net, K.xm)]
q = t[~t.FS & ~t.NH & ~t.BU & cap & (t.era != "B28")]; rows += [("master", "HT", n, x) for n, x in zip(q.net, q.xt)]
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); w = m[(m.entry_strategy == "FRENZY_WILLY") & m.stack_keep.astype(bool)]; rows += [("master", "WILLY", n, x) for n, x in zip(w.stack_pct, ms(w.closed_at))]
b = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv")); rows += [("master", "FB", n, x) for n, x in zip(b[b.src == "MASTER"].net, b[b.src == "MASTER"].tx)]
F = pd.DataFrame(rows, columns=["blk", "sl", "net", "xm"]); F["day"] = F.xm // DAY
E = pd.read_pickle(os.path.join(D, "runner_bt_exh_1129.pkl")); H = pd.read_pickle(os.path.join(D, "runner_bt_ht_1129.pkl")); k = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False); k = k[k.rsi1h >= 74.07]; dd = pd.to_datetime(k.entry_ms, unit="ms").dt.floor("D").map(DD.btc_dd()); k = k[~((dd <= -20) & (k.fund_last >= .005 - 1e-9))]
bb = b[b.src == "BT"]; BT = pd.concat([pd.DataFrame(dict(sl="EXH", net=E.net, day=E.xm // DAY)), pd.DataFrame(dict(sl="HT", net=H.net, day=H.xm // DAY)), pd.DataFrame(dict(sl="DIST", net=k.net_LIVE, day=k.LIVE_x // DAY)), pd.DataFrame(dict(sl="FB", net=bb.net, day=bb.tx // DAY))])
d = lambda s: int(pd.Timestamp(s).value // 10**6 // DAY); SIZE = dict(EXH=.5, HT=.5, DIST=.5, FB=.2, WILLY=.5); nt = lambda i: .24375 * i * 5
def pf(x): L = -x[x <= 0].sum(); return x[x > 0].sum() / L if L > 0 else np.inf
def eq(Z, S, a, c):
    r = (Z.net * Z.sl.map(S).map(nt) / 100).groupby(Z.day).sum().reindex(np.arange(a, c + 1), fill_value=0.); e = np.r_[1, (1 + r).cumprod()]; return (e[-1] ** (1 / len(r)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100
def res(Z, a, c, S=SIZE, lbl=""):
    x = Z.net.values.astype(float); z = eq(Z, S, a, c); s = np.sort(x)[::-1]; lo = (x.sum() - x.max()) / (len(x) - 1) if len(x) > 1 else np.nan; loo = pf(np.sort(x)[:-1]) if len(x) > 1 else np.nan
    print(f"{lbl:14s} {len(x):4d} · {(x>0).mean():.0%} · avg {x.mean():+.2f} · Σ {x.sum():+.1f} · W {x[x>0].mean() if (x>0).any() else 0:.2f} L {x[x<=0].mean() if (x<=0).any() else 0:.2f} · PF {pf(x):.2f} (ex-best {loo:.2f}) · BE {(-x[x<=0].mean())/(x[x>0].mean()-x[x<=0].mean()) if (x<=0).any() and (x>0).any() else 0:.0%} · DCR {z[0]:+.2f} DD {z[1]:.1f} worst {z[2]:.1f}")
B0, B1 = d("2026-11-18"), d("2026-11-29")
o = P; print("\n== as traded (booked), batch"); 
for s in SIZE:
    g = o[o.sl == s]; print(f"{s:6s} {len(g)} · {(g.booked>0).mean():.0%} · avg {g.booked.mean():+.2f} · PF% {pf(g.booked.values):.2f} · PF$ {pf(g.usd.values):.2f} · ${g.usd.sum():+.0f}")
print(f"BOOK {len(o)} PF$ {pf(o.usd.values):.2f} ${o.usd.sum():+.0f}")
print("\n== BATCH on today's stack (today's sizes)"); Z = F[F.blk == "batch"]
for s in SIZE: res(Z[Z.sl == s], B0, B1, lbl=s)
res(Z, B0, B1, lbl="BOOK"); res(Z[Z.sl != "FB"], B0, B1, lbl="BOOK no FB")
zz = Z.assign(net=Z.net * Z.sl.map(SIZE).map(nt)); print("BOOK size-weighted PF", round(pf(zz.net.values), 2), {s: round(zz[zz.sl == s].net.sum(), 1) for s in SIZE})
print("\n== MASTER (real, 10-23 → 11-17)"); 
for s in ("HT", "WILLY", "FB"): g = F[(F.blk == "master") & (F.sl == s)]; res(g, int(g.day.min()), d("2026-11-17"), lbl=s)
print("\n== REAL all"); 
for s in SIZE: g = F[F.sl == s]; res(g, int(g.day.min()), B1, lbl=s)
print("\n== BACKTEST"); 
for s in ("EXH", "HT", "DIST", "FB"):
    g = BT[BT.sl == s]; res(g, int(g.day.min()), d("2026-11-17"), lbl=s); h = g[g.day >= d("2025-07-01")]; res(h, d("2025-07-01"), d("2026-11-17"), lbl=s + " HOLD")
    print("   halves PF", {f"{y}": round(pf(v.net.values), 2) for y, v in g.groupby(pd.to_datetime(g.day * DAY, unit="ms").dt.year.astype(str) + "-H" + ((pd.to_datetime(g.day * DAY, unit="ms").dt.month > 6).astype(int) + 1).astype(str))})
def wil(p, n, z=1.645): return (p + z * z / 2 / n - z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)) / (1 + z * z / n)
print("\n== Kelly (invest-mult units; 0.5 = today)")
for nm, g in (("EXH real", F[F.sl == "EXH"]), ("EXH bt HOLDOUT", BT[(BT.sl == "EXH") & (BT.day >= d("2025-07-01"))]), ("EXH bt all", BT[BT.sl == "EXH"]), ("HT real", F[F.sl == "HT"]), ("HT batch", F[(F.sl == "HT") & (F.blk == "batch")]), ("HT master", F[(F.sl == "HT") & (F.blk == "master")]), ("WILLY real", F[F.sl == "WILLY"]), ("WILLY master", F[(F.sl == "WILLY") & (F.blk == "master")]), ("HT bt", BT[BT.sl == "HT"]), ("HT bt 26-H2", BT[(BT.sl == "HT") & (BT.day >= d("2026-07-01"))])):
    x = g.net.values; W, L, p = x[x > 0].mean(), -x[x <= 0].mean(), (x > 0).mean(); f = wil(p, len(x)); ky = lambda q: (q / L - (1 - q) / W) * 100 / 1.21875
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(3000)]; print(f"{nm:16s} N {len(x)} WR {p:.0%} floor {f:.0%} BE {L/(W+L):.0%} PF {pf(x):.2f} | Kelly {ky(p):+.2f} · at floor {ky(f):+.2f} · one stop at 0.5 = {L*.609:.1f} % of account | mean 5–95 % {np.percentile(bs,5):+.2f}…{np.percentile(bs,95):+.2f}")
    # clustering (several stops same day)
    dl = g.groupby("day").net.agg(["sum", "size"]); print("    worst 1 % day Σ", round(dl["sum"].quantile(.01), 1), "· max stops/day", int((g.net < -2).groupby(g.day).sum().max()), "· days", len(dl))
print("\n== size grid (one sleeve alone)")
for s in ("EXH", "HT"):
    for i in (.2, .25, .35, .5, .65, .75, 1.0):
        S = {s: i}; f = lambda Z, a, c: "%+.2f / DD %.1f / worst %.1f" % eq(Z, S, a, c); g = F[F.sl == s]
        print(f"{s} {i:<4} batch {f(g[g.blk == 'batch'], B0, B1)}", "| master " + f(g[g.blk == "master"], d("2026-10-23"), d("2026-11-17")) if s == "HT" else "", f"| real {f(g, int(g.day.min()), B1)} | BT 25-01→ {f(BT[BT.sl == s], d('2025-01-01'), d('2026-11-17'))} | BT 26-H2 {f(BT[BT.sl == s], d('2026-07-01'), d('2026-11-17'))}")
print("\n== whole book")
SETS = {"TODAY EXH .5 HT .5": {}, "EXH .35": dict(EXH=.35), "EXH .25": dict(EXH=.25), "HT .75": dict(HT=.75), "HT .75 WILLY .75 (DL 669)": dict(HT=.75, WILLY=.75), "HT .65": dict(HT=.65), "EXH .35 HT .75": dict(EXH=.35, HT=.75), "EXH .25 HT .75": dict(EXH=.25, HT=.75), "EXH .35 DIST .35": dict(EXH=.35, DIST=.35), "EXH .35 DIST .35 HT .65": dict(EXH=.35, DIST=.35, HT=.65), "HT .25": dict(HT=.25), "HT .35": dict(HT=.35), "EXH .35 HT .35": dict(EXH=.35, HT=.35)}
for n, c in SETS.items():
    S = {**SIZE, **c}; f = lambda Z, a, e: "%+.2f / %.1f / %.1f" % eq(Z, S, a, e); print(f"{n:26s} batch {f(Z, B0, B1)} | real 10-23→ {f(F, d('2026-10-23'), B1)} | BT 25-01→ {f(BT, d('2025-01-01'), d('2026-11-17'))} | BT 26-H2 {f(BT, d('2026-07-01'), d('2026-11-17'))}")
