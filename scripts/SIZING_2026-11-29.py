#!/usr/bin/env python3
"""SIZING_2026-11-29 — per-sleeve size from real fills (master + current batch) on TODAY's filters and exits, cross-checked on the backtest (research only).
Prior: SIZING_EXH_FLATBASE 11-18 (EXH 0.15, FB 0.25), DL 547 (Kelly at the one-sided 95 % Wilson WR floor), DIST_WL Kelly. New: today's filters, HT / DIST / WILLY, B28.
notional = 0.24375 × invest × 5 × equity (0.5 → 0.61). Size in the backtest has one position per coin per sleeve; shared-book slots, depth caps and slot
conflicts are not simulated. Real HT / FB / WILLY / EXH / DIST = the sets of the 11-29 before → after + MASTER. argv: ht65.pkl fb_wl.pkl"""
import importlib, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; HT65, FBW = sys.argv[1:3]; sys.argv = sys.argv[:1]
DD = importlib.import_module("DIST_DEEP_DIVE_2026-11-27"); DAY = 86_400_000; D = os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data")
ms = lambda s: pd.to_datetime(s, format="mixed").astype("datetime64[ns]").astype("int64") // 10**6
P = pd.read_csv(os.path.join(D, "before_after_1129.csv")); P = P[P.blk.isna()].copy(); P["xm"] = ms(P.cl); P["sl"] = P.s.map(dict(EXHAUSTION_SHORT="EXH", FRENZY_WILLY_HT="HT", DISTRIBUTION_SHORT="DIST", FRENZY_WILLY="WILLY", FLATBASE_SHORT="FB"))
rows = [("batch", a, n, x) for a, n, x in zip(P.sl, P.net, P.xm)]
t = pd.read_pickle(HT65); t = t[~t.FS & ~t.NH & ~t.BU & (t.era != "B28")]; rows += [("master", "HT", n, x) for n, x in zip(t.net, t.xt)]
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); w = m[(m.entry_strategy == "FRENZY_WILLY") & m.stack_keep.astype(bool)]
rows += [("master", "WILLY", n, x) for n, x in zip(w.stack_pct, ms(w.closed_at))]
b = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv")); rows += [("master", "FB", n, x) for n, x in zip(b[b.src == "MASTER"].net, b[b.src == "MASTER"].tx)]
F = pd.DataFrame(rows, columns=["blk", "sl", "net", "xm"]); F["day"] = F.xm // DAY
E = pd.read_pickle(os.path.join(D, "runner_bt_exh_1129.pkl")); H = pd.read_pickle(os.path.join(D, "runner_bt_ht_1129.pkl"))
k = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False); k = k[k.rsi1h >= 74.07].copy(); dd = DD.btc_dd(); k["dd30"] = pd.to_datetime(k.entry_ms, unit="ms").dt.floor("D").map(dd)
fl = pd.to_numeric(k.fund_last, errors="coerce"); print("DIST fund_last scale", fl.describe().round(6).to_dict(), [c for c in k.columns if "ms" in c or c in ("day", "xm", "exit_ms")]); unit = 0.005 if fl.abs().median() > 0.001 else 0.00005
k = k[~((k.dd30 <= -20) & (fl >= unit))]; bb = b[b.src == "BT"]; xd = pd.to_numeric(k.get("exit_ms", k.entry_ms)) // DAY
BT = pd.concat([pd.DataFrame(dict(sl="EXH", net=E.net, day=E.xm // DAY)), pd.DataFrame(dict(sl="HT", net=H.net, day=H.xm // DAY)), pd.DataFrame(dict(sl="DIST", net=k.net_LIVE, day=xd)), pd.DataFrame(dict(sl="FB", net=bb.net, day=bb.tx // DAY))]); print("BT spans", {s: (len(g), str(pd.to_datetime(g.day.min() * DAY, unit="ms"))[:10], str(pd.to_datetime(g.day.max() * DAY, unit="ms"))[:10]) for s, g in BT.groupby("sl")})
def wil(p, n, z=1.645): return (p + z * z / 2 / n - z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)) / (1 + z * z / n)
def kel(p, W, L): return (p / L - (1 - p) / W) * 100      # × equity notional, W / L in %
def logk(x):                                       # growth-optimal notional by fill, empirical
    g = np.linspace(0, 8, 801); return g[np.argmax([np.log1p(np.maximum(a * x / 100, -.999)).mean() for a in g])]
def row(x, lbl):
    x = np.asarray(x, float); W, L = x[x > 0].mean(), -x[x <= 0].mean() if (x <= 0).any() else np.nan; p = (x > 0).mean(); f = wil(p, len(x)); LL = L if L == L else 4.; return f"{lbl:16s} {len(x):5d} · WR {p:.0%} · floor {f:.0%} · BE {LL/(W+LL):.0%} · avg {x.mean():+.2f} W {W:.2f} L {LL:.2f} · Kelly {kel(p, W, LL):+.2f} · Kelly@floor {kel(f, W, LL):+.2f}"
for s in ("EXH", "HT", "DIST", "FB", "WILLY"):
    g = F[F.sl == s]; print(row(g.net, s + " real"))
    for q in ("master", "batch"):
        if len(g[g.blk == q]): print("   ", q, len(g[g.blk == q]), f"{(g[g.blk == q].net > 0).mean():.0%} {g[g.blk == q].net.mean():+.2f} sum {g[g.blk == q].net.sum():+.1f}")
    z = BT[BT.sl == s]
    if len(z):
        print(row(z.net, s + " bt")); hd = z[z.day >= int(pd.Timestamp("2025-07-01").value // 10**6 // DAY)]; print(row(hd.net, s + " bt HOLDOUT")); print("     worst day stops", int((z.net < -2).groupby(z.day).sum().max()), "· worst-day sum %", round(z.groupby("day").net.sum().min(), 1), "· 1 % day", round(z.groupby("day").net.sum().quantile(.01), 1))
nt = lambda inv: 0.24375 * inv * 5
SETS = {"BEFORE (0.5 all)": dict(EXH=.5, HT=.5, DIST=.5, FB=.5, WILLY=.5), "A only FB 0.25": dict(EXH=.5, HT=.5, DIST=.5, FB=.25, WILLY=.5), "B FB 0.2": dict(EXH=.5, HT=.5, DIST=.5, FB=.2, WILLY=.5),
        "C FB .25 HT .75": dict(EXH=.5, HT=.75, DIST=.5, FB=.25, WILLY=.5), "D EXH .35 FB .2 DIST .35": dict(EXH=.35, HT=.5, DIST=.35, FB=.2, WILLY=.5), "E EXH .25 FB .2 DIST .25 HT .5": dict(EXH=.25, HT=.5, DIST=.25, FB=.2, WILLY=.5),
        "F EXH .25 FB .2 DIST .2 HT .75": dict(EXH=.25, HT=.75, DIST=.2, FB=.2, WILLY=.5), "G 11-18 rec EXH .15 FB .25 DIST .15 HT .35": dict(EXH=.15, HT=.35, DIST=.15, FB=.25, WILLY=.25), "H no FB": dict(EXH=.5, HT=.5, DIST=.5, FB=0, WILLY=.5),
        "I EXH .2 HT .2 DIST .2 FB .2": dict(EXH=.2, HT=.2, DIST=.2, FB=.2, WILLY=.2), "K EXH .35 HT .75 DIST .35 FB .2": dict(EXH=.35, HT=.75, DIST=.35, FB=.2, WILLY=.5), "L EXH .5 HT .75 DIST .5 FB .2": dict(EXH=.5, HT=.75, DIST=.5, FB=.2, WILLY=.5), "J no HT (bt)": dict(EXH=.25, HT=0, DIST=.2, FB=.2, WILLY=0)}
def eq(Z, S, d0, d1):
    r = (Z.net * Z.sl.map(S).map(nt) / 100).groupby(Z.day).sum().reindex(np.arange(d0, d1 + 1), fill_value=0.); e = np.r_[1, (1 + r).cumprod()]; return f"DCR {(e[-1] ** (1 / len(r)) - 1) * 100:+.2f} DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.1f} worst {r.min() * 100:.1f}"
d = lambda s: int(pd.Timestamp(s).value // 10**6 // DAY)
BLK = {"B19-24 10-07→10-22": (F, d("2026-10-07"), d("2026-10-22")), "B25 10-23→11-10": (F, d("2026-10-23"), d("2026-11-10")), "B26-27 11-11→11-17": (F, d("2026-11-11"), d("2026-11-17")), "batch 11-18→29": (F, d("2026-11-18"), d("2026-11-29")), "REAL 10-23→11-29": (F, d("2026-10-23"), d("2026-11-29")),
       "BT 2025-01→2026-11-17 (4 sleeves)": (BT, d("2025-01-01"), d("2026-11-17")), "BT 26-H2": (BT, d("2026-07-01"), d("2026-11-17")), "BT 26-H1": (BT, d("2026-01-01"), d("2026-06-30")), "BT 25-H2": (BT, d("2025-07-01"), d("2025-12-31")), "BT 25-H1": (BT, d("2025-01-01"), d("2025-06-30"))}
for bn, (Z, a, c) in BLK.items():
    z = Z[(Z.day >= a) & (Z.day <= c)]; print(f"\n## {bn}: {len(z)} fills {z.groupby('sl').size().to_dict()}")
    for n, S in SETS.items(): print(f"   {n:46s} {eq(z, S, a, c)}")
print("\nbatch per sleeve by size"); z = F[F.blk == "batch"]
for s in ("EXH", "HT", "DIST", "FB"):
    for i in (.1, .2, .25, .35, .5, .75): print("  ", s, i, "batch", eq(z[z.sl == s], {s: i}, d("2026-11-18"), d("2026-11-29")), "| master", eq(F[(F.blk == "master") & (F.sl == s)], {s: i}, d("2026-10-23"), d("2026-11-17")) if len(F[(F.blk == "master") & (F.sl == s)]) else "-", "| BT", eq(BT[BT.sl == s], {s: i}, d("2025-01-01"), d("2026-11-17")))
print("BT daily corr", BT.groupby(["day", "sl"]).net.sum().unstack().fillna(0).corr().round(2).to_dict())
