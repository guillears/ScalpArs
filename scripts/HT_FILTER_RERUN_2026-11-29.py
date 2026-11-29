#!/usr/bin/env python3
"""HT_FILTER_RERUN_2026-11-29 — the REAL-data comparison of WILLY_HT's NEAR_HIGH and BURST blockers, with correct labels (research only).
Why: HT_FILTER_THEORY_AUDIT_2026-11-28 left FAILED_SPIKE empty on every fill (its loader), so its real "kept by all filters" group held fills
FAILED_SPIKE refuses. Here every FILL gets FS from its own stamp (entry_frenzy_vs_vwap_pct <= 0) and H from entry_frenzy_willy_spike_high,
taking the last non-null value across the order exports. Outcomes (+6 net / -4 / 24 h) are RE-PRICED at the entry minute (the audit entered one minute late).
Design per filter: the setups the OTHER TWO filters pass — blocked vs kept — per period, LOO, day-clustered bootstrap, label shuffle.
The backtest half of the audit (labels were right) is not repeated. Out: reports/HT_FILTER_RERUN_2026-11-29_tables.txt"""
import glob, importlib.util, os, sys
import numpy as np
import pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(20261129)
A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
A = A[A.cohort == "REAL"].copy()
# the audit passed te WITH seconds, so its walk entered at the NEXT minute's open (~51 s late) → every setup re-priced here at te floored to
# its minute, the ruler of FAILED_SPIKE_AUDIT_2026-11-29 and (within seconds) of the live pricer
sys.path[:0] = [os.path.join(R, "scripts"), R]
sp = importlib.util.spec_from_file_location("th_audit", os.path.join(R, "scripts", "HT_FILTER_THEORY_AUDIT_2026-11-28.py")); TH = importlib.util.module_from_spec(sp); sp.loader.exec_module(TH)
new = []
for q in A.to_dict("records"):
    z = dict(pair=q["pair"], te=int(q["te"]) // 60000 * 60000, H=q["H"], kind=q["kind"], lines=q["lines"])
    o = TH.AU.one(z) or {}
    o.update(TH.path({**z, **o}) if o else {})
    new.append({k: o.get(k) for k in ("net", "why", "xt", "E", "dip", "burst", "pre_vol", "cloc", "H_used", "worked", "mfe_trade", "r30")})
N = pd.DataFrame(new, index=A.index)
for k in ("net", "why", "burst", "dip"): A[k + "_late"] = A[k]
A["priced"] = N.net.notna()
for k in N.columns: A[k] = N[k]
fr = []
for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv"))):
    d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("opened_at", "pair", "entry_strategy", "entry_price", "entry_frenzy_vs_vwap_pct",
                    "entry_frenzy_willy_spike_high", "entry_frenzy_willy_dip_pct", "pnl_percentage"))
    if "entry_strategy" in d:
        fr.append(d[d.entry_strategy.astype(str) == "FRENZY_WILLY_HT"])
O = pd.concat(fr, ignore_index=True)
O["te"] = [int(pd.Timestamp(x).value // 10**6) for x in O.opened_at]
first = O.drop_duplicates(["te", "pair"])
G = O.groupby(["te", "pair"], as_index=False).last()                      # groupby.last = last NON-NULL per column
A = A.merge(G[["te", "pair", "entry_price", "entry_frenzy_vs_vwap_pct", "entry_frenzy_willy_spike_high", "entry_frenzy_willy_dip_pct", "pnl_percentage"]], on=["te", "pair"], how="left")
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
mk = {(str(a)[:19], p): (e, k) for a, p, e, k in zip(m.opened_at, m.pair, m.era, m.stack_keep)}
A["op"] = pd.to_datetime(A.te, unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S")
A["era"] = [mk.get((o, p), ("current", None))[0] for o, p in zip(A.op, A.pair)]
A["sk"] = [mk.get((o, p), (None, None))[1] for o, p in zip(A.op, A.pair)]
fill = A.kind == "FILL"
A.loc[~fill, "era"] = "live refusals"   # refusals are not in the master pool
A["vs"] = A.entry_frenzy_vs_vwap_pct
A["FS2"] = np.where(fill, A.vs <= 0, A.lines.astype(str).str.contains("FAILED_SPIKE"))
A["H2"] = A.entry_frenzy_willy_spike_high
A["dip2"] = np.where(fill & A.entry_frenzy_willy_dip_pct.notna(), A.entry_frenzy_willy_dip_pct, np.where(fill & A.H2.notna(), (A.H2 - A.entry_price) / A.H2 * 100, A.dip))   # the engine's own decision dip where stamped (8 fills)
A["NH2"] = np.where(fill, A.dip2 < 1.4, A.lines.astype(str).str.contains("NEAR_HIGH"))   # a refusal = the bot's own line only
A["BU2"] = (A.burst == "zone") | A.lines.astype(str).str.contains("BURST")   # a live refusal counts as what the bot did (PORTAL 11-27 10:30: the server log reads cloc15 0.498113 → refused; the rebuild reads just over the cut)
L = []
def P(*x): s = " ".join(str(v) for v in x); L.append(s); print(s)
def s(g): return f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
def test(b, k, lab):
    if len(b) < 8: return P(f"{lab}: blocked {s(b)} ({b.day.nunique()} days) vs kept {s(k)} | too few to test")
    d = b.net.mean() - k.net.mean(); n = len(b); y = pd.concat([b, k])
    days = y.day.unique(); bo = []
    for _ in range(4000):
        w = pd.Series(1, index=rng.choice(days, len(days))).groupby(level=0).sum()
        wb, wk = b.day.map(w).fillna(0).values, k.day.map(w).fillna(0).values
        if wb.sum() and wk.sum(): bo.append((b.net.values * wb).sum() / wb.sum() - (k.net.values * wk).sum() / wk.sum())
    bb = []
    for _ in range(4000):
        w = pd.Series(1, index=rng.choice(b.day.unique(), b.day.nunique())).groupby(level=0).sum(); x = b.day.map(w).fillna(0).values
        bb.append((b.net.values * x).sum() / x.sum())
    v = y.net.values; p = (1 + sum(v[rng.permutation(len(v))[:n]].mean() - 0 <= b.net.mean() for _ in range(10000))) / 10001
    lo = [(b.net.sum() - z) / (n - 1) for z in b.net]
    top = -b[b.net < 0].groupby("pair").net.sum().min() / -b[b.net < 0].net.sum() if (b.net < 0).any() else np.nan
    P(f"{lab}: blocked {s(b)} ({b.day.nunique()} days, LOO {min(lo):+.2f}..{max(lo):+.2f}, P(mean<0) {np.mean(np.array(bb) < 0):.2f}, top pair {top:.0%} of loss) vs kept {s(k)} | gap {d:+.2f} CI {np.percentile(bo, 2.5):+.2f}..{np.percentile(bo, 97.5):+.2f} | 1-sided trade shuffle p {p:.3f} (ignores day clustering)")
    P(f"   WORKED {b.worked.mean():.0%} vs {k.worked.mean():.0%} · best move in trade (median) {b.mfe_trade.median():+.1f} vs {k.mfe_trade.median():+.1f} · +30 min {b.r30.median():+.1f} vs {k.r30.median():+.1f}")
F = A[fill]
P("re-priced", int(A.priced.sum()), "of", len(A), "| outcomes moved > 1 pt", int(((A.net - A.net_late).abs() > 1).sum()), "| burst label changed", int((A.burst.astype(str) != A.burst_late.astype(str)).sum()), "| audit-dip < 1.4 changed", int(((A.dip < 1.4) != (A.dip_late < 1.4)).sum()))
P("entry vs booked fill price, median |error| %: ", "%.2f" % ((F.E / 1.001 / F.entry_price - 1).abs() * 100).median())
P("booked pnl (old exits, context only) same sign as re-walk:", int(((F.pnl_percentage > 0) == (F.net > 0)).sum()), "of", len(F))
A = A[A.priced]; fill = A.kind == "FILL"; F = A[fill]
P("rows", len(A), "fills", len(F), "refusals", int((~fill).sum()), "| stamps: vs_vwap", int(F.vs.notna().sum()), "spike high", int(F.H2.notna().sum()), "| spike high in the FIRST copy (the audit's loader)", int(first.entry_frenzy_willy_spike_high.notna().sum()), "of", len(first))
x = F[F.H2.notna()]; P("dip: own stamp vs the audit's dip — flag changes", int(((x.dip2 < 1.4) != (x.dip < 1.4)).sum()), "of", len(x), "| |diff| median %.2f" % (x.dip2 - x.dip).abs().median())
x = F[F.entry_frenzy_willy_dip_pct.notna()]; fd = (x.H2 - x.entry_price) / x.H2 * 100
P("fill-price dip vs the engine decision dip stamp: N", len(x), "median |diff| %.2f max %.2f" % ((fd - x.entry_frenzy_willy_dip_pct).abs().median(), (fd - x.entry_frenzy_willy_dip_pct).abs().max()), "| flag differs on", int(((fd < 1.4) != (x.entry_frenzy_willy_dip_pct < 1.4)).sum()))
P("audit's 'kept' fills (FS empty, its dip):", s(F[~(F.dip < 1.4) & ~F.BU2]), "of which FAILED_SPIKE refuses:", s(F[~(F.dip < 1.4) & ~F.BU2 & (F.FS2 == True)]))
P("fills passing all three, own stamps:", s(F[~F.FS2.astype(bool) & ~F.NH2.astype(bool) & ~F.BU2]))
P("burst unread on fills:", int((~F.burst.isin(["zone", "rest"])).sum()), "| burst values", F.burst.value_counts(dropna=False).to_dict())
for lab, me, ot in (("NEAR_HIGH", "NH2", ("FS2", "BU2")), ("BURST", "BU2", ("FS2", "NH2"))):
    P("\n##", lab, "— setups the other two filters pass")
    b0 = A[~A[ot[0]].astype(bool) & ~A[ot[1]].astype(bool)]; f = b0[me].astype(bool)
    test(b0[f], b0[~f], "ALL real (fills + priced refusals)")
    q = b0[b0.kind == "FILL"]; test(q[q[me].astype(bool)], q[~q[me].astype(bool)], "fills only")
    for e, g in b0.groupby("era"): P("  ", e, "| blocked", s(g[g[me].astype(bool)]), "| kept", s(g[~g[me].astype(bool)]))
    r = b0[(b0.kind != "FILL") & f]; P("   live refusals only:", s(r))
    P("   ignoring the other filters: blocked", s(A[A[me].astype(bool)]), "| rest", s(A[~A[me].astype(bool)]))
P("\n## sensitivity — fills passing all three under each dip reading")
for nm, dd in (("engine stamp, else fill price", F.dip2), ("fill price", (F.H2 - F.entry_price) / F.H2 * 100), ("audit (1m open, its H)", F.dip)):
    P("  ", nm, s(F[~F.FS2.astype(bool) & ~(dd < 1.4) & ~F.BU2]))
P("\n## all eight cells (FS NH BU):")
for k, g in A.groupby([A.FS2.astype(bool), A.NH2.astype(bool), A.BU2]): P("  ", k, s(g))
open(os.path.join(R, "reports", "HT_FILTER_RERUN_2026-11-29_tables.txt"), "w").write("\n".join(L) + "\n")
