"""extra reads of FAILED_SPIKE_AUDIT_2026-11-29: the real gap (kept vs zone), by period, era-of-arming, concentration, plain WILLY (pricer store)."""
import os, sys, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); rng = np.random.default_rng(1129)
F = pd.read_pickle(os.path.join(os.environ.get("FS_SCRATCH", "/tmp"), "fs_feat.pkl")); F = F[F.net.notna()]
F["NH"] = F.NH0.where(F.blk == "D", F.dip < 1.4).astype(bool); F["BU"] = F.BU0.where(F.blk == "D", F.burst == "zone").astype(bool)
s = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
def opc(d):
    last, keep = {}, []
    for i, p, te, xt in zip(d.index, d.pair, d.te, d.xt):
        if not (p in last and te < last[p]): last[p] = xt; keep.append(i)
    return d.loc[keep]
def gap(z, f, n=4000):
    u = np.unique(z.day); ix = {k: np.nonzero(z.day.values == k)[0] for k in u}; y, fl = z.net.values, f.values
    o = y[~fl].mean() - y[fl].mean(); b = []
    for _ in range(n):
        i = np.concatenate([ix[k] for k in rng.choice(u, len(u))])
        if fl[i].any() and (~fl[i]).any(): b.append(y[i][~fl[i]].mean() - y[i][fl[i]].mean())
    return o, np.percentile(b, [2.5, 97.5]), float(np.mean(np.array(b) > 0))
A, B, C, D = (F[F.blk == k].sort_values("te") for k in "ABCD")
zone = pd.concat([B[B.FS], A]); kept = pd.concat([B[~B.FS], C[~C.FS]])
for nm, z in (("real, all filters ignored", pd.concat([zone, kept])), ("real, NH+BU pass", pd.concat([zone, kept])[lambda x: ~x.NH & ~x.BU]), ("B only, NH+BU pass", B[~B.NH & ~B.BU])):
    z = z.sort_values("te"); o, ci, p = gap(z, z.FS); print(nm, "zone", s(z[z.FS]), "| kept", s(z[~z.FS]), f"| gap {o:+.2f} CI {ci.round(2)} P(gap>0) {p:.2f} | days {z.day.nunique()}")
print("zone by arming era NH+BU pass: B (10-23..11-11, traded)", s(B[B.FS & ~B.NH & ~B.BU]), "| A (11-12..28, refused)", s(A[~A.NH & ~A.BU]))
print("FS zone NH/BU cross (real B+A):", {k: s(g) for k, g in zone.groupby(["NH", "BU"])})
print("same calendar window in D (rebuild), NH/BU pass, one-per-coin")
P = D[~D.NH & ~D.BU]
for a, b in (("2026-10-23", "2026-11-12"), ("2026-11-12", "2026-12-01"), ("2026-07-01", "2026-12-01")):
    w = P[(P.day >= a) & (P.day < b)].sort_values("te"); print(" ", a, b, "zone", s(opc(w[w.FS])), "| kept", s(opc(w[~w.FS])))
print("A by week", {k: s(g) for k, g in A.groupby(pd.to_datetime(A.day).dt.strftime("%G-%V"))})
print("A hour-clusters / btc daily sign", A.btc_d.value_counts().to_dict(), {k: s(g) for k, g in A.groupby("btc_d")})
o, ci, p = gap(opc(P.sort_values("te")), opc(P.sort_values("te")).FS); print("D NH+BU pass gap", round(o, 2), ci.round(2), p)
for c in ("BTC up", "BTC down"):
    w = P[P.btc_d == (1 if c == "BTC up" else -1)]; w = opc(w.sort_values("te")); o, ci, p = gap(w, w.FS); print("  ", c, "gap", round(o, 2), ci.round(2), "P>0", p)
th = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv")); t = th[(th.cohort == "REAL")]
m = t.merge(F[F.blk.isin(list("BC"))][["pair", "te", "vs", "FS"]].rename(columns={"FS": "FS_true", "vs": "vs_true"}), on=["pair", "te"], how="left"); k = m[m.kind == "FILL"]
print("theory audit FILLs:", len(k), "had vs_vwap NULL", int(k.vs_vwap.isna().sum()), "treated as kept; FS-zone by the stamp:", int(k.FS_true.sum()))
kk = k[~k.NH.astype(bool) & ~k.BU.astype(bool)]; print("  its '≈ +1.96' kept set (NH,BU pass):", s(kk), "| of which stamp-zone", s(kk[kk.FS_true == True]), "| stamp-kept", s(kk[kk.FS_true == False]))
w = pd.read_csv(os.path.join(R, "reports", "SCOUT_BLOCKED_FILTERS.csv")); w["sl"] = w.key.str.split("|").str[-2]; print("store columns", list(w.columns))
sys.path[:0] = [os.path.join(R, "scripts"), R]; import scout_blocked_filters as SB
b = SB.load_blocked(); b = b.merge(w[["key", "pct"]], on="key", how="left"); b = b[(b.sleeve == "FRENZY_WILLY") & b.lines.str.contains("FAILED_SPIKE") & b.pct.notna()]
print("plain WILLY refused by FAILED_SPIKE", len(b), f"{(b.pct > 0).mean():.0%}", round(b.pct.mean(), 2)); bb = b[~b.lines.str.contains("GAP")]; print("  sole", len(bb), f"{(bb.pct > 0).mean():.0%}", round(bb.pct.mean(), 2))
print("W/L sole plain: vs median W/L", {k: round(float(np.median([x.get("entry_frenzy_vs_vwap_pct") for x in g.snap])), 2) for k, g in b.groupby(b.pct > 0)})
mm = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); mm = mm[mm.entry_strategy == "FRENZY_WILLY"]; v = pd.to_numeric(mm.entry_frenzy_vs_vwap_pct, errors="coerce")
for e, g in mm.assign(v=v).groupby("era"): print("  plain WILLY master", e, "zone", len(g[g.v <= 0]), round(g[g.v <= 0].stack_pct.mean(), 2), "| kept", len(g[g.v > 0]), round(g[g.v > 0].stack_pct.mean(), 2))
