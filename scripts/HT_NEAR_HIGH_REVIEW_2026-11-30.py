#!/usr/bin/env python3
"""WILLY_HT NEAR_HIGH review (operator 2026-11-30): theory path metrics, dose, removal case (DCR / DD), by half-year, live refusals, fills + refusals per day. Backtest only (cuts 0 / 0.7 / 1.4 and the batch / master rows of DL 675 were one-off reads). Post-hoc splits are descriptive. Research only; re-uses DL 655 / 662 / 664 data."""
import os, sys
import numpy as np, pandas as pd, warnings
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore"); rng = np.random.default_rng(5); SZ = .9140625      # 0.75 × 5× × 0.24375
A = pd.read_csv("reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv", low_memory=False); B = A[A.cohort == "BT"] if (A.cohort == "BT").any() else A[A.cohort != "REAL"]; print("cohorts", A.cohort.value_counts().to_dict())
B = B[~B.FS.astype(bool) & ~B.BU.astype(bool) & B.net.notna()].copy(); B["d"] = pd.to_datetime(B.te, unit="ms").dt.floor("D"); B = B.sort_values("te"); B["des"] = B.d < "2025-07-01"; B["hh"] = B.d.dt.year.astype(str) + "H" + ((B.d.dt.month > 6) + 1).astype(str); print("FS and BURST pass", len(B), "near-high", int(B.NH.sum()))
# one position per coin on each scenario
def one(S):
    k, last = [], {}
    for p, t, x in zip(S.pair, S.te, S.xt): ok = t >= last.get(p, -1); k.append(ok); last[p] = x if ok else last.get(p, -1)
    return S[np.array(k, bool)]
D = (B.d.max() - B.d.min()).days + 1
def dcr(x, sz=SZ, d=None): q = x.groupby("d").net.sum() * sz / 100; e = (1 + q).cumprod(); return ((1 + q).prod() ** (1 / (d or D)) - 1) * 100, (e / e.cummax().clip(lower=1) - 1).min() * 100, q.min() * 100
def ci(g):
    u = g.net.groupby(g.d).agg(["sum", "size"]).values; i = rng.integers(0, len(u), (3000, len(u))); z = u[i, 0].sum(1) / u[i, 1].sum(1); return f"({np.percentile(z,2.5):+.2f}…{np.percentile(z,97.5):+.2f}; P<0 {(z<0).mean():.2f})"
def s(g): return f"{len(g)} · {(g.net>0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
g, k = B[B.NH.astype(bool)], B[~B.NH.astype(bool)]
print("\nblocked", s(g), ci(g), "| kept", s(k)); print("by half-year", {h: (s(x[x.NH.astype(bool)]), s(x[~x.NH.astype(bool)])) for h, x in B.groupby("hh")})
for n, S in (("with NEAR_HIGH (today)", k), ("without NEAR_HIGH", B)): S = one(S); c = dcr(S); print(f"{n}: {s(S)} · Σ {S.net.sum():+.0f} · DCR {c[0]:+.3f} · DD {c[1]:.0f} · worst {c[2]:.0f}")
for h in ("HOLDOUT", "DESIGN"):
    f = B.des if h == "DESIGN" else ~B.des; dd = (B[f].d.max() - B[f].d.min()).days + 1
    for n, S in (("with", k[k.des == (h == "DESIGN")]), ("without", B[f])): c = dcr(one(S), d=dd); print("  ", h, n, s(one(S)), f"DCR {c[0]:+.3f} DD {c[1]:.0f}")
print("\ndose by dip below the high (FS and BURST pass; sign of the theory: smaller dip = worse)")
for a, b in ((-99, 0), (0, .7), (.7, 1.4), (1.4, 2.1), (2.1, 3), (3, 5), (5, 99)): x = B[(B.dip >= a) & (B.dip < b)]; print(f"  dip {a}..{b}: {s(x)}" + (f" best move {x.mfe_trade.median():+.1f} worked {x.worked.mean():.0%} clears H {x.clear_H.mean():.0%}" if len(x) > 4 else ""))
print("\npath: blocked vs kept: best move", g.mfe_trade.median(), k.mfe_trade.median(), "| worked", g.worked.mean().round(2), k.worked.mean().round(2), "| reach a new high in 24h", g.clear_H.mean().round(2), k.clear_H.mean().round(2), "| by trade", g.clear_H_trade.mean().round(2), k.clear_H_trade.mean().round(2), "| share with the TP above H", pd.to_numeric(g.tp_above_H, errors='coerce').mean(), pd.to_numeric(k.tp_above_H, errors='coerce').mean(), "| net drift +30m", g.r30.median(), k.r30.median())
# counter theory partners inside the blocked zone: what would make a near-high setup good?
Z = g.copy(); med = lambda c: Z[c].median()
PA = [("above VWAP far (strong hold)", "vs_vwap"), ("pre-burst volume high", "pre_vol"), ("closes high in its bar (cloc)", "cloc"), ("funding high", "f_rate")]
print("\ninside blocked zone, high vs low half (post-hoc, 4 partners + BTC trend)")
for n, c in PA:
    q = Z[c].notna(); m = Z[c][q].median(); hi = q & (Z[c] > m); print(f"  {n}: high {s(Z[hi])} | low {s(Z[q & ~hi])}")
print("   BTC trend split", {str(v): s(x) for v, x in Z.groupby("btc_trend")})

print("\ncut sweep (DL 675): DCR at size 0.75 (0.914 × equity), whole pool / since 2025-07 / 2026-H2")
for c in (0, .7, 1.4):
    for n_, q_ in (("all", B), ("since 2025-07", B[B.d >= "2025-07-01"]), ("2026-H2", B[B.d >= "2026-07-01"])):
        S = one(q_[~(q_.dip < c)].sort_values("te")); dd_ = (S.d.max() - S.d.min()).days + 1; v = dcr(S, d=dd_); print(f"  cut {c} {n_}: {s(S)} · DCR {v[0]:+.3f} · DD {v[1]:.0f}")
for n_, x in (("slice 0.7-1.4", B[(B.dip >= .7) & (B.dip < 1.4)]), ("core < 0.7", B[B.dip < .7])): print(n_, s(x), ci(x), {h: s(y) for h, y in x.groupby("hh")})
