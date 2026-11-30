#!/usr/bin/env python3
"""FLATBASE_LONGTREND eval (PREREG reports/FLATBASE_LONGTREND_2026-11-29_PREREG.md). Research only."""
import os, itertools, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(R, "reports", "FLATBASE_LONGTREND_2026-11-29_data"); rng = np.random.default_rng(1129); DAY = 86_400_000
X = pd.read_pickle(os.path.join(D, "feat_bt.pkl")); Y = pd.read_pickle(os.path.join(D, "feat_real.pkl")); X["net"] = X.net.astype(float)
X["half"] = [f"{t.year}-H{1 + (t.month > 6)}" for t in pd.to_datetime(X.te, unit="ms")]; X["hol"] = X.te >= pd.Timestamp("2025-07-01").value // 10**6; X["w"] = X.te // (4 * 3_600_000); X["day"] = X.te // DAY
K = X[X.src == "KEPT"].reset_index(drop=True); U = X[X.src == "REFUSED"].reset_index(drop=True); M = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); M = M[(M.entry_strategy == "FLATBASE_SHORT") & M.stack_keep.astype(bool)]; sp_ = {(p, int(pd.Timestamp(o).value // 10**6)): v for p, o, v in zip(M.pair, M.opened_at, M.stack_pct)}; Y["net_asis"] = Y.net; Y["net"] = [sp_.get((p, t), n) if k else n for p, t, n, k in zip(Y.pair, Y.te // 1000 * 1000, Y.net, Y.kept.astype(bool))]   # kept master fills: stack_pct (the FB_CONFIRM entry re-priced)
r = Y[Y.net.notna()].copy(); RK = r[r.kept.astype(bool)].copy(); BE = (lambda n: -n[n <= 0].mean() / (n[n > 0].mean() - n[n <= 0].mean()))(K.net)
s = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else "0"
print("KEPT", s(K), "BE", round(BE, 3), "| REFUSED", s(U), "| REAL all", s(r), "| REAL kept today", s(RK), "| losers real kept", (RK.net < 0).sum())
FE = [c for c in X.columns if c not in ("src", "pair", "te", "sp", "key", "net", "why", "E", "n1d", "half", "hol", "w", "day")]; cov = {c: (K[c].notna().mean(), RK[c].notna().mean()) for c in FE}; print("coverage<90%:", {c: tuple(round(v, 2) for v in q) for c, q in cov.items() if q[0] < .9 or q[1] < .9})
SG = {c: 0. for c in FE if c.startswith(("r3", "r6", "r9", "r1", "d1_ema", "d1_s", "reg", "h12", "h4", "e_vs", "pk_vs", "r2"))}
des = ~K.hol.values; cuts = []
for c in FE:
    x = K[c]; q = x[des].dropna()
    if len(q) < 40: continue
    for nm, v in (("sign", SG.get(c)), ("median", q.median()), ("T1", q.quantile(1 / 3)), ("T3", q.quantile(2 / 3)), ("Q20", q.quantile(.2)), ("Q80", q.quantile(.8))):
        if v is None: continue
        m = (x < v).values if nm not in ("T3", "Q80") else (x > v).values
        ok = x.notna().values
        if (m & ok).sum() >= 25 and ((~m) & ok).sum() >= 25: cuts.append((c, nm, v, "<" if nm not in ("T3", "Q80") else ">", m & ok, (~m) & ok))
net = K.net.values; H = list(K.groupby("half").indices.values())
def t_(a, b, n): d = n[a].mean() - n[b].mean(); return d, d / np.sqrt(n[a].var() / a.sum() + n[b].var() / b.sum())
rows = []
for c, nm, v, sgn, a, b in cuts:
    d, t = t_(a, b, net); dd = [(lambda p, q: net[p].mean() - net[q].mean())(a & des, b & des), (lambda p, q: net[p].mean() - net[q].mean())(a & ~des, b & ~des)]; hs = [np.sign(net[a & ix].mean() - net[b & ix].mean()) for ix in [(K.half == h).values for h in sorted(K.half.unique())] if (a & ix).sum() >= 5 and (b & ix).sum() >= 5]
    q = RK[c]; za = RK[(q < v) if sgn == "<" else (q > v)]; zb = RK[~((q < v) if sgn == "<" else (q > v)) & q.notna()]; u = U[c]; ua = U[(u < v) if sgn == "<" else (u > v)]; ub = U[~((u < v) if sgn == "<" else (u > v)) & u.notna()]
    rows.append(dict(var=c, gran=nm, cut=round(v, 2), sgn=sgn, N=int(a.sum()), WR=(net[a] > 0).mean(), avg=net[a].mean(), rest=net[b].mean(), d=d, t=t, dDES=dd[0], dHOL=dd[1], halves=f"{int(sum(1 for z in hs if z == np.sign(d)))}/{len(hs)}", realN=len(za), realWR=(za.net > 0).mean() if len(za) else np.nan, real=za.net.mean() if len(za) else np.nan, realrest=zb.net.mean() if len(zb) else np.nan, refZ=ua.net.mean() - ub.net.mean() if len(ua) > 5 and len(ub) > 5 else np.nan))
T = pd.DataFrame(rows); NB = 1000; mx = []
A = np.array([a for *_, a, b in cuts]); Bm = np.array([b for *_, a, b in cuts])
for _ in range(NB):
    n = net.copy()
    for ix in H: n[ix] = net[rng.permutation(ix)]
    na, nb = A.sum(1), Bm.sum(1); ma, mb = A @ n / na, Bm @ n / nb; sa = (A @ (n * n)) / na - ma**2; sb = (Bm @ (n * n)) / nb - mb**2; mx.append(np.abs((ma - mb) / np.sqrt(sa / na + sb / nb)).max())
mx = np.array(mx); T["fw"] = [(mx >= abs(z)).mean() for z in T.t]; SGN = [k for k, c in enumerate(cuts) if c[1] == "sign"]; BASE_ = [k for k in SGN if not cuts[k][0].startswith(("e_vs", "pk_vs"))]; mz = []
for _ in range(3000):
    n = net.copy()
    for ix in H: n[ix] = net[rng.permutation(ix)]
    na, nb = A.sum(1), Bm.sum(1); ma, mb = A @ n / na, Bm @ n / nb; sa = (A @ (n * n)) / na - ma**2; sb = (Bm @ (n * n)) / nb - mb**2; q = np.abs((ma - mb) / np.sqrt(sa / na + sb / nb)); mz.append((q[SGN].max(), q[BASE_].max()))
mz = np.array(mz); k0 = [k for k in SGN if cuts[k][0] == "d1_ema20"][0]; print("sign cuts", len(SGN), "base-only", len(BASE_), "| d1_ema20 sign luck p over all sign cuts", (mz[:, 0] >= abs(T.t[k0])).mean().round(3), "· base-only", (mz[:, 1] >= abs(T.t[k0])).mean().round(3))
pd.set_option("display.width", 320, "display.max_columns", 40, "display.max_rows", 400)
print("cuts", len(T), "| null 95% |t|", round(np.quantile(mx, .95), 2), "best |t|", round(T.t.abs().max(), 2)); print("--- worst zones (avg)"); print(T.sort_values("t").head(16).round(2).to_string()); print("--- best zones"); print(T.sort_values("t", ascending=False).head(12).round(2).to_string())
# operator's predictions, a-priori cuts
def P(nm, f):
    def z(F):
        m = f(F); m = m.fillna(False).astype(bool) if hasattr(m, "fillna") else m; return F[m], F[~m]
    a, b = z(K); u, ub = z(U); q, qb = z(RK); qq, qqb = z(r); gd = a.groupby("w").net.agg(["sum", "size"]).values
    bs = [(lambda v: v[:, 0].sum() / v[:, 1].sum())(gd[rng.integers(0, len(gd), len(gd))]) for _ in range(1500)] if len(a) > 4 else [np.nan]; dh = a[~a.hol].net.mean(), a[a.hol].net.mean(); hv = a.groupby("half").net.mean(); hb = b.groupby("half").net.mean(); wr = sum(hv[h] < hb[h] for h in hv.index if h in hb.index)
    print(f"{nm:52s} BT {s(a)} vs rest {s(b)} | P(<0) {np.mean(np.array(bs) < 0):.2f} des/hol {dh[0]:+.2f}/{dh[1]:+.2f} worse halves {wr}/{len(hv)} | refused {s(u)} vs {s(ub)} | REAL kept {s(q)} vs {s(qb)} | REAL all {s(qq)} vs {s(qqb)}")
G = lambda F, c: F[c]
print("\n### PREDICTIONS (a-priori cuts)")
P("P1 r60 < 0", lambda F: F.r60 < 0); P("P1 r30 < -10", lambda F: F.r30 < -10); P("P1 r60 < -20", lambda F: F.r60 < -20); P("P1 r90 < -20", lambda F: F.r90 < -20); P("P1 r180 < -30", lambda F: F.r180 < -30); P("P1 below 1D EMA50", lambda F: F.d1_ema50 < 0); P("P1 1D stack fully down", lambda F: F.d1_stack <= -2); P("P1 1D EMA50 slope < -5 %/10d", lambda F: F.d1_s50 < -5); P("P1 12h EMA50 falling", lambda F: F.h12_s50 < 0); P("P1 4h EMA200 falling", lambda F: F.h4_s200 < 0); P("P1 4h below EMA200", lambda F: F.h4_ema200 < 0); P("P1 >= 50 % below 90d high", lambda F: F.dd90 < -50); P("P1 lower highs 2/2", lambda F: F.lh >= 2); P("P1 60d regression < -3 %/10d, R2 < -0.3", lambda F: (F.reg60 < -3) & (F.r2_60 < -.3))
print("--- P2 downtrend AND broke it (price above at entry)")
for nm, dn in (("below EMA50", lambda F: F.d1_ema50 < 0), ("1D stack down", lambda F: F.d1_stack <= -1), ("r60<0", lambda F: F.r60 < 0)):
    P(f"P2 {nm} ∧ entry above 1D EMA50", lambda F: dn(F) & (F.e_vs_d1_50 > 0)); P(f"P2 {nm} ∧ peak > EMA50, entry back below", lambda F: dn(F) & (F.pk_vs_d1_50 > 0) & (F.e_vs_d1_50 <= 0)); P(f"C  {nm} ∧ peak never above EMA50", lambda F: dn(F) & (F.pk_vs_d1_50 <= 0)); P(f"P2 {nm} ∧ entry above 1D EMA200", lambda F: dn(F) & (F.e_vs_d1_200 > 0)); P(f"P2 {nm} ∧ entry above 30d high", lambda F: dn(F) & (F.e_vs_hi30 > 0)); P(f"P2 {nm} ∧ peak above 30d high", lambda F: dn(F) & (F.pk_vs_hi30 > 0))
P("P2 entry above falling 60d line (reg60<0)", lambda F: (F.reg60 < 0) & (F.e_vs_reg60 > 0)); P("P2 entry > 10 % above falling 60d line", lambda F: (F.reg60 < 0) & (F.e_vs_reg60 > 10)); P("all: entry above 1D EMA200", lambda F: F.e_vs_d1_200 > 0); P("all: entry above 60d high", lambda F: F.e_vs_hi60 > 0); P("all: entry above 1D EMA50", lambda F: F.e_vs_d1_50 > 0)
print("--- P3 truly flat"); P("P3 |r30|<10 ∧ |r60|<15", lambda F: (F.r30.abs() < 10) & (F.r60.abs() < 15)); P("P3 |r60|<15 ∧ dd90 > -30", lambda F: (F.r60.abs() < 15) & (F.dd90 > -30)); P("P3 flat30 < 30", lambda F: F.flat30 < 30); P("P3 flat30<40 ∧ |reg60|<3", lambda F: (F.flat30 < 40) & (F.reg60.abs() < 3)); P("P3 1D EMA stack mixed (−1..1) ∧ |d1_s50|<3", lambda F: (F.d1_stack.abs() <= 1) & (F.d1_s50.abs() < 3)); P("P3 long uptrend r60 > 20", lambda F: F.r60 > 20)
# real W/L medians
print("\n### REAL kept (today) W / L medians"); W, L = RK[RK.net > 0], RK[RK.net < 0]
out = [(c, W[c].median(), L[c].median(), (W[c].median() - L[c].median()) / (RK[c].std() + 1e-9)) for c in FE]; print(pd.DataFrame(out, columns="var W L std".split()).assign(a=lambda q: q["std"].abs()).sort_values("a", ascending=False).head(16).round(2).to_string())
print("\nall real (47 re-walked) W/L"); W, L = r[r.net > 0], r[r.net < 0]; out = [(c, W[c].median(), L[c].median(), (W[c].median() - L[c].median()) / (r[c].std() + 1e-9)) for c in FE]; print(pd.DataFrame(out, columns="var W L std".split()).assign(a=lambda q: q["std"].abs()).sort_values("a", ascending=False).head(12).round(2).to_string())
T.to_csv(os.path.join(R, "reports", "FLATBASE_LONGTREND_2026-11-29.csv"), index=False)
# 2D sign/median pairs
C = [(c, v, K[c].values < v) for c, nm, v, *_ in cuts if nm in ("median",)] ; ok = {c: K[c].notna().values for c, *_ in C}; best = []
ix2 = list(itertools.combinations(range(len(C)), 2)); M = []
for i, j in ix2:
    a, b = C[i], C[j]; o = ok[a[0]] & ok[b[0]]
    for p in (True, False):
        for q in (True, False):
            m = o & (a[2] == p) & (b[2] == q)
            if m.sum() >= 30 and (o & ~m).sum() >= 30: M.append((a[0], b[0], p, q, m, o & ~m))
AA = np.array([m[4] for m in M], bool); BB = np.array([m[5] for m in M], bool); na, nb = AA.sum(1), BB.sum(1)
def tv(n): ma, mb = AA @ n / na, BB @ n / nb; sa = (AA @ (n * n)) / na - ma**2; sb = (BB @ (n * n)) / nb - mb**2; return ma - mb, (ma - mb) / np.sqrt(sa / na + sb / nb)
d, t = tv(net); lo, hi = t.min(), t.max(); nl = []
for _ in range(400):
    n = net.copy()
    for ix in H: n[ix] = net[rng.permutation(ix)]
    z = tv(n)[1]; nl.append((z.min(), z.max()))
nl = np.array(nl); print(f"\n2D cells {len(M)}: worst t {lo:.2f} luck p {(nl[:, 0] <= lo).mean():.2f} · best t {hi:.2f} luck p {(nl[:, 1] >= hi).mean():.2f}")
for k in list(np.argsort(t)[:6]) + list(np.argsort(-t)[:6]): mm = M[k]; a = AA[k]; print(f"  {mm[0]} {'<' if mm[2] else '≥'} med ∧ {mm[1]} {'<' if mm[3] else '≥'} med: {a.sum()} · {(net[a] > 0).mean():.0%} · {net[a].mean():+.2f} (d {d[k]:+.2f}, t {t[k]:.2f}) des {net[a & des].mean():+.2f} hol {net[a & ~des].mean():+.2f}")
def dcr(m):
    v = (K[m].net * .61 / 100).groupby(K[m].te // DAY).sum().reindex(range(int(K.day.min()), int(K.day.max()) + 1), fill_value=0); e = np.r_[1, (1 + v).cumprod()]; return f"{int(m.sum())} DCR {(e[-1] ** (1 / len(v)) - 1) * 100:+.3f} DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.1f}"
print("\nDCR kept (0.61):", dcr(K.net > -99)); 
for nm, f in (("block r60<0", K.r60 < 0), ("block below 1D EMA50", K.d1_ema50 < 0), ("block stack down", K.d1_stack <= -1), ("block P2 below EMA50 ∧ entry above EMA50", (K.d1_ema50 < 0) & (K.e_vs_d1_50 > 0)), ("block dd90<-50", K.dd90 < -50)): print("  ", nm, dcr(~f))
