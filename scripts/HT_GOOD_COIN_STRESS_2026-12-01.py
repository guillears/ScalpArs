#!/usr/bin/env python3
"""HT_GOOD_COIN_STRESS_2026-12-01 — post-hoc stress of the $-volume lead: family luck over variables × exits, concentration, control, whole-sleeve before → after. argv: folder"""
import os, sys, itertools, numpy as np, pandas as pd
W = sys.argv[1]; X = pd.read_pickle(W + "/htgood.pkl"); B = pd.read_pickle(W + "/httrend_B.pkl"); A = pd.read_pickle(W + "/httrend_A.pkl"); v = lambda d, c: d[c].str[0].astype(float); DAY = 86_400_000; rng = np.random.default_rng(6); CUT = np.log10(130e6)
hf = lambda te: [f"{q.year}-H{1 if q.month <= 6 else 2}" for q in pd.to_datetime(te, unit="ms")]; X["pump"] = ((X.taker24h > .5).astype(int) + (X.taker240 > .5).astype(int) + (X.vol24_prev24 > 1.5).astype(int) + (X.buyhrs12 >= 8).astype(int) + (X.vs_vwap24 > 0).astype(int)).astype(float); X["fuel"] = ((X.glob < 1).astype(int) + (X.glob_4h < 0).astype(int) + (X.oi_4h >= 0).astype(int) + (X.funding <= .01).astype(int) + (X.vs_vwap24 > 0).astype(int)).astype(float)
BASE = {"src", "pair", "te", "E", "m", "qt", "era", "kept", "REACH", "RAN", "NET", "why", "full"}; F = [c for c in X.columns if c not in BASE]; key = ["src", "pair", "te"]; TR = [c for c in B.columns if c not in ("src", "pair", "te", "ref", "era", "kept", "E", "trg", "ent_t", "up")]
M3 = X[X.m == "M3"][key + F + ["qt"]]; U = B[B.trg == "UP10"].merge(M3, on=key); U["half"] = hf(U.te); U["day"] = U.te // DAY; U["ev"] = (U.pair == "EVAAUSDT") & (U.te > 1795900000000); b = U[U.src != "REAL"].reset_index(drop=True); r = U[U.src == "REAL"]
# 1. luck: 1D (median, both tercile ends) x every exit and the mean over exits; day-block shuffle
Z, nm = [], []
for c in F:
    x = b[c].astype(float).values; ok = np.isfinite(x)
    if ok.mean() < .6 or len(np.unique(x[ok])) < 2: continue
    q = np.nanpercentile(x, [33.3, 50, 66.7])
    for lab, z in ((">med", x > q[1]), ("<=med", (x <= q[1]) & ok), (">t2", x > q[2]), ("<t1", x < q[0])): Z.append(z & ok); nm.append(c + lab)
Z = np.stack(Z, 1).astype(float); Y = np.stack([v(b, c).clip(upper=100) for c in TR], 1); Y = np.c_[Y, Y.mean(1)]
def T(Z, Y):
    n1 = Z.sum(0)[:, None]; n0 = len(Y) - n1; s1 = Z.T @ Y; m1 = s1 / np.maximum(n1, 1); m0 = (Y.sum(0) - s1) / np.maximum(n0, 1); q1 = Z.T @ Y**2; v1 = q1 / np.maximum(n1, 1) - m1**2; v0 = ((Y**2).sum(0) - q1) / np.maximum(n0, 1) - m0**2; t = (m1 - m0) / np.sqrt(v1 / np.maximum(n1, 1) + v0 / np.maximum(n0, 1) + 1e-9); t[(n1 < 25)[:, 0] | (n0 < 25)[:, 0]] = 0; return t
t = T(Z, Y); u, inv = np.unique(b.day, return_inverse=True); base = np.argsort(inv, kind="stable"); mx, mxm = [], []
for _ in range(2000): o = np.argsort(rng.permutation(len(u))[inv], kind="stable"); y = np.empty_like(Y); y[base] = Y[o]; q = np.abs(T(Z, y)); mx.append(q.max()); mxm.append(q[:, -1].max())
mx, mxm = np.array(mx), np.array(mxm); i = nm.index("usd24>med"); print("zones", len(nm), "exits", len(TR)); print("usd24>med: t per exit", dict(zip(TR + ["MEAN"], t[i].round(1)))); print("family p over all variables x all exits (best |t|)", (mx >= np.abs(t).max()).mean(), "usd24 best exit t", np.abs(t[i]).max(), "family p", (mx >= np.abs(t[i]).max()).mean(), "| mean-of-exits read: usd24 t", t[i, -1], "family p", (mxm >= abs(t[i, -1])).mean())
o = np.argsort(-np.abs(t[:, -1]))[:10]; print("top zones on the mean of all exits:", [(nm[k], round(t[k, -1], 2), round(Y[Z[:, k] > 0, -1].mean(), 2), round((mxm >= abs(t[k, -1])).mean(), 3)) for k in o])
# 2. concentration
d = b[b.usd24 > CUT]; c = "trail20%"; x = v(d, c); print("\nCUT $130M N", len(d), "avg", x.mean().round(2), "coins", d.pair.nunique(), "days", d.day.nunique()); g = x.groupby(d.pair).sum().sort_values(); print("top coins", g.tail(5).round(0).to_dict(), "total", round(x.sum())); print("w/o top coin", x[d.pair != g.index[-1]].mean().round(2), "w/o top 3 coins", x[~d.pair.isin(g.index[-3:])].mean().round(2)); gd = x.groupby(d.day).sum().sort_values(); print("w/o top 3 days", x[~d.day.isin(gd.index[-3:])].mean().round(2)); print("months + :", (x.groupby(pd.to_datetime(d.te, unit="ms").dt.to_period("M")).sum() > 0).sum(), "/", pd.to_datetime(d.te, unit="ms").dt.to_period("M").nunique())
for k in (30, 60, 100, 130, 200, 300, 500): z = b.usd24 > np.log10(k * 1e6); y = r[~r.ev]; zr = y.usd24 > np.log10(k * 1e6); print(f"cut ${k}M: BT {z.sum()} {v(b[z], c).mean():+.2f} below {v(b[~z], c).mean():+.2f} | 3xATR {v(b[z], '3xATR1h').mean():+.2f} | 15m<EMA20 {v(b[z], '15m<EMA20').mean():+.2f} | REAL ex {zr.sum()} {v(y[zr], c).mean():+.2f}")
RN = B[(B.trg == "RANDOM") & (B.src != "REAL")].merge(X[(X.m == "M1") & (X.src != "REAL")][key + ["usd24"]], on=key); h = RN.usd24 > CUT; print("random minute after +6, high $ volume:", {c_: (int(h.sum()), round(v(RN[h], c_).mean(), 2), "low", round(v(RN[~h], c_).mean(), 2)) for c_ in ("trail20%", "3xATR1h", "1h<EMA20", "15m<EMA20", "stale12h")})
for tg in ("UP10", "UP20", "UP30", "NEWHIGH", "RECLAIM", "STACK15", "EXP1H"):
    q = B[(B.trg == tg)].merge(X[X.m == "M1"][key + ["usd24"]], on=key); z = q.usd24 > CUT; e = (q.pair == "EVAAUSDT") & (q.te > 1795900000000); k = q[z & (q.src != "REAL")]; lo = q[~z & (q.src != "REAL")]; rr = q[z & (q.src == "REAL") & ~e]; print(tg, "HI", len(k), {c_: round(v(k, c_).mean(), 2) for c_ in ("trail20%", "3xATR1h", "1h<EMA20", "15m<EMA20", "stale12h")}, "LO", round(v(lo, "trail20%").mean(), 2), "real ex", len(rr), round(v(rr, "trail20%").mean(), 2))
# 3. whole sleeve: volume at the +6 touch ≥ $130M → no sale, else sell +6 (A cells); + re-buy sleeve at M3
M1 = X[X.m == "M1"][key + ["usd24", "vol24_7d"]]; Q = A.merge(M1, on=key, how="left"); Q["half"] = hf(Q.te); Q["ev"] = (Q.pair == "EVAAUSDT") & (Q.te > 1795900000000); dd = lambda s: int(pd.Timestamp(s).value // 10**6 // DAY)
def perf(P, a, z, sz=.61):
    x = (P.n * sz / 100).groupby(P.d).sum().reindex(np.arange(dd(a), dd(z) + 1), fill_value=0.); e = np.r_[1, (1 + x.clip(lower=-.99)).cumprod()]; return (e[-1]**(1 / len(x)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100
SEG = {"MASTER": ((Q.src == "REAL") & Q.kept & (Q.era != "B28"), "2026-10-23", "2026-11-22"), "BATCH": ((Q.src == "REAL") & Q.kept & (Q.era == "B28"), "2026-11-18", "2026-12-01"), "BATCH exEVAA1129": ((Q.src == "REAL") & Q.kept & (Q.era == "B28") & ~Q.ev, "2026-11-18", "2026-12-01"), "BT PASS": (Q.src == "PASS", "2025-02-13", "2026-11-23"), "BT REFUSED": (Q.src == "REFUSED", "2025-02-13", "2026-11-23")}
print("\nwhole sleeve: HI-volume touches held, others sold +6")
for cell in ("TODAY", "A stop-10 trail20%", "A stop-4 trail20%", "A stop+0.2 trail20%", "A stop-10 15mEMA20<50", "A stop-10 1h<EMA20", "A stop-10 1h half of max ext50", "A stop-10 stale12h", "A stop-10 trail30%"):
    n = np.where((Q.usd24 > CUT) & (Q.w == "TP"), v(Q, cell), v(Q, "TODAY")); day = np.where((Q.usd24 > CUT) & (Q.w == "TP"), Q[cell].str[1], Q["TODAY"].str[1]); P = pd.DataFrame(dict(n=n, d=day)); s = [f"{cell:32s}"]
    for k, (m, a, z) in SEG.items(): p = perf(P[m.values], a, z); y = P.n[m.values]; s.append(f"{k} {len(y)} {(y > 0).mean():.0%} {y.mean():+.2f} wo1 {np.sort(y)[:-1].mean():+.2f} DCR {p[0]:+.2f} DD {p[1]:.0f}")
    m = (Q.src == "PASS") & (Q.w == "TP") & (Q.usd24 > CUT); D = (P.n - v(Q, "TODAY").values)[m.values]; s.append("PASS Δ halves " + "".join("+" if q > 0 else "-" for q in D.groupby(Q.half[m].values).mean()) + f" w/o3 {np.sort(D)[:-3].sum() / max(len(D), 1):+.2f} N {len(D)}"); print(" | ".join(s))
print("\nre-buy sleeve (HI volume at the re-buy), one size .61 / .30 / .15")
for c in ("trail20%", "3xATR1h", "trail30%", "5xATR1h", "15m<EMA20", "1h<EMA20", "1h gap20-50 shrinks", "stale12h"):
    s = [f"{c:20s}"]
    for k, m, a, z in (("MASTER", (U.src == "REAL") & U.kept & (U.era != "B28"), "2026-10-23", "2026-11-22"), ("BATCH", (U.src == "REAL") & U.kept & (U.era == "B28"), "2026-11-18", "2026-12-01"), ("BATCH exEV", (U.src == "REAL") & U.kept & (U.era == "B28") & ~U.ev, "2026-11-18", "2026-12-01"), ("REAL not kept", (U.src == "REAL") & ~U.kept.astype(bool), "2026-10-23", "2026-12-01"), ("BT PASS", U.src == "PASS", "2025-02-13", "2026-11-23"), ("BT REF", U.src == "REFUSED", "2025-02-13", "2026-11-23")):
        q = U[m & (U.usd24 > CUT)]
        if not len(q): s.append(k + " 0"); continue
        P = pd.DataFrame(dict(n=v(q, c).values, d=q[c].str[1].values)); p = [perf(P, a, z, h) for h in (.61, .15)]; s.append(f"{k} {len(q)} {(P.n > 0).mean():.0%} {P.n.mean():+.1f} wo1 {np.sort(P.n)[:-1].mean():+.1f} DCR {p[0][0]:+.2f}/{p[1][0]:+.2f} DD {p[0][1]:.0f}/{p[1][1]:.0f}")
    print(" | ".join(s))
