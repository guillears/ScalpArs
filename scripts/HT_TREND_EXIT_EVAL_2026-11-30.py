#!/usr/bin/env python3
"""HT_TREND_EXIT_EVAL_2026-11-30 — reads httrend_A/B.pkl; bar in reports/HT_TREND_EXIT_2026-11-30_PREREG.md. argv: folder"""
import os, sys, numpy as np, pandas as pd
W = sys.argv[1]; A = pd.read_pickle(os.path.join(W, "httrend_A.pkl")); B = pd.read_pickle(os.path.join(W, "httrend_B.pkl")); DAY = 86_400_000; rng = np.random.default_rng(1130); pd.set_option("display.width", 320, "display.max_columns", 40, "display.max_rows", 300)
half = lambda s: [f"{q.year}-H{1 if q.month <= 6 else 2}" for q in pd.to_datetime(s, unit="ms")]; cut = pd.Timestamp("2026-01-01").value // 10**6; d = lambda s: int(pd.Timestamp(s).value // 10**6 // DAY)
for X in (A, B): X["half"] = half(X.te); X["day"] = X.te // DAY; X["y26"] = X.te >= cut; X["ev"] = (X.pair == "EVAAUSDT") & (pd.to_datetime(X.te, unit="ms") >= "2026-11-29")
TR = [c for c in B.columns if c not in ("src", "pair", "te", "ref", "era", "kept", "E", "trg", "ent_t", "up", "half", "day", "y26", "ev")]; CA = [c for c in A.columns if c.startswith("A ")]
v = lambda X, c: X[c].str[0].astype(float)
def perf(X, c, a, b, sz):
    r = (v(X, c) * sz / 100).groupby(X[c].str[1].values).sum().reindex(np.arange(d(a), d(b) + 1), fill_value=0.); q = np.r_[1, (1 + r.clip(lower=-.99)).cumprod()]; return (q[-1] ** (1 / len(r)) - 1) * 100, (q / np.maximum.accumulate(q) - 1).min() * 100
P = A[A.src == "PASS"]; F = A[A.src == "REFUSED"]; M = A[(A.src == "REAL") & A.kept & (A.era != "B28")]; K = A[(A.src == "REAL") & A.kept & (A.era == "B28")]; RK = A[(A.src == "REAL") & A.kept]; RX = RK[~RK.ev]
print("N", len(P), len(F), len(M), len(K)); print("giants: best price before the −4 stop, 5 days")
for nm, x in (("PASS", P), ("REFUSED", F), ("REAL all", A[A.src == "REAL"]), ("REAL kept", RK)): print(nm, len(x), {k: int((x.MFE5 >= k).sum()) for k in (6, 20, 50, 100, 200, 300, 500)}, "| raw", {k: int((x.MFE5raw >= k).sum()) for k in (20, 50, 100, 200, 300, 500)})
SP = {"P": ("2025-02-13", "2026-11-23"), "M": ("2026-10-23", "2026-11-22"), "K": ("2026-11-18", "2026-12-01")}
rows = [dict(cell="TODAY", bt=v(P, "TODAY").mean(), wr=(v(P, "TODAY") > 0).mean(), btD=perf(P, "TODAY", *SP["P"], .61)[0], btDD=perf(P, "TODAY", *SP["P"], .61)[1], ref=v(F, "TODAY").mean(), ma=v(M, "TODAY").mean(), maD=perf(M, "TODAY", *SP["M"], .61)[0], ba=v(K, "TODAY").mean(), baD=perf(K, "TODAY", *SP["K"], .61)[0], bax=v(K[~K.ev], "TODAY").mean(), evaa=v(A[A.ev], "TODAY").iloc[0])]; mats = {}
for c in CA:
    D = v(P, c) - v(P, "TODAY"); s = np.sort(D)[::-1]; n = len(D); DF = v(F, c) - v(F, "TODAY"); p = perf(P, c, *SP["P"], .61); hit = P.w == "TP"
    rows.append(dict(cell=c, bt=v(P, c).mean(), wr=(v(P, c) > 0).mean(), btD=p[0], btDD=p[1], d=D.mean(), hp=int((D.groupby(P.half).mean() > 0).sum()), wo1=s[1:].sum() / n, wo3=s[3:].sum() / n, y25=D[~P.y26].mean(), y26=D[P.y26].mean(), ref=v(F, c).mean(), dref=DF.mean(), ma=v(M, c).mean(), maD=perf(M, c, *SP["M"], .61)[0], dma=(v(M, c) - v(M, "TODAY")).mean(), ba=v(K, c).mean(), baD=perf(K, c, *SP["K"], .61)[0], bax=v(K[~K.ev], c).mean(), drx=(v(RX, c) - v(RX, "TODAY")).mean(), evaa=v(A[A.ev], c).iloc[0], hold=P.loc[hit, c].str[3].astype(float).median())); mats[("A", c)] = D.groupby(P.day).sum(), n
TA = pd.DataFrame(rows)
BB = B[B.src != "REAL"]; rr = B[B.src == "REAL"]; rows = []
for t in ["UP10", "UP20", "UP30", "UP50", "NEWHIGH", "RECLAIM", "STACK15", "EXP1H"]:
    b = BB[BB.trg == t]; q = rr[rr.trg == t]; rn = BB[BB.trg == "RANDOM"]
    for c in TR:
        x = v(b, c); s = np.sort(x)[::-1]; y = v(q, c); qm = q.kept & (q.era != "B28"); qb = q.kept & (q.era == "B28")
        z = b.copy(); z["te"] = z.ent_t; p61 = perf(b, c, *SP["P"], .61); p15 = perf(b, c, *SP["P"], .15)
        rows.append(dict(trg=t, exit=c, N=len(x), wr=(x > 0).mean(), avg=x.mean(), med=x.median(), wo1=s[1:].sum() / len(s), wo3=s[3:].sum() / len(s), y25=x[~b.y26].mean(), y26=x[b.y26].mean(), hp=int((x.groupby(b.half).mean() > 0).sum()), rand=v(rn, c).mean(), ps=x[b.src == "PASS"].mean(), rf=x[b.src == "REFUSED"].mean(), D61=p61[0], DD61=p61[1], D15=p15[0], DD15=p15[1], rN=len(y), real=y.mean(), realx=y[~q.ev].mean(), realxx=np.sort(y[~q.ev])[:-1].mean() if len(y) > 2 else np.nan, ma=y[qm].mean(), ba=y[qb].mean(), bax=y[qb & ~q.ev].mean(), evaa=y[q.ev].mean(), hold=b[c].str[3].astype(float).median())); mats[(t, c)] = x.groupby(b.day).sum(), len(x)
TB = pd.DataFrame(rows); days = np.unique(np.r_[P.day, BB.day]); ks = list(mats); AA = np.stack([mats[k][0].reindex(days, fill_value=0).values for k in ks], 1); NN = np.array([mats[k][1] for k in ks]); obs = AA.sum(0) / NN; bs = np.empty((3000, len(ks)))
for i in range(3000): k = rng.integers(0, len(AA), len(AA)); bs[i] = AA[k].sum(0) / NN
sd = bs.std(0) + 1e-9; nl = ((bs - obs) / sd).max(1); t = obs / sd; fw = {k: (nl >= x).mean() for k, x in zip(ks, t)}; tv = dict(zip(ks, t)); pb = dict(zip(ks, (bs > 0).mean(0)))
TA["t"] = [tv.get(("A", c)) for c in TA.cell]; TA["P"] = [pb.get(("A", c)) for c in TA.cell]; TA["fw"] = [fw.get(("A", c)) for c in TA.cell]; TB["P"] = [pb[(a, b)] for a, b in zip(TB.trg, TB.exit)]; TB["fw"] = [fw[(a, b)] for a, b in zip(TB.trg, TB.exit)]
TA["pass"] = (TA.hp >= 3) & (TA.wo3 > 0) & (TA.fw <= .1) & (TA.y25 > 0) & (TA.y26 > 0) & (TA.dref > 0) & (TA.dma >= 0) & (TA.drx >= 0)
TB["pass"] = (TB.y25 > 0) & (TB.y26 > 0) & (TB.hp >= 3) & (TB.wo3 > 0) & (TB.fw <= .1) & (TB.avg > TB["rand"]) & (TB.ps > 0) & (TB.rf > 0) & (TB.realx > 0)
print("PASS A", int(TA["pass"].sum()), "B", int(TB["pass"].sum())); print("=== A"); print(TA.round(2).to_string(index=False)); print("=== B best avg"); print(TB.sort_values("avg", ascending=False).head(30).round(2).to_string(index=False)); print("=== B best wo3"); print(TB.sort_values("wo3", ascending=False).head(12).round(2).to_string(index=False)); print("=== B best realx"); print(TB.sort_values("realx", ascending=False).head(14).round(2).to_string(index=False)); print("=== B UP10"); print(TB[TB.trg == "UP10"].round(2).to_string(index=False))
print("EVAA B:"); e = B[B.ev & (B.trg != "RANDOM")]; print(e.assign(**{c: e[c].str[0].astype(float).round(0).astype(str) + " " + e[c].str[2] for c in TR}).T.to_string())
TA.to_csv("reports/HT_TREND_EXIT_2026-11-30_A.csv", index=False); TB.to_csv("reports/HT_TREND_EXIT_2026-11-30_B.csv", index=False)
