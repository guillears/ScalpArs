#!/usr/bin/env python3
"""HT_GOOD_COIN_EVAL_2026-12-01 — reads htgood.pkl; bar in reports/HT_GOOD_COIN_2026-12-01_PREREG.md. argv: folder"""
import itertools, os, sys, numpy as np, pandas as pd
W = sys.argv[1]; X = pd.read_pickle(os.path.join(W, "htgood.pkl")); rng = np.random.default_rng(1201); pd.set_option("display.width", 260, "display.max_rows", 400, "display.max_columns", 40); DAY = 86_400_000
X["pump"] = ((X.taker24h > .5).astype(int) + (X.taker240 > .5) .astype(int)+ (X.vol24_prev24 > 1.5).astype(int) + (X.buyhrs12 >= 8).astype(int) + (X.vs_vwap24 > 0).astype(int)).astype(float)      # the stored column of the first run OR-ed numpy booleans (max 1): recomputed here from its parts
X["fuel"] = ((X.glob < 1).astype(int) + (X.glob_4h < 0).astype(int) + (X.oi_4h >= 0).astype(int) + (X.funding <= .01).astype(int) + (X.vs_vwap24 > 0).astype(int)).astype(float).where(X[["glob", "glob_4h", "oi_4h", "funding"]].notna().all(axis=1))
BASE = {"src", "pair", "te", "E", "m", "qt", "era", "kept", "REACH", "RAN", "NET", "why", "full"}; F = [c for c in X.columns if c not in BASE]; LOW = {"funding", "prem60", "topp_4h", "mins", "btc24", "glob", "glob_4h", "glob_24h", "topa", "topa_4h"}
X["y26"] = X.te >= pd.Timestamp("2026-01-01").value // 10**6; X["day"] = X.te // DAY; X["W"] = X.NET.clip(upper=100); X["ev"] = (X.pair == "EVAAUSDT") & (pd.to_datetime(X.te, unit="ms") >= "2026-11-29"); NS = 1000
def tstat(Z, Y):
    n1 = Z.sum(0); n0 = len(Y) - n1; s1 = Z.T @ Y; s = Y.sum(); q = (Y**2).sum(); m1 = s1 / np.maximum(n1, 1); m0 = (s - s1) / np.maximum(n0, 1); q1 = Z.T @ (Y**2); v1 = q1 / np.maximum(n1, 1) - m1**2; v0 = (q - q1) / np.maximum(n0, 1) - m0**2; return np.where((n1 >= 25) & (n0 >= 25), (m1 - m0) / np.sqrt(v1 / np.maximum(n1, 1) + v0 / np.maximum(n0, 1) + 1e-9), 0)
def shuffles(Y, day):
    u, inv = np.unique(day, return_inverse=True); out = []                          # day labels permuted as blocks: sort rows by a random day order, outcomes keep their own order
    base = np.argsort(inv, kind="stable")
    for _ in range(NS): pr = rng.permutation(len(u)); o = np.argsort(pr[inv], kind="stable"); y = np.empty(len(Y)); y[base] = Y[o]; out.append(y)
    return np.stack(out, 1)
for mo in ("M1", "M2", "M3"):
    D = X[(X.m == mo) & (X.src != "REAL")].reset_index(drop=True); RL = X[(X.m == mo) & (X.src == "REAL")]
    print(f"\n######## {mo}: backtest {len(D)} (PASS {(D.src == 'PASS').sum()} / REFUSED {(D.src == 'REFUSED').sum()}) RAN {np.nanmean(D.RAN):.0%} NET {D.NET.mean():+.2f} median {D.NET.median():+.2f} | REAL {len(RL)} kept {RL.kept.sum()} RAN {np.nanmean(RL.RAN.astype(float)):.0%} NET {RL.NET.mean():+.2f}")
    for nm, c, k in (("SHORT_FUEL≥4", "fuel", 4), ("PUMP≥4", "pump", 4), ("shorts_added", "shorts_added", 1), ("early_regime", "early_regime", 1)):
        for lab, d in (("backtest", D), ("2025", D[~D.y26]), ("2026", D[D.y26]), ("PASS", D[D.src == "PASS"]), ("REFUSED", D[D.src == "REFUSED"]), ("REAL ex-EVAA1129", RL[~RL.ev]), ("REAL kept ex", RL[~RL.ev & RL.kept])):
            d = d[d[c].notna()]; a, b = d[d[c] >= k], d[d[c] < k]; print(f"{nm:14s} {lab:18s} yes {len(a):3d} RAN {np.nanmean(a.RAN.astype(float)) if len(a) else np.nan:.0%} NET {a.NET.mean():+6.2f} (w/o best {np.sort(a.NET)[:-1].mean() if len(a) > 1 else np.nan:+6.2f}) | no {len(b):3d} RAN {np.nanmean(b.RAN.astype(float)) if len(b) else np.nan:.0%} NET {b.NET.mean():+6.2f}")
    Zs, nm = [], []; BIN = {}
    for c in F:
        x = D[c].astype(float).values; ok = np.isfinite(x)
        if ok.mean() < .6 or len(np.unique(x[ok])) < 2: continue
        med = np.nanmedian(x); qs = np.nanpercentile(x, [33.3, 66.7]); hi = (x > med) & ok
        if hi.sum() < 25: hi = (x >= med) & ok
        BIN[c] = (hi, ok & ~hi, med)
        for lab, z in ((">med", hi), (">t2", (x > qs[1]) & ok), ("<t1", (x < qs[0]) & ok)): Zs.append(z); nm.append((c, lab))
    n1 = len(nm); cs = list(BIN)
    for a, b in itertools.combinations(cs, 2):
        for i, j in itertools.product((0, 1), (0, 1)): Zs.append(BIN[a][i] & BIN[b][j]); nm.append((a + (" HI" if i == 0 else " LO"), b + (" HI" if j == 0 else " LO")))
    Z = np.stack(Zs, 1).astype(float)
    for on in ("RAN", "W"):
        Y = D[on].astype(float).fillna(0).values; t = tstat(Z, Y); S = shuffles(Y, D.day.values); mx1, mx2 = [], []
        for k in range(NS): q = np.abs(tstat(Z, S[:, k])); mx1.append(q[:n1].max()); mx2.append(q.max())
        mx1, mx2 = np.array(mx1), np.array(mx2); print(f"--- {mo} · {on}: 1D best family p {(mx1 >= np.abs(t[:n1]).max()).mean():.3f} · 1D+2D best family p {(mx2 >= np.abs(t).max()).mean():.3f} (tests {len(t)})")
        rows = []
        for i in list(np.argsort(-np.abs(t[:n1]))[:14]) + list(n1 + np.argsort(-np.abs(t[n1:]))[:10]):
            z = Z[:, i] > 0; g = lambda m: (np.nanmean(D[on][z & m].astype(float)) - np.nanmean(D[on][~z & m].astype(float))) if (z & m).sum() > 4 else np.nan
            rr = np.nan
            if i < n1: x = RL[~RL.ev]; c, lab = nm[i]; xs = D[c].astype(float); cut = {">med": BIN[c][2], ">t2": np.nanpercentile(xs, 66.7), "<t1": np.nanpercentile(xs, 33.3)}[lab]; zz = (x[c] < cut) if lab == "<t1" else (x[c] > cut); rr = x[on][zz].astype(float).mean() - x[on][~zz].astype(float).mean()
            rows.append(dict(var=" · ".join(nm[i]), N=int(z.sum()), zone=np.nanmean(D[on][z].astype(float)), rest=np.nanmean(D[on][~z].astype(float)), RANz=np.nanmean(D.RAN[z].astype(float)), NETz=D.NET[z].mean(), t=t[i], fam=((mx1 if i < n1 else mx2) >= abs(t[i])).mean(), d25=g((~D.y26).values), d26=g(D.y26.values), dPASS=g((D.src == "PASS").values), dREF=g((D.src == "REFUSED").values), dREAL=rr))
        print(pd.DataFrame(rows).round(2).to_string(index=False))
print("\n==== REAL kept at M1 (theory variables) + EVAA rank inside the backtest"); r = X[(X.src == "REAL") & X.kept & (X.m == "M1")]; b = X[(X.src != "REAL") & (X.m == "M1")]; show = ["taker60", "taker240", "taker24h", "net24_day", "vol24_prev24", "vol4_prev4", "buyhrs12", "pump", "oi_1h", "oi_4h", "oi_24h", "glob", "glob_4h", "glob_24h", "topa", "fuel", "funding", "prem60", "px_50_1h", "px_200_1h", "e50_200_1h", "e20_50_1h", "exp20_50_1h", "exp50_200_1h", "ribbon_1h", "early_regime", "vs_vwap24", "range7d", "off7hi", "REACH", "NET"]; show = [c for c in show if c in X]
print(r.assign(d=pd.to_datetime(r.te, unit="ms").dt.strftime("%m-%d")).set_index(["pair", "d"])[show].astype(float).round(2).T.to_string()); ev = X[X.ev]
for mo in ("M1", "M2", "M3"):
    e = ev[ev.m == mo]
    if len(e): bb = X[(X.src != "REAL") & (X.m == mo)]; print(mo, "EVAA percentile in backtest:", {c: (round(float(e[c].iloc[0]), 2), int((bb[c].astype(float) < float(e[c].iloc[0])).mean() * 100)) for c in F if pd.notna(e[c].iloc[0])})
