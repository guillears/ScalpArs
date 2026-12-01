#!/usr/bin/env python3
"""ENCORE_WL2 2026-12-01 — winners vs losers of the ≥ $130M re-buys on the ENTRY labels and new variables (reports/ENCORE_OOS_2026-12-01_PREREG.md Addendum 4). argv: scratch folder"""
import importlib, itertools, os, sys
import numpy as np, pandas as pd
W = sys.argv[1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
P = os.path.join(W, "enc_wl2.pkl"); rng = np.random.default_rng(5)
if not os.path.exists(P):
    sys.argv = [sys.argv[0], W]; C = importlib.import_module("HT_GOOD_COIN_2026-12-01").C; out = []
    f = pd.read_pickle(f"{W}/enc_feat.pkl"); ex = pd.read_pickle(f"{W}/enc_exit.pkl")
    for nm in ("DEV", "OOS"):
        S = pd.read_pickle(f"{W}/enc_{nm}_S.pkl"); B = pd.read_pickle(f"{W}/enc_{nm}_B.pkl"); B = B[B.trg == "UP10"].sort_values("ent_t"); g = f[f.nm == nm].merge(ex[nm][["pair", "te", "A5", "T20"]], on=["pair", "te"]); st = np.sort(S.te.values); tp = S.w.eq("TP").values[np.argsort(S.te.values, kind="stable")]; ss = np.sort(S.te.values)
        for r in g.to_dict("records"):
            a = C.k1m(r["pair"], int(r["te"]) - DAY, int(r["te"]) + 7 * DAY); a = C.grid(a, int(a["t"][0]), int(a["t"][-1]) + MIN); q = int(np.searchsorted(a["t"], r["ent_t"])); E = a["o"][q] * 1.001; h, l = a["h"][q:q + 7200], a["l"][q:q + 7200]
            z = np.nonzero(l <= E * .9010)[0]; n = z[0] if len(z) else len(h); reach = max((h[:n].max() / E - 1) * 100 if n else 0, 0); hold = int(r["5xATR1h"][3] * 60); mfe = max((h[:max(hold, 1)].max() / E - 1) * 100, 0); first10 = np.nonzero(h >= E * 1.05)[0]
            i = np.searchsorted(ss, r["ent_t"]); lo24 = np.searchsorted(ss, r["ent_t"] - DAY); x0, x1 = np.searchsorted(ss, r["ent_t"] - 8 * DAY), np.searchsorted(ss, r["ent_t"] - DAY)
            pr = B[(B.pair == r["pair"]) & (B.ent_t < r["ent_t"])]; done = pr[pr.ent_t + pr["5xATR1h"].str[3] * HR < r["ent_t"]]
            out.append(dict(r, reach=reach, mfe=mfe, stopped=len(z) > 0, t5=first10[0] if len(first10) else np.nan, n7=(pr.ent_t > r["ent_t"] - 7 * DAY).sum(), n30=(pr.ent_t > r["ent_t"] - 30 * DAY).sum(), last_a5=float(done["5xATR1h"].iloc[-1][0]) if len(done) and done.ent_t.iloc[-1] > r["ent_t"] - 30 * DAY else np.nan, hot24=i - lo24, cont7=tp[x0:x1].mean() if x1 - x0 >= 8 else np.nan, wday=pd.Timestamp(r["ent_t"], unit="ms").dayofweek))
    pd.DataFrame(out).to_pickle(P)
F = pd.read_pickle(P); F["zone_ch"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613); F["A5n"] = np.minimum(F.A5, 100.); F["REACH"] = np.log1p(F.reach); F["WORKED"] = (F.reach >= 20).astype(float); F["WIN"] = (F.A5 > 0).astype(float)
D = F[(F.nm == "DEV") & ~(F.R < 1) & ~F.zone_ch].sort_values("ent_t").reset_index(drop=True); O = F[(F.nm == "OOS") & ~F.zone_ch].sort_values("ent_t").reset_index(drop=True)
print("rows DEV", len(D), "OOS", len(O))
for nm, d in (("DEV", D), ("OOS", O)):
    L = d[d.A5 <= 0]; print(f"\n{nm} losers {len(L)} of {len(d)} · their best before the exit (A5 MFE):", {f"<{a}": round((L.mfe < a).mean(), 2) for a in (3, 5, 10, 20, 30)}, "avg loss", L.A5.mean().round(2))
    for a, b in ((0, 3), (3, 10), (10, 20), (20, 1e9)): g = L[(L.mfe >= a) & (L.mfe < b)]; print(f"   best {a}–{b}: {len(g)} · {len(g) / len(L):.0%} of losers · Σ {g.A5.sum():+.0f} ({g.A5.sum() / L.A5.sum():.0%} of the loss)")
    w = d[d.A5 > 0]; print("   winners: avg", w.A5.mean().round(1), "median MFE", w.mfe.median().round(1), "captured share of MFE", (w.A5.sum() / w.mfe.sum()).round(2), "| stopped-reach: coins that still reach ≥ +20 before −10:", d.WORKED.mean().round(2), "| ≥+30", (d.reach >= 30).mean().round(2), "of losers WORKED", L.WORKED.mean().round(2))
SK = {"nm", "pair", "te", "ent_t", "R", "kept", "RAN", "trail20%", "5xATR1h", "A5", "T20", "A5n", "REACH", "WORKED", "WIN", "reach", "mfe", "stopped", "t5", "zone_ch"}; COLS = [c for c in F.columns if c not in SK and D[c].notna().mean() >= .6 and D[c].dropna().nunique() > 1]
yrs = pd.to_datetime(D.te, unit="ms").dt.year.values; dy = (D.te // DAY).values; cut = {c: D[c].quantile([1 / 3, .5, 2 / 3]).values for c in COLS}; Z = []
for c, (a, m, b) in cut.items(): Z += [[(c, ">", .5)], [(c, "<=", .5)]] if D[c].dropna().nunique() <= 2 else [[(c, ">", m)], [(c, "<=", m)], [(c, ">", b)], [(c, "<=", a)]]
bn = {c: ([(c, ">", .5), (c, "<=", .5)] if D[c].dropna().nunique() <= 2 else [(c, ">", v[1]), (c, "<=", v[1])]) for c, v in cut.items()}
Z += [[x, y] for c, d in itertools.combinations(cut, 2) for x in bn[c] for y in bn[d]]
def mk(d, zs):
    M, K = [], []
    for z in zs:
        m = np.ones(len(d), bool); k = m.copy()
        for c, o, x in z: v = d[c].values.astype(float); k &= np.isfinite(v); m &= (v > x) if o == ">" else (v <= x)
        M.append(m & k); K.append(k)
    return np.array(M), np.array(K)
def wt(M, K, y):
    M = M.astype(float); N = K - M; n1, n0 = M.sum(1), N.sum(1); m1, m0 = M @ y / np.maximum(n1, 1), N @ y / np.maximum(n0, 1); v1, v0 = M @ y**2 / np.maximum(n1, 1) - m1**2, N @ y**2 / np.maximum(n0, 1) - m0**2; return (m1 - m0) / np.sqrt(np.maximum(v1 / np.maximum(n1 - 1, 1) + v0 / np.maximum(n0 - 1, 1), 1e-9))
def shuf(days, y):
    u = rng.permutation(np.unique(days)); ix = np.concatenate([np.nonzero(days == d)[0] for d in u]); return y[np.roll(ix, rng.integers(len(ix)))]
M, K = mk(D, Z); ok = (M.sum(1) >= 20) & ((K & ~M).sum(1) >= 20); Z = [z for z, q in zip(Z, ok) if q]; M, K = M[ok], K[ok]; print("\ntests per label", len(Z), "variables", len(COLS))
MO, KO = mk(O, Z); do = (O.te // DAY).values
for lab in ("REACH", "WORKED", "WIN"):
    y = D[lab].values; T = wt(M, K, y); TB = wt(M, K, D.A5n.values); same = np.sign(T) == np.sign(TB)
    for yy in (2025, 2026): i = yrs == yy; same &= (np.sign(wt(M[:, i], K[:, i], y[i])) == np.sign(T)) & (np.sign(wt(M[:, i], K[:, i], D.A5n.values[i])) == np.sign(T))
    mx = np.abs(T).max(); nul = [np.abs(wt(M, K, shuf(dy, y))).max() for _ in range(300)]; pick = []
    for d in (1, 2):
        seen = []
        for i in np.argsort(-np.abs(T)):
            if not same[i] or len(Z[i]) != d: continue
            s = tuple(sorted(c for c, *_ in Z[i]))
            if s in seen: continue
            seen.append(s); pick.append(i)
            if len(seen) == 10: break
    sg = np.sign(T[pick]); to = wt(MO[pick], KO[pick], O[lab].values) * sg; ta = wt(MO[pick], KO[pick], O.A5n.values) * sg; nu = np.array([(wt(MO[pick], KO[pick], shuf(do, O[lab].values)) * sg).max() for _ in range(500)])
    print(f"\n== {lab}: DEV max |t| {mx:.2f}, luck p {np.mean(np.array(nul) >= mx):.3f} · consistent zones {same.sum()} · OOS same sign {int(((to > 0) & (ta > 0)).sum())}/20 · best p {np.mean(nu >= to.max()):.3f}")
    for j, i in enumerate(pick):
        m, r = MO[i], KO[i] & ~MO[i]; dm, dr = M[i], K[i] & ~M[i]; print(f"  {'CONF' if to[j] > 0 and ta[j] > 0 and np.mean(nu >= to[j]) <= .10 else ('sign' if to[j] > 0 and ta[j] > 0 else 'no  ')} p {np.mean(nu >= to[j]):.2f} {'+' if sg[j] > 0 else '-'}", " & ".join(f"{c}{o}{x:.3g}" for c, o, x in Z[i]), f"| DEV zone {dm.sum()} A5 {D.A5[dm].mean():+.1f} WR {D.WIN[dm].mean():.0%} · rest {D.A5[dr].mean():+.1f} {D.WIN[dr].mean():.0%} | OOS zone {m.sum()} {O.A5[m].mean():+.1f} {O.WIN[m].mean():.0%} · rest {r.sum()} {O.A5[r].mean():+.1f} {O.WIN[r].mean():.0%}")
