#!/usr/bin/env python3
"""ENCORE_WL 2026-12-01 — winners vs losers of the ≥ $130M ENCORE re-buys (reports/ENCORE_OOS_2026-12-01_PREREG.md Addendum 1): find on 2025–26, confirm once on 2021–24. argv: scratch folder, step (feat | find | confirm)"""
import importlib, io, itertools, json, os, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
W, STEP = sys.argv[1], sys.argv[2]; sys.argv_nm = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("DEV", "OOS"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; EX = ("trail20%", "5xATR1h"); CUT = 130e6; OUTJ = os.path.join(R, "reports", "ENCORE_WL_2026-12-01_frozen.json")


def feat():
    sys.argv = [sys.argv[0], W]; GC = importlib.import_module("HT_GOOD_COIN_2026-12-01"); TE, C, MIN, HR, DAY = GC.TE, GC.C, GC.MIN, GC.HR, GC.DAY; H1 = os.path.join(W, "h1"); os.makedirs(H1, exist_ok=True); fr_ = []
    def h1(p, m):
        f = os.path.join(H1, f"{p}-{m}.npy")
        if os.path.exists(f): return
        z = C._get(f"{C.VIS}/monthly/klines/{p}/1h/{p}-1h-{m}.zip"); r = C._csv_rows(zipfile.ZipFile(io.BytesIO(z)).open(p + f"-1h-{m}.csv").read()) if z else []
        np.save(f, np.array([[float(q[k]) for k in (0, 2, 3, 4, 7)] for q in r]).reshape(-1, 5))
    ser = lambda p, ms: (lambda a: a[np.argsort(a[:, 0])])(np.concatenate([np.load(os.path.join(H1, f"{p}-{m}.npy")) for m in ms]))
    mon = lambda t, n: [(pd.Timestamp(t, unit="ms").to_period("M") - k).strftime("%Y-%m") for k in range(n, -1, -1)]
    U = []
    NM = sys.argv_nm
    for nm in NM: x = pd.read_pickle(os.path.join(W, f"enc_{nm}_B.pkl")); x = x[(x.trg == "UP10") & (x.usd24 >= CUT)]; S = pd.read_pickle(os.path.join(W, f"enc_{nm}_S.pkl")); U.append(x.merge(S[["pair", "te", "vs_vwap", "H"]], on=["pair", "te"]).assign(nm=nm))
    U = pd.concat(U, ignore_index=True); need = {(r.pair, d) for r in U.itertuples() for d in C.days_of(r.te - 9 * DAY, r.te)}; need = [q for q in need if not os.path.exists(os.path.join(C.K1, *q) + ".npz")]; print("1m", len(need), flush=True)
    md = {(r.pair, d) for r in U.itertuples() for d in C.days_of(r.ent_t - 2 * DAY, r.ent_t)}; hm = {(r.pair, m) for r in U.itertuples() for m in mon(r.ent_t, 2)} | {("BTCUSDT", m) for r in U.itertuples() for m in mon(r.ent_t, 14)}
    for fn, jobs in ((C.fetch_kday, need), (GC.met_day, md), (h1, hm)):
        with ThreadPoolExecutor(16) as e: list(e.map(lambda q: fn(*q), jobs))
        print(fn.__name__, len(jobs), flush=True)
    C._KC.clear(); cur = pd.Timestamp.utcnow().strftime("%Y-%m"); bm = sorted({m for p, m in hm if p == "BTCUSDT"}); B = ser("BTCUSDT", [m for m in bm]); btc = (B[:, 0].astype("int64") + HR, B[:, 3]); D = pd.Series(B[:, 3], index=B[:, 0].astype("int64") // DAY).groupby(level=0).last()
    if bm[-1] >= cur or B[-1, 0] < U.ent_t.max() - HR:                              # the running month comes from the API
        s = int(B[-1, 0]) + HR; x = GC.HM.api(f"/fapi/v1/klines?symbol=BTCUSDT&interval=1h&startTime={s}&limit=1500"); btc = (np.r_[btc[0], [int(k[0]) + HR for k in x]], np.r_[btc[1], [float(k[4]) for k in x]]); D = pd.concat([D, pd.Series([float(k[4]) for k in x], index=[int(k[0]) // DAY for k in x]).groupby(level=0).last()]).groupby(level=0).last()
    e5, e2 = D.ewm(span=50, adjust=False).mean(), D.ewm(span=200, adjust=False).mean(); reg = (e5 / e2 - 1) * 100
    for r in U.to_dict("records"):
        p, te, E = r["pair"], int(r["te"]), r["E"]; a = C.k1m(p, te - 9 * DAY, te + 10 * DAY); a = C.grid(a, max(te - 9 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN)); G = {k: a[k] for k in ("t", "o", "h", "l", "c", "qv")}; q = int(np.searchsorted(G["t"], r["ent_t"])); i0 = int(np.searchsorted(G["t"], te)); ft, fr = C.funding(p)
        if q < 2900: continue
        f = GC.feats(G, a["tbq"], q, te, i0, E, GC.met(p, r["ent_t"] - 2 * DAY, r["ent_t"]), ft, fr, btc, np.nan); f.pop("prem60")
        w = G["h"][q:q + 7200]; lo = G["l"][q:q + 7200]; E2 = G["o"][q] * 1.001; z = np.nonzero(lo <= E2 * .9)[0]; n = z[0] if len(z) else len(w); f["RAN"] = float((w[:max(n, 1)].max() / E2 - 1) >= .3)
        ms = mon(r["ent_t"], 2); h = ser(p, ms); h = h[h[:, 0] + HR <= r["ent_t"]]
        if len(h) < 240 or h[-1, 0] + 2 * HR < r["ent_t"]:
            j = (len(G["t"][:q]) // 60) * 60; h = None if len(h) < 240 else h
        if h is not None:
            k = pd.Series(h[:, 3]); L = lambda s: float(s.iloc[-1]); e = {x: k.ewm(span=x, adjust=False).mean() for x in (20, 50, 200)}; g = lambda x, y: (x / y - 1) * 100
            f |= dict(px_20_1h=g(L(k), L(e[20])), px_50_1h=g(L(k), L(e[50])), px_200_1h=g(L(k), L(e[200])), e50_200_1h=g(L(e[50]), L(e[200])), e20_50_1h=g(L(e[20]), L(e[50])), exp20_50=L(g(e[20], e[50])) - float(g(e[20], e[50]).iloc[-5]), exp50_200=L(g(e[50], e[200])) - float(g(e[50], e[200]).iloc[-5]), range30=(h[-720:, 1].max() / h[-720:, 2].min() - 1) * 100, off30hi=g(L(k), h[-720:, 1].max()), ret14=g(L(k), k.iloc[-336]) if len(k) > 336 else np.nan)
            tr = np.maximum(h[1:, 1] - h[1:, 2], np.maximum(abs(h[1:, 1] - h[:-1, 3]), abs(h[1:, 2] - h[:-1, 3]))); f["atr1h"] = tr[-14:].mean() / h[-1, 3] * 100
        i = np.searchsorted(btc[0], r["ent_t"], "right") - 1; f["btc7d"] = (btc[1][i] / btc[1][i - 168] - 1) * 100; d = reg[reg.index < r["ent_t"] // DAY]; f["btc_reg"] = d.iloc[-1]; T = pd.Timestamp(r["ent_t"], unit="ms"); f["hour"] = T.hour; f["weekend"] = float(T.dayofweek >= 5)
        f |= dict(turnover=r["R"], ht_kept=float(r["kept"]), ht_vwap=r["vs_vwap"], touch_mins=(r["ent_t"] - te) / MIN, ext_entry=(E2 / E - 1) * 100)
        fr_.append(dict(nm=r["nm"], pair=p, te=te, ent_t=r["ent_t"], R=r["R"], kept=r["kept"], **{x: r[x] for x in EX}, **f))
    F = pd.DataFrame(fr_); F.to_pickle(os.path.join(W, "enc_feat%s.pkl" % ("" if NM == ("DEV", "OOS") else "_" + "_".join(NM)))); print(F.groupby("nm").size().to_dict(), "coverage <60%:", [c for c in F.columns if F[c].notna().mean() < .6])


def prep(nm):
    F = pd.read_pickle(os.path.join(W, "enc_feat.pkl")); F = F[F.nm == nm].sort_values("ent_t").reset_index(drop=True); Y = np.column_stack([np.minimum(F[c].str[0].astype(float), 100) for c in EX]); return F, Y, pd.to_datetime(F.te, unit="ms").dt.year.values, (F.te // 86_400_000).values


COLS = lambda F: [c for c in F.columns if c not in ("nm", "pair", "te", "ent_t", "R", "kept", "RAN", "reach_dummy", *EX) and F[c].notna().mean() >= .6]


def zones(F):
    cut = {c: F[c].quantile([1 / 3, .5, 2 / 3]).values for c in COLS(F)}; Z = []
    for c, (a, m, b) in cut.items():
        s = F[c].dropna().nunique() <= 2; Z += [([(c, ">", .5)],), ([(c, "<=", .5)],)] if s else [([(c, ">", m)],), ([(c, "<=", m)],), ([(c, ">", b)],), ([(c, "<=", a)],)]
    bins = {c: [(c, ">", .5 if F[c].dropna().nunique() <= 2 else cut[c][1]), (c, "<=", .5 if F[c].dropna().nunique() <= 2 else cut[c][1])] for c in cut}
    Z += [([x, y],) for c, d in itertools.combinations(cut, 2) for x in bins[c] for y in bins[d]]; return [z[0] for z in Z]


def mask(F, z):
    m = np.ones(len(F), bool); k = np.ones(len(F), bool)
    for c, o, x in z: v = F[c].values.astype(float); k &= np.isfinite(v); m &= (v > x) if o == ">" else (v <= x)
    return m & k, k


def tmat(M, K, Y):
    """Welch t of zone vs rest for every zone × exit. M, K = zones × rows bool"""
    M = M.astype(float); N = K.astype(float) - M; o = []
    for y in Y.T:
        n1, n0 = M.sum(1), N.sum(1); m1, m0 = M @ y / np.maximum(n1, 1), N @ y / np.maximum(n0, 1); v1, v0 = M @ y ** 2 / np.maximum(n1, 1) - m1 ** 2, N @ y ** 2 / np.maximum(n0, 1) - m0 ** 2; o.append((m1 - m0) / np.sqrt(np.maximum(v1 / np.maximum(n1 - 1, 1) + v0 / np.maximum(n0 - 1, 1), 1e-9)))
    return np.array(o)


def shuf(days, Y, rng):
    """permute the outcomes by day block (days in a random order, then re-dealt to the rows)"""
    u = rng.permutation(np.unique(days)); ix = np.concatenate([np.nonzero(days == d)[0] for d in u]); return Y[np.roll(ix, rng.integers(len(ix)))]


def find():
    F, Y, yr, dy = prep("DEV"); Z = zones(F); MK = [mask(F, z) for z in Z]; M = np.array([a for a, b in MK]); K = np.array([b for a, b in MK]); ok = (M.sum(1) >= 25) & ((K & ~M).sum(1) >= 25); Z = [z for z, q in zip(Z, ok) if q]; M, K = M[ok], K[ok]; T = tmat(M, K, Y); sc = T.mean(0); same = np.sign(T[0]) == np.sign(T[1])
    for y in (2025, 2026): i = yr == y; t = tmat(M[:, i], K[:, i], Y[i]); same &= (np.sign(t) == np.sign(T)).all(0)
    print("DEV rows", len(F), "avg", Y.mean(0).round(2), "WR", (Y > 0).mean(0).round(2), "tests", len(Z), "consistent", int(same.sum())); rng = np.random.default_rng(1); nul = []
    for _ in range(500): y = shuf(dy, Y, rng); nul.append(np.abs(tmat(M, K, y).mean(0)).max())
    print("max |score|", np.abs(sc).max().round(2), "family p", np.mean(np.array(nul) >= np.abs(sc).max()).round(3), "| consistent max", np.abs(sc[same]).max().round(2), "p vs all", np.mean(np.array(nul) >= np.abs(sc[same]).max()).round(3)); pick = []
    for d in (1, 2):
        seen = []
        for i in np.argsort(-np.abs(sc)):
            if not same[i] or len(Z[i]) != d: continue
            vs = tuple(sorted(c for c, *_ in Z[i]))
            if vs in seen: continue
            seen.append(vs); pick.append(i)
            if len(seen) == 10: break
    for i in pick: m, k = M[i], K[i]; r = k & ~m; print(f"{'+' if sc[i] > 0 else '-'} score {sc[i]:+.2f}", " & ".join(f"{c}{o}{x:.4g}" for c, o, x in Z[i]), f"| zone {m.sum()} T20 {Y[m, 0].mean():+.1f} A5 {Y[m, 1].mean():+.1f} WR {(Y[m, 0] > 0).mean():.0%} | rest {r.sum()} {Y[r, 0].mean():+.1f} {Y[r, 1].mean():+.1f} {(Y[r, 0] > 0).mean():.0%}")
    json.dump([dict(zone=[(c, o, float(x)) for c, o, x in Z[i]], score=float(sc[i])) for i in pick], open(OUTJ, "w"), indent=1)


def confirm():
    F, Y, yr, dy = prep("OOS"); P = json.load(open(OUTJ)); rng = np.random.default_rng(2)
    for nm, sub in (("ALL classes", np.ones(len(F), bool)), ("R>=1 or unknown", ~(F.R < 1).values)):
        f, y, d = F[sub].reset_index(drop=True), Y[sub], dy[sub]; MK = [mask(f, [tuple(q) for q in p["zone"]]) for p in P]; M = np.array([a for a, b in MK]); K = np.array([b for a, b in MK]); T = tmat(M, K, y); sg = np.sign([p["score"] for p in P]); s = T.mean(0) * sg; nul = np.array([np.max(tmat(M, K, shuf(d, y, rng)).mean(0) * sg) for _ in range(500)]); print(f"\n== OOS {nm}: {len(f)} rows, avg {y.mean(0).round(2)}, WR {(y > 0).mean(0).round(2)} · family p of the best {np.mean(nul >= s.max()):.3f}")
        for i, p in enumerate(P):
            m, k = M[i], K[i]; r = k & ~m
            print(f"{'CONF-SIGN' if (T[:, i] * sg[i] > 0).all() else 'no       '} score {s[i]:+.2f} p {np.mean(nul >= s[i]):.2f}", " & ".join(f"{c}{o}{x:.4g}" for c, o, x in p["zone"]), f"| zone {m.sum()} T20 {y[m, 0].mean() if m.any() else np.nan:+.1f} A5 {y[m, 1].mean() if m.any() else np.nan:+.1f} | rest {r.sum()} {y[r, 0].mean() if r.any() else np.nan:+.1f} {y[r, 1].mean() if r.any() else np.nan:+.1f}")


if __name__ == "__main__": dict(feat=feat, find=find, confirm=confirm)[STEP]()
