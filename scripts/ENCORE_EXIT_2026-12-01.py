#!/usr/bin/env python3
"""ENCORE_EXIT 2026-12-01 — exhaustion exits + profit locks on the ≥ $130M ENCORE runs (reports/ENCORE_OOS_2026-12-01_PREREG.md Addendum 2). argv: scratch folder, step (build | find | confirm | real)"""
import importlib, itertools, json, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
W, STEP = sys.argv[1], sys.argv[2]; NM = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("DEV", "OOS"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; CUT = 130e6; OUTJ = os.path.join(R, "reports", "ENCORE_EXIT_2026-12-01_frozen.json"); MIN, HR, DAY = 60_000, 3_600_000, 86_400_000; SLIP, FEE = .1, .05
SG = ["taker60", "taker240", "net4h_px", "vol_decel", "vol4_stale", "blowoff", "wick", "cvd_div", "stale6_taker", "oi4h_drop", "oi1h_div", "crowd_long", "funding"]; ARM = (0, 30, 100)
LOCK = [("gb", g, a) for g in (30, 40, 50) for a in (30, 100)] + [("tight", x, a) for x in (20, 30) for a in (100, 200)] + [("ratchet", 0, 0), ("atr3", 3, 100)]
CELLS = ["T20", "A5"] + [f"{s}@{a}" for s in SG for a in ARM] + [f"{k}{x}@{a}" for k, x, a in LOCK]


def run(G, q, ft, fr, M):
    """G: 1m arrays t o h l c qv tb (≥ 24 h before q); → {cell: (net incl funding, exit bar)} """
    t, o, h, l, c, v, tb = (G[k] for k in ("t", "o", "h", "l", "c", "qv", "tb")); n = min(len(t), q + 7200); E = o[q] * 1.001; hs = E * (100 - 10 + FEE) / (100 - FEE); S130 = __import__("scout_ht_encore130_677"); atr = S130.atr1h(dict(t=t, h=h, l=l, c=c))
    pk = np.maximum.accumulate(np.r_[E, h[q:n]])[:-1]; best = np.maximum.accumulate(np.r_[E, h[q:n]])[1:]; gain = (best / E - 1) * 100; A = pk - 5 * atr[q:n]; lo, op = l[q:n], o[q:n]; N = n - q; st_a5 = np.fmax(A, hs); cv, cb = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(tb)]
    def book(i, px): px *= .999; m = (ft > t[q]) & (ft <= t[q + i] + MIN - 1); f = -sum(r * o[min(np.searchsorted(t, x), n - 1)] / E * 100 for x, r in zip(ft[m], fr[m])); return ((px / E - 1) * 100 - FEE - FEE * px / E + f, q + i)
    def ex(line, sig=None):
        z = np.nonzero(lo <= line)[0]; a = z[0] if len(z) else 10 ** 9; b = sig if sig is not None else 10 ** 9
        if a <= b and a < 10 ** 9: return book(a, min(line[a], op[a]))
        if b + 1 < N: return book(b + 1, op[b + 1])
        return book(N - 1, c[n - 1])
    out = dict(T20=ex(np.fmax(pk * .8, hs)), A5=ex(st_a5)); e = np.nonzero((t[q:n] + MIN) % (15 * MIN) == 0)[0]; e = e[e >= 29]; F = {s: np.zeros(N, bool) for s in SG}
    vs = lambda i, k: cv[i + 1] - cv[max(i + 1 - k, 0)]; bs = lambda i, k: cb[i + 1] - cb[max(i + 1 - k, 0)]; net = lambda i, k: 2 * bs(i, k) - vs(i, k); v1max = 0; lastnew = 0; pmax = E; gl = np.inf
    newhi = np.r_[True, best[1:] > best[:-1]]; last = np.maximum.accumulate(np.where(newhi, np.arange(N), 0)); ma = lambda col, ts, back=0: (lambda j: M[col][j] if j >= 0 and ts - back * MIN - M["t"][j] < 30 * MIN else np.nan)(np.searchsorted(M["t"], ts - 5 * MIN - back * MIN, "right") - 1) if M is not None else np.nan
    for x in e:
        i = q + x; ts = t[i] + MIN; v1 = vs(i, 60); v1max = max(v1max, v1 if x >= 59 else 0); H1, L1 = h[i - 59:i + 1].max(), l[i - 59:i + 1].min(); rg = max(H1 - L1, 1e-12)
        F["taker60"][x] = bs(i, 60) / max(v1, 1) < .47; F["taker240"][x] = bs(i, 240) / max(vs(i, 240), 1) < .49; F["net4h_px"][x] = net(i, 240) < 0 and c[i] < c[i - 240]; F["vol_decel"][x] = x >= 119 and v1 < .25 * v1max
        F["vol4_stale"][x] = x - last[x] >= 240 and vs(i, 240) < .5 * (cv[i - 239] - cv[max(i - 479, 0)]); F["blowoff"][x] = v1 >= 4 * vs(i, 1440) / 24 and (c[i] - L1) / rg <= 1 / 3; F["wick"][x] = (H1 - max(c[i], o[i - 59])) / rg >= .5 and rg >= 2 * atr[i]
        F["cvd_div"][x] = x - last[x] < 15 and c[i] > c[max(i - 720, 0)] and net(i, 240) < .5 * (net(i, 480) - net(i, 240)) and net(i, 480) - net(i, 240) > 0; F["stale6_taker"][x] = x - last[x] >= 360 and bs(i, 240) / max(vs(i, 240), 1) < .5
        o0 = ma("oi", ts); F["oi4h_drop"][x] = o0 / ma("oi", ts, 240) - 1 <= -.08; F["oi1h_div"][x] = o0 / ma("oi", ts, 60) - 1 <= -.04 and c[i] > c[i - 60]; g = ma("glob", ts); gl = np.nanmin([gl, g]) if g == g else gl; F["crowd_long"][x] = g >= 1.3 * gl; z = np.searchsorted(ft, ts) - 1; F["funding"][x] = z >= 0 and ts - ft[z] < 9 * HR and fr[z] >= .001
    for s, a in itertools.product(SG, ARM): z = np.nonzero(F[s] & (gain >= a))[0]; out[f"{s}@{a}"] = ex(st_a5, int(z[0]) if len(z) else None)
    g0 = (pk / E - 1) * 100
    for k, x, a in LOCK:
        if k == "gb": L = np.where(g0 >= a, E * (1 + g0 * (1 - x / 100) / 100), -np.inf)
        elif k == "tight": L = np.where(g0 >= a, pk * (1 - x / 100), -np.inf)
        elif k == "ratchet": L = np.maximum.accumulate(np.where(np.isfinite(A), A, -np.inf))
        else: L = np.where(g0 >= a, pk - 3 * atr[q:n], -np.inf)
        out[f"{k}{x}@{a}"] = ex(np.fmax(st_a5, L))
    out["peak"] = gain[-1]; return out


def build():
    sys.argv = [sys.argv[0], W]; GC = importlib.import_module("HT_GOOD_COIN_2026-12-01"); C = GC.C; res = {}
    for nm in NM:
        U = pd.read_pickle(os.path.join(W, f"enc_{nm}_B.pkl")); U = U[(U.trg == "UP10") & (U.usd24 >= CUT)]; md = {(r.pair, d) for r in U.itertuples() for d in C.days_of(r.ent_t - DAY, r.ent_t + 5 * DAY)}
        with ThreadPoolExecutor(16) as e: list(e.map(lambda x: GC.met_day(*x), md))
        rows = []
        for r in U.to_dict("records"):
            p, te = r["pair"], int(r["te"]); a = C.k1m(p, te - 2 * DAY, te + 10 * DAY); a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN)); G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"], qv=a["qv"], tb=a["tbq"]); q = int(np.searchsorted(G["t"], r["ent_t"])); ft, fr = C.funding(p)
            if q < 1500: continue
            x = run(G, q, ft, fr, GC.met(p, r["ent_t"] - DAY, r["ent_t"] + 5 * DAY)); rows.append(dict(pair=p, te=te, ent_t=r["ent_t"], R=r["R"], kept=r["kept"], t20=r["trail20%"][0], a5=r["5xATR1h"][0], **{k: (z if k == "peak" else z[0]) for k, z in x.items()}))
        res[nm] = pd.DataFrame(rows); print(nm, len(rows), "parity T20", (res[nm].T20 - res[nm].t20).abs().max().round(3), "A5", (res[nm].A5 - res[nm].a5).abs().max().round(3), flush=True)
    pd.to_pickle(res, os.path.join(W, "enc_exit%s.pkl" % ("" if NM == ("DEV", "OOS") else "_" + "_".join(NM))))


def stats(F, cells, rng, nb=2000):
    d = np.column_stack([np.clip(F[k] - F.A5, -100, 100) for k in cells]); g = pd.DataFrame(d).groupby((F.te // DAY).values); s, n = g.sum().values, g.size().values; m = d.mean(0); ix = rng.integers(0, len(n), (nb, len(n))); b = s[ix].sum(1) / n[ix].sum(1)[:, None] - m; se = b.std(0) + 1e-9; nul = (b / se).max(1); return d, m, m / se, nul


def show(F, k, d, m, t, nul, y): x = np.sort(d)[::-1]; print(f"{k:18s} Δ {m:+.2f} w/o3 {x[3:].sum() / len(x):+.2f} t {t:+.2f} p {np.mean(nul >= t):.2f} | avg {F[k].mean():+.2f} WR {(F[k] > 0).mean():.0%} worst {F[k].min():+.0f} | by year " + " ".join(f"{q}:{d[y == q].mean():+.2f}" for q in np.unique(y)))


def find():
    F = pd.read_pickle(os.path.join(W, "enc_exit.pkl"))["DEV"]; F = F[~(F.R < 1)].reset_index(drop=True); y = pd.to_datetime(F.te, unit="ms").dt.year.values; cells = [c for c in CELLS if c != "A5"]; d, m, t, nul = stats(F, cells, np.random.default_rng(4)); print("DEV", len(F), "A5", F.A5.mean().round(2), "T20", F.T20.mean().round(2), "| best gain median", F.peak.median().round(1)); o = np.argsort(-t)
    for i in o: show(F, cells[i], d[:, i], m[i], t[i], nul, y)
    good = [i for i in o if cells[i] != "T20" and m[i] > 0 and (np.sort(d[:, i])[::-1][3:].sum() > 0) and all(d[y == q, i].mean() > 0 for q in (2025, 2026))][:5]; json.dump([cells[i] for i in good], open(OUTJ, "w")); print("FROZEN", [cells[i] for i in good])


def confirm():
    Z = pd.read_pickle(os.path.join(W, "enc_exit.pkl"))["OOS"]; P = json.load(open(OUTJ))
    for nm, F in (("ALL classes", Z), ("R>=1 or unknown", Z[~(Z.R < 1)]), ("R>=1", Z[Z.R >= 1])): F = F.reset_index(drop=True); y = pd.to_datetime(F.te, unit="ms").dt.year.values; c = P + ["T20"]; d, m, t, nul = stats(F, P or ["T20"], np.random.default_rng(5)); d2, m2, t2, _ = stats(F, c, np.random.default_rng(5)); print("\nOOS", nm, len(F), "A5", F.A5.mean().round(2), "T20", F.T20.mean().round(2)); [show(F, k, d2[:, i], m2[i], t2[i], nul, y) for i, k in enumerate(c)]


def real():
    sys.argv = [sys.argv[0], W]; GC = importlib.import_module("HT_GOOD_COIN_2026-12-01"); HM, C = GC.HM, GC.C; U = pd.read_pickle(os.path.join(W, "httrend_B.pkl")); U = U[(U.src == "REAL") & (U.trg == "UP10")]; X = pd.read_pickle(os.path.join(W, "htgood.pkl")); U = U.merge(X[X.m == "M3"][["src", "pair", "te", "usd24"]], on=["src", "pair", "te"]); U = U[U.usd24 >= np.log10(CUT)]; P = json.load(open(OUTJ)) if os.path.exists(OUTJ) else []; now = int(time.time() * 1000); rows = []
    k = HM.api(f"/fapi/v1/klines?symbol=BTCUSDT&interval=1h&startTime={int(U.te.min()) - 3 * DAY}&limit=1500"); btc = (np.array([int(x[0]) + HR for x in k]), np.array([float(x[4]) for x in k]))
    for r in U.to_dict("records"):
        s, o = int(r["te"]) - 9 * DAY, []; e = min(int(r["ent_t"]) + 5 * DAY, now)
        while s < e:
            x = HM.api(f"/fapi/v1/klines?symbol={r['pair']}&interval=1m&startTime={s}&endTime={e - 1}&limit=1000")
            if not x: break
            o += x; s = int(x[-1][0]) + MIN; time.sleep(.3)
        a = np.array([[float(z) for z in x[:11]] for x in o if int(x[6]) < now]); G = dict(t=a[:, 0].astype("int64"), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], qv=a[:, 7], tb=a[:, 10]); q = int(np.searchsorted(G["t"], r["ent_t"])); f = HM.api(f"/fapi/v1/fundingRate?symbol={r['pair']}&startTime={int(r['te']) - 2 * DAY}&limit=1000"); ft, fr = np.array([int(z["fundingTime"]) for z in f]), np.array([float(z["fundingRate"]) for z in f])
        for d in C.days_of(r["ent_t"] - 2 * DAY, min(r["ent_t"] + 5 * DAY, now)):
            try: GC.met_day(r["pair"], d)
            except Exception: pass
        M = GC.met(r["pair"], r["ent_t"] - 2 * DAY, r["ent_t"] + 5 * DAY); z = run(G, q, ft, fr, M); fe = GC.feats(G, G["tb"], q, int(r["te"]), int(np.searchsorted(G["t"], r["te"])), r["E"], None, ft, fr, btc, np.nan); rows.append(dict(pair=r["pair"], te=r["te"], ent_t=r["ent_t"], kept=r["kept"], taker24h=fe["taker24h"], vol24_7d=fe["vol24_7d"], net24_day=fe["net24_day"], open=bool(e >= now - 1), **{k: (v if k == "peak" else v[0]) for k, v in z.items()}))
    F = pd.DataFrame(rows); F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613); F.to_pickle(os.path.join(W, "enc_real.pkl")); F["t"] = pd.to_datetime(F.ent_t, unit="ms").astype(str).str[:16]; print(F[["t", "pair", "kept", "taker24h", "vol24_7d", "net24_day", "zone", "peak", "T20", "A5"] + P].round(3).to_string())


if __name__ == "__main__": dict(build=build, find=find, confirm=confirm, real=real)[STEP]()
