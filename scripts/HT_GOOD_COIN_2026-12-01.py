#!/usr/bin/env python3
"""HT_GOOD_COIN_2026-12-01 — features + outcomes at M1 (+6 touch), M2 (+60 min), M3 (first 5m close ≥ +10 %); see reports/HT_GOOD_COIN_2026-12-01_PREREG.md (research only). argv: scratch folder (httrend_A.pkl, httrend_B.pkl must exist: the 1m cache is filled by HT_TREND_EXIT)"""
import importlib, io, os, pickle, sys, time, warnings, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; W = sys.argv[1]; sys.argv = [sys.argv[0], os.path.join(W, "htmoon.pkl")]
TE = importlib.import_module("HT_TREND_EXIT_2026-11-30"); HM, C, MIN, HR, DAY, TK, NOW = TE.HM, TE.C, TE.MIN, TE.HR, TE.DAY, TE.TK, TE.NOW; MD = os.path.join(W, "metr")


def met_day(p, ds):
    f = os.path.join(MD, p, ds + ".npz")
    if os.path.exists(f): return
    os.makedirs(os.path.dirname(f), exist_ok=True); z = C._get(f"{C.VIS}/daily/metrics/{p}/{p}-metrics-{ds}.zip")
    if not z:
        if ds >= "2026-11-28": return
        np.savez(f, t=np.array([], "int64")); return
    zz = zipfile.ZipFile(io.BytesIO(z)); x = pd.read_csv(zz.open(zz.namelist()[0])); t = (pd.to_datetime(x.create_time) - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1); g = lambda c: pd.to_numeric(x[c], errors="coerce").values.astype(float) if c in x else np.full(len(x), np.nan)
    np.savez(f, t=t.values.astype("int64"), oi=g("sum_open_interest"), glob=g("count_long_short_ratio"), topa=g("count_toptrader_long_short_ratio"), topp=g("sum_toptrader_long_short_ratio"), tls=g("sum_taker_long_short_vol_ratio"))


def met(p, t0, t1):
    P = []
    for ds in C.days_of(t0, t1):
        f = os.path.join(MD, p, ds + ".npz")
        if os.path.exists(f):
            z = np.load(f)
            if len(z["t"]): P.append({k: z[k] for k in z.files})
    if not P: return None
    o = {k: np.concatenate([x[k] for x in P]) for k in P[0]}; s = np.argsort(o["t"], kind="stable"); return {k: v[s] for k, v in o.items()}


def prem(p, q):
    x = HM.api(f"/fapi/v1/premiumIndexKlines?symbol={p}&interval=5m&startTime={q - HR}&endTime={q - 1}&limit=20"); time.sleep(.05); return np.mean([float(k[4]) for k in x]) * 100 if x else np.nan


def feats(G, tb, q, te, i0, E, M, ft, fr, btc, pm):
    """G = 1m arrays incl. qv; q = index of the decision bar's OPEN (uses bars < q)"""
    t, o, h, l, c, v = G["t"], G["o"], G["h"], G["l"], G["c"], G["qv"]; f = {}; p = c[q - 1]; b = lambda n: slice(max(q - n, 0), q); S = lambda a, n: a[b(n)].sum()
    for n in (15, 60, 240): f[f"taker{n}"] = S(tb, n) / max(S(v, n), 1e-9)
    f["taker_since"] = tb[i0:q].sum() / max(v[i0:q].sum(), 1e-9)
    nb = lambda n: 2 * S(tb, n) - S(v, n); day = max(S(v, 10080) / min(7, q / 1440), 1e-9); f["taker24h"] = S(tb, 1440) / max(S(v, 1440), 1e-9); f["net4h_day"], f["net24_day"] = nb(240) / day, nb(1440) / day; f["net4h_usd"], f["net24_usd"] = (np.sign(nb(n)) * np.log10(1 + abs(nb(n))) for n in (240, 1440))
    f["vol24_prev24"] = S(v, 1440) / max(v[max(q - 2880, 0):max(q - 1440, 1)].sum(), 1e-9); f["vol4_prev4"] = S(v, 240) / max(v[q - 480:q - 240].sum(), 1e-9); f["buyhrs12"] = float(((2 * tb[q - 720:q].reshape(12, 60).sum(1) - v[q - 720:q].reshape(12, 60).sum(1)) > 0).sum())
    k = q - 240; m = max((q - k) // 5, 1); R5 = lambda a: a[q - m * 5:q].reshape(m, 5); O5, C5 = R5(o)[:, 0], R5(c)[:, -1]; V5 = R5(v).sum(1); T5 = R5(tb).sum(1); up = C5 > O5
    f["updown_vol"] = V5[up].sum() / max(V5[~up].sum(), 1e-9); f["taker_red"] = T5[~up].sum() / max(V5[~up].sum(), 1e-9); f["effic4h"] = abs(C5[-1] - O5[0]) / max(np.abs(np.diff(np.r_[O5[0], C5])).sum(), 1e-12)
    L15 = l[q - 240:q].reshape(16, 15).min(1); f["higher_low"] = (np.diff(L15) > 0).mean()
    f["vol60_24h"] = S(v, 60) / max(S(v, 1440) / 24, 1e-9); f["vol24_7d"] = S(v, 1440) / max(S(v, 10080) / 7, 1e-9); f["vol5_60"] = S(v, 5) / 5 / max(S(v, 60) / 60, 1e-9); f["usd24"] = np.log10(max(S(v, 1440), 1))
    vw = (v[b(1440)] * (h + l + c)[b(1440)] / 3).sum() / max(S(v, 1440), 1e-9); f["vs_vwap24"] = (p / vw - 1) * 100
    n1 = min(q // 60, 190); K1 = c[q - n1 * 60:q].reshape(n1, 60)[:, -1]; e20 = pd.Series(K1).ewm(span=20, adjust=False).mean().iloc[-1]; e50 = pd.Series(K1).ewm(span=50, adjust=False).mean().iloc[-1]; f["ema20_50_1h"] = (e20 / e50 - 1) * 100; f["vs_ema20_1h"] = (p / e20 - 1) * 100
    f["dip"] = (l[i0:q].min() / E - 1) * 100; f["mins"] = (t[q] - te) / MIN; x = slice(max(q - 225, 0), q); H15, L_, C15 = h[x].reshape(-1, 15).max(1), l[x].reshape(-1, 15).min(1), c[x].reshape(-1, 15)[:, -1]; f["atr15"] = np.maximum(H15[1:] - L_[1:], np.maximum(abs(H15[1:] - C15[:-1]), abs(L_[1:] - C15[:-1]))).mean() / p * 100
    w = b(10080); f["range7d"] = (h[w].max() / l[w].min() - 1) * 100; f["off7hi"] = (p / h[w].max() - 1) * 100; f["ret7d"] = (p / c[max(q - 10080, 0)] - 1) * 100; f["ret24"] = (p / c[max(q - 1440, 0)] - 1) * 100; f["ret4h"] = (p / c[q - 240] - 1) * 100
    f["pump"] = float(sum(int(z_) for z_ in (f["taker24h"] > .5, f["taker240"] > .5, f["vol24_prev24"] > 1.5, f["buyhrs12"] >= 8, f["vs_vwap24"] > 0)))
    i = np.searchsorted(btc[0], t[q], "right") - 1; f["btc24"] = (btc[1][i] / btc[1][i - 24] - 1) * 100
    z = np.searchsorted(ft, t[q]) - 1; f["funding"] = fr[z] * 100 if z >= 0 else np.nan; f["prem60"] = pm
    if M is not None:
        a = lambda k_, back: (lambda j: M[k_][j] if j >= 0 and t[q] - back * MIN - M["t"][j] < 30 * MIN else np.nan)(np.searchsorted(M["t"], t[q] - 5 * MIN - back * MIN, "right") - 1)
        for n, u in ((60, "1h"), (240, "4h"), (1440, "24h")): f["oi_" + u] = (a("oi", 0) / a("oi", n) - 1) * 100
        f["glob"], f["topa"] = a("glob", 0), a("topa", 0); f["glob_4h"], f["glob_24h"], f["topa_4h"], f["topp_4h"] = a("glob", 0) - a("glob", 240), a("glob", 0) - a("glob", 1440), a("topa", 0) - a("topa", 240), a("topp", 0) - a("topp", 240); f["topp"] = a("topp", 0)
        f["oi_minus_px4h"] = f["oi_4h"] - f["ret4h"]; ok = np.isfinite([f["glob"], f["glob_4h"], f["oi_4h"], f["funding"]]).all()
        f["shorts_added"] = float(f["oi_4h"] > 0 and f["glob_4h"] < 0) if ok else np.nan; f["fuel"] = float(sum(int(z_) for z_ in (f["glob"] < 1, f["glob_4h"] < 0, f["oi_4h"] >= 0, f["funding"] <= .01, f["vs_vwap24"] > 0))) if ok else np.nan
    return f


def emas(p, q):
    """15m / 1h EMA structure at time q from fapi klines (closed bars only)"""
    f = {}
    for tf, ms, n4 in (("15m", 15 * MIN, 16), ("1h", HR, 4)):
        try: x = HM.api(f"/fapi/v1/klines?symbol={p}&interval={tf}&endTime={q - 1}&limit=499")
        except Exception: x = []
        time.sleep(.1); x = [k for k in x if int(k[6]) < q]
        if len(x) < 210: continue
        k = pd.Series([float(z[4]) for z in x]); E = {n: k.ewm(span=n, adjust=False).mean() for n in (5, 8, 13, 20, 50, 200)}; g = lambda a, b: (a / b - 1) * 100; L = lambda s: float(s.iloc[-1])
        g25, g52 = g(E[20], E[50]), g(E[50], E[200]); f |= {f"px_50_{tf}": g(L(k), L(E[50])), f"px_200_{tf}": g(L(k), L(E[200])), f"e50_200_{tf}": L(g52), f"e20_50_{tf}": L(g25), f"exp20_50_{tf}": L(g25) - float(g25.iloc[-1 - n4]), f"exp50_200_{tf}": L(g52) - float(g52.iloc[-1 - n4]), f"slope50_{tf}": g(L(E[50]), float(E[50].iloc[-1 - n4])), f"ribbon_{tf}": float(sum(L(E[a]) > L(E[b]) for a, b in ((5, 8), (8, 13), (13, 20), (20, 50))))}
        if tf == "1h": f["early_regime"] = float(L(k) > L(E[200]) and L(E[50]) < L(E[200]))
    return f


def outcome(G, q, E0, te):
    E = G["o"][q] * 1.001; n = min(len(G["t"]), int(np.searchsorted(G["t"], G["t"][q] + 5 * DAY))); s = E * .9; z = np.nonzero(G["l"][q:n] <= s)[0]; e = q + (z[0] if len(z) else n - q); mx = (G["h"][q:max(e, q + 1)].max() / E - 1) * 100; full = n - q >= 7198 or len(z) > 0
    la, x, px = TE.trend(G, q, E, "1h<EMA20", E * (100 - 10 + TK) / (100 - TK), int(G["t"][q]) + 5 * DAY, E); return dict(REACH=mx, RAN=float(mx >= 30) if full or mx >= 30 else np.nan, NET=HM.net(E, px * .999, TK) + (G["fund"][x] - G["fund"][q]) * E0 / E, why=la, full=full)


def build(job):
    src, p, te, E, meta, a, ft, fr, btc = job
    G = TE.prep(a, te, ft, fr, E); i0 = G["i0"]; g = {k: G[k][i0:] for k in ("t", "o", "h", "l", "c", "fund")}; w, j, n0 = HM.base(g, E, 24, 6.0)
    if w != "TP": return []
    J = j + i0; tr = TE.trig(G, E, J); out = []; ms = [("M1", J + 1), ("M2", J + 61)] + ([("M3", tr["UP10"])] if "UP10" in tr else [])
    M = met(p, int(G["t"][J]) - 2 * DAY, int(G["t"][J]) + 2 * DAY)
    for nm, q in ms:
        if q >= len(G["t"]) - 30 or q < 2900: continue
        try: out.append(dict(src=src, pair=p, te=te, E=E, m=nm, qt=int(G["t"][q]), **meta, **feats(G, a["tbq"], q, te, i0, E, M, ft, fr, btc, np.nan), **outcome(G, q, E, te)))
        except Exception as x: print("skip", p, te, nm, repr(x)[:80])
    return out


def main():
    A = pd.read_pickle(os.path.join(W, "httrend_A.pkl")); A = A[A.w == "TP"]; x = []; s = int(A.te.min()) - 3 * DAY
    while s < NOW:
        k = HM.api(f"/fapi/v1/klines?symbol=BTCUSDT&interval=1h&startTime={s}&limit=1500"); x += k
        if len(k) < 1500: break
        s = int(k[-1][0]) + 1
    btc = (np.array([int(k[0]) + HR for k in x]), np.array([float(k[4]) for k in x])); btc = (btc[0][btc[0] <= NOW], btc[1][btc[0] <= NOW])
    need = {(r.pair, ds) for r in A.itertuples() for ds in C.days_of(r.te - 2 * DAY, min(r.te + 2 * DAY, NOW))}; print("met days", len(need), flush=True)
    with ThreadPoolExecutor(12) as e: list(e.map(lambda q: met_day(*q), need))
    rc = os.path.join(W, "htgood_paths.pkl"); PC = pickle.load(open(rc, "rb")) if os.path.exists(rc) else {}; rows = []
    for r in A.itertuples():
        p, te, E = r.pair, int(r.te), float(r.E); meta = dict(era=r.era, kept=r.kept)
        if r.src != "REAL":
            a = C.k1m(p, te - TE.PRE, te + 2 * TE.POST); a = C.grid(a, max(te - TE.PRE, int(a["t"][0])), min(te + 2 * TE.POST, int(a["t"][-1]) + MIN)); ft, fr = C.funding(p)
        else:
            if (p, te) not in PC:
                out, s = [], te - TE.PRE; e = min(te + 2 * TE.POST, NOW)
                while s < e:
                    k = HM.api(f"/fapi/v1/klines?symbol={p}&interval=1m&startTime={s}&endTime={e - 1}&limit=1000")
                    if not k: break
                    out += [[float(v) for v in q_[:11]] for q_ in k]; s = int(k[-1][0]) + MIN; time.sleep(.35)
                f = HM.api(f"/fapi/v1/fundingRate?symbol={p}&startTime={te - 5 * DAY}&endTime={e}&limit=1000"); PC[(p, te)] = (np.array(out), [(int(q_["fundingTime"]), float(q_["fundingRate"])) for q_ in f]); pickle.dump(PC, open(rc, "wb"))
            z, f = PC[(p, te)]; z = z[z[:, 0] + MIN <= NOW]; a = {k: z[:, i] for k, i in zip(("t", "o", "h", "l", "c", "v", "x", "qv", "n", "tbv", "tbq"), range(11))}; a["t"] = a["t"].astype("int64"); ft, fr = np.array([q_[0] for q_ in f], "int64"), np.array([q_[1] for q_ in f])
        rows += build((r.src, p, te, E, meta, a, ft, fr, btc))
    X = pd.DataFrame(rows); pm = {}
    for p, q in {(r.pair, r.qt) for r in X.itertuples()}:
        try: pm[(p, q)] = prem(p, q)
        except Exception: pm[(p, q)] = np.nan
    X["prem60"] = [pm[(p, q)] for p, q in zip(X.pair, X.qt)]; em = {k: emas(*k) for k in pm}; X = pd.concat([X, pd.DataFrame([em[(p, q)] for p, q in zip(X.pair, X.qt)], index=X.index)], axis=1); X.to_pickle(os.path.join(W, "htgood.pkl")); print(X.groupby(["src", "m"]).size().to_string(), "\n", X.isna().mean()[lambda s: s > .02].round(2).to_string())


if __name__ == "__main__": main()
