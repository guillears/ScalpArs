#!/usr/bin/env python3
"""HT_TREND_EXIT_2026-11-30 — see reports/HT_TREND_EXIT_2026-11-30_PREREG.md (research only). argv: htmoon.pkl (scratch; its folder holds htmoon_oos.pkl, ht65.pkl)"""
import importlib, itertools, os, pickle, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; PK = sys.argv[1]; W = os.path.dirname(PK); sys.argv = [sys.argv[0], os.path.join(W, "ht65.pkl")]
HM = importlib.import_module("HT_MOONSHOT_2026-11-29"); C, MIN, HR, DAY, NOW = HM.C, HM.MIN, HM.HR, HM.DAY, HM.NOW; TK = HM.TK; PRE, POST = 8 * DAY, 5 * DAY; rng = np.random.default_rng(30)
T = {**{f"15m<EMA{n}": ("ema", 15, n) for n in (20, 50, 100)}, **{f"1h<EMA{n}": ("ema", 60, n) for n in (20, 50)}, **{f"low{h}h": ("don", h) for h in (6, 12, 24)},
     **{f"{k}xATR1h": ("atr", k) for k in (3, 5, 8)}, **{f"trail{x}%": ("pct", x) for x in (20, 30, 40)}, **{f"stale{h}h": ("stale", h) for h in (6, 12, 24)},
     "1hEMA5<13": ("x", 60, 5, 13), "1hEMA8<20": ("x", 60, 8, 20), "15mEMA20<50": ("x", 15, 20, 50), "1h<EMA13": ("ema", 60, 13), "1h gap20-50 shrinks": ("gap",), "1h half of max ext50": ("ext",)}
TRG = ["UP10", "UP20", "UP30", "UP50", "NEWHIGH", "RECLAIM", "STACK15", "EXP1H"]


def prep(a, te, ft, fr, E):
    """full 1m grid (with history) → arrays + per-1m-bar flags known at that bar's close"""
    t, o, h, l, c = (a[k] for k in "tohlc"); n = len(t); G = dict(t=t, o=o, h=h, l=l, c=c, qv=a.get("qv"), i0=int(np.searchsorted(t, te)))
    ex = {}
    for m in (15, 60):
        b = t // (m * MIN); e = np.nonzero(np.r_[np.diff(b), 1])[0]; e = e[(t[e] + MIN) % (m * MIN) == 0]; st = np.searchsorted(b, b[e])
        H = np.array([h[x:y + 1].max() for x, y in zip(st, e)]); L = np.array([l[x:y + 1].min() for x, y in zip(st, e)]); K = c[e]; ex[m] = (e, H, L, K)
    for nm, s in T.items():
        f = np.zeros(n, bool)
        if s[0] == "ema": e, H, L, K = ex[s[1]]; m_ = pd.Series(K).ewm(span=s[2], adjust=False).mean().values; f[e[K < m_]] = True
        elif s[0] == "don": e, H, L, K = ex[15]; w = pd.Series(L).shift(1).rolling(s[1] * 4).min().values; f[e[K < w]] = True
        elif s[0] == "x": e, H, L, K = ex[s[1]]; k = pd.Series(K); f[e[(k.ewm(span=s[2], adjust=False).mean() < k.ewm(span=s[3], adjust=False).mean()).values]] = True
        elif s[0] == "gap": e, H, L, K = ex[60]; k = pd.Series(K); z = k.ewm(span=20, adjust=False).mean() / k.ewm(span=50, adjust=False).mean(); f[e[(z < z.shift(3)).values]] = True
        elif s[0] == "ext": e, H, L, K = ex[60]; k = pd.Series(K); G["ext"] = (e, (k / k.ewm(span=50, adjust=False).mean() - 1).values); continue
        else: continue
        G[nm] = f
    e, H, L, K = ex[15]; k = pd.Series(K); E_ = {n_: k.ewm(span=n_, adjust=False).mean().values for n_ in (20, 50, 200)}; G["st15"] = (e, (E_[20] > E_[50]) & (E_[50] > E_[200]))
    e, H, L, K = ex[60]; k = pd.Series(K); a2, a5 = k.ewm(span=20, adjust=False).mean(), k.ewm(span=50, adjust=False).mean(); z = a2 / a5; G["ex1"] = (e, ((k > a5) & (a2 > a5) & (z > z.shift(3))).values)
    e, H, L, K = ex[60]; pc = np.r_[np.nan, K[:-1]]; tr = np.maximum(H - L, np.maximum(abs(H - pc), abs(L - pc))); A = pd.Series(tr).rolling(14).mean().values; v = np.full(n, np.nan); v[e] = A; G["atr"] = pd.Series(v).ffill().shift(1).values     # absolute price, last closed 1h bar
    G["fund"] = C.fund_cum(t, o, E, 1, ft, fr, te); return G


def trend(G, q, E, nm, hs, cap_t, pk0):
    """in T mode from 1m bar q (inclusive); hard stop = price hs; → (label, bar, exit price)"""
    s = T[nm]; n = int(np.searchsorted(G["t"], cap_t)); n = min(n, len(G["t"])); h, l, o, c = (G[k][q:n] for k in "hloc")
    if not len(h): return "OPEN", q - 1, G["c"][q - 1]
    pk = np.maximum.accumulate(np.r_[pk0, h])[:-1]; st = np.full(len(h), hs)
    if s[0] == "pct": st = np.maximum(st, pk * (1 - s[1] / 100))
    elif s[0] == "atr": st = np.fmax(st, pk - s[1] * G["atr"][q:n])
    k = np.nonzero(l <= st)[0]; a = k[0] if len(k) else 10 ** 9; b = 10 ** 9
    if nm in G: z = np.nonzero(G[nm][q:n])[0]; b = z[0] if len(z) else 10 ** 9
    elif s[0] == "ext":
        e, x = G["ext"]; m = (e >= q) & (e < n)
        if m.any(): z = np.nonzero(x[m] < .5 * np.maximum.accumulate(x[m]))[0]; b = int(e[m][z[0]] - q) if len(z) else 10 ** 9
    elif s[0] == "stale":
        new = np.r_[True, h[1:] > pk[1:]]; last = np.maximum.accumulate(np.where(new, np.arange(len(h)), 0)); z = np.nonzero(np.arange(len(h)) - last >= s[1] * 60)[0]; b = z[0] if len(z) else 10 ** 9
    if a <= b and a < 10 ** 9: return "stop", q + a, min(st[a], o[a])
    if b < 10 ** 9 and q + b + 1 < len(G["t"]): return "trend", q + b + 1, G["o"][q + b + 1]
    return ("cap" if G["t"][n - 1] + MIN >= cap_t else "OPEN"), n - 1, c[-1]


def trig(G, E, j):
    out = {}; t, c, h, l = G["t"], G["c"], G["h"], G["l"]; e = np.nonzero((t + MIN) % (5 * MIN) == 0)[0]; lim = min(j + 1440, len(t) - 2); e = e[(e > j + 4) & (e < lim)]; pk = np.maximum.accumulate(h[G["i0"]:]); o0 = G["i0"]
    for b in e:
        for x in (10, 20, 30, 50):
            if f"UP{x}" not in out and c[b] >= E * (1 + x / 100): out[f"UP{x}"] = b + 1
        if "NEWHIGH" not in out and c[b] > pk[b - 5 - o0]: out["NEWHIGH"] = b + 1
        if "RECLAIM" not in out and l[j + 1:b - 4].min(initial=np.inf) < E * 1.02 and c[b] > E * 1.0607: out["RECLAIM"] = b + 1
    for nm_, key in (("STACK15", "st15"), ("EXP1H", "ex1")):
        e_, f_ = G[key]; pr = np.nonzero(e_ <= j)[0]
        if len(pr) and not f_[pr[-1]]:
            z = np.nonzero((e_ > j) & (e_ < lim) & f_)[0]
            if len(z): out[nm_] = int(e_[z[0]]) + 1
    return out


def one(rec, a, ft, fr, te, E):
    G = prep(a, te, ft, fr, E); g = {k: G[k][G["i0"]:] for k in ("t", "o", "h", "l", "c")}; g["fund"] = G["fund"][G["i0"]:]; w, j, n0 = HM.base(g, E, 24, 6.0); D = lambda q: int(G["t"][q] // DAY); J = j + G["i0"]
    res = {**rec, "w": w, "TODAY": (n0, D(J), w, 0)}; s4 = HM.npx(E, -4); z = np.nonzero(g["l"] <= s4)[0]; e = z[0] if len(z) else len(g["t"]); res["MFE5"] = (g["h"][:max(e, 1)].max() / E - 1) * 100; res["MFE5raw"] = (g["h"].max() / E - 1) * 100
    cap = te + POST; B = []
    for hs, nm in itertools.product((-4., .2, -10.), T):
        k = f"A stop{hs:+g} {nm}"
        if w != "TP": res[k] = res["TODAY"]; continue
        la, q, px = trend(G, J + 1, E, nm, HM.npx(E, hs), cap, HM.tpx(E, 6)); res[k] = (HM.net(E, px * .999, TK) + G["fund"][q], D(q), la, (q - J) / 60)
    if w == "TP":
        tr = trig(G, E, J); hi = min(len(G["t"]) - 5, J + 1440); rs = rng.integers(J + 5, max(hi, J + 6), 5); items = list(tr.items()) + [("RANDOM", int(q)) for q in rs]
        for nm_, q in items:
            if q >= len(G["t"]) - 3: continue
            E2 = G["o"][q] * 1.001; row = {**rec, "trg": nm_, "ent_t": int(G["t"][q]), "up": (G["o"][q] / E - 1) * 100}; hs = E2 * (100 - 10 + TK) / (100 - TK)
            for nm in T:
                la, x, px = trend(G, q, E2, nm, hs, int(G["t"][q]) + POST, E2); row[nm] = (HM.net(E2, px * .999, TK) + (G["fund"][x] - G["fund"][q]) * E / E2, D(x), la, (x - q) / 60)
            B.append(row)
    return res, B


def fapi_path(p, te):
    out, s, e = [], te - PRE, min(te + 2 * POST, NOW)
    while s < e:
        x = HM.api(f"/fapi/v1/klines?symbol={p}&interval=1m&startTime={s}&endTime={e - 1}&limit=1000")
        if not x: break
        out += [[float(v) for v in q[:8]] for q in x]; s = int(x[-1][0]) + MIN; time.sleep(.35)
    a = np.array(out); a = a[a[:, 0] + MIN <= NOW]; a = {k: a[:, i] for k, i in zip(("t", "o", "h", "l", "c", "v", "x", "qv"), range(8))}; a["t"] = a["t"].astype("int64")
    f = HM.api(f"/fapi/v1/fundingRate?symbol={p}&startTime={te}&endTime={e}&limit=1000"); return a, np.array([int(q["fundingTime"]) for q in f], "int64"), np.array([float(q["fundingRate"]) for q in f])


def main():
    Z = pd.read_pickle(PK); O = pd.read_pickle(os.path.join(W, "htmoon_oos.pkl")); D = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_ht_1129.pkl"))
    jobs = [("PASS", r.pair, int(r.te), float(r.E), float(r.net)) for r in D.itertuples()] + [("REFUSED", r.pair, int(r.te), float(r.E), float(r.net)) for r in O.itertuples() if r.TODAY is not None]
    need = {(p, ds) for _, p, t, _, _ in jobs for ds in C.days_of(t - PRE, t + 2 * POST)}; need = {(p, ds) for p, ds in need if ds < "2026-11-29"}
    bad = [q for q in need if q[1] >= "2026-11-15" and os.path.exists(os.path.join(C.K1, q[0], q[1] + ".npz")) and len(np.load(os.path.join(C.K1, q[0], q[1] + ".npz"))["t"]) < 1440]
    for q in bad: os.remove(os.path.join(C.K1, q[0], q[1] + ".npz"))
    miss = [q for q in need if not os.path.exists(os.path.join(C.K1, q[0], q[1] + ".npz"))]; print("jobs", len(jobs), "fetch", len(miss), "refetch partial", len(bad), flush=True)
    with ThreadPoolExecutor(12) as ex: list(ex.map(lambda q: C.fetch_kday(*q), miss))
    C._KC.clear(); fm = {}
    for _, p, t, _, _ in jobs: fm.setdefault(p, set()).update(pd.Timestamp(x, unit="ms").strftime("%Y-%m") for x in (t, t + POST, t + 2 * POST))
    for p, m in fm.items():
        try: C.fetch_funding(p, m)
        except SystemExit: print("fapi stop"); break
        except Exception as x: print("funding", p, x)
    C._FC.clear(); RA, RB = [], []
    for src, p, t, E, ref in jobs:
        a = C.k1m(p, t - PRE, t + 2 * POST)
        if a is None or not len(a["t"]): continue
        gg = C.grid(a, max(t - PRE, int(a["t"][0])), min(t + 2 * POST, int(a["t"][-1]) + MIN)); ft, fr = C.funding(p); r, b = one(dict(src=src, pair=p, te=t, ref=ref, era="", kept=src == "PASS", E=E), {k: gg[k] for k in ("t", "o", "h", "l", "c", "qv")}, ft, fr, t, E); RA.append(r); RB += b
    t65 = pd.read_pickle(os.path.join(W, "ht65.pkl")); oo = pd.concat([pd.read_csv(os.path.join(R, "exports_archive", f), low_memory=False, usecols=lambda c: c in ("opened_at", "pair", "entry_strategy", "entry_price", "status")) for f in sorted(os.listdir(os.path.join(R, "exports_archive"))) if f.startswith("scalpars_orders_")]); oo = oo[(oo.entry_strategy == "FRENZY_WILLY_HT") & (oo.status == "CLOSED")]; px = {(a, b): c for a, b, c in zip(oo.opened_at.astype(str).str[:16], oo.pair, oo.entry_price)}
    cf = os.path.join(W, "httrend_paths.pkl"); PATH = pickle.load(open(cf, "rb")) if os.path.exists(cf) else {}
    for r in t65.to_dict("records"):
        k = (r["pair"], int(r["te"]))
        if k not in PATH: PATH[k] = fapi_path(*k); pickle.dump(PATH, open(cf, "wb"))
        a, ft, fr = PATH[k]; E = float(px[(r["opened"], r["pair"])]); x, b = one(dict(src="REAL", pair=r["pair"], te=k[1], ref=r["net"], era=r["era"], kept=not (r["FS"] or r["NH"] or r["BU"]), E=E), a, ft, fr, k[1], E); RA.append(x); RB += b
    pd.DataFrame(RA).to_pickle(os.path.join(W, "httrend_A.pkl")); pd.DataFrame(RB).to_pickle(os.path.join(W, "httrend_B.pkl"))
    A = pd.DataFrame(RA); print(A.groupby("src").size().to_dict(), "parity |Δ|>0.15:", (abs(A.TODAY.str[0] - A.ref) > .15).groupby(A.src).sum().to_dict())


if __name__ == "__main__": main()
